//! LBQ CPU/Wasm inference. Weights are unpacked once, shared across utterances.
//! Matrix rows are always contiguous along the channel axis.
//! Intermediate activations reuse a thread-local scratch workspace, and both
//! `edge.0` and `PitchBranch::conv` are algebraically factored at load time.

mod entropy;
mod kernel;
mod weights;

use std::cell::RefCell;
use weights::Reader;

const KANA: usize = 128;
const PHRASE: usize = 64;
const CTX_DIM: usize = 32;
const EDGE_CTX_DIM: usize = 16;
const DILATIONS_V1: [usize; 4] = [1, 2, 4, 1];
const DILATIONS_V2: [usize; 4] = [1, 2, 4, 8];
const ALIBI_SLOPES: [f32; 4] = [0.5, 0.25, 0.125, 0.0625];

fn conv_dilations(layers: usize, arch: u8) -> Vec<usize> {
    if arch == 1 {
        return vec![1; layers];
    }
    match layers {
        8 => vec![1, 1, 2, 4, 4, 2, 1, 1],
        5 => vec![1, 2, 4, 2, 1],
        _ => (0..layers)
            .map(|i| 1usize << i.min(layers - 1 - i).min(2))
            .collect(),
    }
}

#[derive(Default)]
struct Scratch {
    pooled: Vec<f32>,
    norm: Vec<f32>,
    expanded: Vec<f32>,
    local: Vec<f32>,
    proj: Vec<f32>,
    qkv: Vec<f32>,
    attn_weights: Vec<f32>,
    attn_out: Vec<f32>,
    sem: Vec<f32>,
    prefix_mean: Vec<f32>,
    sum_f64: Vec<f64>,
    tail_in: Vec<f32>,
    edge_hidden: Vec<f32>,
    edge_out: Vec<f32>,
    word_ctx: Vec<f32>,
    phrase_in: Vec<f32>,
    phrase_stem: Vec<f32>,
    branch_x: Vec<f32>,
    branch_norm: Vec<f32>,
    branch_proj: Vec<f32>,
    branch_delta: Vec<f32>,
    branch_out: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

struct Linear {
    input: usize,
    output: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    fn from_raw(input: usize, output: usize, weight: Vec<f32>, bias: Vec<f32>) -> Self {
        Self {
            input,
            output,
            weight: kernel::pack(weight, input, output),
            bias,
        }
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.; x.len() / self.input * self.output];
        kernel::multiply(x, &self.weight, &self.bias, self.input, &mut y);
        y
    }

    fn apply_into(&self, x: &[f32], out: &mut Vec<f32>) {
        let len = x.len() / self.input * self.output;
        out.resize(len, 0.);
        kernel::multiply(x, &self.weight, &self.bias, self.input, out);
    }
}

struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn apply_into(&self, x: &[f32], y: &mut Vec<f32>) {
        let d = self.gain.len();
        y.resize(x.len(), 0.);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            for (row, out) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
                kernel::norm_row(row, &self.gain, &self.bias, out);
            }
            return;
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let stop = x.len() / (4 * d) * (4 * d);
            for (rows, out) in x[..stop]
                .chunks_exact(4 * d)
                .zip(y[..stop].chunks_exact_mut(4 * d))
            {
                self.rows::<4>(rows, out);
            }
            for (row, out) in x[stop..].chunks_exact(d).zip(y[stop..].chunks_exact_mut(d)) {
                self.rows::<1>(row, out);
            }
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    fn rows<const N: usize>(&self, x: &[f32], y: &mut [f32]) {
        let d = self.gain.len();
        debug_assert_eq!(x.len(), N * d);
        let mut mean = [-0.; N];
        let mut variance = [0.; N];
        for k in 0..d {
            for (j, sum) in mean.iter_mut().enumerate() {
                *sum += x[j * d + k];
            }
        }
        for value in &mut mean {
            *value /= d as f32;
        }
        for k in 0..d {
            for (j, sum) in variance.iter_mut().enumerate() {
                *sum += (x[j * d + k] - mean[j]).powi(2);
            }
        }
        for (j, (row, out)) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)).enumerate() {
            let scale = 1. / (variance[j] / d as f32 + 1e-5).sqrt();
            for (((z, g), b), v) in row.iter().zip(&self.gain).zip(&self.bias).zip(out) {
                *v = (z - mean[j]) * scale * g + b;
            }
        }
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = Vec::with_capacity(x.len());
        self.apply_into(x, &mut y);
        y
    }
}

fn pool<T: Copy + Into<usize>>(table: &[f32], ids: &[T], out: &mut [f32]) -> Result<(), String> {
    let d = out.len();
    let mut total = 0.;
    for (pos, &symbol) in ids.iter().enumerate() {
        let id = symbol.into();
        if id == 0 {
            continue;
        }
        let row = table
            .get(id * d..(id + 1) * d)
            .ok_or("embedding ID out of range")?;
        let weight = 1. / ((pos + 1) as f32).sqrt();
        total += weight;
        kernel::add_scaled(out, row, weight);
    }
    if total != 0. {
        let inv = 1. / total;
        for v in out {
            *v *= inv;
        }
    }
    Ok(())
}

struct Block {
    dilation: usize,
    norm: Norm,
    expand: Linear,
    taps: Vec<f32>,
    bias: Vec<f32>,
    output: Linear,
}

impl Block {
    fn apply(&self, x: &mut [f32], s: &mut Scratch) {
        self.norm.apply_into(x, &mut s.norm);
        self.expand.apply_into(&s.norm, &mut s.expanded);
        let h = self.bias.len();
        let t = s.expanded.len() / (2 * h);
        let dil = self.dilation;
        s.local.resize(t * h, 0.);
        for (i, row) in s.local.chunks_exact_mut(h).enumerate() {
            row.copy_from_slice(&self.bias);
            for (tap, weight) in self.taps.chunks_exact(h).enumerate() {
                // tap in 0..5 corresponds to offset (tap as isize - 2) * dil
                let shift = tap * dil;
                let center = 2 * dil;
                if i + shift >= center {
                    let src_t = i + shift - center;
                    if src_t < t {
                        let from = src_t * 2 * h;
                        kernel::madd_slice(row, weight, &s.expanded[from..from + h]);
                    }
                }
            }
        }
        for (row, out) in s.expanded.chunks_exact(2 * h).zip(s.local.chunks_exact_mut(h)) {
            kernel::silu_multiply(&row[h..], out);
        }
        self.output.apply_into(&s.local, &mut s.proj);
        kernel::add_slice(x, &s.proj);
    }
}

struct Attention {
    alibi: bool,
    norm: Norm,
    qkv: Linear,
    output: Linear,
    ff_norm: Norm,
    ff_in: Linear,
    ff_out: Linear,
}

impl Attention {
    fn apply(&self, x: &mut [f32], s: &mut Scratch) {
        self.norm.apply_into(x, &mut s.norm);
        self.qkv.apply_into(&s.norm, &mut s.qkv);
        let rank = self.output.input;
        let head = rank / 4;
        let scale = 1. / (head as f32).sqrt();
        let n = s.qkv.len() / (3 * rank);
        s.attn_weights.resize(n, 0.);
        s.attn_out.clear();
        s.attn_out.resize(n * rank, 0.);
        for (qi, (query, dst)) in s
            .qkv
            .chunks_exact(3 * rank)
            .zip(s.attn_out.chunks_exact_mut(rank))
            .enumerate()
        {
            for (head_idx, &slope) in ALIBI_SLOPES.iter().enumerate() {
                let h = head_idx * head;
                let q = &query[h..h + head];
                let mut maximum = f32::NEG_INFINITY;
                for (kj, (w, row)) in s
                    .attn_weights
                    .iter_mut()
                    .zip(s.qkv.chunks_exact(3 * rank))
                    .enumerate()
                {
                    let k = &row[rank + h..rank + h + head];
                    let mut score = kernel::dot_f32(q, k) * scale;
                    if self.alibi {
                        score -= slope * (qi.abs_diff(kj) as f32);
                    }
                    *w = score;
                    maximum = maximum.max(score);
                }
                let mut sum = 0.;
                for w in &mut s.attn_weights {
                    *w = (*w - maximum).exp();
                    sum += *w;
                }
                let inv_sum = 1. / sum;
                for (&w, row) in s.attn_weights.iter().zip(s.qkv.chunks_exact(3 * rank)) {
                    let v = &row[2 * rank + h..2 * rank + h + head];
                    kernel::add_scaled(&mut dst[h..h + head], v, w * inv_sum);
                }
            }
        }
        self.output.apply_into(&s.attn_out, &mut s.proj);
        kernel::add_slice(x, &s.proj);
        self.ff_norm.apply_into(x, &mut s.norm);
        self.ff_in.apply_into(&s.norm, &mut s.expanded);
        kernel::silu(&mut s.expanded);
        self.ff_out.apply_into(&s.expanded, &mut s.proj);
        kernel::add_slice(x, &s.proj);
    }
}

struct PitchConv {
    norm: Norm,
    /// `[W_left (64x64); W_mid (64x64); W_right (64x64)]` stacked into a single `(192, 64)` GEMM.
    stacked: Linear,
    bias: Vec<f32>,
    dilation: usize,
}

struct PitchBranch {
    conv: Vec<PitchConv>,
    norm: Norm,
    logits: Linear,
}

struct PhraseHead {
    context: Vec<f32>,
    kana: Vec<f32>,
    ctx_proj: Option<Linear>,
    projection: Linear,
    branches: Vec<PitchBranch>,
}

/// Stateless forward passes over a validated, group-dequantized model.
pub struct Network {
    arch: u8,
    chars: Vec<f32>,
    parts: Vec<f32>,
    compose: Linear,
    inject: Linear,
    blocks: Vec<Block>,
    attention: Attention,
    norm: Norm,
    kana: Vec<f32>,
    edge_ctx: Vec<f32>,
    /// Factored `edge.0`: `sem` maps `x[t]` (d) -> `[S(p), E(p), M(p)]` (3*p).
    edge_sem: Linear,
    /// Factored `edge.0`: `tail` maps `[kana(32), (ctx(16)), feat(8)]` -> `p` (with bias).
    edge_tail: Linear,
    edge_out: Linear,
    unknown: (Linear, Linear),
    phrase: Vec<PhraseHead>,
}

fn factor_edge_input(
    raw: &[f32],
    bias: Vec<f32>,
    d: usize,
    tail: usize,
    p: usize,
) -> (Linear, Linear) {
    let full_in = 3 * d + tail;
    debug_assert_eq!(raw.len(), p * full_in);
    let mut w_sem = Vec::with_capacity(3 * p * d);
    // Rows 0..p = W_start, p..2p = W_end, 2p..3p = W_mean
    for part in 0..3 {
        let off = part * d;
        for row in raw.chunks_exact(full_in) {
            w_sem.extend_from_slice(&row[off..off + d]);
        }
    }
    let mut w_tail = Vec::with_capacity(p * tail);
    for row in raw.chunks_exact(full_in) {
        w_tail.extend_from_slice(&row[3 * d..full_in]);
    }
    (
        Linear::from_raw(d, 3 * p, w_sem, vec![0.; 3 * p]),
        Linear::from_raw(tail, p, w_tail, bias),
    )
}

fn stack_pitch_conv(raw: &[f32], bias: Vec<f32>, norm: Norm, dilation: usize) -> PitchConv {
    debug_assert_eq!(raw.len(), PHRASE * 3 * PHRASE);
    // Rearrange `[64, 3*64]` -> `[3*64, 64]` so a single GEMM produces `[left, mid, right]`.
    let mut stacked = Vec::with_capacity(3 * PHRASE * PHRASE);
    for slot in 0..3 {
        let off = slot * PHRASE;
        for row in raw.as_chunks::<{ 3 * PHRASE }>().0 {
            stacked.extend_from_slice(&row[off..off + PHRASE]);
        }
    }
    PitchConv {
        norm,
        stacked: Linear::from_raw(PHRASE, 3 * PHRASE, stacked, vec![0.; 3 * PHRASE]),
        bias,
        dilation,
    }
}

impl Network {
    pub fn load(data: &[u8]) -> Result<Self, String> {
        let decoded;
        let data = if data.starts_with(b"LBE1") {
            decoded = entropy::unpack(data)?;
            decoded.as_slice()
        } else if data.starts_with(b"LBE2") {
            decoded = entropy::unpack_split(data, weights::layout_specs)?;
            decoded.as_slice()
        } else {
            data
        };
        let (mut r, d, layers, rank, pitch_counts, arch) = Reader::open(data)?;
        let p = d / 2;
        let h = 2 * d;
        let chars = r.matrix(1024, d)?;
        let parts = r.int8(1024 * p)?;
        let compose = r.linear(p, d, false)?;
        let inject = r.linear(8, d, false)?;
        let dilations = conv_dilations(layers, arch);
        let mut blocks = Vec::with_capacity(layers);
        for dilation in dilations {
            let norm = r.norm(d)?;
            let expand = r.linear(d, 2 * h, true)?;
            let dw = r.int8(5 * h)?;
            // Depthwise kernels are stored [channel,1,5], but use [tap,channel].
            let taps = (0..5 * h).map(|i| dw[5 * (i % h) + i / h]).collect();
            let bias = r.int8(h)?;
            let output = r.linear(h, d, true)?;
            blocks.push(Block {
                dilation,
                norm,
                expand,
                taps,
                bias,
                output,
            });
        }
        let attention = Attention {
            alibi: arch == 2,
            norm: r.norm(d)?,
            qkv: r.linear(d, 3 * rank, false)?,
            output: r.linear(rank, d, false)?,
            ff_norm: r.norm(d)?,
            ff_in: r.linear(d, h, true)?,
            ff_out: r.linear(h, d, true)?,
        };
        let norm = r.norm(d)?;
        let kana = r.matrix(KANA, 32)?;
        let edge_ctx = if arch == 2 {
            r.matrix(256, EDGE_CTX_DIM)?
        } else {
            Vec::new()
        };
        let tail = 32 + if arch == 2 { EDGE_CTX_DIM } else { 0 } + 8;
        let (edge0_w, edge0_b) = r.linear_raw(3 * d + tail, p, true)?;
        let (edge_sem, edge_tail) = factor_edge_input(&edge0_w, edge0_b, d, tail, p);
        let edge_out = r.linear(p, 7, true)?;
        let unknown = (r.linear(d, 64, true)?, r.linear(64, 4 * KANA, true)?);
        let phrase_dilations = if arch == 2 { DILATIONS_V2 } else { DILATIONS_V1 };
        let mut phrase = Vec::new();
        for pitch_count in pitch_counts.into_iter().filter(|&n| n != 0) {
            let context = r.matrix(256, 16)?;
            let kana = r.matrix(KANA, 12)?;
            let (ctx_proj, projection) = if arch == 2 {
                (
                    Some(r.linear(d, CTX_DIM, true)?),
                    r.linear(PHRASE + CTX_DIM, PHRASE, true)?,
                )
            } else {
                (None, r.linear(PHRASE, PHRASE, true)?)
            };
            let mut branches = Vec::with_capacity(pitch_count);
            for _ in 0..pitch_count {
                let mut conv = Vec::with_capacity(phrase_dilations.len());
                for dilation in phrase_dilations {
                    let bnorm = r.norm(PHRASE)?;
                    let (w, b) = r.linear_raw(PHRASE * 3, PHRASE, true)?;
                    conv.push(stack_pitch_conv(&w, b, bnorm, dilation));
                }
                branches.push(PitchBranch {
                    conv,
                    norm: r.norm(PHRASE)?,
                    logits: r.linear(PHRASE, 5, true)?,
                });
            }
            phrase.push(PhraseHead {
                context,
                kana,
                ctx_proj,
                projection,
                branches,
            });
        }
        r.finish()?;
        Ok(Self {
            arch,
            chars,
            parts,
            compose,
            inject,
            blocks,
            attention,
            norm,
            kana,
            edge_ctx,
            edge_sem,
            edge_tail,
            edge_out,
            unknown,
            phrase,
        })
    }

    pub fn arch(&self) -> u8 {
        self.arch
    }

    pub fn needs_encoded_for_prosody(&self) -> bool {
        self.arch == 2 && !self.phrase.is_empty()
    }

    /// Encode character IDs, ragged IDS rows and the eight local lattice features.
    pub fn encode(
        &self,
        chars: &[u16],
        parts: &[Vec<u16>],
        features: &[[f32; 8]],
    ) -> Result<Vec<f32>, String> {
        if chars.is_empty() || parts.len() != chars.len() || features.len() != chars.len() {
            return Err("inconsistent or empty character input".into());
        }
        let d = self.compose.output;
        SCRATCH.with_borrow_mut(|s| {
            let p_len = chars.len() * self.compose.input;
            s.pooled.clear();
            s.pooled.resize(p_len, 0.);
            for (ids, output) in parts
                .iter()
                .zip(s.pooled.chunks_exact_mut(self.compose.input))
            {
                pool(&self.parts, ids, output)?;
            }
            let mut x = self.compose.apply(&s.pooled);
            for (&id, row) in chars.iter().zip(x.chunks_exact_mut(d)) {
                let offset = usize::from(id) * d;
                kernel::add_slice(
                    row,
                    self.chars
                        .get(offset..offset + d)
                        .ok_or("character ID out of range")?,
                );
            }
            self.inject.apply_into(features.as_flattened(), &mut s.proj);
            kernel::add_slice(&mut x, &s.proj);
            for block in &self.blocks {
                block.apply(&mut x, s);
            }
            self.attention.apply(&mut x, s);
            Ok(self.norm.apply(&x))
        })
    }

    /// Each output row contains a reading logit followed by six accent residuals (arch=1).
    pub fn score(
        &self,
        x: &[f32],
        spans: &[[usize; 2]],
        readings: &[Vec<u8>],
        features: &[[f32; 8]],
    ) -> Result<Vec<[f32; 7]>, String> {
        self.score_with_context(x, spans, readings, None, features)
    }

    /// Score edges with optional POS/connection context IDs (required when arch=2).
    pub fn score_with_context(
        &self,
        x: &[f32],
        spans: &[[usize; 2]],
        readings: &[Vec<u8>],
        contexts: Option<&[u8]>,
        features: &[[f32; 8]],
    ) -> Result<Vec<[f32; 7]>, String> {
        let d = self.compose.output;
        let p = self.edge_tail.output;
        let tail = self.edge_tail.input;
        if !x.len().is_multiple_of(d)
            || readings.len() != spans.len()
            || features.len() != spans.len()
        {
            return Err("inconsistent candidate input".into());
        }
        if self.arch == 2 {
            let Some(ctx) = contexts else {
                return Err("edge contexts required for arch=2".into());
            };
            if ctx.len() != spans.len() {
                return Err("inconsistent edge context length".into());
            }
        }
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        let t = x.len() / d;
        SCRATCH.with_borrow_mut(|s| {
            // 1. Pre-project character states once: X @ [W_start; W_end; W_mean]^T -> [T, 3*p]
            self.edge_sem.apply_into(x, &mut s.sem);
            // 2. Prefix sum of W_mean projections in f64 for precision parity.
            s.prefix_mean.clear();
            s.prefix_mean.resize((t + 1) * p, 0.);
            s.sum_f64.clear();
            s.sum_f64.resize(p, 0_f64);
            for (sem_row, dest_row) in s
                .sem
                .chunks_exact(3 * p)
                .zip(s.prefix_mean[p..].chunks_exact_mut(p))
            {
                let mean_part = &sem_row[2 * p..3 * p];
                for ((acc, &v), dst) in s.sum_f64.iter_mut().zip(mean_part).zip(dest_row) {
                    *acc += f64::from(v);
                    *dst = *acc as f32;
                }
            }
            // 3. Build compact tail inputs [E, tail] (40 or 56 floats/arc instead of 616).
            s.tail_in.clear();
            s.tail_in.reserve(spans.len() * tail);
            for (idx, ((&[i, j], reading), f)) in
                spans.iter().zip(readings).zip(features).enumerate()
            {
                if i >= j || j > t {
                    return Err("invalid candidate span".into());
                }
                let mut kana = [0.; 32];
                pool(&self.kana, reading, &mut kana)?;
                s.tail_in.extend_from_slice(&kana);
                if self.arch == 2 {
                    let c = usize::from(contexts.unwrap()[idx]) * EDGE_CTX_DIM;
                    s.tail_in
                        .extend_from_slice(&self.edge_ctx[c..c + EDGE_CTX_DIM]);
                }
                s.tail_in.extend_from_slice(f);
            }
            // 4. Tail GEMM + bias -> [E, p], then add start/end/mean span terms.
            self.edge_tail.apply_into(&s.tail_in, &mut s.edge_hidden);
            for (&[i, j], hidden_row) in spans.iter().zip(s.edge_hidden.chunks_exact_mut(p)) {
                let start_vec = &s.sem[i * 3 * p..i * 3 * p + p];
                let end_vec = &s.sem[(j - 1) * 3 * p + p..(j - 1) * 3 * p + 2 * p];
                let p_i = &s.prefix_mean[i * p..(i + 1) * p];
                let p_j = &s.prefix_mean[j * p..(j + 1) * p];
                let inv_len = 1. / (j - i) as f32;
                for k in 0..p {
                    hidden_row[k] += start_vec[k] + end_vec[k] + (p_j[k] - p_i[k]) * inv_len;
                }
            }
            kernel::silu(&mut s.edge_hidden);
            self.edge_out.apply_into(&s.edge_hidden, &mut s.edge_out);
            Ok(s.edge_out.as_chunks::<7>().0.to_vec())
        })
    }

    /// Four slots of 128 logits, only for an unknown character on the selected path.
    pub fn oov(&self, x: &[f32], position: usize) -> Result<Vec<f32>, String> {
        let d = self.compose.output;
        if !x.len().is_multiple_of(d) || position >= x.len() / d {
            return Err("invalid OOV position".into());
        }
        let mut hidden = self.unknown.0.apply(&x[position * d..(position + 1) * d]);
        kernel::silu(&mut hidden);
        Ok(self.unknown.1.apply(&hidden))
    }

    pub fn has_prosody(&self) -> bool {
        !self.phrase.is_empty()
    }

    pub(crate) fn paired(&self) -> bool {
        self.phrase.len() == 2
    }

    /// Five potentials per mora (arch=1).
    pub fn prosody(
        &self,
        ids: &[[u8; 3]],
        features: &[[f32; 24]],
    ) -> Result<Vec<[f32; 5]>, String> {
        self.prosody_with_context(ids, features, None)
    }

    /// Five potentials per mora, with optional `(word_x, mora_word)` for arch=2 contextual heads.
    pub fn prosody_with_context(
        &self,
        ids: &[[u8; 3]],
        features: &[[f32; 24]],
        context: Option<(&[f32], &[usize])>,
    ) -> Result<Vec<[f32; 5]>, String> {
        let head = self.phrase.first().ok_or("LBQ1 has no phrase head")?;
        if ids.len() != features.len() {
            return Err("inconsistent prosody input".into());
        }
        SCRATCH.with_borrow_mut(|s| {
            let mut values = head.score(ids, features, context, s)?;
            if let Some(other) = self.phrase.get(1) {
                let second = other.score(ids, features, context, s)?;
                kernel::add_slice(&mut values, &second);
                values.iter_mut().for_each(|v| *v *= 0.5);
            }
            Ok(values.as_chunks::<5>().0.to_vec())
        })
    }
}

impl PhraseHead {
    fn score(
        &self,
        ids: &[[u8; 3]],
        features: &[[f32; 24]],
        context: Option<(&[f32], &[usize])>,
        s: &mut Scratch,
    ) -> Result<Vec<f32>, String> {
        let has_ctx = self.ctx_proj.is_some();
        let mora_word = if let Some(proj) = &self.ctx_proj {
            let Some((word_x, mapping)) = context else {
                return Err("contextual phrase head requires word_x and mora_word".into());
            };
            if mapping.len() != ids.len() {
                return Err("inconsistent mora_word length".into());
            }
            proj.apply_into(word_x, &mut s.word_ctx);
            Some(mapping)
        } else {
            None
        };
        let row_width = PHRASE + if has_ctx { CTX_DIM } else { 0 };
        s.phrase_in.clear();
        s.phrase_in.reserve(ids.len() * row_width);
        for (m_idx, (&[ctx_id, first, second], feats)) in ids.iter().zip(features).enumerate() {
            let i = usize::from(ctx_id) * 16;
            s.phrase_in.extend_from_slice(&self.context[i..i + 16]);
            for kana in [first, second] {
                let k = usize::from(kana) * 12;
                s.phrase_in
                    .extend_from_slice(self.kana.get(k..k + 12).ok_or("invalid mora ID")?);
            }
            s.phrase_in.extend(feats.iter().map(|f| 3. * f));
            if let Some(mapping) = mora_word {
                let w = mapping[m_idx] * CTX_DIM;
                s.phrase_in.extend_from_slice(&s.word_ctx[w..w + CTX_DIM]);
            }
        }
        self.projection.apply_into(&s.phrase_in, &mut s.phrase_stem);
        let mut total = vec![0.; ids.len() * 5];
        for (idx, branch) in self.branches.iter().enumerate() {
            s.branch_x.clear();
            s.branch_x.extend_from_slice(&s.phrase_stem);
            branch.apply(s);
            if idx == 0 {
                total.copy_from_slice(&s.branch_out);
            } else {
                kernel::add_slice(&mut total, &s.branch_out);
            }
        }
        if self.branches.len() > 1 {
            let inv = 1. / self.branches.len() as f32;
            for v in &mut total {
                *v *= inv;
            }
        }
        Ok(total)
    }
}

impl PitchBranch {
    fn apply(&self, s: &mut Scratch) {
        let m = s.branch_x.len() / PHRASE;
        for layer in &self.conv {
            layer.norm.apply_into(&s.branch_x, &mut s.branch_norm);
            // Single GEMM produces [left(64), mid(64), right(64)] per mora; no 3x copy.
            layer.stacked.apply_into(&s.branch_norm, &mut s.branch_proj);
            s.branch_delta.resize(m * PHRASE, 0.);
            let dil = layer.dilation;
            for (t, dst) in s.branch_delta.as_chunks_mut::<PHRASE>().0.iter_mut().enumerate() {
                dst.copy_from_slice(&layer.bias);
                let mid = &s.branch_proj[t * 3 * PHRASE + PHRASE..t * 3 * PHRASE + 2 * PHRASE];
                kernel::add_slice(dst, mid);
                if t >= dil {
                    let left = &s.branch_proj[(t - dil) * 3 * PHRASE..(t - dil) * 3 * PHRASE + PHRASE];
                    kernel::add_slice(dst, left);
                }
                if t + dil < m {
                    let right = &s.branch_proj
                        [(t + dil) * 3 * PHRASE + 2 * PHRASE..(t + dil) * 3 * PHRASE + 3 * PHRASE];
                    kernel::add_slice(dst, right);
                }
            }
            kernel::silu(&mut s.branch_delta);
            kernel::add_slice(&mut s.branch_x, &s.branch_delta);
        }
        self.norm.apply_into(&s.branch_x, &mut s.branch_norm);
        self.logits.apply_into(&s.branch_norm, &mut s.branch_out);
    }
}
