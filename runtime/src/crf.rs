//! Tokyo-accent Viterbi on a selected lexical path.
//!
//! The two heads share segment geometry. Each edge chooses exactly one
//! legal nucleus or the flat label. A pause consumes one network row but
//! cannot occur inside any segment. LBQ2 mixes in expected H/L accuracy
//! from the original CRF before the final constrained Viterbi pass.

use crate::{Arc, Phrase};

const MAX_WORDS: usize = 8;
const MERGE_BIAS: [f64; 4] = [-2., 2., 2., 2.];
const SHIFT_COST: f64 = 0.75;
const NUMERIC_NUCLEUS_BONUS: f64 = 5.5;

fn small(c: char) -> bool {
    matches!(
        c,
        'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ャ' | 'ュ' | 'ョ' | 'ヮ'
    )
}

/// Split normalized katakana without allocating a string per input character.
fn units(mut s: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        let mut chars = s.chars();
        let c = chars.next()?;
        let mut bytes = c.len_utf8();
        if ('ァ'..='ヺ').contains(&c) && !small(c) && !matches!(c, 'ン' | 'ッ') {
            if let Some(next) = chars.next().filter(|&ch| small(ch)) {
                bytes += next.len_utf8();
            }
        }
        let (m, tail) = s.split_at(bytes);
        s = tail;
        Some(m)
    })
}

pub fn moras(s: &str) -> Vec<String> {
    units(s).map(str::to_owned).collect()
}

pub fn mora_count(s: &str) -> usize {
    units(s).count()
}

/// LBQ2 inputs, in the order of lexibit_yomi.prosody.inputs.
pub fn inputs(arcs: &[Arc]) -> (Vec<[u8; 3]>, Vec<[f32; 24]>) {
    fn flag(x: bool) -> f32 {
        u8::from(x) as f32
    }
    let mut ids = Vec::new();
    let mut features = Vec::new();
    for a in arcs {
        let e = &a.entry;
        let n = mora_count(&e.reading);
        let context = match (e.context, a.kind) {
            (0, "pause") => 3,
            (0, "number") => 2,
            (0, _) => 1,
            (value, _) => value,
        };
        let first = e.surface.chars().next().unwrap_or_default();
        let first_norm = crate::lattice::normalize_variant(first);
        let is_kanji = matches!(first, '㐀'..='鿿' | '𠀀'..='𯨟')
            || matches!(first_norm, '㐀'..='鿿' | '𠀀'..='𯨟');
        let width = e.surface.chars().take(6).count() as f32 / 6.;
        let k = e.accent;
        for (index, m) in units(&e.reading).chain((n == 0).then_some("")).enumerate() {
            let i = index + 1;
            let mut row = [context, 0, 0];
            for (slot, c) in row[1..].iter_mut().zip(m.chars()) {
                *slot = (c as u32).saturating_sub(0x30a0).try_into().unwrap_or(0);
            }
            ids.push(row);
            // The pause marker has n=0, i=1, so its signed remaining length is -1.
            let remaining = if n == 0 { -1. } else { (n - i).min(8) as f32 };
            features.push([
                flag(i == 1),
                flag(i == n),
                flag(i <= 2),
                flag(i + 1 >= n),
                i.min(8) as f32 / 8.,
                remaining / 8.,
                n.min(10) as f32 / 10.,
                width,
                flag(k == 0),
                flag(k == i),
                flag(k == i - 1 && k > 0),
                flag(k == i + 1),
                flag(k != 0 && i > k),
                flag(e.join == 1),
                flag(e.join == 2),
                flag(e.join == 3),
                e.cost as f32 / 15.,
                flag(is_kanji),
                flag(('ァ'..='ヺ').contains(&first)),
                flag(a.kind == "pause"),
                flag(!matches!(a.kind, "dict" | "patch" | "kana" | "pause")),
                flag(m == "ン"),
                flag(m == "ッ"),
                flag(m == "ー"),
            ]);
        }
    }
    (ids, features)
}

struct Span {
    first: usize,
    stop: usize,
    prior: usize,
    bias: f64,
}

impl Span {
    fn word_score(&self, row: &[f32; 6], k: usize) -> f64 {
        if k == self.prior {
            self.bias + row[2] as f64
        } else if k == 0 {
            self.bias + row[3] as f64 - 1.5
        } else {
            let d = self.prior.abs_diff(k) as f64;
            let scale = if k < self.prior { row[4] } else { row[5] };
            self.bias + d * scale as f64 - SHIFT_COST * d * d
        }
    }

    fn mora_edge(&self, rows: &[[f32; 5]], prefix: &[f64], k: usize, end: usize) -> MoraEdge {
        let i = self.first;
        let j = self.stop - 1;
        // Only a head drop starts high. A flat phrase stays high until its end.
        let lo = if k == 1 { i } else { i + 1 };
        let hi = if k == 0 { self.stop } else { i + k };
        let mut value = self.bias + rows[i][0] as f64 + prefix[hi] - prefix[lo];
        if k == self.prior {
            value += 1.5 + rows[j][3] as f64;
        }
        value += if k == 0 {
            rows[j][4]
        } else {
            rows[i + k - 1][2]
        } as f64;
        MoraEdge {
            end,
            k,
            lo,
            hi,
            score: value,
        }
    }
}

#[derive(Clone, Copy)]
struct Cell {
    score: f64,
    start: usize,
    nucleus: usize,
}

/// One LBQ2 label. The H interval is half open in network rows.
#[derive(Clone, Copy)]
struct MoraEdge {
    end: usize,
    k: usize,
    lo: usize,
    hi: usize,
    score: f64,
}

fn log_add(a: f64, b: f64) -> f64 {
    let (larger, smaller) = if a < b { (b, a) } else { (a, b) };
    if smaller == f64::NEG_INFINITY {
        larger
    } else {
        larger + (smaller - larger).exp().ln_1p()
    }
}

/// Sum label posteriors over all legal segmentations at temperature one.
fn high_posteriors(edges: &[Vec<MoraEdge>], size: usize) -> Vec<f64> {
    let n = edges.len();
    let mut alpha = vec![f64::NEG_INFINITY; n + 1];
    alpha[0] = 0.;
    for (i, row) in edges.iter().enumerate() {
        for e in row {
            alpha[e.end] = log_add(alpha[e.end], alpha[i] + e.score);
        }
    }
    let mut beta = vec![f64::NEG_INFINITY; n + 1];
    beta[n] = 0.;
    let mut diff = vec![0.; size + 1];
    for (i, row) in edges.iter().enumerate().rev() {
        for e in row {
            let suffix = e.score + beta[e.end];
            beta[i] = log_add(beta[i], suffix);
            if e.lo < e.hi {
                let mass = (alpha[i] + suffix - alpha[n]).min(0.).exp();
                diff[e.lo] += mass;
                diff[e.hi] -= mass;
            }
        }
    }
    diff.pop();
    let mut high = 0.;
    for p in &mut diff {
        high += *p;
        *p = high.clamp(0., 1.);
    }
    diff
}

fn mbr_viterbi(edges: &[Vec<MoraEdge>], size: usize, best: &mut [Cell]) {
    // Relative to all L, predicting H saves 2P(H)-1 expected errors.
    let mut prefix = high_posteriors(edges, size);
    let mut utility = 0.;
    for p in &mut prefix {
        let high = *p;
        *p = utility;
        utility += 2. * high - 1.;
    }
    prefix.push(utility);
    let mut raw = vec![f64::NEG_INFINITY; edges.len() + 1];
    raw[0] = 0.;
    for (start, row) in edges.iter().enumerate() {
        for e in row {
            let value = best[start].score + (prefix[e.hi] - prefix[e.lo]) + 0.5 * e.score;
            let original = raw[start] + e.score;
            let previous = best[e.end].score;
            // Match the Python tie order: original path score, then first label.
            if value > previous + 1e-10
                || ((value - previous).abs() <= 1e-10 && original > raw[e.end])
            {
                best[e.end] = Cell {
                    score: value,
                    start,
                    nucleus: e.k,
                };
                raw[e.end] = original;
            }
        }
    }
}

/// Word scores (LBQ1), mora scores (LBQ2), or neither for unmodified priors.
/// Offsets are in normalized characters. The nucleus counts moras from one.
pub fn decode(
    arcs: &[Arc],
    word: Option<&[[f32; 6]]>,
    mora: Option<&[[f32; 5]]>,
) -> Result<Vec<Phrase>, String> {
    if word.is_some() && mora.is_some() {
        return Err("use either word or mora scores".into());
    }
    if let Some(rows) = word {
        if rows.len() != arcs.len() || !rows.iter().flatten().all(|v| v.is_finite()) {
            return Err("expected six finite scores per arc".into());
        }
    }

    let mut offsets = Vec::with_capacity(arcs.len() + 1);
    let mut mora_units = Vec::new();
    let mut previous_end = 0;
    for a in arcs {
        if a.start < previous_end || a.end <= a.start {
            return Err("expected ordered non-overlapping arcs".into());
        }
        previous_end = a.end;
        let first = mora_units.len();
        offsets.push(first);
        mora_units.extend(units(&a.entry.reading));
        let n = mora_units.len() - first;
        if (a.kind == "pause") != (n == 0) {
            return Err("only pauses must have empty readings".into());
        }
        if a.entry.accent > n || a.entry.join > 3 {
            return Err("invalid accent or join class".into());
        }
        if n == 0 {
            mora_units.push("");
        }
    }
    offsets.push(mora_units.len());
    let mut prefix = Vec::new();
    if let Some(rows) = mora {
        if rows.len() != mora_units.len() || !rows.iter().flatten().all(|v| v.is_finite()) {
            return Err("expected five finite scores per mora or pause".into());
        }
        prefix.reserve(rows.len() + 1);
        prefix.push(0.);
        for row in rows {
            prefix.push(prefix[prefix.len() - 1] + row[1] as f64);
        }
    }

    let mut best = vec![
        Cell {
            score: f64::NEG_INFINITY,
            start: 0,
            nucleus: 0
        };
        arcs.len() + 1
    ];
    best[0].score = 0.;
    let mut legal = Vec::new();
    let mut edges = Vec::new();
    if mora.is_some() {
        edges.resize_with(arcs.len(), Vec::new);
    }
    for (start, a) in arcs.iter().enumerate() {
        let previous = best[start].score;
        if a.kind == "pause" {
            if mora.is_some() {
                edges[start].push(MoraEdge {
                    end: start + 1,
                    k: 0,
                    lo: 0,
                    hi: 0,
                    score: 0.,
                });
            } else {
                best[start + 1] = Cell {
                    score: previous,
                    start,
                    nucleus: 0,
                };
            }
            continue;
        }
        legal.clear();
        let first = offsets[start];
        // Mirror crf._mora_edges. Only a generated date/fraction followed by
        // one or more preserving dependents gets the WFST nucleus bonus.
        let mut numeric_prior = matches!(a.kind, "date" | "fraction") && a.entry.accent > 0;
        let mut span = Span {
            first,
            stop: first,
            prior: a.entry.accent,
            bias: word.map_or(0., |rows| rows[start][0] as f64),
        };
        for j in start..(start + MAX_WORDS).min(arcs.len()) {
            if arcs[j].kind == "pause" {
                break;
            }
            let row = word.map_or(&[0.; 6], |rows| &rows[j]);
            if j != start {
                let entry = &arcs[j].entry;
                numeric_prior &= entry.join == 1;
                span.bias += MERGE_BIAS[entry.join as usize] + row[1] as f64;
                match entry.join {
                    2 => span.prior = span.stop - first + entry.accent.max(1),
                    3 => span.prior = 0,
                    _ => {}
                }
            }
            span.stop = offsets[j + 1];
            for (index, &unit) in mora_units[offsets[j]..span.stop].iter().enumerate() {
                if !matches!(unit, "ン" | "ッ" | "ー") {
                    legal.push(offsets[j] + index + 1 - first);
                }
            }

            let mut candidates = &legal[..];
            // For a shift d >= 1 the score difference to d+1 is
            // r - .75*(2*d+1). If negative, all farther nuclei are dominated.
            if mora.is_none() && (row[4].max(row[5]) as f64) < 3. * SHIFT_COST {
                let p = legal.partition_point(|&k| k < span.prior);
                let exact = legal.get(p) == Some(&span.prior);
                candidates =
                    &legal[p.saturating_sub(1)..(p + 1 + usize::from(exact)).min(legal.len())];
            }
            for k in std::iter::once(0).chain(candidates.iter().copied()) {
                if let Some(rows) = mora {
                    let mut edge = span.mora_edge(rows, &prefix, k, j + 1);
                    if numeric_prior && j > start && k == span.prior {
                        edge.score += NUMERIC_NUCLEUS_BONUS;
                    }
                    edges[start].push(edge);
                    continue;
                }
                let value = previous + span.word_score(row, k);
                // Preserve Python's deterministic tie order by updating strictly.
                if value > best[j + 1].score {
                    best[j + 1] = Cell {
                        score: value,
                        start,
                        nucleus: k,
                    };
                }
            }
        }
    }
    if mora.is_some() {
        mbr_viterbi(&edges, mora_units.len(), &mut best);
    }

    let mut end = arcs.len();
    let mut phrases = Vec::new();
    while end != 0 {
        let Cell {
            start, nucleus: k, ..
        } = best[end];
        if arcs[start].kind != "pause" {
            let parts = &mora_units[offsets[start]..offsets[end]];
            let mut pitch = vec![2; parts.len()];
            pitch[0] = 1;
            if k != 0 {
                pitch[k - 1] = 3;
                pitch[k..].fill(0);
            }
            phrases.push(Phrase {
                start: arcs[start].start,
                end: arcs[end - 1].end,
                reading: parts.concat(),
                moras: parts.iter().map(|&s| s.to_owned()).collect(),
                accent: k,
                pitch,
            });
        }
        end = start;
    }
    phrases.reverse();
    Ok(phrases)
}
