//! Unrolled 4x16 / 2x16 / 1x16 micro-kernel for Y = X W^T + bias on wasm32+simd128.
//!
//! Keeps register pressure at 21 v128 locals (16 accumulators + 4 row splats +
//! 1 weight vector) with bias added only at store, eliminating register spills
//! while reusing every loaded weight vector 4x (2x higher arithmetic intensity
//! than 2x32).

use core::arch::wasm32::*;

pub(super) const PANEL: usize = 16;

#[inline(always)]
fn madd(a: v128, b: v128, c: v128) -> v128 {
    #[cfg(target_feature = "relaxed-simd")]
    return f32x4_relaxed_madd(a, b, c);
    #[cfg(not(target_feature = "relaxed-simd"))]
    f32x4_add(f32x4_mul(a, b), c)
}

#[inline(always)]
fn load(row: &[f32; 4]) -> v128 {
    unsafe { v128_load(row.as_ptr().cast()) }
}

#[inline(always)]
fn store(row: &mut [f32; 4], x: v128) {
    unsafe { v128_store(row.as_mut_ptr().cast(), x) }
}

#[inline(always)]
fn silu4(x: v128) -> v128 {
    let z = f32x4_pmax(
        f32x4_pmin(f32x4_neg(x), f32x4_splat(80.)),
        f32x4_splat(-80.),
    );
    let n = f32x4_nearest(f32x4_mul(z, f32x4_splat(std::f32::consts::LOG2_E)));
    let r = madd(n, f32x4_splat(-0.693_145_75), z);
    let r = madd(n, f32x4_splat(-1.428_606_8e-6), r);
    let mut exp = f32x4_splat(1. / 720.);
    for c in [1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
        exp = madd(exp, r, f32x4_splat(c));
    }
    let scale = i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(n), i32x4_splat(127)), 23);
    let output = f32x4_div(x, madd(exp, scale, f32x4_splat(1.)));
    v128_andnot(output, f32x4_lt(x, f32x4_splat(-80.)))
}

pub(super) fn silu_multiply<'a, 'b>(
    gate: &'a [f32],
    out: &'b mut [f32],
) -> (&'a [f32], &'b mut [f32]) {
    let (gates, gate_tail) = gate.as_chunks::<4>();
    let (rows, out_tail) = out.as_chunks_mut::<4>();
    for (g, row) in gates.iter().zip(rows) {
        store(row, f32x4_mul(load(row), silu4(load(g))));
    }
    (gate_tail, out_tail)
}

pub(super) fn silu(values: &mut [f32]) -> &mut [f32] {
    let (vectors, tail) = values.as_chunks_mut::<4>();
    for vector in vectors {
        store(vector, silu4(load(vector)));
    }
    tail
}

#[inline(always)]
pub(super) fn add_slice(dst: &mut [f32], src: &[f32]) {
    let (d, dt) = dst.as_chunks_mut::<4>();
    let (s, st) = src.as_chunks::<4>();
    for (a, b) in d.iter_mut().zip(s) {
        store(a, f32x4_add(load(a), load(b)));
    }
    for (a, b) in dt.iter_mut().zip(st) {
        *a += *b;
    }
}

#[inline(always)]
pub(super) fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    let vscale = f32x4_splat(scale);
    let (d, dt) = dst.as_chunks_mut::<4>();
    let (s, st) = src.as_chunks::<4>();
    for (a, b) in d.iter_mut().zip(s) {
        store(a, madd(vscale, load(b), load(a)));
    }
    for (a, b) in dt.iter_mut().zip(st) {
        *a += scale * *b;
    }
}

#[inline(always)]
pub(super) fn madd_slice(dst: &mut [f32], w: &[f32], v: &[f32]) {
    let (d, dt) = dst.as_chunks_mut::<4>();
    let (wc, wt) = w.as_chunks::<4>();
    let (vc, vt) = v.as_chunks::<4>();
    for ((a, b), c) in d.iter_mut().zip(wc).zip(vc) {
        store(a, madd(load(b), load(c), load(a)));
    }
    for ((a, b), c) in dt.iter_mut().zip(wt).zip(vt) {
        *a += *b * *c;
    }
}

#[inline(always)]
fn hsum(v: v128) -> f32 {
    let hi = i32x4_shuffle::<2, 3, 0, 1>(v, v);
    let s = f32x4_add(v, hi);
    let s2 = f32x4_add(s, i32x4_shuffle::<1, 0, 3, 2>(s, s));
    f32x4_extract_lane::<0>(s2)
}

#[inline(always)]
pub(super) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let (ac, at) = a.as_chunks::<4>();
    let (bc, bt) = b.as_chunks::<4>();
    let mut acc0 = f32x4_splat(0.);
    let mut acc1 = f32x4_splat(0.);
    let mut pairs_a = ac.chunks_exact(2);
    let mut pairs_b = bc.chunks_exact(2);
    for (pa, pb) in pairs_a.by_ref().zip(pairs_b.by_ref()) {
        acc0 = madd(load(&pa[0]), load(&pb[0]), acc0);
        acc1 = madd(load(&pa[1]), load(&pb[1]), acc1);
    }
    for (va, vb) in pairs_a.remainder().iter().zip(pairs_b.remainder()) {
        acc0 = madd(load(va), load(vb), acc0);
    }
    let mut total = hsum(f32x4_add(acc0, acc1));
    for (x, y) in at.iter().zip(bt) {
        total += x * y;
    }
    total
}

#[inline(always)]
pub(super) fn norm_row(row: &[f32], gain: &[f32], bias: &[f32], out: &mut [f32]) {
    let d = row.len();
    let (rc, rt) = row.as_chunks::<4>();
    let mut s = f32x4_splat(0.);
    for v in rc {
        s = f32x4_add(s, load(v));
    }
    let mut sum = hsum(s);
    for &x in rt {
        sum += x;
    }
    let mean = sum / d as f32;
    let vmean = f32x4_splat(mean);
    let mut vs = f32x4_splat(0.);
    for v in rc {
        let diff = f32x4_sub(load(v), vmean);
        vs = madd(diff, diff, vs);
    }
    let mut var = hsum(vs);
    for &x in rt {
        let diff = x - mean;
        var += diff * diff;
    }
    let scale = 1. / (var / d as f32 + 1e-5).sqrt();
    let vscale = f32x4_splat(scale);
    let (gc, gt) = gain.as_chunks::<4>();
    let (bc, bt) = bias.as_chunks::<4>();
    let (oc, ot) = out.as_chunks_mut::<4>();
    for (((r, g), b), o) in rc.iter().zip(gc).zip(bc).zip(oc) {
        let norm = f32x4_mul(f32x4_sub(load(r), vmean), vscale);
        store(o, madd(norm, load(g), load(b)));
    }
    for (((&r, &g), &b), o) in rt.iter().zip(gt).zip(bt).zip(ot) {
        *o = (r - mean) * scale * g + b;
    }
}

pub(super) fn pack(w: &[f32], k: usize) -> Vec<f32> {
    let mut packed = Vec::with_capacity(w.len());
    for panel in w.chunks_exact(PANEL * k) {
        for offset in 0..k {
            for lane in 0..PANEL {
                packed.push(panel[lane * k + offset]);
            }
        }
    }
    packed
}

#[inline(always)]
fn store_bias(dst: &mut [f32], bias: &[f32], a0: v128, a1: v128, a2: v128, a3: v128) {
    let bs = bias.as_chunks::<4>().0;
    let chunks = dst.as_chunks_mut::<4>().0;
    store(&mut chunks[0], f32x4_add(a0, load(&bs[0])));
    store(&mut chunks[1], f32x4_add(a1, load(&bs[1])));
    store(&mut chunks[2], f32x4_add(a2, load(&bs[2])));
    store(&mut chunks[3], f32x4_add(a3, load(&bs[3])));
}

pub(super) fn panel(x: &[f32], packed: &[f32], bias: &[f32], k: usize, y: &mut [f32]) {
    let n = bias.len();
    for (block, weights) in packed.chunks_exact(PANEL * k).enumerate() {
        let col = block * PANEL;
        let biases = &bias[col..col + PANEL];
        let wrows = weights.as_chunks::<PANEL>().0;

        let mut quads = x.chunks_exact(4 * k);
        let mut dests = y.chunks_exact_mut(4 * n);
        for (inp, out) in quads.by_ref().zip(dests.by_ref()) {
            let z = f32x4_splat(0.);
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
            let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
            let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
            let x0 = &inp[..k];
            let x1 = &inp[k..2 * k];
            let x2 = &inp[2 * k..3 * k];
            let x3 = &inp[3 * k..4 * k];
            for i in 0..k {
                let w = unsafe { wrows.get_unchecked(i) }.as_chunks::<4>().0;
                let r0 = f32x4_splat(unsafe { *x0.get_unchecked(i) });
                let r1 = f32x4_splat(unsafe { *x1.get_unchecked(i) });
                let r2 = f32x4_splat(unsafe { *x2.get_unchecked(i) });
                let r3 = f32x4_splat(unsafe { *x3.get_unchecked(i) });
                let wv = load(&w[0]);
                a0 = madd(r0, wv, a0);
                b0 = madd(r1, wv, b0);
                c0 = madd(r2, wv, c0);
                d0 = madd(r3, wv, d0);
                let wv = load(&w[1]);
                a1 = madd(r0, wv, a1);
                b1 = madd(r1, wv, b1);
                c1 = madd(r2, wv, c1);
                d1 = madd(r3, wv, d1);
                let wv = load(&w[2]);
                a2 = madd(r0, wv, a2);
                b2 = madd(r1, wv, b2);
                c2 = madd(r2, wv, c2);
                d2 = madd(r3, wv, d2);
                let wv = load(&w[3]);
                a3 = madd(r0, wv, a3);
                b3 = madd(r1, wv, b3);
                c3 = madd(r2, wv, c3);
                d3 = madd(r3, wv, d3);
            }
            store_bias(&mut out[col..col + PANEL], biases, a0, a1, a2, a3);
            store_bias(&mut out[n + col..n + col + PANEL], biases, b0, b1, b2, b3);
            store_bias(
                &mut out[2 * n + col..2 * n + col + PANEL],
                biases,
                c0,
                c1,
                c2,
                c3,
            );
            store_bias(
                &mut out[3 * n + col..3 * n + col + PANEL],
                biases,
                d0,
                d1,
                d2,
                d3,
            );
        }
        for (row, out) in quads
            .remainder()
            .chunks_exact(k)
            .zip(dests.into_remainder().chunks_exact_mut(n))
        {
            let z = f32x4_splat(0.);
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            for i in 0..k {
                let w = unsafe { wrows.get_unchecked(i) }.as_chunks::<4>().0;
                let r0 = f32x4_splat(unsafe { *row.get_unchecked(i) });
                a0 = madd(r0, load(&w[0]), a0);
                a1 = madd(r0, load(&w[1]), a1);
                a2 = madd(r0, load(&w[2]), a2);
                a3 = madd(r0, load(&w[3]), a3);
            }
            store_bias(&mut out[col..col + PANEL], biases, a0, a1, a2, a3);
        }
    }
}
