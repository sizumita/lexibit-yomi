//! Matrix and vector kernels for row-major activations and output-major PyTorch weights.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[path = "simd.rs"]
mod simd;

/// Apply a gate without writing every activation back to its input buffer.
pub(super) fn silu_multiply(row: &[f32], out: &mut [f32]) {
    debug_assert_eq!(row.len(), out.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (row, out) = simd::silu_multiply(row, out);
    for (x, y) in row.iter().zip(out) {
        *y *= *x / (1. + (-*x).exp());
    }
}

pub(super) fn silu(row: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let row = simd::silu(row);
    for x in row {
        *x /= 1. + (-*x).exp();
    }
}

#[inline(always)]
pub(super) fn add_slice(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        simd::add_slice(dst, src);
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (v, r) in dst.iter_mut().zip(src) {
        *v += r;
    }
}

#[inline(always)]
pub(super) fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        simd::add_scaled(dst, src, scale);
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (v, r) in dst.iter_mut().zip(src) {
        *v += scale * r;
    }
}

#[inline(always)]
pub(super) fn madd_slice(dst: &mut [f32], w: &[f32], v: &[f32]) {
    debug_assert_eq!(dst.len(), w.len());
    debug_assert_eq!(dst.len(), v.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        simd::madd_slice(dst, w, v);
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for ((r, weight), val) in dst.iter_mut().zip(w).zip(v) {
        *r += weight * val;
    }
}

#[inline(always)]
pub(super) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return simd::dot_f32(a, b);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(super) fn norm_row(row: &[f32], gain: &[f32], bias: &[f32], out: &mut [f32]) {
    simd::norm_row(row, gain, bias, out);
}

pub(super) fn pack(weight: Vec<f32>, _input: usize, _output: usize) -> Vec<f32> {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if _output.is_multiple_of(simd::PANEL) {
        return simd::pack(&weight, _input);
    }
    weight
}

pub(super) fn multiply(x: &[f32], w: &[f32], bias: &[f32], k: usize, y: &mut [f32]) {
    let n = bias.len();
    assert!(x.len().is_multiple_of(k));
    // Check products without wrapping, including on 32-bit Wasm.
    assert_eq!((x.len() / k).checked_mul(n), Some(y.len()));
    assert_eq!(n.checked_mul(k), Some(w.len()));
    if y.is_empty() {
        return;
    }
    #[cfg(target_vendor = "apple")]
    {
        apple::sgemm(x, w, k, n, y);
        for row in y.chunks_exact_mut(n) {
            add_slice(row, bias);
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if n.is_multiple_of(simd::PANEL) {
            simd::panel(x, w, bias, k, y);
            return;
        }
        for (row, out) in x.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
            for ((col, &b), v) in w.chunks_exact(k).zip(bias).zip(out) {
                *v = dot_f32(row, col) + b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_matches_reference() {
        let mut xs: Vec<_> = (-3000..=3002).map(|x| x as f32 / 32.).collect();
        let before = xs.clone();
        silu(&mut xs);
        let mut gated = vec![0.375; xs.len()];
        silu_multiply(&before, &mut gated);
        for ((x, v), result) in before.into_iter().zip(xs).zip(gated) {
            assert_eq!(result, v * 0.375);
            let expected = x / (1. + (-x).exp());
            assert!((v - expected).abs() < 2e-6, "silu({x}): {v} != {expected}");
        }
    }

    #[test]
    fn affine_panels_and_tails_match_reference() {
        for m in 1..=9 {
            for (n, k) in [
                (5, 64),
                (7, 11),
                (16, 1),
                (32, 15),
                (48, 22),
                (64, 192),
                (192, 64),
                (96, 616),
            ] {
                let values = |len| {
                    (0..len)
                        .map(|i| ((i * 13 + 1) % 53) as f32 / 53. - 0.5)
                        .collect::<Vec<_>>()
                };
                let x = values(m * k);
                let w = values(n * k);
                let b = values(n);
                let mut y = vec![0.; m * n];
                let packed = pack(w.clone(), k, n);
                multiply(&x, &packed, &b, k, &mut y);
                for i in 0..m {
                    for j in 0..n {
                        let z = (0..k).map(|p| x[i * k + p] * w[j * k + p]).sum::<f32>() + b[j];
                        assert!((y[i * n + j] - z).abs() < 1e-4, "m={m} n={n} k={k} {i},{j}");
                    }
                }
            }
        }
    }
}

#[cfg(target_vendor = "apple")]
mod apple {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    pub(super) fn sgemm(x: &[f32], w: &[f32], k: usize, n: usize, y: &mut [f32]) {
        let m = i32::try_from(x.len() / k).expect("matrix too tall");
        let (k, n) = (k as i32, n as i32);
        const ROW_MAJOR: i32 = 101;
        const NO_TRANSPOSE: i32 = 111;
        const TRANSPOSE: i32 = 112;
        // SAFETY: multiply checked all lengths, k and n come from bounded LBQ
        // dimensions. None of the immutable input spans alias y.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                NO_TRANSPOSE,
                TRANSPOSE,
                m,
                n,
                k,
                1.,
                x.as_ptr(),
                k,
                w.as_ptr(),
                k,
                0.,
                y.as_mut_ptr(),
                n,
            );
        }
    }
}
