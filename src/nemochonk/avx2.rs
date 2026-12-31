// The experts' maths with AVX2, for processors without AVX-512. It does the same sums in the same order as avx512.rs, eight numbers
// at a time instead of sixteen, so the results are the same to the last bit: change both together.
use super::experts::{I, L, ROWS, W_NIB, W_SCL};
use crate::cpu::{add2, sum16};
use super::any::{by16, four, half as half_of, less, zero, N};
use crate::gguf::{IQ4_XS, Q2_K, Q3_K, Q5_0, Q5_K, Q6_K, Q8_0};
use crate::qwen4::kq;
use std::arch::x86_64::*;

/// (16 tanh(x / 16))^2 for x > 0, else 0.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn act8(x: __m256) -> __m256 {
    let s = |v: f32| _mm256_set1_ps(v);
    // -2 (x / 16). Below -87 e^t - 1 is -1 anyway, and above 0 the result is not used.
    let t = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x, s(-0.125)), s(-87.0)), _mm256_setzero_ps());
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(t, s(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, s(-2.121_944_4e-4), _mm256_fnmadd_ps(n, s(0.693_359_4), t));
    let mut p = s(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] { p = _mm256_fmadd_ps(p, r, s(c)); }
    p = _mm256_mul_ps(p, r); // e^r - 1
    let k = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)))); // 2^n
    let em1 = _mm256_fmadd_ps(p, k, _mm256_sub_ps(k, s(1.0))); // e^t - 1
    let th = _mm256_div_ps(em1, _mm256_add_ps(em1, s(2.0))); // -tanh(x / 16)
    let y = _mm256_mul_ps(th, s(16.0));
    _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_setzero_ps()), _mm256_mul_ps(y, y))
}
#[target_feature(enable = "avx2,fma")]
pub unsafe fn act(y: *mut f32, n: usize) {
    for i in (0..n).step_by(8) { _mm256_storeu_ps(y.add(i), act8(_mm256_loadu_ps(y.add(i)))); }
}

/// The MXFP4 constants (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives)
/// have an all-zero low byte in binary16. Look up the high bytes, low
/// nibbles first. Both zeros stay +0 as in the integer table. Only the
/// lookup constants use this encoding. Scales and sums stay FP32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn codes(p: *const u8) -> __m256i {
    let lut = _mm_setr_epi8(0, 56, 60, 62, 64, 66, 68, 70, 0, -72, -68, -66, -64, -62, -60, -58);
    let v = _mm_loadu_si128(p as _);
    let mask = _mm_set1_epi8(15);
    let lo = _mm_shuffle_epi8(lut, _mm_and_si128(v, mask));
    let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(v), mask));
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}
/// Expand eight constants to their exact FP32 values.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn eight<const K: usize>(q: __m256i) -> __m256 {
    let h = if K < 2 { _mm256_castsi256_si128(q) } else { _mm256_extracti128_si256::<1>(q) };
    let zero = _mm_setzero_si128();
    _mm256_cvtph_ps(if K & 1 == 1 { _mm_unpackhi_epi8(zero, h) } else { _mm_unpacklo_epi8(zero, h) })
}
/// The scales that `n` exponent bytes stand for, as FP32.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn scales(s: *const u8, n: usize, out: *mut f32) {
    for b in (0..n).step_by(8) { _mm256_storeu_ps(out.add(b), half(_mm_loadl_epi64(s.add(b) as _))); }
}
/// The scales as FP32 from their exponent bytes: 2^(byte - 127), the same values as avx512.rs.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn half(e: __m128i) -> __m256 { _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_cvtepu8_epi32(e))) }

/// y[r] = W[r] . x for rows r0..r1 of an MXFP4 matrix with KB blocks of 32 columns. FP32 accumulation.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv<const KB: usize>(w: *const u8, s: *const u8, x: *const f32, r0: usize, r1: usize, y: *mut f32) {
    let mut sc = [0f32; 128];
    for r in r0..r1 {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        let mut a = [[_mm256_setzero_ps(); 2]; 4];
        for b in (0..KB).step_by(4) {
            for j in 0..4 {
                let q = codes(p.add((b + j) * 16));
                let xp = x.add((b + j) * 32);
                let f = _mm256_broadcast_ss(sc.get_unchecked(b + j));
                let d = _mm256_fmadd_ps(eight::<2>(q), _mm256_loadu_ps(xp.add(16)), _mm256_mul_ps(eight::<0>(q), _mm256_loadu_ps(xp)));
                let e = _mm256_fmadd_ps(eight::<3>(q), _mm256_loadu_ps(xp.add(24)), _mm256_mul_ps(eight::<1>(q), _mm256_loadu_ps(xp.add(8))));
                a[j] = [_mm256_fmadd_ps(d, f, a[j][0]), _mm256_fmadd_ps(e, f, a[j][1])];
            }
        }
        *y.add(r) = sum16(add2(add2(a[0], a[1]), add2(a[2], a[3])));
    }
}

/// For every pattern of eight: which of them are set, one after the other.
static PICK: [[u8; 8]; 256] = {
    let mut t = [[0u8; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut i, mut n) = (0, 0);
        while i < 8 { if m >> i & 1 == 1 { t[m][n] = i as u8; n += 1; } i += 1; }
        m += 1;
    }
    t
};
/// Piece `q` of the second layer: rows q * 128 .. + 128. Reads only the columns whose input is not zero.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    let w = e.add(W_NIB + W_SCL + q * I * 64);
    let s = e.add(2 * W_NIB + W_SCL + q * I / 32 * ROWS);
    let mut raw = [std::mem::MaybeUninit::<i32>::uninit(); I + 16];
    let lp = raw.as_mut_ptr() as *mut i32;
    let mut n = 0;
    for i in (0..I).step_by(8) {
        let k = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(_mm256_loadu_ps(inter.add(i)), _mm256_setzero_ps())) as usize;
        let at = _mm256_cvtepu8_epi32(_mm_loadl_epi64(PICK[k].as_ptr() as _));
        _mm256_storeu_si256(lp.add(n) as _, _mm256_add_epi32(at, _mm256_set1_epi32(i as i32)));
        n += k.count_ones() as usize;
    }
    let list = std::slice::from_raw_parts(lp, n);
    const AHEAD: usize = 40; // columns
    for &c in &list[..n.min(AHEAD)] { _mm_prefetch::<_MM_HINT_T0>(w.add(c as usize * 64) as _); }
    // the bytes of eight rows' scales as pack2 leaves them -> rows 16 j .. + 16, then rows 16 j + 64 .. + 16
    let sort = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15));
    let mut acc = [[[_mm256_setzero_ps(); 2]; 8]; 4];
    let mut i = 0;
    while i < n {
        let b = list[i] as usize / 32;
        let first = i;
        while i < n && list[i] as usize / 32 == b {
            if i + AHEAD < n { _mm_prefetch::<_MM_HINT_T0>(w.add(list[i + AHEAD] as usize * 64) as _); }
            i += 1;
        }
        let to = &mut acc[b & 3];
        // 32 of the 128 rows at a time: their sums stay in registers
        for j in 0..4 {
            let mut a = [_mm256_setzero_ps(); 4];
            for &c in &list[first..i] {
                let q = codes(w.add(c as usize * 64 + j * 16));
                let x = _mm256_broadcast_ss(&*inter.add(c as usize));
                a = [_mm256_fmadd_ps(eight::<0>(q), x, a[0]), _mm256_fmadd_ps(eight::<1>(q), x, a[1]), _mm256_fmadd_ps(eight::<2>(q), x, a[2]), _mm256_fmadd_ps(eight::<3>(q), x, a[3])];
            }
            let v = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(_mm256_loadu_si256(s.add(b * ROWS + j * 32) as _), sort));
            let (v, u) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            to[j] = [_mm256_fmadd_ps(a[0], half(v), to[j][0]), _mm256_fmadd_ps(a[1], half(_mm_unpackhi_epi64(v, v)), to[j][1])];
            to[4 + j] = [_mm256_fmadd_ps(a[2], half(u), to[4 + j][0]), _mm256_fmadd_ps(a[3], half(_mm_unpackhi_epi64(u, u)), to[4 + j][1])];
        }
    }
    for j in 0..8 {
        let v = add2(add2(acc[0][j], acc[1][j]), add2(acc[2][j], acc[3][j]));
        _mm256_storeu_ps(out.add(q * ROWS + j * 16), v[0]);
        _mm256_storeu_ps(out.add(q * ROWS + j * 16 + 8), v[1]);
    }
}

/// The products of R rows with T tokens, `k` columns. Every product is the sum of 64 running sums, as in avx512.rs; they take turns by
/// sixteen, so that three rows and two tokens fit into the 16 registers and every number fetched is used two or three times.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dots<const R: usize, const T: usize>(w: *const f32, x: &[*const f32], k: usize, r: usize, y: &[*mut f32]) {
    let mut part = [[[[_mm256_setzero_ps(); 2]; T]; R]; 4];
    for (q, part) in part.iter_mut().enumerate() {
        let mut a = [[[_mm256_setzero_ps(); 2]; T]; R];
        for c in (q * 16..k).step_by(64) {
            for h in 0..2 {
                let v: [__m256; R] = std::array::from_fn(|i| _mm256_load_ps(w.add(i * L + c + h * 8)));
                for t in 0..T {
                    let u = _mm256_loadu_ps(x.get_unchecked(t).add(c + h * 8));
                    for i in 0..R { a[i][t][h] = _mm256_fmadd_ps(v[i], u, a[i][t][h]); }
                }
            }
        }
        *part = a;
    }
    for i in 0..R { for t in 0..T { *y.get_unchecked(t).add(r + i) = sum16(add2(add2(part[0][i][t], part[1][i][t]), add2(part[2][i][t], part[3][i][t]))); } }
}
/// One token: every weight is decoded and multiplied at once, so nothing goes through the 3-row buffer. `KB` is even. The
/// eight running sums per row and their order are the same as in `dots::<_, 1>`, and `eight * scale` is rounded to FP32 before
/// the FMA, the same bits that the buffer store in `gemm` would hold.
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm1<const KB: usize>(w: *const u8, s: *const u8, x: *const f32, y: *mut f32, rows: usize) {
    let mut sc = [0f32; 128];
    for r in 0..rows {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        let mut a = [[_mm256_setzero_ps(); 2]; 4];
        for b in (0..KB).step_by(2) {
            let (xb, f) = (x.add(b * 32), _mm256_broadcast_ss(sc.get_unchecked(b)));
            let q = codes(p.add(b * 16));
            let w = _mm256_mul_ps(eight::<0>(q), f);
            a[0][0] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb), a[0][0]);
            let w = _mm256_mul_ps(eight::<1>(q), f);
            a[0][1] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb.add(8)), a[0][1]);
            let w = _mm256_mul_ps(eight::<2>(q), f);
            a[1][0] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb.add(16)), a[1][0]);
            let w = _mm256_mul_ps(eight::<3>(q), f);
            a[1][1] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb.add(24)), a[1][1]);
            let (xb, f) = (x.add((b + 1) * 32), _mm256_broadcast_ss(sc.get_unchecked(b + 1)));
            let q = codes(p.add((b + 1) * 16));
            let w = _mm256_mul_ps(eight::<0>(q), f);
            a[2][0] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb), a[2][0]);
            let w = _mm256_mul_ps(eight::<1>(q), f);
            a[2][1] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb.add(8)), a[2][1]);
            let w = _mm256_mul_ps(eight::<2>(q), f);
            a[3][0] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb.add(16)), a[3][0]);
            let w = _mm256_mul_ps(eight::<3>(q), f);
            a[3][1] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb.add(24)), a[3][1]);
        }
        let v = sum16(add2(add2([a[0][0], a[0][1]], [a[1][0], a[1][1]]), add2([a[2][0], a[2][1]], [a[3][0], a[3][1]])));
        *y.add(r) = v;
    }
}
/// Y[t][r] = W[r] . X[t] for several tokens: three weight rows at a time are decoded once into L1.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    const { assert!(KB * 32 == L) };
    if x.len() == 1 {
        return gemm1::<KB>(w, s, *x.get_unchecked(0), *y.get_unchecked(0), rows);
    }
    #[repr(align(64))]
    struct Rows([f32; 3 * L]);
    let mut buf = Rows([0.0; 3 * L]);
    let rp = buf.0.as_mut_ptr();
    let mut sc = [0f32; 128];
    let mut r = 0;
    while r < rows {
        let nr = if r + 3 <= rows { 3 } else { 1 };
        for i in 0..nr {
            let p = w.add((r + i) * KB * 16);
            scales(s.add((r + i) * KB), KB, sc.as_mut_ptr());
            for b in 0..KB {
                let (q, f, to) = (codes(p.add(b * 16)), _mm256_broadcast_ss(sc.get_unchecked(b)), rp.add(i * L + b * 32));
                _mm256_store_ps(to, _mm256_mul_ps(eight::<0>(q), f));
                _mm256_store_ps(to.add(8), _mm256_mul_ps(eight::<1>(q), f));
                _mm256_store_ps(to.add(16), _mm256_mul_ps(eight::<2>(q), f));
                _mm256_store_ps(to.add(24), _mm256_mul_ps(eight::<3>(q), f));
            }
        }
        let mut t = 0;
        while t < x.len() {
            let nt = (x.len() - t).min(2);
            let (x0, y0) = (*x.get_unchecked(t), *y.get_unchecked(t));
            let (xx, yy) = if nt == 2 { ([x0, *x.get_unchecked(t + 1)], [y0, *y.get_unchecked(t + 1)]) } else { ([x0, x0], [y0, y0]) };
            match nr { 3 => dots::<3, 2>(rp, &xx, L, r, &yy), _ => dots::<1, 2>(rp, &xx, L, r, &yy) }
            t += nt;
        }
        r += nr;
    }
}

#[test]
fn mx4_scale_edges() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) { return; }
    for b in 0..=255u8 {
        let expected = f32::from_bits((b as u32) << 23);
        let mut out = [0f32; 8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), half(_mm_cvtsi32_si128(b as i32))); }
        assert_eq!(out[0].to_bits(), expected.to_bits(), "scale byte {b}");
        for &c in super::experts::LUT.iter() {
            // The old encoding doubled the code and halved the scale; power-of-two factors keep the bits.
            let old = (2.0 * c) * (0.5 * expected);
            let new = c * expected;
            assert_eq!(old.to_bits(), new.to_bits(), "scale byte {b}, code {c}");
        }
    }
}

#[test]
fn mx4_matches_both_nibbles() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) { return; }
    for base in (0..256).step_by(16) {
        let bytes: [u8; 16] = std::array::from_fn(|i| (base + i) as u8);
        let got: [f32; 32] = unsafe {
            let q = codes(bytes.as_ptr());
            std::mem::transmute([eight::<0>(q), eight::<1>(q), eight::<2>(q), eight::<3>(q)])
        };
        for (i, &v) in got.iter().enumerate() {
            let code = (bytes[i % 16] >> (4 * (i / 16))) & 15;
            let expected = if code == 8 { 0.0 } else { super::experts::LUT[code as usize] };
            assert_eq!(v.to_bits(), expected.to_bits());
        }
    }
}

/// Rows 16 j .. + 16 and 16 j + 64 .. + 16 of a column of a second matrix as bytes: see `column` in avx512.rs.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn column<const TY: u32>(low: *const u8, ext: *const u8, j: usize) -> [__m128i; 2] {
    let f = _mm_set1_epi8(15);
    let v = _mm_loadu_si128(low.add(j * 16) as _);
    let mut q = [_mm_and_si128(v, f), _mm_and_si128(_mm_srli_epi16::<4>(v), f)];
    let bits = |t: __m128i, by: i64, q: &mut [__m128i; 2], add: i8| for (h, q) in q.iter_mut().enumerate() {
        let b = _mm_set1_epi64x(by << (2 * h));
        *q = _mm_or_si128(*q, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(t, b), b), _mm_set1_epi8(add)));
    };
    match TY {
        Q8_0 => {
            let u = _mm_loadu_si128(ext.add(j * 16) as _);
            q = [_mm_or_si128(q[0], _mm_slli_epi16::<4>(_mm_and_si128(u, f))), _mm_or_si128(q[1], _mm_andnot_si128(f, u))];
        }
        Q5_K | Q5_0 => {
            let t = _mm_shuffle_epi8(_mm_cvtsi32_si128((ext.add(j * 4) as *const i32).read_unaligned()), _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3));
            bits(t, 0x2010_0201_2010_0201, &mut q, 16);
        }
        Q6_K => {
            let t = _mm_shuffle_epi8(_mm_loadl_epi64(ext.add(j * 8) as _), _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7));
            bits(t, 0x0201_0201_0201_0201, &mut q, 16);
            bits(t, 0x2010_2010_2010_2010, &mut q, 32);
        }
        _ => { let t = _mm_loadu_si128(const { &four(TY) }.as_ptr() as _); return [_mm_shuffle_epi8(t, q[0]), _mm_shuffle_epi8(t, q[1])]; }
    }
    let z = _mm_set1_epi8(zero(TY));
    if zero(TY) == 0 { q } else { q.map(|q| _mm_sub_epi8(q, z)) }
}
/// 128 f16 in the order of the lanes, by rows: [16 rows][8 of them].
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn halves(p: *const u8) -> [[__m256; 2]; 8] {
    let mut r = [[_mm256_setzero_ps(); 2]; 8];
    for h in 0..8 {
        // two rows and the two 64 further on, twice
        let (a, b) = (_mm_loadu_si128(p.add(h * 32) as _), _mm_loadu_si128(p.add(h * 32 + 16) as _));
        let (a, b) = (_mm_shuffle_epi32::<0xD8>(a), _mm_shuffle_epi32::<0xD8>(b));
        r[h / 2][h % 2] = _mm256_cvtph_ps(_mm_unpacklo_epi64(a, b));
        r[4 + h / 2][h % 2] = _mm256_cvtph_ps(_mm_unpackhi_epi64(a, b));
    }
    r
}
/// 128 bytes in the order of the lanes, by rows.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn bytes(p: *const u8) -> [__m128i; 8] {
    let sort = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15));
    let mut r = [_mm_setzero_si128(); 8];
    for j in 0..4 {
        let v = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(_mm256_loadu_si256(p.add(j * 32) as _), sort));
        (r[j], r[4 + j]) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    }
    r
}
/// As `layer2`, for a second matrix `m` in one of the common formats: the sums of avx512.rs.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn second<const TY: u32>(m: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    let extra = kq::upper(TY, ROWS);
    let w = m.add(q * I * 64);
    let sc = m.add(kq::sc_at(N) + q * (I / 32) * 256);
    let sup = m.add(kq::sup_at(N) + q * (I / 256) * 512);
    let ext = m.add(kq::ext_at(N) + q * I * extra);
    let mut list = [0i32; I + 16];
    let mut n = 0;
    for i in (0..I).step_by(8) {
        let k = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(_mm256_loadu_ps(inter.add(i)), _mm256_setzero_ps())) as usize;
        let at = _mm256_cvtepu8_epi32(_mm_loadl_epi64(PICK[k].as_ptr() as _));
        _mm256_storeu_si256(list.as_mut_ptr().add(n) as _, _mm256_add_epi32(at, _mm256_set1_epi32(i as i32)));
        n += k.count_ones() as usize;
    }
    const AHEAD: usize = 40; // columns
    let ahead = |c: i32| { _mm_prefetch::<_MM_HINT_T0>(w.add(c as usize * 64) as _); if extra > 0 { _mm_prefetch::<_MM_HINT_T0>(ext.add(c as usize * extra) as _); } };
    for &c in &list[..n.min(AHEAD)] { ahead(c); }
    let none = _mm256_setzero_ps();
    let mut acc = [[[none; 2]; 8]; 4];
    let (mut d, mut l, mut have) = ([[none; 2]; 8], [[none; 2]; 8], usize::MAX);
    let unit = if by16(TY) { 16 } else { 32 };
    let up = |q: __m128i, signed: bool| [_mm256_cvtepi32_ps(if signed { _mm256_cvtepi8_epi32(q) } else { _mm256_cvtepu8_epi32(q) }), { let q = _mm_unpackhi_epi64(q, q); _mm256_cvtepi32_ps(if signed { _mm256_cvtepi8_epi32(q) } else { _mm256_cvtepu8_epi32(q) }) }];
    let mut i = 0;
    while i < n {
        let b = list[i] as usize / unit;
        let (first, mut sum) = (i, 0f32);
        while i < n && list[i] as usize / unit == b {
            if i + AHEAD < n { ahead(list[i + AHEAD]); }
            sum += *inter.add(list[i] as usize);
            i += 1;
        }
        let mut a = [[none; 2]; 8];
        for j in 0..4 { // 32 of the 128 rows at a time: their sums stay in registers
            let mut t = [none; 4];
            for &c in list.get_unchecked(first..i) {
                let c = c as usize;
                let x = _mm256_broadcast_ss(&*inter.add(c));
                let [lo, hi] = column::<TY>(w.add(c * 64), ext.add(c * extra), j);
                let (lo, hi) = (up(lo, true), up(hi, true));
                t = [_mm256_fmadd_ps(lo[0], x, t[0]), _mm256_fmadd_ps(lo[1], x, t[1]), _mm256_fmadd_ps(hi[0], x, t[2]), _mm256_fmadd_ps(hi[1], x, t[3])];
            }
            (a[j], a[4 + j]) = ([t[0], t[1]], [t[2], t[3]]);
        }
        let c = b * unit;
        let to = &mut acc[c / 32 & 3];
        let s = sc.add(c / 32 * 256);
        if half_of(TY) {
            let s = halves(s);
            for j in 0..8 { for h in 0..2 { to[j][h] = _mm256_fmadd_ps(a[j][h], s[j][h], to[j][h]); } }
            continue;
        }
        if have != c / 256 { have = c / 256; d = halves(sup.add(have * 512)); if less(TY) { l = halves(sup.add(have * 512 + 256)); } }
        let s = bytes(s.add(if by16(TY) { c / 16 % 2 * 128 } else { 0 }));
        let o = if less(TY) && !by16(TY) { bytes(sc.add(c / 32 * 256 + 128)) } else { s };
        let f = _mm_set1_epi8(15);
        for j in 0..8 {
            let (s, o) = match TY {
                Q2_K => (up(_mm_and_si128(s[j], f), false), up(_mm_and_si128(_mm_srli_epi16::<4>(s[j]), f), false)),
                Q6_K | Q3_K | IQ4_XS => (up(s[j], true), [none; 2]),
                _ => (up(s[j], false), if less(TY) { up(o[j], false) } else { [none; 2] }),
            };
            for h in 0..2 {
                let (a, t) = (a[j][h], &mut to[j][h]);
                *t = _mm256_fmadd_ps(_mm256_mul_ps(a, s[h]), d[j][h], *t);
                if less(TY) { *t = _mm256_fnmadd_ps(_mm256_mul_ps(o[h], _mm256_set1_ps(sum)), l[j][h], *t); }
            }
        }
    }
    for j in 0..8 {
        let v = add2(add2(acc[0][j], acc[1][j]), add2(acc[2][j], acc[3][j]));
        _mm256_storeu_ps(out.add(q * ROWS + j * 16), v[0]);
        _mm256_storeu_ps(out.add(q * ROWS + j * 16 + 8), v[1]);
    }
}

#[cfg(test)]
mod cold_bench {
    use super::*;
    use crate::cpu::{self, Pool};
    use crate::nemochonk::experts::{self, PARTS, PIECES, SLOT};
    use std::hint::black_box;
    use std::time::Instant;

    const MANY: usize = 64; // 214 MB, more than the 32 MB last-level cache
    const ROUNDS: usize = 5;
    const W1_BYTES: usize = W_NIB + W_SCL;

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }
    fn hash(v: &[f32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for x in v { h = (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3); }
        h
    }

    /// Time one closure per expert, cycling over MANY experts. Returns best and median microseconds per call.
    fn time_cold<F: FnMut(*const u8)>(base: *mut u8, mut f: F) -> (f64, f64) {
        for e in 0..MANY { f(unsafe { base.add(e * SLOT) }); }
        let mut times = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let t = Instant::now();
            for e in 0..MANY { f(unsafe { base.add(e * SLOT) }); }
            times.push(t.elapsed().as_secs_f64() * 1e6 / MANY as f64);
        }
        (times.iter().copied().fold(f64::MAX, f64::min), median(times))
    }

    struct Pattern { name: &'static str, v: Vec<f32>, cols: usize, blocks: usize }
    fn pattern(name: &'static str, on: impl Fn(usize) -> bool) -> Pattern {
        let v: Vec<f32> = (0..I).map(|i| if on(i) { ((i * 37 + 11) % 1000) as f32 / 100.0 + 0.5 } else { 0.0 }).collect();
        let cols = v.iter().filter(|&&x| x != 0.0).count();
        let mut blocks = [false; I / 32];
        for (i, &x) in v.iter().enumerate() { if x != 0.0 { blocks[i / 32] = true; } }
        let blocks = blocks.iter().filter(|&&b| b).count();
        Pattern { name, v, cols, blocks }
    }
    fn l2_bytes(p: &Pattern) -> usize { PIECES * 64 * p.cols + PIECES * ROWS * p.blocks }

    /// The zero-column scan of layer2, kept separate to show its share of the fixed cost.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn scan_only(inter: *const f32) -> usize {
        let mut list = [0i32; I + 16];
        let mut n = 0;
        for i in (0..I).step_by(8) {
            let k = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(_mm256_loadu_ps(inter.add(i)), _mm256_setzero_ps())) as usize;
            let at = _mm256_cvtepu8_epi32(_mm_loadl_epi64(PICK[k].as_ptr() as _));
            _mm256_storeu_si256(list.as_mut_ptr().add(n) as _, _mm256_add_epi32(at, _mm256_set1_epi32(i as i32)));
            n += k.count_ones() as usize;
        }
        black_box(&list[..n]);
        n
    }

    #[test] #[ignore]
    fn cold_profile() {
        cpu::pin(0);
        let size = MANY * SLOT;
        let layout = std::alloc::Layout::from_size_align(size, 4096).unwrap();
        let base = unsafe { std::alloc::alloc(layout) };
        assert!(!base.is_null());
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        unsafe {
            for at in (0..size).step_by(8) {
                let off = at % SLOT;
                seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                let v = if off < W_NIB {
                    if off % (L / 2) < 16 { 0xCCCC_CCCC_CCCC_CCCC } else { seed }
                } else if off < W1_BYTES {
                    0x7575_7575_7575_7575
                } else if off < W1_BYTES + W_NIB {
                    seed
                } else {
                    0x7575_7575_7575_7575
                };
                *(base.add(at) as *mut u64) = v;
            }
        }
        let e0 = base as *const u8;
        println!("AVX2={} L={} I={} slot={} MANY={} ({:.0} MB) ROUNDS={}", !crate::cpu::wide(), L, I, SLOT, MANY, size as f64 / 1e6, ROUNDS);

        let lat: Vec<f32> = (0..L).map(|i| if i < 32 { 0.7 } else { ((i * 7919) % 2001) as f32 / 1000.0 - 1.0 }).collect();
        let mut y = vec![0f32; I];
        let mut out = vec![0f32; L];

        println!("\n[1 thread, cold experts from RAM]");
        let (gmin, gmed) = time_cold(base, |e| unsafe {
            gemv::<24>(e, e.add(W_NIB), lat.as_ptr(), 0, I, y.as_mut_ptr());
            black_box(y[0]);
        });
        println!("layer1 gemv<24>         min {:7.1} med {:7.1} us/expert  {:5.2} GB/s ({} B)", gmin, gmed, W1_BYTES as f64 / (gmin * 1000.0), W1_BYTES);
        let (amin, amed) = time_cold(base, |_e| unsafe {
            for _ in 0..16 { act(y.as_mut_ptr(), I); black_box(y[0]); }
        });
        let (amin, amed) = (amin / 16.0, amed / 16.0);
        println!("layer1 act (warm, 4096) min {:7.2} med {:7.2} us/expert", amin, amed);
        let (l1min, l1med) = time_cold(base, |e| unsafe {
            experts::layer1(e, lat.as_ptr(), 0, I, y.as_mut_ptr());
            black_box(y[0]);
        });
        println!("layer1 layer1(gemv+act) min {:7.1} med {:7.1} us/expert  {:5.2} GB/s", l1min, l1med, W1_BYTES as f64 / (l1min * 1000.0));
        let (h3min, _) = time_cold(base, |_e| unsafe {
            gemv::<24>(e0, e0.add(W_NIB), lat.as_ptr(), 0, I, y.as_mut_ptr());
            black_box(y[0]);
        });
        println!("layer1 gemv L3-hot       min {:7.1} us/expert  {:5.2} GB/s if it were RAM", h3min, W1_BYTES as f64 / (h3min * 1000.0));
        let (hl2, _) = time_cold(base, |_e| unsafe {
            for _ in 0..(I / 128) { gemv::<24>(e0, e0.add(W_NIB), lat.as_ptr(), 0, 128, y.as_mut_ptr()); }
            black_box(y[0]);
        });
        println!("layer1 gemv L2-hot 128r  min {:7.1} us per 4096-row equivalent ({:.2} us per 128 rows)", hl2, hl2 / 32.0);

        let pats = vec![
            pattern("zero", |_| false),
            pattern("1/64", |i| i % 64 == 0),
            pattern("1/16", |i| i % 16 == 0),
            pattern("1/6", |i| i % 6 == 0),
            pattern("1/3", |i| i % 3 == 0),
            pattern("1/2", |i| i % 2 == 0),
            pattern("all", |_| true),
            pattern("128c/4b", |i| i < 128),
            pattern("128c/128b", |i| i % 32 == 0),
        ];
        println!("\nlayer2 all 6 pieces, cold experts from RAM (bytes = W2 nibbles for active columns + scales for active blocks)");
        println!("{:<10} {:>6} {:>6} {:>10} {:>9} {:>9} {:>8} {:>8}", "pattern", "cols", "blocks", "bytes", "min us", "med us", "GB/s", "ns/col");
        let mut layer2_1_6 = 0.0;
        for p in &pats {
            let (min, med) = time_cold(base, |e| unsafe {
                for q in 0..PIECES { layer2(e, p.v.as_ptr(), q, out.as_mut_ptr()); }
                black_box(out[0]);
            });
            let bytes = l2_bytes(p);
            let gb = bytes as f64 / (min * 1000.0);
            let nscol = if p.cols > 0 { min * 1000.0 / (PIECES * p.cols) as f64 } else { 0.0 };
            println!("{:<10} {:>6} {:>6} {:>10} {:>9.1} {:>9.1} {:>8.2} {:>8.1}", p.name, p.cols, p.blocks, bytes, min, med, gb, nscol);
            if p.name == "1/6" { layer2_1_6 = min; }
        }
        let p16 = pats.iter().find(|p| p.name == "1/6").unwrap();
        let (scanmin, _) = time_cold(base, |_e| unsafe {
            for _ in 0..PIECES { black_box(scan_only(p16.v.as_ptr())); }
        });
        let (zero_min, _) = time_cold(base, |e| unsafe {
            for q in 0..PIECES { layer2(e, pats[0].v.as_ptr(), q, out.as_mut_ptr()); }
            black_box(out[0]);
        });
        println!("layer2 fixed: all-zero {zero_min:.1} us, scan replica 6x {scanmin:.1} us, other fixed {:.1} us", zero_min - scanmin);
        let (hot16, _) = time_cold(base, |_e| unsafe {
            for q in 0..PIECES { layer2(e0, p16.v.as_ptr(), q, out.as_mut_ptr()); }
            black_box(out[0]);
        });
        let pall = pats.iter().find(|p| p.name == "all").unwrap();
        let (hotall, _) = time_cold(base, |_e| unsafe {
            for q in 0..PIECES { layer2(e0, pall.v.as_ptr(), q, out.as_mut_ptr()); }
            black_box(out[0]);
        });
        println!("layer2 same-expert hot: 1/6 {hot16:.1} us, all {hotall:.1} us (cold: {layer2_1_6:.1} / see table)");
        unsafe {
            layer2(e0, p16.v.as_ptr(), 0, out.as_mut_ptr());
            for q in 1..PIECES { layer2(e0, p16.v.as_ptr(), q, out.as_mut_ptr()); }
            let h16 = hash(&out);
            for q in 0..PIECES { layer2(e0, pall.v.as_ptr(), q, out.as_mut_ptr()); }
            let hall = hash(&out);
            gemv::<24>(e0, e0.add(W_NIB), lat.as_ptr(), 0, I, y.as_mut_ptr());
            println!("fingerprints gemv {:016x} layer2-1/6 {:016x} layer2-all {:016x}", hash(&y), h16, hall);
        }

        println!("\n[1 thread, multi-token path: gemm + act + layer2(q outer, token inner), cold experts]");
        let xs: Vec<Vec<f32>> = (0..32).map(|t| (0..L).map(|i| if i < 32 { 0.7 } else { ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0 }).collect()).collect();
        let inters: Vec<Vec<f32>> = (0..32).map(|t| (0..I).map(|i| if (i + t * 7) % 6 == 0 { ((i * 37 + t * 13) % 1000) as f32 / 100.0 + 0.5 } else { 0.0 }).collect()).collect();
        let mut tmp = Vec::new();
        let mut gemm1_mid: Vec<f32> = Vec::new();
        println!("{:>6} {:>9} {:>8} {:>10} {:>9} {:>10} {:>10} {:>8} {:>7}", "tokens", "gemm us", "act us", "layer2 us", "sum us", "expert us", "us/token", "mid nz%", "GB/s");
        for &t in &[1usize, 2, 3, 4, 5, 6, 7, 8, 16, 32] {
            let mut mids = vec![vec![0f32; I]; t];
            let mut outs = vec![vec![0f32; L]; t];
            let xptrs: Vec<*const f32> = xs[..t].iter().map(|v| v.as_ptr()).collect();
            let yptrs: Vec<*mut f32> = mids.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let optrs: Vec<*mut f32> = outs.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let (g, _) = time_cold(base, |e| unsafe {
                gemm::<24>(e, e.add(W_NIB), &xptrs, I, &yptrs);
                black_box(*(yptrs[0]));
            });
            let act_t = t as f64 * amin;
            let (l2, _) = time_cold(base, |e| unsafe {
                for q in 0..PIECES {
                    for tt in 0..t { layer2(e, inters[tt].as_ptr(), q, optrs[tt]); }
                }
                black_box(*(optrs[0]));
            });
            let mut actual_out = vec![vec![0f32; L]; t];
            let actual_ptrs: Vec<*mut f32> = actual_out.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let (ex, _) = time_cold(base, |e| unsafe {
                experts::expert(e, &xptrs, &actual_ptrs, &mut tmp);
                black_box(*(actual_ptrs[0]));
            });
            let nz = tmp[..I].iter().filter(|&&v| v != 0.0).count();
            let nz_frac = nz as f64 * 100.0 / I as f64;
            let sum = g + act_t + l2;
            let bytes = W1_BYTES + t * l2_bytes(p16);
            println!("{:>6} {:>9.1} {:>8.1} {:>10.1} {:>9.1} {:>10.1} {:>10.1} {:>8.1} {:>7.2}", t, g, act_t, l2, sum, ex, ex / t as f64, nz_frac, bytes as f64 / (ex * 1000.0));
            if t == 1 {
                unsafe { gemm::<24>(e0, e0.add(W_NIB), &xptrs, I, &yptrs); }
                gemm1_mid = mids[0].clone();
                println!("fingerprints gemm1 {:016x}", hash(&gemm1_mid));
            }
            if t == 3 {
                unsafe {
                    gemm::<24>(e0, e0.add(W_NIB), &xptrs, I, &yptrs);
                    experts::expert(e0, &xptrs, &actual_ptrs, &mut tmp);
                }
                assert!(gemm1_mid.iter().zip(&mids[0]).all(|(a, b)| a.to_bits() == b.to_bits()), "gemm1 differs from gemm3 token 0");
                println!("fingerprints gemm3 {:016x} expert3 {:016x}", hash(&mids.concat()), hash(&actual_out.concat()));
            }
        }

        let threads = cpu::cores().len().clamp(1, 16);
        let pool = Pool::new(threads);
        pool.hot(true);
        let mut mids = vec![0f32; 8 * I];
        let mut outs = vec![0f32; 8 * L];
        let (bp, lp, mp, op) = (base as usize, lat.as_ptr() as usize, mids.as_mut_ptr() as usize, outs.as_mut_ptr() as usize);
        let mut next = 0usize;
        println!("\n[{threads}-thread pool, cold experts, us per expert]");
        println!("{:>8} {:>10} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9}", "experts", "layer1 us", "layer2 us", "total us", "total GB/s", "l1 GB/s", "l2 GB/s", "spec MB/e");
        for &n in &[1usize, 3, 8] {
            let mut rows = Vec::new();
            for it in 0..70 {
                let start = next;
                next = (next + 7) % MANY;
                let t0 = Instant::now();
                pool.run(n * PARTS, &|j| unsafe {
                    let (i, p) = (j / PARTS, j % PARTS);
                    let e = (bp as *mut u8).add(((start + i * 17) % MANY) * SLOT);
                    experts::layer1(e, lp as *const f32, p * I / PARTS, (p + 1) * I / PARTS, (mp as *mut f32).add(i * I));
                });
                let t1 = Instant::now();
                pool.run(n * PIECES, &|j| unsafe {
                    let (i, q) = (j / PIECES, j % PIECES);
                    let e = (bp as *mut u8).add(((start + i * 17) % MANY) * SLOT);
                    experts::layer2(e, (mp as *const f32).add(i * I), q, (op as *mut f32).add(i * L));
                });
                let t2 = Instant::now();
                if it >= 10 {
                    let l1 = t1.duration_since(t0).as_secs_f64() * 1e6 / n as f64;
                    let l2 = t2.duration_since(t1).as_secs_f64() * 1e6 / n as f64;
                    rows.push((l1, l2, l1 + l2));
                }
            }
            let l1 = median(rows.iter().map(|r| r.0).collect());
            let l2 = median(rows.iter().map(|r| r.1).collect());
            let tot = median(rows.iter().map(|r| r.2).collect());
            let l2b = l2_bytes(p16) as f64;
            let bytes = W1_BYTES as f64 + l2b;
            println!("{:>8} {:>10.1} {:>10.1} {:>10.1} {:>9.2} {:>9.2} {:>9.2} {:>9.2}", n, l1, l2, tot, bytes / (tot * 1000.0), W1_BYTES as f64 / (l1 * 1000.0), l2b / (l2 * 1000.0), bytes / 1e6);
        }
        pool.hot(false);
        unsafe { std::alloc::dealloc(base, layout) };
    }
}
