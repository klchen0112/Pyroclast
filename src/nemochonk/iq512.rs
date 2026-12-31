// `rows` of iq.rs for processors with AVX-512 VBMI and GFNI (Zen 4, Ice Lake and later). It adds in another order than with AVX2: other last bits.
//
// The levels of the weights are few: 8 with IQ3_*, no more than 4 with IQ2_*. So a codebook fits into tables of bytes that `vpermi2b` reads 64 at a time, half a
// byte per weight, whose upper bit is left for the sign. From there on it is as with MXFP4: half a byte picks one of 16 floats. The eight half bytes of a
// doubleword belong to weights that share a scale, so 16 columns of the inputs, turned beforehand, meet all doublewords at once, and the scales come
// in only once per 256 weights.
use super::*;
use crate::qwen4::grids::{LEVELS2, LEVELS3X};
use std::mem::MaybeUninit;

/// Whether this processor can, and `--simd` lets it.
#[inline]
pub fn can() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    wide() && *HAS.get_or_init(|| is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("gfni") && is_x86_feature_detected!("bmi2"))
}
/// IQ2_XS and IQ1_M stay with AVX2.
pub const fn knows(ty: u32) -> bool { matches!(ty, IQ3_S | IQ3_XXS | IQ2_S | IQ2_XXS) }

/// The codebooks. Byte e of the first table: weights 0 and 1 of entry e by their level, half a byte each; of the second: 2 and 3. With IQ2_* an entry
/// is two bytes with 2 bits per weight, the first ones in the first table. `sizes`: the levels, then with a minus.
#[repr(C, align(64))]
struct Books { s: [[u8; 512]; 2], x: [[u8; 256]; 2], xxs: [[u8; 256]; 2], small: [[u8; 1024]; 2], sizes: [[f32; 16]; 3], odd: [f32; 16] }
fn books() -> &'static Books {
    static B: OnceLock<Box<Books>> = OnceLock::new();
    B.get_or_init(|| {
        let g = iq::tables();
        let odd: [u8; 8] = std::array::from_fn(|i| 2 * i as u8 + 1);
        let level = |of: &[u8], v: u8| of.iter().position(|&l| l == v).unwrap() as u8;
        let four = |of: &[u8], e: u32, i: usize| level(of, (e >> (16 * i)) as u8) | level(of, (e >> (16 * i + 8)) as u8) << 4;
        let eight = |e: u64, i: usize| (0..4).fold(0, |a, j| a | level(&LEVELS2, (e >> (32 * i + 8 * j)) as u8) << (2 * j));
        // the scales of the formats' weights: IQ3_XXS counts in quarters, IQ2_* in eighths
        let signed = |of: &[u8], n: usize, by: f32| std::array::from_fn(|i| if i < 8 { of[i % n] as f32 * by } else { -(of[i % n] as f32) * by });
        Box::new(Books {
            s: std::array::from_fn(|i| std::array::from_fn(|e| four(&odd, g.four[e], i))),
            x: std::array::from_fn(|i| std::array::from_fn(|e| four(&LEVELS3X, g.four[X3_AT + e], i))),
            xxs: std::array::from_fn(|i| std::array::from_fn(|e| eight(g.eight[e], i))),
            small: std::array::from_fn(|i| std::array::from_fn(|e| eight(g.eight[S_AT + e], i))),
            sizes: [signed(&odd, 8, 1.0), signed(&LEVELS3X, 8, 0.25), signed(&LEVELS2, 4, 0.125)],
            odd: std::array::from_fn(|i| 2.0 * i as f32 + 1.0),
        })
    })
}
const fn sizes_of(ty: u32) -> usize { if ty == IQ3_S { 0 } else if ty == IQ3_XXS { 1 } else { 2 } }

#[repr(align(64))] struct Bytes([i8; 64]);
#[repr(align(64))] struct Words([i32; 16]);
/// For every byte of a quadword the bit it begins with.
const fn starts(first: i32) -> Bytes { let mut v = [0; 64]; let mut i = 0; while i < 64 { v[i] = ((first - 2 * (i as i32 % 8)) & 63) as i8; i += 1; } Bytes(v) }
// signs: weight 2k at bit 15 - k, 2k + 1 at bit 31 - k. They go to bits 3 and 7 of a byte.
static SIGN: [Bytes; 4] = [starts(12), starts(24), starts(11), starts(23)];
/// IQ3_S: byte 2i + 1 is the scale of 32 weights, for lanes 2i and 2i + 1.
static SCALE: Bytes = Bytes({ let mut v = [0; 64]; let mut i = 0; while i < 16 { v[i * 4] = i as i8 / 2 * 2 + 1; i += 1; } v });
/// The same for scales of half a byte.
static NIBBLE: Words = Words([0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28]);
/// Over GF(2): bit 0 of a byte becomes the sum of bits 0 to 3, bit 4 that of 4 to 7.
const EVEN: i64 = 0x0F00_0000_F000_0000;

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")]
unsafe fn all(b: &Bytes) -> __m512i { _mm512_load_si512(b.0.as_ptr() as _) }
/// Entries i of a table of 256 bytes; `upper`: those with i > 127.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")]
unsafe fn look(p: *const u8, i: __m512i, upper: __mmask64) -> __m512i {
    let part = |at: usize| _mm512_load_si512(p.add(at) as _);
    _mm512_mask_blend_epi8(upper, _mm512_permutex2var_epi8(part(0), i, part(64)), _mm512_permutex2var_epi8(part(128), i, part(192)))
}
/// `even` of iq.rs, sooner.
#[inline]
#[target_feature(enable = "avx512f,avx512vl,avx2,gfni")]
unsafe fn evened(s: __m256i) -> __m256i {
    let own = _mm256_set1_epi32(0xEEEEFFFFu32 as i32);
    let v = _mm256_and_si256(s, own);
    let v = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_xor_si256(v, _mm256_srli_epi32::<16>(v)), _mm256_set1_epi64x(EVEN));
    _mm256_ternarylogic_epi32::<0xCA>(own, s, _mm256_slli_epi32::<16>(v))
}
/// Eight scales from the places of every eighth sign (bits 16, 20, 24, 28 of 32), for 16 lanes: their half bytes in the lowest bits.
#[inline]
#[target_feature(enable = "avx512f,bmi2")]
unsafe fn spare(two: impl Fn(usize) -> u64) -> __m512i {
    let of = |i: usize| (_pext_u64(two(i), 0x1111_0000_1111_0000) as u32) << (8 * i);
    _mm512_srlv_epi32(_mm512_set1_epi32((of(0) | of(1) | of(2) | of(3)) as i32), _mm512_load_si512(NIBBLE.0.as_ptr() as _))
}

/// Block `b` of 256 weights: half a byte for each, those of weights 0 and 1 of every four in the first vector, 2 and 3 in the second. Doubleword j has
/// weights 16j to 16j + 15. And its scale.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx2,fma,f16c,bmi2,gfni")]
unsafe fn open<const TY: u32>(m: Matrix, b: usize, t: &Books) -> (__m512i, __m512i, __m512) {
    let a = _mm512_loadu_si512(m.a.add(b * 64) as _);
    // h: the levels; `signs`: 32 of them in every quadword; `sc`: what picks the scales
    let (h0, h1, signs, sc);
    if TY == IQ3_S {
        let upper = _mm512_movepi8_mask(a);
        let c = m.c.add(b * 16) as *const u64;
        let ninth = |i: usize| _pext_u64(c.add(i).read_unaligned(), 0x00FF_00FF_00FF_00FF);
        let ninth = ninth(0) | ninth(1) << 32;
        let half = |p: *const u8| _mm512_mask_blend_epi8(ninth, look(p, a, upper), look(p.add(256), a, upper));
        (h0, h1) = (half(t.s[0].as_ptr()), half(t.s[1].as_ptr()));
        signs = _mm512_cvtepu32_epi64(_mm256_loadu_si256(m.b.add(b * 32) as _));
        sc = _mm512_permutexvar_epi8(all(&SCALE), _mm512_broadcast_i32x4(_mm_loadu_si128(c as _)));
    } else if TY == IQ3_XXS {
        let upper = _mm512_movepi8_mask(a);
        (h0, h1) = (look(t.x[0].as_ptr(), a, upper), look(t.x[1].as_ptr(), a, upper));
        let s = m.b.add(b * 32);
        signs = _mm512_cvtepu32_epi64(evened(_mm256_loadu_si256(s as _)));
        sc = spare(|i| (s as *const u64).add(i).read_unaligned());
    } else {
        // In every quadword lie four indices, then the signs. Each index goes to two bytes: 16 bits for eight weights.
        let i = _mm512_shuffle_epi8(a, _mm512_broadcast_i32x4(_mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 8, 8, 9, 9, 10, 10, 11, 11)));
        let upper = _mm512_movepi8_mask(i);
        let entry = |p: &[*const u8; 2]| _mm512_mask_blend_epi8(0xAAAA_AAAA_AAAA_AAAA, look(p[0], i, upper), look(p[1], i, upper));
        let eights;
        if TY == IQ2_S {
            // byte 2c has the upper two bits of the four indices of quadword c, byte 2c + 1 the scales of its two halves
            let c = _mm_loadu_si128(m.c.add(b * 16) as _);
            let more = _mm512_shuffle_epi8(_mm512_cvtepu16_epi64(c), _mm512_broadcast_i32x4(_mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8)));
            let (one, two) = (_mm512_test_epi8_mask(more, _mm512_set1_epi64(0x4040_1010_0404_0101)), _mm512_test_epi8_mask(more, _mm512_set1_epi64(0x8080_2020_0808_0202u64 as i64)));
            let quarter = |q: usize| entry(&[t.small[0].as_ptr().add(q * 256), t.small[1].as_ptr().add(q * 256)]);
            eights = _mm512_mask_blend_epi8(two, _mm512_mask_blend_epi8(one, quarter(0), quarter(1)), _mm512_mask_blend_epi8(one, quarter(2), quarter(3)));
            let s = _mm_shuffle_epi8(c, _mm_setr_epi8(1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15));
            sc = _mm512_srlv_epi32(_mm512_cvtepu8_epi32(s), _mm512_set1_epi64(4 << 32));
            signs = _mm512_srli_epi64::<32>(a);
        } else {
            eights = entry(&[t.xxs[0].as_ptr(), t.xxs[1].as_ptr()]);
            let s = _mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(a));
            let p = m.a.add(b * 64) as *const u32;
            sc = spare(|i| p.add(i * 4 + 1).read_unaligned() as u64 | (p.add(i * 4 + 3).read_unaligned() as u64) << 32);
            signs = _mm512_cvtepu32_epi64(evened(s));
        }
        // from four times 2 bits to twice two half bytes; what is left in their third bit does not matter, `sizes` has everything twice
        let low = _mm512_set1_epi8(15);
        h0 = _mm512_ternarylogic_epi64::<0xCA>(low, eights, _mm512_slli_epi64::<2>(eights));
        h1 = _mm512_ternarylogic_epi64::<0xCA>(low, _mm512_srli_epi64::<4>(eights), _mm512_srli_epi64::<2>(eights));
    }
    let (third, both) = (_mm512_set1_epi8(8), _mm512_set1_epi8(0x88u8 as i8));
    let signed = |h: __m512i, i: usize| {
        let s = _mm512_ternarylogic_epi64::<0xCA>(third, _mm512_multishift_epi64_epi8(all(&SIGN[i]), signs), _mm512_multishift_epi64_epi8(all(&SIGN[i + 1]), signs));
        _mm512_ternarylogic_epi64::<0xCA>(both, s, h)
    };
    let d = _mm512_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((m.s.add(b * 2) as *const u16).read_unaligned() as i32)));
    (signed(h0, 0), signed(h1, 2), _mm512_mul_ps(_mm512_permutexvar_ps(sc, _mm512_load_ps(t.odd.as_ptr())), d))
}

/// 16 rows of 16 become columns.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn turned(p: *const f32) -> [__m512; 16] {
    let mut v = [_mm512_setzero_ps(); 16];
    let mut u = v;
    for i in 0..4 {
        let [a, b, c, d] = [0, 16, 32, 48].map(|o| _mm512_loadu_ps(p.add(i * 64 + o)));
        let (e, f, g, h) = (_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b), _mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
        (u[i * 4], u[i * 4 + 1]) = (_mm512_shuffle_ps::<0x44>(e, g), _mm512_shuffle_ps::<0xEE>(e, g));
        (u[i * 4 + 2], u[i * 4 + 3]) = (_mm512_shuffle_ps::<0x44>(f, h), _mm512_shuffle_ps::<0xEE>(f, h));
    }
    for i in 0..4 {
        let (a, b, c, d) = (u[i], u[4 + i], u[8 + i], u[12 + i]);
        let (e, f, g, h) = (_mm512_shuffle_f32x4::<0x88>(a, b), _mm512_shuffle_f32x4::<0xDD>(a, b), _mm512_shuffle_f32x4::<0x88>(c, d), _mm512_shuffle_f32x4::<0xDD>(c, d));
        (v[i], v[8 + i]) = (_mm512_shuffle_f32x4::<0x88>(e, g), _mm512_shuffle_f32x4::<0xDD>(e, g));
        (v[4 + i], v[12 + i]) = (_mm512_shuffle_f32x4::<0x88>(f, h), _mm512_shuffle_f32x4::<0xDD>(f, h));
    }
    v
}
/// Which of 16 weights the half bytes of a doubleword are: those of the first vector, then of the second.
const OF: [usize; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];
#[repr(align(64))] struct Inputs<const T: usize>([[MaybeUninit<f32>; I]; T]);
macro_rules! seven { ($m:ident) => { $m!(1, 4); $m!(2, 8); $m!(3, 12); $m!(4, 16); $m!(5, 20); $m!(6, 24); $m!(7, 28); } }

/// As `rows` in iq.rs.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx2,fma,f16c,bmi2,gfni")]
unsafe fn rows<const TY: u32, const T: usize>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    assert!(kb * 256 <= I);
    let mut turn = Inputs([[MaybeUninit::uninit(); I]; T]);
    let xs: [*mut f32; T] = std::array::from_fn(|i| turn.0[i].as_mut_ptr() as *mut f32);
    for i in 0..T { for b in 0..kb { let v = turned((*x.get_unchecked(i)).add(b * 256)); for k in 0..16 { _mm512_store_ps(xs[i].add(b * 256 + k * 16), v[OF[k]]); } } }
    let (t, zero) = (books(), _mm512_setzero_ps());
    let sizes = _mm512_load_ps(t.sizes[sizes_of(TY)].as_ptr());
    let mut at = r0 * kb;
    for r in 0..r1 - r0 {
        let mut a = [zero; T];
        for b in 0..kb {
            for d in [512, 576] { _mm_prefetch::<_MM_HINT_T0>(m.a.wrapping_add(at * 64 + d) as _); }
            if const { fours(TY) } { _mm_prefetch::<_MM_HINT_T0>(m.b.wrapping_add(at * 32 + 256) as _); }
            let (p, q, sc) = open::<TY>(m, at, t);
            at += 1;
            let mut s = [[zero; T]; 2];
            for (h, v) in [p, q].into_iter().enumerate() {
                let w = _mm512_permutexvar_ps(v, sizes); // uses the low 4 bits
                for i in 0..T { s[h][i] = _mm512_mul_ps(w, _mm512_load_ps(xs[i].add(b * 256 + h * 128))); }
                macro_rules! step { ($k:literal, $by:literal) => {
                    let w = _mm512_permutexvar_ps(_mm512_srli_epi32::<$by>(v), sizes);
                    for i in 0..T { s[h][i] = _mm512_fmadd_ps(w, _mm512_load_ps(xs[i].add(b * 256 + h * 128 + $k * 16)), s[h][i]); }
                } }
                seven!(step);
            }
            for i in 0..T { a[i] = _mm512_fmadd_ps(_mm512_add_ps(s[0][i], s[1][i]), sc, a[i]); }
        }
        for i in 0..T { *y.get_unchecked(i).add(r) = _mm512_reduce_add_ps(a[i]); }
    }
}

/// As `few` in iq.rs, for a type that `knows` knows.
pub unsafe fn few(ty: u32, m: Matrix, k: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    macro_rules! of { ($t:literal, $x:expr, $y:expr) => { match ty { IQ3_S => rows::<IQ3_S, $t>(m, k / 256, r0, r1, $x, $y), IQ3_XXS => rows::<IQ3_XXS, $t>(m, k / 256, r0, r1, $x, $y),
        IQ2_S => rows::<IQ2_S, $t>(m, k / 256, r0, r1, $x, $y), IQ2_XXS => rows::<IQ2_XXS, $t>(m, k / 256, r0, r1, $x, $y), _ => unreachable!("type {ty} is not read here") } } }
    for (x, y) in x.chunks(4).zip(y.chunks(4)) { match x.len() { 1 => of!(1, x, y), 2 => of!(2, x, y), 3 => of!(3, x, y), _ => of!(4, x, y) } }
}
