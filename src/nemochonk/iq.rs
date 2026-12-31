// Rows of an expert in i-quants times a vector, FP32 sums: with AVX2, and four of the formats with AVX-512 (iq512.rs). The numbers of the file lie as muse/mixed.rs sorts
// them, row after row: A with the indices into a codebook (IQ2_*: 4 bytes of them, then 4 of signs), B with the signs of IQ3_* or the upper
// bits of IQ1's indices, C with scales, S with the f16 of 256 weights. Nothing is rounded: a weight is its entry's number times a scale, which
// comes in after the sum over the 16 or 32 weights that share it.
//
// An expert is its two matrices, one after the other, wherever it lies: at most 4% more than in the file. No column of the second can be
// skipped as in MXFP4, because an index stands for 4 or 8 of them. More than half of all fours of columns meet nothing but zeros, but to leave
// those out was no faster as long as the numbers lie row after row. The kernels are in kernels/iqn.h.
//
// Many files have a few matrices of experts in other formats beside them: Q2_K to Q6_K, Q8_0 and IQ4_XS lie the same way here, MXFP4 as in
// files with nothing else.
mod col4;
use super::experts::{self, I, L, PIECES, W_NIB, W_SCL};
use super::{avx2, avx512};
use crate::cpu::{sum16, wide};
use crate::gguf::{IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS, MXFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0};
use crate::muse::mixed;
use crate::qwen4::kq;
use crate::qwen4::grids::{M_AT, S_AT, X3_AT, XS_AT};
use crate::qwen4::iq;
use std::arch::x86_64::*;
use std::sync::OnceLock;
#[path = "iq512.rs"]
mod iq512;

/// Weights per matrix of an expert.
pub const N: usize = I * L;
pub const FORMS: [u32; 7] = [IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S];
/// Those with a number per weight, and not one for 4 or 8 of them.
pub const PLAIN: [u32; 7] = [Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS];
const fn plain(ty: u32) -> bool { matches!(ty, Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | Q8_0 | IQ4_XS) }
/// A format's number in a kind is this much more than in GGUF files: any.rs has some of them too, and they lie in another way there. MXFP4 lies the
/// same way here and there, and has the same number.
const HERE: usize = 32;
/// The number of an expert whose matrices have these formats, 6 bits each, as in any.rs. IQ1_S is turned into IQ1_M. Of two in MXFP4 it is any.rs' own.
pub fn kind(t: [u32; 2]) -> Option<usize> {
    let of = |t| if t == MXFP4 { t as usize } else { mixed::kernel_format(t) as usize + HERE };
    t.iter().all(|t| *t == MXFP4 || FORMS.contains(t) || PLAIN.contains(t)).then(|| of(t[0]) | of(t[1]) << 6)
}
/// Whether a kind is one of these. All numbers of any.rs are below.
pub const fn is(kind: usize) -> bool { kind & 63 >= HERE + Q8_0 as usize || kind >> 6 >= HERE + Q8_0 as usize }
/// How the second matrices of a kind lie in memory: each has a kernel (`ffn2` in kernels/nemochonk.cpp) and a size of the pieces for the processor.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Layout {
    /// MXFP4, column after column: those that meet a zero are skipped.
    Columns,
    /// Row after row: read whole.
    Rows,
    /// IQ3_XXS and IQ3_S, four columns together as their indices are: fours that meet nothing but zeros are skipped.
    Col4,
}
pub const fn layout(kind: usize) -> Layout {
    if !is(kind) || types(kind)[1] == MXFP4 { Layout::Columns } else if col4::is(types(kind)[1]) { Layout::Col4 } else { Layout::Rows }
}
/// In how many pieces the processor calculates the second matrix while writing.
pub const fn pieces(kind: usize) -> usize { if matches!(layout(kind), Layout::Rows) { WHOLE_PIECES } else { PIECES } }
/// Whether prompts need the kernels that know more than i-quants (nemochonkm).
pub fn more(kind: usize) -> bool { !is(kind) || types(kind).iter().any(|t| !FORMS.contains(t)) }
/// Whether iq512.rs has kernels for both matrices, and this processor for them.
pub fn quick(kind: usize) -> bool { is(kind) && types(kind).iter().all(|&t| iq512::knows(t)) && iq512::can() }
pub const fn types(kind: usize) -> [u32; 2] { [of_file(kind & 63), of_file(kind >> 6)] }
const fn of_file(n: usize) -> u32 { if n == MXFP4 as usize { MXFP4 } else { (n - HERE) as u32 } }
fn bytes(ty: u32) -> usize { if ty == MXFP4 { W_NIB + W_SCL } else { mixed::size(ty, N) } }
/// Where the second matrix begins, and the bytes of an expert.
pub fn second_at(kind: usize) -> usize { bytes(types(kind)[0]) }
pub fn used(kind: usize) -> usize { second_at(kind) + if col4::is(types(kind)[1]) { col4::size(types(kind)[1]) } else { bytes(types(kind)[1]) } }
/// The thirds `t` of matrix `which` of an expert as the file has it, to their place; `file` begins with the first of them, `to` is the whole matrix.
pub unsafe fn pack(which: usize, ty: u32, file: &[u8], to: *mut u8, t: std::ops::Range<usize>) {
    if which == 1 && col4::is(ty) { col4::pack(ty, file, to, t); }
    else if ty != MXFP4 { mixed::words(ty, file, t.start * L / 3, L, I, to) } // block after block, however long the rows are
    else if which == 0 { super::model::pack1(file, to, t.start * W_SCL / 3..t.end * W_SCL / 3) } else { experts::pack2(file.as_ptr(), to, t.start * PIECES / 3..t.end * PIECES / 3) }
}
/// The format of one of the two, where it begins, and what `few` and `many` need.
unsafe fn part(e: *const u8, kind: usize, which: usize) -> (u32, *const u8) { (types(kind)[which], if which == 0 { e } else { e.add(second_at(kind)) }) }
unsafe fn activate(y: *mut f32, n: usize) { if wide() { avx512::act(y, n) } else { avx2::act(y, n) } }
/// Rows r0..r1 of the first matrix times each x, activation included.
pub unsafe fn first(e: *const u8, kind: usize, x: &[*const f32], r0: usize, r1: usize, mid: &[*mut f32]) {
    let to: Vec<*mut f32> = mid.iter().map(|m| m.add(r0)).collect();
    let (ty, m) = part(e, kind, 0);
    if ty == MXFP4 { for (x, m) in x.iter().zip(mid) { experts::layer1(e, *x, r0, r1, *m); } return; }
    few(ty, Matrix::new(ty, m, N), L, r0, r1, x, &to);
    for m in to { activate(m, r1 - r0); }
}
/// Pieces of a second matrix that is read whole, 32 rows each. It takes as long as the first, and often a layer misses one or two experts alone: with
/// as few pieces as in MXFP4 most threads had nothing to do at the end.
pub const WHOLE_PIECES: usize = L / 32;
/// Piece `q` of the second one, of `pieces`.
pub unsafe fn second(e: *const u8, kind: usize, mid: &[*const f32], q: usize, out: &[*mut f32]) {
    let (ty, m) = part(e, kind, 1);
    if ty == MXFP4 { for (x, o) in mid.iter().zip(out) { experts::layer2(m.wrapping_sub(W_NIB + W_SCL), *x, q, *o); } return; }
    if col4::is(ty) { return col4::piece(ty, m, mid, q, out); }
    debug_assert!(q < WHOLE_PIECES);
    let to: Vec<*mut f32> = out.iter().map(|o| o.add(q * L / WHOLE_PIECES)).collect();
    few(ty, Matrix::new(ty, m, N), I, q * L / WHOLE_PIECES, (q + 1) * L / WHOLE_PIECES, mid, &to);
}
/// One whole expert for many tokens.
pub unsafe fn expert(e: *const u8, kind: usize, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    let [(t1, w1), (t2, w2)] = [part(e, kind, 0), part(e, kind, 1)];
    if t1 != MXFP4 {
        if lat.len() <= 4 { few(t1, Matrix::new(t1, w1, N), L, 0, I, lat, &mid); }
        else { many(t1, Matrix::new(t1, w1, N), L, 0, I, lat, &mid); }
    }
    else if wide() { avx512::gemm::<24>(w1, w1.add(W_NIB), lat, I, &mid) } else { avx2::gemm::<24>(w1, w1.add(W_NIB), lat, I, &mid) }
    for m in &mid { activate(*m, I); }
    let mids: Vec<*const f32> = mid.iter().map(|&m| m as _).collect();
    if t2 == MXFP4 { for q in 0..PIECES { for (m, o) in mid.iter().zip(out) { experts::layer2(w2.wrapping_sub(W_NIB + W_SCL), *m, q, *o); } } return; }
    if col4::is(t2) { return col4::whole(t2, w2, &mids, out); }
    many(t2, Matrix::new(t2, w2, N), I, 0, L, &mids, out);
}

/// `four`: entries for 4 weights, IQ3_S's 512, then IQ3_XXS's 256. `eight`: for 8 weights, IQ2_XXS's 256, then IQ2_XS's 512. As bytes, so that
/// they fit into the first-level cache: `small`, IQ2_S's 1024, and `one`, IQ1's 4096, which have their signs.
#[repr(C, align(64))]
struct Tables {
    four: [[f32; 4]; 768], eight: [[f32; 8]; 768], small: [u64; 1024], one: [u64; 4096],
    four_col_s: [[f32; 512]; 4], four_col_x: [[f32; 256]; 4],
}
fn tables() -> &'static Tables {
    static T: OnceLock<Box<Tables>> = OnceLock::new();
    T.get_or_init(|| {
        let g = iq::tables();
        Box::new(Tables {
            four: std::array::from_fn(|e| std::array::from_fn(|i| (g.four[e] >> (8 * i)) as u8 as f32)),
            eight: std::array::from_fn(|e| std::array::from_fn(|i| (g.eight[e] >> (8 * i)) as u8 as f32)),
            small: std::array::from_fn(|e| g.eight[S_AT + e]),
            one: std::array::from_fn(|e| g.eight[M_AT + e]),
            four_col_s: std::array::from_fn(|k| std::array::from_fn(|e| (g.four[e] >> (8 * k)) as u8 as f32)),
            four_col_x: std::array::from_fn(|k| std::array::from_fn(|e| (g.four[X3_AT + e] >> (8 * k)) as u8 as f32)),
        })
    })
}

/// A matrix of `n` weights in RAM.
#[derive(Clone, Copy)]
pub struct Matrix { a: *const u8, b: *const u8, c: *const u8, s: *const u8 }
impl Matrix { pub unsafe fn new(ty: u32, p: *const u8, n: usize) -> Matrix { let at = mixed::places(ty, n); Matrix { a: p, b: p.add(at[1]), c: p.add(at[2]), s: p.add(at[3]) } } }

/// 256 weights: entries (one per 4 weights with IQ3_*, else per 8), the signs of every 32 as formats.h has them, a scale per 16.
#[repr(C, align(64))]
struct Open { idx: [u16; 64], signs: [u32; 8], sc: [f32; 16] }
const EMPTY: Open = Open { idx: [0; 64], signs: [0; 8], sc: [0.0; 16] };
const fn fours(ty: u32) -> bool { ty == IQ3_S || ty == IQ3_XXS }
/// Do the two halves of 32 weights have scales of their own?
const fn two(ty: u32) -> bool { ty == IQ2_S || ty == IQ2_XS || ty == IQ1_M }
/// The signs of block `b` of 256 weights, 32 bits for every 32: weight 2k at bit 15 - k, 2k + 1 at bit 31 - k. See `even` for the eighths.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sign_words<const TY: u32>(m: Matrix, b: usize) -> __m256i {
    if const { fours(TY) } { _mm256_loadu_si256(m.b.add(b * 32) as _) } else {
        let p = m.a.add(b * 64);
        _mm256_permute4x64_epi64::<0b11011000>(_mm256_castps_si256(_mm256_shuffle_ps::<0b11011101>(_mm256_loadu_ps(p as _), _mm256_loadu_ps(p.add(32) as _))))
    }
}
/// In most formats something else lies in the place of every eighth sign, which makes the number of them even.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn even<const TY: u32>(s: __m256i) -> __m256i {
    if TY == IQ3_S || TY == IQ2_S { return s; }
    let s = _mm256_and_si256(s, _mm256_set1_epi32(0xEEEEFFFFu32 as i32));
    let v = _mm256_xor_si256(s, _mm256_srli_epi32::<16>(s));
    let v = _mm256_xor_si256(v, _mm256_srli_epi32::<2>(v));
    let v = _mm256_xor_si256(v, _mm256_srli_epi32::<1>(v));
    _mm256_or_si256(s, _mm256_slli_epi32::<16>(_mm256_and_si256(v, _mm256_set1_epi32(0x1111))))
}
/// Block `b` of 256 weights.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn open<const TY: u32>(m: Matrix, b: usize, o: &mut Open) {
    let d = _mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128((m.s.add(b * 2) as *const u16).read_unaligned() as i32)), _mm_set_ss(if TY == IQ3_S { 1.0 } else if TY == IQ3_XXS { 0.25 } else { 0.125 })));
    let scales = |s: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32::<1>(s), _mm256_set1_epi32(1))), d);
    let (ip, sp, low) = (o.idx.as_mut_ptr(), o.sc.as_mut_ptr(), _mm_set1_epi8(15));
    // eight scales, one per 32 weights, or sixteen
    let each = |s: __m256i| {
        let s = scales(s);
        _mm256_store_ps(sp, _mm256_permutevar8x32_ps(s, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)));
        _mm256_store_ps(sp.add(8), _mm256_permutevar8x32_ps(s, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7)));
    };
    let halves = |s: __m128i| { _mm256_store_ps(sp, scales(_mm256_cvtepu8_epi32(s))); _mm256_store_ps(sp.add(8), scales(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(s)))); };
    let nibbles = |v: __m128i| _mm_unpacklo_epi8(_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
    if TY == IQ1_M {
        let v = _mm_loadu_si128(m.b.add(b * 16) as _);
        let (l, h) = (_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
        let entry = |at: usize, more: __m128i| _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(m.a.add(b * 32 + at) as _)), _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(more)));
        _mm256_store_si256(ip as _, entry(0, _mm_unpacklo_epi8(l, h)));
        _mm256_store_si256(ip.add(16) as _, entry(16, _mm_unpackhi_epi8(l, h)));
        let (c, three) = (_mm_loadl_epi64(m.c.add(b * 8) as _), _mm_set1_epi8(7));
        halves(_mm_unpacklo_epi8(_mm_and_si128(c, three), _mm_and_si128(_mm_srli_epi16::<3>(c), three)));
        return;
    }
    let (idx, s) = if const { fours(TY) } { (_mm256_setzero_si256(), _mm256_loadu_si256(m.b.add(b * 32) as _)) } else {
        let (u, v) = (_mm256_loadu_ps(m.a.add(b * 64) as _), _mm256_loadu_ps(m.a.add(b * 64 + 32) as _));
        let sort = |x: __m256| _mm256_permute4x64_epi64::<0b11011000>(_mm256_castps_si256(x));
        (sort(_mm256_shuffle_ps::<0b10001000>(u, v)), sort(_mm256_shuffle_ps::<0b11011101>(u, v)))
    };
    _mm256_store_si256(o.signs.as_mut_ptr() as _, even::<TY>(sign_words::<TY>(m, b)));
    // what lies in the place of every eighth sign: bits 16, 20, 24, 28
    let spare = |s: __m256i| _mm256_and_si256(_mm256_srli_epi32::<12>(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32::<16>(s), _mm256_set1_epi32(0x1111)), _mm256_set1_epi32(0x1248))), _mm256_set1_epi32(15));
    match TY {
        IQ3_S => {
            let c = _mm_loadu_si128(m.c.add(b * 16) as _);
            let ninth = _mm256_broadcastsi128_si256(_mm_shuffle_epi8(c, _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15)));
            let bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
            let put = |i: usize, h: __m256i| {
                let on = _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(h, bit), bit), _mm256_set1_epi16(256));
                _mm256_store_si256(ip.add(i * 16) as _, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(m.a.add(b * 64 + i * 16) as _)), on));
            };
            let of = |at: i8| _mm256_shuffle_epi8(ninth, _mm256_setr_epi8(at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1));
            put(0, of(0)); put(1, of(2)); put(2, of(4)); put(3, of(6));
            each(_mm256_cvtepu8_epi32(_mm256_castsi256_si128(_mm256_permute4x64_epi64::<1>(ninth))));
        }
        IQ3_XXS => {
            for i in 0..4 { _mm256_store_si256(ip.add(i * 16) as _, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(m.a.add(b * 64 + i * 16) as _)), _mm256_set1_epi16(X3_AT as i16))); }
            each(spare(s));
        }
        IQ2_XXS => {
            _mm256_store_si256(ip as _, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(idx)));
            _mm256_store_si256(ip.add(16) as _, _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(idx)));
            each(spare(s));
        }
        IQ2_XS => {
            // half a byte of each half of a word to every byte, the first weights' first
            let spread = |v: __m256i| { let v = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi32::<8>(v)), _mm256_set1_epi32(0x00FF00FF)); _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi32::<4>(v)), _mm256_set1_epi8(15)) };
            let y = _mm256_or_si256(spread(_mm256_and_si256(s, _mm256_set1_epi32(0xFFFF))), _mm256_slli_epi32::<4>(spread(_mm256_srli_epi32::<16>(s))));
            let y = _mm256_shuffle_epi8(y, _mm256_broadcastsi128_si256(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)));
            // the ninth bits lie in the spare places, which are now bit 4 of each byte
            let ninth = |h: __m128i| _mm256_and_si256(_mm256_slli_epi16::<4>(_mm256_cvtepu8_epi16(h)), _mm256_set1_epi16(256));
            let put = |i: usize, q: __m128i, h: __m128i| _mm256_store_si256(ip.add(i * 16) as _, _mm256_add_epi16(_mm256_or_si256(_mm256_cvtepu8_epi16(q), ninth(h)), _mm256_set1_epi16(XS_AT as i16)));
            put(0, _mm256_castsi256_si128(idx), _mm256_castsi256_si128(y));
            put(1, _mm256_extracti128_si256::<1>(idx), _mm256_extracti128_si256::<1>(y));
            halves(nibbles(_mm_loadl_epi64(m.c.add(b * 8) as _)));
        }
        _ => {
            let c = _mm_loadu_si128(m.c.add(b * 16) as _);
            // byte c of the upper bits goes to the four indices of its 32 weights, shifted there by a product
            let high = |v: __m128i| _mm256_and_si256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(v), _mm256_setr_epi16(256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4)), _mm256_set1_epi16(0x300));
            let four = |at: i8| _mm_shuffle_epi8(c, _mm_add_epi8(_mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6), _mm_set1_epi8(at)));
            _mm256_store_si256(ip as _, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(idx)), high(four(0))));
            _mm256_store_si256(ip.add(16) as _, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(idx)), high(four(8))));
            halves(nibbles(_mm_shuffle_epi8(c, _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1))));
        }
    }
}
/// For the compiler: what was stored is read from memory. Left alone, it replaces the cheap loads of single indices by twice as many shuffles.
#[inline(always)]
unsafe fn keep(o: &mut Open) { std::arch::asm!("/* {0} */", in(reg) o as *mut Open, options(nostack, preserves_flags)); }
/// Weights 32c .. 32c + 31 of an opened block, without their scale.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn block<const TY: u32>(o: &Open, t: &Tables, c: usize) -> [__m256; 4] {
    let bytes = |e: &u64| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(e as *const u64 as _)));
    let one = |l: usize| *o.idx.get_unchecked(c * 4 + l) as usize;
    if TY == IQ1_M { return [bytes(t.one.get_unchecked(one(0))), bytes(t.one.get_unchecked(one(1))), bytes(t.one.get_unchecked(one(2))), bytes(t.one.get_unchecked(one(3)))]; }
    let size: [__m256; 4] = if const { fours(TY) } {
        let four = |i: u64, j: u32| t.four.as_ptr().byte_add((i >> (16 * j) & 0xFFFF) as usize) as *const f32;
        let ip = o.idx.as_ptr().add(c * 8) as *const u64;
        let pair = |i: u64, j: u32| _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_load_ps(four(i, j))), _mm_load_ps(four(i, j + 1)));
        // four indices at a time, times the 16 bytes of an entry
        let (a, b) = (*ip << 4, *ip.add(1) << 4);
        [pair(a, 0), pair(a, 2), pair(b, 0), pair(b, 2)]
    } else if TY == IQ2_S { [bytes(t.small.get_unchecked(one(0))), bytes(t.small.get_unchecked(one(1))), bytes(t.small.get_unchecked(one(2))), bytes(t.small.get_unchecked(one(3)))] }
    else { let e = |l: usize| _mm256_load_ps(t.eight.get_unchecked(one(l)).as_ptr()); [e(0), e(1), e(2), e(3)] };
    let (s, minus) = (_mm256_set1_epi32(*o.signs.get_unchecked(c) as i32), _mm256_set1_epi32(i32::MIN));
    let left = |l: i32| _mm256_setr_epi32(16 + l, l, 17 + l, 1 + l, 18 + l, 2 + l, 19 + l, 3 + l);
    let with = |v: __m256, l: i32| _mm256_xor_ps(v, _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(s, left(l)), minus)));
    [with(size[0], 0), with(size[1], 4), with(size[2], 8), with(size[3], 12)]
}
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn total(a: [__m256; 2]) -> f32 { sum16(a) }

/// 32 weights of a format of PLAIN, with their scale and what is taken off. `at` counts blocks of 32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn weights<const TY: u32>(m: Matrix, at: usize) -> [__m256; 4] {
    let [a, b, c, s] = const { mixed::sizes(TY) };
    let half = |p: *const u8| _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)));
    let word = |p: *const u8| (p as *const u32).read_unaligned() as i32;
    let (c, s) = (m.c.add(at * c), m.s.add(at / 8 * s));
    let d = half(if TY == Q8_0 { c } else { s });
    let (scale, less) = match TY {
        Q8_0 => ([d; 2], [0.0; 2]),
        IQ4_XS => ([d * *(c as *const i8) as f32; 2], [0.0; 2]),
        Q3_K | Q6_K => ([d * *(c as *const i8) as f32, d * *(c as *const i8).add(1) as f32], [0.0; 2]),
        Q2_K => { let low = half(s.add(2)); ([d * (*c & 15) as f32, d * (*c.add(1) & 15) as f32], [low * (*c >> 4) as f32, low * (*c.add(1) >> 4) as f32]) }
        _ => ([d * *c as f32; 2], [half(s.add(2)) * *c.add(1) as f32; 2]),
    };
    // bit o of byte b belongs to weight 4o + b, and pair o of byte b of a word to weight 4o + b of its 16
    let bits = |p: *const u8| _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(word(p)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)), _mm256_set1_epi32(0x01010101));
    let q = match TY {
        Q8_0 => _mm256_loadu_si256(m.a.add(at * 32) as _),
        Q2_K | Q3_K => { let v = (m.a.add(at * a) as *const i64).read_unaligned(); _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(_mm256_castsi128_si256(_mm_cvtsi64_si128(v)), _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1)), _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)), _mm256_set1_epi8(3)) }
        _ => { let v = _mm_loadu_si128(m.a.add(at * a) as _); _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(v), v), _mm256_set1_epi8(15)) }
    };
    let up = m.b.add(at * b);
    let q = match TY {
        Q3_K => _mm256_sub_epi8(_mm256_or_si256(q, _mm256_slli_epi16::<2>(bits(up))), _mm256_set1_epi8(4)),
        Q5_K => _mm256_or_si256(q, _mm256_slli_epi16::<4>(bits(up))),
        Q6_K => _mm256_sub_epi8(_mm256_or_si256(q, _mm256_or_si256(_mm256_slli_epi16::<4>(bits(up)), _mm256_slli_epi16::<5>(bits(up.add(4))))), _mm256_set1_epi8(32)),
        IQ4_XS => _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(kq::STEPS.as_ptr() as _)), q),
        _ => q,
    };
    let (l, h) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
    let eight = |v: __m128i, h: usize| _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), _mm256_set1_ps(scale[h]), _mm256_set1_ps(less[h]));
    [eight(l, 0), eight(_mm_srli_si128::<8>(l), 0), eight(h, 1), eight(_mm_srli_si128::<8>(h), 1)]
}
/// `rows` for a format of PLAIN.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn plain_rows<const TY: u32, const T: usize>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    let sizes = const { mixed::sizes(TY) };
    for r in 0..r1 - r0 {
        let mut a = [[_mm256_setzero_ps(); 2]; T];
        for c in 0..kb * 8 {
            let at = (r0 + r) * kb * 8 + c;
            _mm_prefetch::<_MM_HINT_T0>(m.a.wrapping_add(at * sizes[0] + 512) as _);
            let w = weights::<TY>(m, at);
            for i in 0..T {
                let xp = x.get_unchecked(i).add(c * 32);
                let v = |l: usize| _mm256_loadu_ps(xp.add(l * 8));
                a[i] = [_mm256_fmadd_ps(w[1], v(1), _mm256_fmadd_ps(w[0], v(0), a[i][0])), _mm256_fmadd_ps(w[3], v(3), _mm256_fmadd_ps(w[2], v(2), a[i][1]))];
            }
        }
        for i in 0..T { *y.get_unchecked(i).add(r) = total(a[i]); }
    }
}

/// Rows `r0..r1` of a matrix with `kb` times 256 columns, times T vectors; the results begin with row r0. With any T the bits are the same.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rows<const TY: u32, const T: usize>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    if const { plain(TY) } { return plain_rows::<TY, T>(m, kb, r0, r1, x, y); }
    let (t, mut o) = (tables(), EMPTY);
    let mut at = r0 * kb;
    for r in 0..r1 - r0 {
        let mut a = [[_mm256_setzero_ps(); 2]; T];
        for b in 0..kb {
            let ab = if TY == IQ1_M { 32 } else { 64 };
            _mm_prefetch::<_MM_HINT_T1>(m.a.wrapping_add(at * ab + 1024) as _);
            _mm_prefetch::<_MM_HINT_T1>(m.a.wrapping_add(at * ab + 1088) as _);
            if const { fours(TY) } { _mm_prefetch::<_MM_HINT_T1>(m.b.wrapping_add(at * 32 + 512) as _); }
            if TY == IQ3_S { _mm_prefetch::<_MM_HINT_T1>(m.c.wrapping_add(at * 16 + 256) as _); }
            _mm_prefetch::<_MM_HINT_T1>(m.s.wrapping_add(at * 2 + 32) as _);
            open::<TY>(m, at, &mut o);
            keep(&mut o);
            at += 1;
            for c in 0..8 {
                let mut d = [[_mm256_setzero_ps(); 2]; T];
                let w = block::<TY>(&o, t, c);
                for i in 0..T {
                    let xp = x.get_unchecked(i).add(b * 256 + c * 32);
                    let v = |l: usize| _mm256_loadu_ps(xp.add(l * 8));
                    d[i] = [_mm256_fmadd_ps(w[1], v(1), _mm256_mul_ps(w[0], v(0))), _mm256_fmadd_ps(w[3], v(3), _mm256_mul_ps(w[2], v(2)))];
                }
                let s0 = _mm256_broadcast_ss(o.sc.get_unchecked(c * 2));
                let s1 = if const { two(TY) } { _mm256_broadcast_ss(o.sc.get_unchecked(c * 2 + 1)) } else { s0 };
                for i in 0..T { a[i] = [_mm256_fmadd_ps(d[i][0], s0, a[i][0]), _mm256_fmadd_ps(d[i][1], s1, a[i][1])]; }
            }
        }
        for i in 0..T { *y.get_unchecked(i).add(r) = total(a[i]); }
    }
}
/// R rows of 256 unpacked weights at `w` times T vectors at x + `col`, added to sums[token][row].
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn meet<const R: usize, const T: usize>(w: *const f32, x: *const *const f32, col: usize, sums: *mut __m256, stride: usize) {
    let mut a: [[__m256; R]; T] = std::array::from_fn(|t| std::array::from_fn(|r| _mm256_load_ps(sums.add(t * stride + r) as _)));
    let xs: [*const f32; T] = std::array::from_fn(|t| (*x.add(t)).add(col));
    for k in (0..256).step_by(8) {
        let v: [__m256; R] = std::array::from_fn(|r| _mm256_load_ps(w.add(r * 256 + k)));
        for t in 0..T { let q = _mm256_loadu_ps(xs[t].add(k)); for r in 0..R { a[t][r] = _mm256_fmadd_ps(v[r], q, a[t][r]); } }
    }
    for t in 0..T { for r in 0..R { _mm256_store_ps(sums.add(t * stride + r) as _, a[t][r]); } }
}
/// The same as `rows` for many vectors, for prompts: other last bits, because it adds in another order.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm<const TY: u32>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    const Q: usize = 6;
    #[repr(align(64))]
    struct Piece([f32; Q * 256]);
    let (t, mut o, mut piece) = (tables(), EMPTY, Piece([0.0; Q * 256]));
    let (w, n) = (piece.0.as_mut_ptr(), x.len());
    let mut sums = vec![_mm256_setzero_ps(); n * Q];
    for q in (r0..r1).step_by(Q) {
        let have = Q.min(r1 - q); // rows past the last are whatever was there and go nowhere
        sums.fill(_mm256_setzero_ps());
        for b in 0..kb {
            if const { plain(TY) } {
                for r in 0..have { for l in 0..8 { for (i, v) in weights::<TY>(m, ((q + r) * kb + b) * 8 + l).into_iter().enumerate() { _mm256_store_ps(w.add(r * 256 + l * 32 + i * 8), v); } } }
            } else { for r in 0..have {
                open::<TY>(m, (q + r) * kb + b, &mut o);
                keep(&mut o);
                for c in 0..8 { for (l, v) in block::<TY>(&o, t, c).into_iter().enumerate() { _mm256_store_ps(w.add(r * 256 + c * 32 + l * 8), _mm256_mul_ps(v, _mm256_broadcast_ss(o.sc.get_unchecked(c * 2 + l / 2)))); } }
            } }
            for part in 0..have.div_ceil(3) {
                let (w, s) = (w.add(part * 3 * 256), sums.as_mut_ptr().add(part * 3));
                for i in (0..n / 4 * 4).step_by(4) { meet::<3, 4>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                for i in n / 4 * 4..n { meet::<3, 1>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
            }
        }
        for (i, y) in y.iter().enumerate() { for r in 0..have { *y.add(q - r0 + r) = total([sums[i * Q + r], _mm256_setzero_ps()]); } }
    }
}

macro_rules! by_type { ($ty:expr, $f:ident $(, $t:literal)? ( $($a:expr),* )) => { match $ty { IQ1_M => $f::<IQ1_M $(, $t)?>($($a),*), IQ2_XXS => $f::<IQ2_XXS $(, $t)?>($($a),*), IQ2_XS => $f::<IQ2_XS $(, $t)?>($($a),*), IQ2_S => $f::<IQ2_S $(, $t)?>($($a),*),
    IQ3_XXS => $f::<IQ3_XXS $(, $t)?>($($a),*), IQ3_S => $f::<IQ3_S $(, $t)?>($($a),*),
    Q2_K => $f::<Q2_K $(, $t)?>($($a),*), Q3_K => $f::<Q3_K $(, $t)?>($($a),*), Q4_K => $f::<Q4_K $(, $t)?>($($a),*), Q5_K => $f::<Q5_K $(, $t)?>($($a),*), Q6_K => $f::<Q6_K $(, $t)?>($($a),*),
    Q8_0 => $f::<Q8_0 $(, $t)?>($($a),*), IQ4_XS => $f::<IQ4_XS $(, $t)?>($($a),*), _ => unreachable!("type {} is not read here", $ty) } } }
/// R rows of 256 unpacked weights at `w` times T vectors at x + `col`, added to sums[token][row], AVX-512.
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn meet512<const R: usize, const T: usize>(w: *const f32, x: *const *const f32, col: usize, sums: *mut __m512, stride: usize) {
    let mut a: [[__m512; R]; T] = std::array::from_fn(|t| std::array::from_fn(|r| _mm512_load_ps(sums.add(t * stride + r) as _)));
    let xs: [*const f32; T] = std::array::from_fn(|t| (*x.add(t)).add(col));
    for k in (0..256).step_by(16) {
        let v: [__m512; R] = std::array::from_fn(|r| _mm512_load_ps(w.add(r * 256 + k)));
        for t in 0..T { let q = _mm512_loadu_ps(xs[t].add(k)); for r in 0..R { a[t][r] = _mm512_fmadd_ps(v[r], q, a[t][r]); } }
    }
    for t in 0..T { for r in 0..R { _mm512_store_ps(sums.add(t * stride + r) as _, a[t][r]); } }
}
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
unsafe fn gemm512<const TY: u32>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    const Q: usize = 6;
    #[repr(align(64))]
    struct Piece([f32; Q * 256]);
    let (t, mut o, mut piece) = (tables(), EMPTY, Piece([0.0; Q * 256]));
    let (w, n) = (piece.0.as_mut_ptr(), x.len());
    thread_local! { static SUMS512: std::cell::RefCell<Vec<__m512>> = const { std::cell::RefCell::new(Vec::new()) }; }
    SUMS512.with(|cell| {
        let mut sums = cell.borrow_mut();
        sums.resize(n * Q, _mm512_setzero_ps());
        for q in (r0..r1).step_by(Q) {
            let have = Q.min(r1 - q);
            sums[..n * Q].fill(_mm512_setzero_ps());
            for b in 0..kb {
                if const { plain(TY) } {
                    for r in 0..have { for l in 0..8 { for (i, v) in weights::<TY>(m, ((q + r) * kb + b) * 8 + l).into_iter().enumerate() { _mm256_store_ps(w.add(r * 256 + l * 32 + i * 8), v); } } }
                } else {
                    for r in 0..have {
                        open::<TY>(m, (q + r) * kb + b, &mut o);
                        keep(&mut o);
                        for c in 0..8 {
                            let s0 = _mm256_broadcast_ss(o.sc.get_unchecked(c * 2));
                            let s1 = if const { two(TY) } { _mm256_broadcast_ss(o.sc.get_unchecked(c * 2 + 1)) } else { s0 };
                            for (l, v) in block::<TY>(&o, t, c).into_iter().enumerate() {
                                _mm256_store_ps(w.add(r * 256 + c * 32 + l * 8), _mm256_mul_ps(v, if l < 2 { s0 } else { s1 }));
                            }
                        }
                    }
                }
                let s = sums.as_mut_ptr();
                if have == Q {
                    for i in (0..n / 4 * 4).step_by(4) { meet512::<6, 4>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                    for i in n / 4 * 4..n { meet512::<6, 1>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                } else {
                    for part in 0..have.div_ceil(3) {
                        let (w, s) = (w.add(part * 3 * 256), s.add(part * 3));
                        for i in (0..n / 4 * 4).step_by(4) { meet512::<3, 4>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                        for i in n / 4 * 4..n { meet512::<3, 1>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                    }
                }
            }
            for (i, y) in y.iter().enumerate() { for r in 0..have { *y.add(q - r0 + r) = _mm512_reduce_add_ps(sums[i * Q + r]); } }
        }
    });
}
/// Rows of a matrix of type `ty` (IQ1_S counts as IQ1_M) with `k` columns times each x, a few tokens at a time. A token's bits do not depend on the others.
pub unsafe fn few(ty: u32, m: Matrix, k: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    if iq512::knows(ty) && iq512::can() { return iq512::few(ty, m, k, r0, r1, x, y); }
    for (x, y) in x.chunks(4).zip(y.chunks(4)) {
        match x.len() { 1 => by_type!(ty, rows, 1(m, k / 256, r0, r1, x, y)), 2 => by_type!(ty, rows, 2(m, k / 256, r0, r1, x, y)), 3 => by_type!(ty, rows, 3(m, k / 256, r0, r1, x, y)), _ => by_type!(ty, rows, 4(m, k / 256, r0, r1, x, y)) }
    }
}
pub unsafe fn many(ty: u32, m: Matrix, k: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    if x.len() <= 6 && iq512::knows(ty) && iq512::can() { return iq512::few(ty, m, k, r0, r1, x, y); } // with more, reading the weights once pays
    if wide() { by_type!(ty, gemm512(m, k / 256, r0, r1, x, y)) } else { by_type!(ty, gemm(m, k / 256, r0, r1, x, y)) }
}

/// A random matrix as a file has it, and its weights: for tests.
pub fn made_up(ty: u32, next: &mut impl FnMut() -> u32) -> (Vec<u8>, Vec<f64>) {
    if ty == MXFP4 { let (b, v) = super::any::random(ty, N, &mut || next() as u64); return (b, v.into_iter().map(|v| v as f64).collect()); }
    let file: Vec<u8> = (0..N / 256).flat_map(|_| mixed::made_up(ty, next)).collect();
    let w = file.chunks_exact(mixed::bytes(ty)).flat_map(|b| mixed::weights(ty, b)).collect();
    (file, w)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::deepseek::raw::tests::dice;
    /// An expert of random weights in i-quants, and its two matrices, row after row.
    pub fn made_up_expert(k: usize, next: &mut impl FnMut() -> u32) -> (Vec<u8>, [Vec<f64>; 2]) {
        let (mut e, mut w) = (vec![0u8; used(k) + 4096], [vec![], vec![]]);
        for (i, (ty, at)) in [(types(k)[0], 0), (types(k)[1], second_at(k))].into_iter().enumerate() {
            let file;
            (file, w[i]) = made_up(ty, next);
            // third by third: the same bytes
            let mut thirds = vec![0u8; used(k) + 4096];
            unsafe { pack(i, ty, &file, e.as_mut_ptr().add(at), 0..3); for j in 0..3 { pack(i, ty, &file[file.len() / 3 * j..][..file.len() / 3], thirds.as_mut_ptr().add(at), j..j + 1); } }
            let end = if i == 0 { second_at(k) } else { used(k) };
            assert!(e[at..end] == thirds[at..end], "type {ty} in thirds");
        }
        (e, w)
    }
    #[test] fn i_quants_against_the_formula() {
        let mut next = dice(4);
        for (up, down) in [(IQ3_S, IQ3_XXS), (IQ3_XXS, IQ2_S), (IQ2_XXS, IQ3_S), (IQ2_S, IQ2_XS), (IQ2_XS, IQ1_M), (IQ1_M, IQ2_XXS), (IQ1_S, IQ3_S),
            (IQ1_S, Q2_K), (Q2_K, IQ2_XXS), (Q3_K, Q3_K), (Q3_K, Q4_K), (Q4_K, Q5_K), (Q5_K, Q6_K), (Q6_K, IQ4_XS), (IQ4_XS, Q8_0), (Q8_0, MXFP4), (MXFP4, IQ3_S), (IQ3_XXS, MXFP4), (MXFP4, Q2_K)] {
            let k = kind([up, down]).unwrap();
            let (b, [w1, w2]) = made_up_expert(k, &mut next);
            let e = b.as_ptr();
            assert!(is(k) && k < 4096);
            let xs: Vec<Vec<f32>> = (0..9).map(|_| (0..L).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * 20.0).collect()).collect();
            let from: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
            let mut out = vec![vec![0f32; L]; 9];
            unsafe { expert(e, k, &from, &out.iter_mut().map(|o| o.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for t in [0, 8] {
                let mid: Vec<f64> = (0..I).map(|r| { let v: f64 = w1[r * L..(r + 1) * L].iter().zip(&xs[t]).map(|(w, x)| w * *x as f64).sum(); if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 } }).collect();
                let want: Vec<f64> = (0..L).map(|r| w2[r * I..(r + 1) * I].iter().zip(&mid).map(|(w, m)| w * m).sum()).collect();
                let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
                for r in 0..L { assert!(top > 1e-3 && (want[r] - out[t][r] as f64).abs() < top * 4e-6, "{k:?}, {r}: {} instead of {}", out[t][r], want[r]); }
            }
            // in pieces, as while writing: alone or with others the bits are the same
            let run = |ts: std::ops::Range<usize>| unsafe {
                let (mut m, mut o) = (vec![vec![0f32; I]; ts.len()], vec![vec![0f32; L]; ts.len()]);
                let (mp, op): (Vec<_>, Vec<_>) = (m.iter_mut().map(|m| m.as_mut_ptr()).collect(), o.iter_mut().map(|o| o.as_mut_ptr()).collect());
                for q in 0..16 { first(e, k, &from[ts.clone()], q * I / 16, (q + 1) * I / 16, &mp); }
                let mp: Vec<_> = mp.iter().map(|&m| m as *const f32).collect();
                for q in 0..pieces(k) { second(e, k, &mp, q, &op); }
                o
            };
            let (all, one) = (run(0..8), run(2..3));
            assert!(all[2].iter().zip(&one[0]).all(|(a, b)| a.to_bits() == b.to_bits()), "{k:?}: a token alone comes out differently");
            let top = out[2].iter().fold(0f32, |a, b| a.max(b.abs()));
            assert!(one[0].iter().zip(&out[2]).all(|(a, b)| (a - b).abs() < top * 4e-6));
        }
    }

    /// The AVX-512 second layer must not fault when the expert does not
    /// start on a 16/64-byte boundary: the weights lie in a byte buffer
    /// whose address carries no alignment guarantee, and the aligned
    /// loads in `avx512::layer2` fault on a misaligned base.
    #[test] fn expert_at_an_unaligned_address() {
        if !wide() { return; }
        let mut next = dice(6);
        let k = kind([IQ3_S, MXFP4]).unwrap();
        let mut e = vec![0u8; used(k) + 4096 + 1];
        let base = unsafe { e.as_mut_ptr().add(1) };
        let mut w = [vec![], vec![]];
        for (i, (ty, at)) in [(types(k)[0], 0), (types(k)[1], second_at(k))].into_iter().enumerate() {
            let (file, weights) = made_up(ty, &mut next);
            unsafe { pack(i, ty, &file, base.add(at), 0..3) };
            w[i] = weights;
        }
        let e = base as *const u8;
        assert_ne!(e as usize % 16, 0, "test needs a misaligned base");
        let xs: Vec<Vec<f32>> = (0..2).map(|_| (0..L).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * 20.0).collect()).collect();
        let from: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
        let mut out = vec![vec![0f32; L]; 2];
        unsafe { expert(e, k, &from, &out.iter_mut().map(|o| o.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
        for t in 0..2 {
            let mid: Vec<f64> = (0..I).map(|r| { let v: f64 = w[0][r * L..(r + 1) * L].iter().zip(&xs[t]).map(|(w, x)| w * *x as f64).sum(); if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 } }).collect();
            let want: Vec<f64> = (0..L).map(|r| w[1][r * I..(r + 1) * I].iter().zip(&mid).map(|(w, m)| w * m).sum()).collect();
            let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
            for r in 0..L { assert!(top > 1e-3 && (want[r] - out[t][r] as f64).abs() < top * 4e-6, "t {t}, r {r}: {} instead of {}", out[t][r], want[r]); }
        }
    }
    /// AVX-512 against AVX2 and the exact sums, for every number of tokens at once, wide and narrow rows, and inputs of all sizes. The number of tokens
    /// and the rows calculated at once do not change a bit.
    #[test] fn avx512_and_avx2_against_the_exact_sums() {
        if !iq512::can() { return; }
        let mut next = dice(9);
        for ty in FORMS.into_iter().filter(|t| iq512::knows(*t)) { let mut worst = [0f64; 2]; for kb in [3usize, 16] {
            let n = 24;
            let file: Vec<u8> = (0..n * kb).flat_map(|_| mixed::made_up(ty, &mut next)).collect();
            let w: Vec<f64> = file.chunks_exact(mixed::bytes(ty)).flat_map(|b| mixed::weights(ty, b)).collect();
            let mut b = vec![0u8; mixed::size(ty, n * kb * 256) + 4096];
            let to = mixed::places(ty, n * kb * 256);
            for (i, f) in file.chunks_exact(mixed::bytes(ty)).enumerate() { unsafe { mixed::store(ty, &mixed::read(ty, f), std::array::from_fn(|j| b.as_mut_ptr().add(to[j])), i, |c| i * 8 + c) }; }
            let m = unsafe { Matrix::new(ty, b.as_ptr(), n * kb * 256) };
            let xs: Vec<Vec<f32>> = (0..7).map(|t| (0..kb * 256).map(|_| { let v = next(); if t % 2 == 1 && v % 100 < 85 { 0.0 } else { ((v / 100 % 20001) as f32 / 1000.0 - 10.0) * [1.0, 1e-3, 1e4][(v / 7 % 3) as usize * (t % 3) / 2] } }).collect()).collect();
            let run = |wide: bool, ts: std::ops::Range<usize>, r0: usize, r1: usize| {
                let mut y = vec![vec![0f32; r1 - r0]; ts.len()];
                let (x, to): (Vec<_>, Vec<_>) = xs[ts].iter().zip(&mut y).map(|(x, y)| (x.as_ptr(), y.as_mut_ptr())).unzip();
                unsafe { if wide { iq512::few(ty, m, kb * 256, r0, r1, &x, &to) } else {
                    for (x, y) in x.chunks(4).zip(to.chunks(4)) { match x.len() { 1 => by_type!(ty, rows, 1(m, kb, r0, r1, x, y)), 2 => by_type!(ty, rows, 2(m, kb, r0, r1, x, y)), 3 => by_type!(ty, rows, 3(m, kb, r0, r1, x, y)), _ => by_type!(ty, rows, 4(m, kb, r0, r1, x, y)) } }
                } }
                y
            };
            let (all, old) = (run(true, 0..7, 0, n), run(false, 0..7, 0, n));
            for t in 0..7 {
                let term = |r: usize| (0..kb * 256).map(move |c| (r, c));
                let want: Vec<f64> = (0..n).map(|r| term(r).map(|(r, c)| w[r * kb * 256 + c] * xs[t][c] as f64).sum()).collect();
                let size: Vec<f64> = (0..n).map(|r| term(r).map(|(r, c)| (w[r * kb * 256 + c] * xs[t][c] as f64).powi(2)).sum::<f64>().sqrt()).collect();
                for r in 0..n { for (i, got) in [&all, &old].into_iter().enumerate() {
                    let off = (got[t][r] as f64 - want[r]).abs() / size[r];
                    worst[i] = worst[i].max(off);
                    assert!(size[r] > 0.0 && off < 4e-6, "type {ty}, {kb} blocks per row, token {t}, row {r}: {} instead of {}", got[t][r], want[r]);
                } }
                for (r0, r1) in [(0, n), (5, 6), (7, 20)] { for n in 1..=4.min(7 - t) {
                    let some = run(true, t..t + n, r0, r1);
                    assert!((0..n).all(|i| some[i].iter().zip(&all[t + i][r0..r1]).all(|(a, b)| a.to_bits() == b.to_bits())), "type {ty}, {kb} blocks per row, tokens {t}..{}, rows {r0}..{r1}: other bits", t + n);
                } }
            }
        } println!("type {ty}: at most {:.1e} off with AVX-512, {:.1e} with AVX2", worst[0], worst[1]); }
    }
    /// Second matrices with as many zeros at the input as the model has, or none, or nothing else: the sums, and that a token's bits are its own.
    #[test] fn second_matrices() {
        let mut next = dice(6);
        for ty in [IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M] {
            let k = kind([MXFP4, ty]).unwrap();
            let (b, [_, w]) = made_up_expert(k, &mut next);
            // of 100 numbers so many are not zero
            let xs: Vec<Vec<f32>> = [15, 15, 100, 0, 3, 15, 50, 15].iter().map(|&n| (0..I).map(|_| { let v = next(); if v % 100 < n { (v / 100 % 1000) as f32 / 37.0 } else { 0.0 } }).collect()).collect();
            let run = |ts: std::ops::Range<usize>| {
                let mut o = vec![vec![7f32; L]; ts.len()];
                let (x, y): (Vec<_>, Vec<_>) = (xs[ts].iter().map(|x| x.as_ptr()).collect(), o.iter_mut().map(|o| o.as_mut_ptr()).collect());
                for q in 0..pieces(k) { unsafe { second(b.as_ptr(), k, &x, q, &y) }; }
                o
            };
            let all = run(0..8);
            for t in 0..8 {
                assert!(run(t..t + 1)[0].iter().zip(&all[t]).all(|(a, b)| a.to_bits() == b.to_bits()), "type {ty}: token {t} alone comes out differently");
                let want: Vec<f64> = (0..L).map(|r| w[r * I..(r + 1) * I].iter().zip(&xs[t]).map(|(w, x)| w * *x as f64).sum()).collect();
                let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
                for r in 0..L { assert!((want[r] - all[t][r] as f64).abs() <= top * 2e-6, "type {ty}, token {t}, row {r}: {} instead of {}", all[t][r], want[r]); }
            }
        }
    }
    /// The whole pool with experts from RAM, 15% of the inputs of the second matrix not zero; every way in turns. `at once`: experts that a
    /// layer misses, `rows`: how many of the second matrix make a job. `cargo test --release ram_speed -- --ignored --nocapture`.
    #[test] #[ignore] fn ram_speed() {
        use std::sync::atomic::{AtomicU32, Ordering::*};
        let pool = crate::cpu::Pool::new(crate::cpu::cores().len().clamp(1, 16));
        pool.hot(true);
        let mut next = dice(8);
        let x: Vec<f32> = (0..L).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mid: Vec<f32> = (0..I).map(|_| { let v = next(); if v % 100 < 15 { (v / 100 % 1000) as f32 / 37.0 } else { 0.0 } }).collect();
        for ty in [[MXFP4, MXFP4], [IQ3_S, IQ3_XXS], [IQ3_S, IQ3_S], [IQ3_S, IQ2_S]] {
            let k = kind(ty).unwrap();
            let (one, _) = made_up_expert(k, &mut next);
            let (slot, own) = (used(k).next_multiple_of(4096), ty == [MXFP4; 2]);
            let all = (1usize << 30) / slot;
            let l = std::alloc::Layout::from_size_align(all * slot, 4096).unwrap();
            let mem = unsafe { std::alloc::alloc(l) } as usize;
            pool.run(all, &|j| unsafe { std::ptr::copy_nonoverlapping(one.as_ptr(), (mem + j * slot) as *mut u8, used(k)) });
            let mut at = 0;
            let mut run = |what: usize, n: usize, rows: usize| { // what: 1 first matrix, 2 second
                const E: usize = 4;
                let (mut m, mut o) = (vec![0f32; E * I], vec![0f32; E * L]);
                let (mp, op) = (m.as_mut_ptr() as usize, o.as_mut_ptr() as usize);
                let did: [AtomicU32; E] = std::array::from_fn(|_| AtomicU32::new(0));
                let e: [usize; E] = std::array::from_fn(|i| mem + (at + i * 7) * 97 % all * slot);
                at += E * 7 + 1;
                let (parts, pieces) = (if what & 1 != 0 { 16 } else { 0 }, if what & 2 != 0 { L / rows } else { 0 });
                let t = std::time::Instant::now();
                pool.run(n * (parts + pieces), &|j| unsafe {
                    if j < n * parts {
                        let (i, q) = (j / parts, j % parts);
                        let to = (mp as *mut f32).add(i * I);
                        if own { experts::layer1(e[i] as _, x.as_ptr(), q * I / parts, (q + 1) * I / parts, to) } else { first(e[i] as _, k, &[x.as_ptr()], q * I / parts, (q + 1) * I / parts, &[to]) }
                        did[i].fetch_add(1, Release);
                    } else {
                        let (i, q) = ((j - n * parts) / pieces, (j - n * parts) % pieces);
                        while did[i].load(Acquire) < parts as u32 { std::hint::spin_loop(); }
                        let (x, to) = ([mid.as_ptr()], (op as *mut f32).add(i * L));
                        if own { return experts::layer2(e[i] as _, x[0], q, to); }
                        if layout(k) == Layout::Col4 { return second(e[i] as _, k, &x, q, &[to]); }
                        let (ty, m) = part(e[i] as _, k, 1);
                        few(ty, Matrix::new(ty, m, N), I, q * rows, (q + 1) * rows, &x, &[to.add(q * rows)]);
                    }
                });
                t.elapsed().as_secs_f64() * 1e6 / n as f64
            };
            for n in 1..4 { for rows in [128, 64, 32] {
                if (own || layout(k) == Layout::Col4) && rows != experts::ROWS { continue; }
                let ways = [1, 2, 3];
                let mut us = ways.map(|_| vec![]);
                for _ in 0..300 { for (w, us) in ways.iter().zip(&mut us) { us.push(run(*w, n, rows)); } }
                let m = us.map(|mut v| { v.sort_by(f64::total_cmp); v[v.len() / 2] });
                println!("types {ty:?}, {n} at once, {rows:3} rows: us per expert: first {:.0}, second {:.0}, both {:.0}", m[0], m[1], m[2]);
            } }
            unsafe { std::alloc::dealloc(mem as *mut u8, l) };
        }
        pool.hot(false);
    }
    /// What one core can do with weights from its own cache: `cargo test --release nemochonk::iq::tests::speed -- --ignored --nocapture`.
    #[test] #[ignore] fn speed() {
        crate::cpu::pin(2);
        let mut next = dice(5);
        for ty in [IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M].into_iter().chain(PLAIN) { for kb in [3usize, 16] {
            let n = 768 / kb;
            let file: Vec<u8> = (0..n * kb).flat_map(|_| mixed::made_up(ty, &mut next)).collect();
            let mut m = vec![0u8; mixed::size(ty, n * kb * 256) + 4096];
            let at = mixed::places(ty, n * kb * 256);
            for (i, b) in file.chunks_exact(mixed::bytes(ty)).enumerate() { unsafe { mixed::store(ty, &mixed::read(ty, b), std::array::from_fn(|j| m.as_mut_ptr().add(at[j])), i, |c| i * 8 + c) }; }
            let m = unsafe { Matrix::new(ty, m.as_ptr(), n * kb * 256) };
            let xs: Vec<Vec<f32>> = (0..32).map(|_| (0..kb * 256).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
            let mut y = vec![vec![0f32; n]; 32];
            let mut time = |t: usize| {
                let (x, y): (Vec<_>, Vec<_>) = (0..t).map(|i| (xs[i].as_ptr(), y[i].as_mut_ptr())).unzip();
                (0..300).map(|_| { let s = std::time::Instant::now(); unsafe { if t > 4 { many(ty, m, kb * 256, 0, n, &x, &y) } else { few(ty, m, kb * 256, 0, n, &x, &y) } }; s.elapsed().as_secs_f64() }).fold(1.0, f64::min) * 1e9 / (n * kb) as f64
            };
            println!("type {ty}, {kb:2} blocks per row: ns per 256 weights: 1 token {:.1}, 2 {:.1}, 4 {:.1}, 32 {:.1}", time(1), time(2), time(4), time(32));
        } }
    }
}
