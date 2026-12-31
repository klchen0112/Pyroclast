// Second matrices in IQ3_XXS and IQ3_S, stored in columns of four; the kernels for the card are in kernels/col4.h. An index stands for four
// weights of a row. About half of all fours of columns meet nothing but zeros while writing, and stored like this they are neither read nor
// calculated. Nothing is rounded.
//
// A piece is 128 rows. Of all its rows for one four of columns: the indices, a byte each; the signs, 4 bits each; with IQ3_S the ninth bits of
// the indices. For every 32 columns the scales, 4 bits each, for every 256 their scale in f16. All pieces' indices come first, then all signs ..
use super::*;

const ROWS: usize = experts::ROWS;
const FOURS: usize = I / 4;
const B32: usize = I / 32;
const B256: usize = I / 256;
pub const fn is(ty: u32) -> bool { ty == IQ3_XXS || ty == IQ3_S }
/// Bytes that a piece takes of each of the five.
const fn sizes(ty: u32) -> [usize; 5] { [FOURS * ROWS, FOURS * 64, if ty == IQ3_S { FOURS * 16 } else { 0 }, B32 * 64, B256 * ROWS * 2] }
pub fn size(ty: u32) -> usize { PIECES * sizes(ty).iter().sum::<usize>() }
/// Where those of piece `q` begin.
fn places(ty: u32, q: usize) -> [usize; 5] {
    let mut at = 0;
    sizes(ty).map(|n| { let p = at + q * n; at += PIECES * n; p })
}

#[inline]
fn all_signs_scalar(mut s: u32) -> u32 {
    s &= 0xEEEEFFFF;
    let mut x = s ^ (s >> 16);
    x ^= x >> 2;
    x ^= x >> 1;
    s | ((x & 0x1111) << 16)
}

/// The thirds `t` of a second matrix, which `file` begins with, to their place in `to`: the whole matrix.
pub unsafe fn pack(ty: u32, file: &[u8], to: *mut u8, t: std::ops::Range<usize>) {
    let rows = (t.end - t.start) * (L / 3);
    let mut tmp = vec![0u8; mixed::size(ty, rows * I)];
    mixed::words(ty, file, 0, rows, I, tmp.as_mut_ptr());
    let m = Matrix::new(ty, tmp.as_ptr(), rows * I);
    let is_s = ty == IQ3_S;
    for q in (t.start * PIECES / 3)..(t.end * PIECES / 3) {
        let base_row = (q - t.start * PIECES / 3) * ROWS;
        let [a, b, n, c, s] = places(ty, q).map(|p| to.add(p));
        let s = s as *mut u16;
        std::ptr::write_bytes(b, 0, FOURS * 64);
        std::ptr::write_bytes(c, 0, B32 * 64);
        if is_s { std::ptr::write_bytes(n, 0, FOURS * 16); }
        for r in 0..ROWS {
            let rl = base_row + r;
            for sb in 0..B256 {
                let d_f16 = (m.s.add((rl * B256 + sb) * 2) as *const u16).read_unaligned();
                *s.add(sb * ROWS + r) = d_f16;
                for bi in 0..8 {
                    let b32 = sb * 8 + bi;
                    let raw_b = (m.b.add((rl * B32 + b32) * 4) as *const u32).read_unaligned();
                    let sg = if is_s { raw_b } else { all_signs_scalar(raw_b) };
                    let sc = if is_s {
                        *m.c.add((rl * B256 + sb) * 16 + bi * 2 + 1) & 15
                    } else {
                        (((raw_b >> 16) & 0x1111).wrapping_mul(0x1248) >> 12) as u8 & 15
                    };
                    let cp = c.add(b32 * 64 + (r >> 1));
                    *cp |= sc << ((r & 1) * 4);
                    let ninth_byte = if is_s { *m.c.add((rl * B256 + sb) * 16 + bi * 2) } else { 0 };
                    for gi in 0..8 {
                        let g = b32 * 8 + gi;
                        *a.add(g * ROWS + r) = *m.a.add(rl * FOURS + g);
                        let k0 = (sg >> (15 - 2 * gi)) & 1;
                        let k1 = (sg >> (31 - 2 * gi)) & 1;
                        let k2 = (sg >> (15 - (2 * gi + 1))) & 1;
                        let k3 = (sg >> (31 - (2 * gi + 1))) & 1;
                        let nib = (k0 | (k1 << 1) | (k2 << 2) | (k3 << 3)) as u8;
                        let bp = b.add(g * 64 + (r >> 1));
                        *bp |= nib << ((r & 1) * 4);
                        if is_s {
                            let nb = (ninth_byte >> gi) & 1;
                            let np = n.add(g * 16 + (r >> 3));
                            *np |= nb << (r & 7);
                        }
                    }
                }
            }
        }
    }
}

/// Piece `q` for each vector.
pub unsafe fn piece(ty: u32, w: *const u8, x: &[*const f32], q: usize, y: &[*mut f32]) {
    for (x, y) in x.iter().zip(y) { if ty == IQ3_S { one::<IQ3_S>(w, *x, q, *y) } else { one::<IQ3_XXS>(w, *x, q, *y) } }
}
/// All pieces.
pub unsafe fn whole(ty: u32, w: *const u8, x: &[*const f32], y: &[*mut f32]) {
    if !wide() || x.len() <= 4 { for q in 0..PIECES { piece(ty, w, x, q, y); } }
    else if ty == IQ3_S { many512::<IQ3_S>(w, x, y) } else { many512::<IQ3_XXS>(w, x, y) }
}
/// Piece `q` of a matrix times one vector, without the fours that meet nothing but zeros.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn one<const TY: u32>(w: *const u8, x: *const f32, q: usize, out: *mut f32) {
    let is_s = TY == IQ3_S;
    let t = tables();
    let mut nz_g = [0u16; FOURS];
    let mut n = 0usize;
    let zero = _mm_setzero_ps();
    for g in 0..FOURS {
        let v = _mm_loadu_ps(x.add(g * 4));
        let m = _mm_movemask_ps(_mm_cmp_ps::<_CMP_NEQ_OQ>(v, zero));
        if m != 0 { nz_g[n] = ((g as u16) << 4) | (m as u16); n += 1; }
    }
    let [a_base, b_base, n_base, c_base, s_base] = places(TY, q).map(|p| w.add(p));
    let s_base = s_base as *const u16;
    let mut acc = [_mm256_setzero_ps(); 16];
    let sh = _mm256_setr_epi32(31, 27, 23, 19, 15, 11, 7, 3);
    let ms = _mm256_set1_epi32(i32::MIN);
    let mul = _mm256_set1_ps(if is_s { 1.0 } else { 0.25 });
    let mut i = 0usize;
    while i < n {
        let sb = ((nz_g[i] >> 4) as usize) >> 6;
        let mut sb_acc = [_mm256_setzero_ps(); 16];
        while i < n && (((nz_g[i] >> 4) as usize) >> 6) == sb {
            let b32 = ((nz_g[i] >> 4) as usize) >> 3;
            let mut b_acc = [_mm256_setzero_ps(); 16];
            while i < n && (((nz_g[i] >> 4) as usize) >> 3) == b32 {
                let entry = nz_g[i];
                let g = (entry >> 4) as usize;
                let mask = entry & 15;
                i += 1;
                if i + 4 < n {
                    let gn = (nz_g[i + 4] >> 4) as usize;
                    _mm_prefetch::<_MM_HINT_T0>(a_base.add(gn * ROWS) as _);
                    _mm_prefetch::<_MM_HINT_T0>(a_base.add(gn * ROWS + 64) as _);
                    _mm_prefetch::<_MM_HINT_T0>(b_base.add(gn * 64) as _);
                    if is_s { _mm_prefetch::<_MM_HINT_T0>(n_base.add(gn * 16) as _); }
                }
                let ap = a_base.add(g * ROWS);
                let bp = b_base.add(g * 64);
                let np = n_base.add(g * 16);
                let mut mleft = mask;
                while mleft != 0 {
                    let kk = mleft.trailing_zeros() as usize;
                    mleft &= mleft - 1;
                    let lut = if is_s { t.four_col_s[kk].as_ptr() } else { t.four_col_x[kk].as_ptr() };
                    let xvec = _mm256_set1_ps(*x.add(g * 4 + kk));
                    for r8 in 0..16 {
                        let r0 = r8 * 8;
                        let nb = if is_s { *np.add(r8) as usize } else { 0 };
                        let wv = _mm256_setr_ps(
                            *lut.add(*ap.add(r0) as usize | ((nb & 1) << 8)),
                            *lut.add(*ap.add(r0 + 1) as usize | (((nb >> 1) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 2) as usize | (((nb >> 2) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 3) as usize | (((nb >> 3) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 4) as usize | (((nb >> 4) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 5) as usize | (((nb >> 5) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 6) as usize | (((nb >> 6) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 7) as usize | (((nb >> 7) & 1) << 8)),
                        );
                        let s4 = (bp.add(r8 * 4) as *const u32).read_unaligned() >> kk;
                        let sm = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(s4 as i32), sh), ms);
                        let xs = _mm256_xor_ps(xvec, _mm256_castsi256_ps(sm));
                        b_acc[r8] = _mm256_fmadd_ps(wv, xs, b_acc[r8]);
                    }
                }
            }
            let cp = c_base.add(b32 * 64);
            for r8 in 0..16 {
                let b4 = (cp.add(r8 * 4) as *const u32).read_unaligned();
                let wv = _mm256_setr_epi32((b4 & 15) as i32, ((b4 >> 4) & 15) as i32, ((b4 >> 8) & 15) as i32, ((b4 >> 12) & 15) as i32,
                    ((b4 >> 16) & 15) as i32, ((b4 >> 20) & 15) as i32, ((b4 >> 24) & 15) as i32, ((b4 >> 28) & 15) as i32);
                let sc = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32::<1>(wv), _mm256_set1_epi32(1)));
                sb_acc[r8] = _mm256_fmadd_ps(b_acc[r8], sc, sb_acc[r8]);
            }
        }
        let sp = s_base.add(sb * ROWS);
        for r8 in 0..16 {
            let d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sp.add(r8 * 8) as _)), mul);
            acc[r8] = _mm256_fmadd_ps(sb_acc[r8], d, acc[r8]);
        }
    }
    for r8 in 0..16 { _mm256_storeu_ps(out.add(q * ROWS + r8 * 8), acc[r8]); }
}
/// The whole matrix times many vectors, for prompts.
/// Transposes x once into [I][npad] and unpacks each 32-column x 16-row col4 tile
/// once per block using 4-wide codebook loads + SSE 4x4 transpose, then runs
/// branchless AVX-512 FMAs in 16-token batches.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
unsafe fn many512<const TY: u32>(w_base: *const u8, x: &[*const f32], y: &[*mut f32]) {
    let is_s = TY == IQ3_S;
    let (t, n) = (tables(), x.len());
    let npad = n.div_ceil(16) * 16;
    let mul = _mm512_set1_ps(if is_s { 1.0 } else { 0.25 });
    let one_i = _mm512_set1_epi32(1);
    let sc_sh = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
    let mask_f = _mm512_set1_epi32(15);
    let zero = _mm512_setzero_ps();
    let slut: [__m128i; 16] = std::array::from_fn(|sg| _mm_setr_epi32(
        ((sg & 1) as i32) << 31, (((sg >> 1) & 1) as i32) << 31,
        (((sg >> 2) & 1) as i32) << 31, (((sg >> 3) & 1) as i32) << 31,
    ));
    let four_base = if is_s { t.four.as_ptr() } else { t.four.as_ptr().add(X3_AT) };

    thread_local! {
        static XT: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        static SBA: std::cell::RefCell<Vec<__m512>> = const { std::cell::RefCell::new(Vec::new()) };
        static OUT: std::cell::RefCell<Vec<__m512>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    XT.with(|xtc| SBA.with(|sbac| OUT.with(|outc| {
        let mut xt = xtc.borrow_mut();
        xt.clear();
        xt.resize(I * npad, 0.0);
        for (i, &xp) in x.iter().enumerate() {
            for k in 0..I { *xt.get_unchecked_mut(k * npad + i) = *xp.add(k); }
        }
        let mut sba = sbac.borrow_mut();
        sba.resize(npad * 8, zero);
        let mut out = outc.borrow_mut();
        out.resize(npad * 8, zero);

        for q in 0..PIECES {
            let [a_p, b_p, n_p, c_p, s_p] = places(TY, q).map(|p| w_base.add(p));
            let s_p = s_p as *const u16;
            out[..npad * 8].fill(zero);
            for sb in 0..B256 {
                sba[..npad * 8].fill(zero);
                for bi in 0..8 {
                    let b32 = sb * 8 + bi;
                    let cp = c_p.add(b32 * 64);
                    for r16 in 0..8 {
                        let ro = r16 * 16;
                        let mut w4 = [zero; 32];
                        for gi in 0..8 {
                            let g = b32 * 8 + gi;
                            let ap = a_p.add(g * ROWS + ro);
                            let bp = b_p.add(g * 64 + r16 * 8);
                            let nb = if is_s { (n_p.add(g * 16 + r16 * 2) as *const u16).read_unaligned() as usize } else { 0 };
                            let mut ccols = [[_mm_setzero_ps(); 4]; 4];
                            for j in 0..4 {
                                let sb2 = (bp.add(j * 2) as *const u16).read_unaligned() as usize;
                                let nj = if is_s { (nb >> (j * 4)) & 15 } else { 0 };
                                let i0 = *ap.add(j * 4) as usize | ((nj & 1) << 8);
                                let i1 = *ap.add(j * 4 + 1) as usize | (((nj >> 1) & 1) << 8);
                                let i2 = *ap.add(j * 4 + 2) as usize | (((nj >> 2) & 1) << 8);
                                let i3 = *ap.add(j * 4 + 3) as usize | (((nj >> 3) & 1) << 8);
                                let mut r0 = _mm_xor_ps(_mm_load_ps((*four_base.add(i0)).as_ptr()), _mm_castsi128_ps(slut[sb2 & 15]));
                                let mut r1 = _mm_xor_ps(_mm_load_ps((*four_base.add(i1)).as_ptr()), _mm_castsi128_ps(slut[(sb2 >> 4) & 15]));
                                let mut r2 = _mm_xor_ps(_mm_load_ps((*four_base.add(i2)).as_ptr()), _mm_castsi128_ps(slut[(sb2 >> 8) & 15]));
                                let mut r3 = _mm_xor_ps(_mm_load_ps((*four_base.add(i3)).as_ptr()), _mm_castsi128_ps(slut[(sb2 >> 12) & 15]));
                                let t0 = _mm_unpacklo_ps(r0, r1); let t2 = _mm_unpacklo_ps(r2, r3);
                                let t1 = _mm_unpackhi_ps(r0, r1); let t3 = _mm_unpackhi_ps(r2, r3);
                                r0 = _mm_movelh_ps(t0, t2); r1 = _mm_movehl_ps(t2, t0);
                                r2 = _mm_movelh_ps(t1, t3); r3 = _mm_movehl_ps(t3, t1);
                                ccols[0][j] = r0; ccols[1][j] = r1; ccols[2][j] = r2; ccols[3][j] = r3;
                            }
                            for kk in 0..4 {
                                let lo = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(ccols[kk][0]), ccols[kk][1]);
                                let hi = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(ccols[kk][2]), ccols[kk][3]);
                                w4[gi * 4 + kk] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo), hi);
                            }
                        }
                        let cpr = cp.add(r16 * 8);
                        let c_lo = (cpr as *const u32).read_unaligned();
                        let c_hi = (cpr.add(4) as *const u32).read_unaligned();
                        let cv = _mm512_inserti32x8::<1>(
                            _mm512_castsi256_si512(_mm256_set1_epi32(c_lo as i32)),
                            _mm256_set1_epi32(c_hi as i32),
                        );
                        let sc = _mm512_cvtepi32_ps(_mm512_or_si512(_mm512_slli_epi32::<1>(_mm512_and_si512(_mm512_srlv_epi32(cv, sc_sh), mask_f)), one_i));
                        for tb in (0..npad).step_by(16) {
                            let mut ba = [zero; 16];
                            for k in 0..32 {
                                let wk = w4[k];
                                let xp = xt.as_ptr().add((b32 * 32 + k) * npad + tb);
                                for tt in 0..16 {
                                    ba[tt] = _mm512_fmadd_ps(wk, _mm512_set1_ps(*xp.add(tt)), ba[tt]);
                                }
                            }
                            for tt in 0..16 {
                                let slot = sba.get_unchecked_mut((tb + tt) * 8 + r16);
                                *slot = _mm512_fmadd_ps(ba[tt], sc, *slot);
                            }
                        }
                    }
                }
                let s0 = s_p.add(sb * ROWS);
                for r16 in 0..8 {
                    let d = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256(s0.add(r16 * 16) as _)), mul);
                    for ti in 0..n {
                        let slot = out.get_unchecked_mut(ti * 8 + r16);
                        *slot = _mm512_fmadd_ps(*sba.get_unchecked(ti * 8 + r16), d, *slot);
                    }
                }
            }
            for ti in 0..n {
                for r16 in 0..8 {
                    _mm512_storeu_ps(y.get_unchecked(ti).add(q * ROWS + r16 * 16), *out.get_unchecked(ti * 8 + r16));
                }
            }
        }
    })));
}
