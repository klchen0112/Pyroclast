// Second matrices in IQ3_XXS and IQ3_S, stored in columns of four: src/nemochonk/iq/col4.rs packs them and has the same for the processor.
// An index stands for four weights of a row. About half of all fours of columns meet nothing but zeros while writing, and stored like this they
// are neither read nor calculated. Nothing is rounded.
#pragma once
#define COL4_X (MIXED + 100)                               // `gemm` with them
#define COL4_S (MIXED + 101)

// A piece is 128 rows. Of all its rows for one four of columns: the indices, a byte each; the signs, 4 bits each; with IQ3_S the ninth bits of
// the indices. For every 32 columns the scales, 4 bits each, for every 256 their scale in f16. All pieces' indices come first, then all signs ..
template <bool IS_S> struct Col4 {
    static constexpr int ROWS = 128, PIECES = L / ROWS, FOURS = I / 4, B32 = I / 32, B256 = I / 256;
    static constexpr u32 SIGNS = (u32)PIECES * FOURS * ROWS, NINTHS = SIGNS + (u32)PIECES * FOURS * 64, SCALES = NINTHS + (IS_S ? (u32)PIECES * FOURS * 16 : 0),
        SUPERS = SCALES + (u32)PIECES * B32 * 64;
    static constexpr f32 MUL = IS_S ? 1.0f : 0.25f;
    static constexpr int BOOK = IS_S ? 512 : 256;          // entries of the codebook
    const u8 *idx, *sign, *ninth, *scale; const u16* super;
    __attribute__((device, always_inline)) Col4(const u8* w, int q) : idx(w + (u32)q * FOURS * ROWS), sign(w + SIGNS + (u32)q * FOURS * 64), ninth(w + NINTHS + (u32)q * FOURS * 16),
        scale(w + SCALES + (u32)q * B32 * 64), super((const u16*)(w + SUPERS + (u32)q * B256 * 256)) {}
};
// Copies the codebook to the group's memory. The whole group calls it: it ends with a barrier.
template <bool IS_S, int THREADS> DEV void col4_book(u32x2 (&book)[512]) {
    const u32x2* all = (const u32x2*)((const u8*)MIX3 + (IS_S ? 0 : GRID3_X * 8));
    for (int i = tid(); i < Col4<IS_S>::BOOK; i += THREADS) book[i] = all[i];
    barrier();
}
// Four weights without their scale: an entry of the codebook with its signs.
struct Four { f16x2 a, b; };
DEV Four col4_four(u32x2 e, u32 s) { return {__builtin_bit_cast(f16x2, e.x | (s & 1u) << 15 | (s & 2u) << 30), __builtin_bit_cast(f16x2, e.y | (s & 4u) << 13 | (s & 8u) << 28)}; }

// For `gemm`: rows row0 .. + NN, columns k0 .. + 64 as f16.
template <bool IS_S, int NT, int NN, class M> DEV void col4_tile(M& m, const u8* w, const u32x2* book, int row0, int rows, int k0, int l) {
#pragma unroll
    for (int r = l; r < NN; r += NT) {
        if (row0 + r >= rows) {
#pragma unroll
            for (int i = 0; i < 8; ++i) m.w[i][r] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
            continue;
        }
        const Col4<IS_S> p(w, (row0 >> 7) + (r >> 7));
        const int rr = r & 127, half = (rr & 1) * 4;
        const f32 super = Col4<IS_S>::MUL * (f32)__builtin_bit_cast(f16, p.super[(k0 >> 8) * 128 + rr]);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int b32 = (k0 >> 5) + b;
            const f32 sc = super * (f32)(2u * ((u32)p.scale[(u32)b32 * 64 + (rr >> 1)] >> half & 15u) + 1u);
            u32 idx[8], sign[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 g = b32 * 8 + i;
                idx[i] = p.idx[g * 128 + rr];
                if constexpr (IS_S) idx[i] |= ((u32)p.ninth[g * 16 + (rr >> 3)] >> (rr & 7) & 1u) << 8;
                sign[i] = (u32)p.sign[g * 64 + (rr >> 1)] >> half & 15u;
            }
            u32x2 e[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) e[i] = book[idx[i]];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const Four u = col4_four(e[j * 2], sign[j * 2]), v = col4_four(e[j * 2 + 1], sign[j * 2 + 1]);
                m.w[b * 4 + j][r] = (f16x8){(f16)((f32)u.a.x * sc), (f16)((f32)u.a.y * sc), (f16)((f32)u.b.x * sc), (f16)((f32)u.b.y * sc),
                                            (f16)((f32)v.a.x * sc), (f16)((f32)v.a.y * sc), (f16)((f32)v.b.x * sc), (f16)((f32)v.b.y * sc)};
            }
        }
    }
}

// Piece q of a second matrix times x, for one token: 16 waves with 256 columns each. Every lane has four rows.
template <bool IS_S> DEV void x_col4(const u8* w, const f32* x, int q, f32* y, f32 (&part)[16][128], u32x2 (&book)[512]) {
    col4_book<IS_S, 512>(book);
    const Col4<IS_S> p(w, q);
    const int lane = tid() & 31, wave = tid() >> 5, sb = wave;
    const f32* xs = x + sb * 256;
    f32 xv[8];
    u32 bms[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) xv[b] = xs[b * 32 + lane];
#pragma unroll
    for (int b = 0; b < 8; ++b) bms[b] = __builtin_amdgcn_ballot_w32(xv[b] != 0.0f);
    f32 sb_acc[4] = {0, 0, 0, 0};
    for (int bi = 0; bi < 8; ++bi) {
        u32 bm = bms[bi];
        if (!bm) continue;
        u32 gm = (bm | (bm >> 1) | (bm >> 2) | (bm >> 3)) & 0x11111111u;
        const i32 xbits = __builtin_bit_cast(i32, xv[bi]);
        const int b32 = sb * 8 + bi;
        f32 b_acc[4] = {0, 0, 0, 0};
        while (gm) {
            int gs[4], ng = 0;
            u32 ms[4];
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) {
                if (!gm) break;
                const int bit = __builtin_ctz(gm);
                gm &= gm - 1;
                gs[ng] = b32 * 8 + (bit >> 2);
                ms[ng] = (bm >> bit) & 15u;
                ++ng;
            }
            u32 a4[4], s16[4], n4[4];
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) if (pp < ng) {
                a4[pp] = *(const u32*)(p.idx + (u32)gs[pp] * 128 + lane * 4);
                s16[pp] = *(const u16*)(p.sign + (u32)gs[pp] * 64 + lane * 2);
                if constexpr (IS_S) n4[pp] = (p.ninth[(u32)gs[pp] * 16 + (lane >> 1)] >> ((lane & 1) * 4)) & 15u;
            }
            u32x2 ev[4][4];
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) if (pp < ng) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    u32 idx = (a4[pp] >> (j * 8)) & 255u;
                    if constexpr (IS_S) idx |= ((n4[pp] >> j) & 1u) << 8;
                    ev[pp][j] = book[idx];
                }
            }
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) if (pp < ng) {
                const u32 m = ms[pp];
                const int bit0 = (gs[pp] & 7) * 4;
                f32 xk[4];
                xk[0] = (m & 1) ? __builtin_bit_cast(f32, __builtin_amdgcn_readlane(xbits, bit0 + 0)) : 0.0f;
                xk[1] = (m & 2) ? __builtin_bit_cast(f32, __builtin_amdgcn_readlane(xbits, bit0 + 1)) : 0.0f;
                xk[2] = (m & 4) ? __builtin_bit_cast(f32, __builtin_amdgcn_readlane(xbits, bit0 + 2)) : 0.0f;
                xk[3] = (m & 8) ? __builtin_bit_cast(f32, __builtin_amdgcn_readlane(xbits, bit0 + 3)) : 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const Four v = col4_four(ev[pp][j], s16[pp] >> (j * 4) & 15u);
                    b_acc[j] += (f32)v.a.x * xk[0] + (f32)v.a.y * xk[1] + (f32)v.b.x * xk[2] + (f32)v.b.y * xk[3];
                }
            }
        }
        const u32 c16 = *(const u16*)(p.scale + (u32)b32 * 64 + lane * 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) sb_acc[j] += b_acc[j] * (f32)(2u * ((c16 >> (j * 4)) & 15u) + 1u);
    }
    const u64 d4 = *(const u64*)(p.super + (u32)sb * 128 + lane * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) part[wave][lane * 4 + j] = sb_acc[j] * ((f32)__builtin_bit_cast(f16, (u16)(d4 >> (j * 16))) * Col4<IS_S>::MUL);
    barrier();
    if (wave == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = lane * 4 + j;
            f32 sum = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 16; ++wi) sum += part[wi][r];
            y[q * 128 + r] = sum;
        }
    }
}
