// Pyroclast GPU kernels for Qwen4 35B-A3B DFlash2 speculative decoding (RDNA 2, 3, 3.5 and 4, wave32).
// Compiled into qwen4d-{chip}.co and loaded as its own HIP module so kernels/qwen4.cpp stays untouched.
//
// Target taps are captured post-amix (sc.xa, H = 2048) at blocks [20, 24, 28, 32, 36] into f16 buffers.
// Dense draft layers are stored as Q8_0 (int8 [N][K] followed by f16 scales [N][K/32]).
// Block forward runs B tokens (<= 6 when causal, 8 when non-causal) reusing Qwen4's own d_embed and gemv(&m.head).
#include "gemm.h"
#include "mulv.h"

extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);

static constexpr int H = 2048;
static constexpr int WIDE = 4 * H;
static constexpr int MID = 6144;
static constexpr int HEADS = 16;
static constexpr int KV_HEADS = 2;
static constexpr int HD = 128;
static constexpr int LAYERS = 5;
static constexpr int WINDOW = 2048;
static constexpr int RING = WINDOW + 32; // multiple of 16; speculative writes never overwrite active WINDOW
static constexpr int CONVS = H / 16;     // 128 groups of 16 channels
static constexpr int RANK = 256;
static constexpr int PICKS = 16;
static constexpr int VOCAB = 248320;
static constexpr int LOGITS = 262144;
static constexpr int DF_SPLIT = 16;
static constexpr int SEGS = (VOCAB + 8191) / 8192; // 31
static constexpr int QKV = (HEADS + 2 * KV_HEADS) * HD; // 2560
static constexpr double TWO_PI = 6.283185307179586476925286766559;

#define PER_T(M) M(1) M(2) M(3) M(4) M(5) M(6)

DEV f32 df_mean_square(f32 (&red)[8], f32 s, int waves) {
    const int l = tid(), lane = l & 31, wave = l >> 5;
    s = lane_sum<32>(s);
    if (lane == 0) red[wave] = s;
    barrier();
    f32 tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < waves) tot += red[i];
    return tot * (1.0f / H);
}

// ================================================================ target tap capture
struct TapF32Args { const f32* xa; f16* dst; i32 slot, tap_row, stride_f16; };
KERNEL WG(256) void df_tap_f32(TapF32Args a) {
    const int t = gid(), l = tid();
    const f32* src = a.xa + (i64)t * H;
    f16* dst = a.dst + (i64)(a.tap_row + t) * a.stride_f16 + a.slot * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 256 + l] = (f16)src[i * 256 + l];
}

struct TapF16Args { const f16* xa; f16* dst; i32 slot, first_off, dst_base; };
KERNEL WG(256) void df_tap_f16(TapF16Args a) {
    const int t = gid(), l = tid();
    const f16* src = a.xa + (i64)(a.first_off + t) * H;
    f16* dst = a.dst + ((i64)(a.dst_base + t) * LAYERS + a.slot) * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 256 + l] = src[i * 256 + l];
}

// ================================================================ Q8_0 matrix products
struct DfMulArgs { const u8* w; const u8* s; const void* x; f32* y; i32 in_stride, out_stride, n; };

// Generic Q8_0 GEMV for T in 1..=6 tokens. Stores f16 activations in registers to halve VGPR pressure.
template <int T, int NW, int RW, class InT>
DEV void df_mul_q8(const DfMulArgs& a) {
    constexpr int K = NW * 1024;
    LDS f32 part[NW][RW][T];
    const int l = tid(), lane = l & 31, wave = l >> 5, blk = wave * 32 + lane;
    const i64 r0 = (i64)gid() * RW;
    f16 xr[T][32];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const InT* row = (const InT*)a.x + (i64)t * a.in_stride + blk * 32;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (sizeof(InT) == 2) {
                const f16x8 v = ((const f16x8*)row)[i];
#pragma unroll
                for (int j = 0; j < 8; ++j) xr[t][i * 8 + j] = v[j];
            } else {
                const f32x4 v0 = ((const f32x4*)row)[i * 2];
                const f32x4 v1 = ((const f32x4*)row)[i * 2 + 1];
                xr[t][i * 8 + 0] = (f16)v0.x; xr[t][i * 8 + 1] = (f16)v0.y; xr[t][i * 8 + 2] = (f16)v0.z; xr[t][i * 8 + 3] = (f16)v0.w;
                xr[t][i * 8 + 4] = (f16)v1.x; xr[t][i * 8 + 5] = (f16)v1.y; xr[t][i * 8 + 6] = (f16)v1.z; xr[t][i * 8 + 7] = (f16)v1.w;
            }
        }
    }
#pragma unroll 1
    for (int r = 0; r < RW; ++r) {
        const i64 row = r0 + r;
        const bool ok = row < a.n;
        f32 acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
        if (ok) {
            const u32x4* wp = (const u32x4*)(a.w + row * K + blk * 32);
            const u32x4 w0 = wp[0], w1 = wp[1];
            const f32 sc = (f32)((const f16*)a.s)[row * (K / 32) + blk];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 v = i < 4 ? w0[i & 3] : w1[i & 3];
                const f32 q0 = (f32)(i32)(i8)v;
                const f32 q1 = (f32)(i32)(i8)(v >> 8);
                const f32 q2 = (f32)(i32)(i8)(v >> 16);
                const f32 q3 = (f32)((i32)v >> 24);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const f16* xb = xr[t] + i * 4;
                    acc[t] += q0 * (f32)xb[0];
                    acc[t] += q1 * (f32)xb[1];
                    acc[t] += q2 * (f32)xb[2];
                    acc[t] += q3 * (f32)xb[3];
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] *= sc;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const f32 v = lane_sum<32>(acc[t]);
            if (lane == 0) part[wave][r][t] = v;
        }
    }
    barrier();
#pragma unroll
    for (int j = tid(); j < RW * T; j += NW * 32) {
        const int r = j / T, t = j % T;
        if (r0 + r < a.n) {
            f32 v = 0.0f;
#pragma unroll
            for (int i = 0; i < NW; ++i) v += part[i][r][t];
            a.y[(i64)t * a.out_stride + r0 + r] = v;
        }
    }
}

// Block-32 Q4_0 GEMV for T in 1..=6 tokens: byte j holds (q_{2j}+8) | ((q_{2j+1}+8) << 4).
// Packs activations as f16x2 (16 VGPRs/token instead of 32) and uses native v_dot2_f32_f16
// with magic 0x64006400 (-1032.0h) nibble decoding for 2x occupancy and full f32 accumulation.
typedef f16 df_f16x2 __attribute__((ext_vector_type(2)));
DEV u32 df_pack_f16x2(f32 a, f32 b) {
    df_f16x2 p = {(f16)a, (f16)b};
    return __builtin_bit_cast(u32, p);
}
DEV f32 df_dot2_f16(df_f16x2 w, u32 xb, f32 c) {
    return __builtin_amdgcn_fdot2(w, __builtin_bit_cast(df_f16x2, xb), c, false);
}
DEV df_f16x2 df_unpack_q4_pair(u32 shifted) {
    const df_f16x2 bias = {(f16)-1032.0f, (f16)-1032.0f};
    return __builtin_bit_cast(df_f16x2, (shifted & 0x000F000Fu) | 0x64006400u) + bias;
}

template <int T, int NW, int RW>
DEV void df_mul_q4(const DfMulArgs& a) {
    constexpr int K = NW * 1024;
    LDS f32 part[NW][RW][T];
    const int l = tid(), lane = l & 31, wave = l >> 5, blk = wave * 32 + lane;
    const i64 r0 = (i64)gid() * RW;
    u32 xr[T][16];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const f32* row = (const f32*)a.x + (i64)t * a.in_stride + blk * 32;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const f32x4 v0 = ((const f32x4*)row)[i * 2];
            const f32x4 v1 = ((const f32x4*)row)[i * 2 + 1];
            xr[t][i * 4 + 0] = df_pack_f16x2(v0.x, v1.x); // (0, 4)
            xr[t][i * 4 + 1] = df_pack_f16x2(v0.y, v1.y); // (1, 5)
            xr[t][i * 4 + 2] = df_pack_f16x2(v0.z, v1.z); // (2, 6)
            xr[t][i * 4 + 3] = df_pack_f16x2(v0.w, v1.w); // (3, 7)
        }
    }
#pragma unroll 1
    for (int r = 0; r < RW; ++r) {
        const i64 row = r0 + r;
        const bool ok = row < a.n;
        f32 acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
        if (ok) {
            const u32x4 w = ((const u32x4*)(a.w + row * (K / 2) + blk * 16))[0];
            const f32 sc = (f32)((const f16*)a.s)[row * (K / 32) + blk];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32 v = w[i];
                const df_f16x2 q04 = df_unpack_q4_pair(v);
                const df_f16x2 q15 = df_unpack_q4_pair(v >> 4);
                const df_f16x2 q26 = df_unpack_q4_pair(v >> 8);
                const df_f16x2 q37 = df_unpack_q4_pair(v >> 12);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    f32 ac = acc[t];
                    ac = df_dot2_f16(q04, xr[t][i * 4 + 0], ac);
                    ac = df_dot2_f16(q15, xr[t][i * 4 + 1], ac);
                    ac = df_dot2_f16(q26, xr[t][i * 4 + 2], ac);
                    ac = df_dot2_f16(q37, xr[t][i * 4 + 3], ac);
                    acc[t] = ac;
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] *= sc;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const f32 v = lane_sum<32>(acc[t]);
            if (lane == 0) part[wave][r][t] = v;
        }
    }
    barrier();
#pragma unroll
    for (int j = tid(); j < RW * T; j += NW * 32) {
        const int r = j / T, t = j % T;
        if (r0 + r < a.n) {
            f32 v = 0.0f;
#pragma unroll
            for (int i = 0; i < NW; ++i) v += part[i][r][t];
            a.y[(i64)t * a.out_stride + r0 + r] = v;
        }
    }
}

#define DF_MULS(T)                                                                         \
    KERNEL WG(64) void df_mul_2048_t##T(DfMulArgs a) { df_mul_q8<T, 2, 4, f32>(a); }       \
    KERNEL WG(192) void df_mul_6144_t##T(DfMulArgs a) { df_mul_q8<T, 6, 4, f32>(a); }      \
    KERNEL WG(320) void df_mul_10240_t##T(DfMulArgs a) { df_mul_q8<T, 10, 4, f32>(a); }    \
    KERNEL WG(320) void df_mul_10240_f16_t##T(DfMulArgs a) { df_mul_q8<T, 10, 4, f16>(a); }\
    KERNEL WG(64) void df_mul_q4_2048_t##T(DfMulArgs a) { df_mul_q4<T, 2, 4>(a); }         \
    KERNEL WG(192) void df_mul_q4_6144_t##T(DfMulArgs a) { df_mul_q4<T, 6, 4>(a); }
PER_T(DF_MULS)

struct DfGemmArgs { const u8* w; const u8* s; const f16* x; f16* y; i32 T, K, N, stride, rows; };
KERNEL WG(128) void df_gemm_q8(DfGemmArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = (a.rows ? gidy() : gid()) * 128, r0 = (a.rows ? gid() : gidy()) * 128;
    Acc<4, 4> c;
    gemm<Q8, 2, 2, 4, 4, 32>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c);
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) {
        if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.stride + r0 + r] = (f16)v;
    });
}

// ================================================================ norms, embed, conv, swiglu
struct DfNormArgs { const void* x; const f32* w; void* y; f32 eps; };
KERNEL WG(256) void df_norm_f32(DfNormArgs a) {
    LDS f32 red[8];
    const int t = gid(), l = tid();
    const f32* x = (const f32*)a.x + (i64)t * H;
    f32* y = (f32*)a.y + (i64)t * H;
    f32 v[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = x[i * 256 + l]; s += v[i] * v[i]; }
    const f32 k = rsqrt(df_mean_square(red, s, 8) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i * 256 + l] = v[i] * k * a.w[i * 256 + l];
}
KERNEL WG(256) void df_norm_f16(DfNormArgs a) {
    LDS f32 red[8];
    const int t = gid(), l = tid();
    const f16* x = (const f16*)a.x + (i64)t * H;
    f16* y = (f16*)a.y + (i64)t * H;
    f32 v[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = (f32)x[i * 256 + l]; s += v[i] * v[i]; }
    const f32 k = rsqrt(df_mean_square(red, s, 8) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i * 256 + l] = (f16)(v[i] * k * a.w[i * 256 + l]);
}

// Extracts stream 0 from Qwen4's d_embed output (stride WIDE = 4 * H) into h and computes xn = rmsnorm(h, w, eps).
struct DfEmbedArgs { const f32* st; f32* h; const f32* w; f32* xn; f32 eps; };
KERNEL WG(256) void df_from_embed(DfEmbedArgs a) {
    LDS f32 red[8];
    const int t = gid(), l = tid();
    const f32* src = a.st + (i64)t * WIDE;
    f32* h = a.h + (i64)t * H;
    f32* xn = a.xn + (i64)t * H;
    f32 v[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = src[i * 256 + l]; h[i * 256 + l] = v[i]; s += v[i] * v[i]; }
    const f32 k = rsqrt(df_mean_square(red, s, 8) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) xn[i * 256 + l] = v[i] * k * a.w[i * 256 + l];
}

// Dynamic grouped 2-tap convolution: o[t][c] = (base[c] + dyn[t][c/16]) * x[t][c] + (t>0 ? (base[H+c] + dyn[t][CONVS+c/16]) * x[t-1][c] : 0).
struct DfConvArgs { const f32* x; const f32* dyn; const f32* base; f32* o; };
KERNEL WG(256) void df_conv(DfConvArgs a) {
    const int t = gid(), l = tid();
    const f32* dyn = a.dyn + (i64)t * 4 * CONVS;
    const f32* x0 = a.x + (i64)t * H;
    const f32* x1 = a.x + (i64)(t - 1) * H;
    f32* o = a.o + (i64)t * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l, g = c >> 4;
        f32 v = (a.base[c] + dyn[g]) * x0[c];
        if (t > 0) v += (a.base[H + c] + dyn[CONVS + g]) * x1[c];
        o[c] = v;
    }
}

// Output dynamic 2-tap convolution added to residual h, then rmsnorm(h, wx, eps) -> xn.
struct DfTurnArgs { const f32* y; const f32* dyn; const f32* base; f32* h; const f32* wx; f32* xn; f32 eps; };
KERNEL WG(256) void df_turn(DfTurnArgs a) {
    LDS f32 red[8];
    const int t = gid(), l = tid();
    const f32* dyn = a.dyn + ((i64)t * 4 + 2) * CONVS;
    const f32* y0 = a.y + (i64)t * H;
    const f32* y1 = a.y + (i64)(t - 1) * H;
    f32* h = a.h + (i64)t * H;
    f32* xn = a.xn + (i64)t * H;
    f32 hv[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l, g = c >> 4;
        f32 v = (a.base[2 * H + c] + dyn[g]) * y0[c];
        if (t > 0) v += (a.base[3 * H + c] + dyn[CONVS + g]) * y1[c];
        hv[i] = h[c] + v;
        h[c] = hv[i];
        s += hv[i] * hv[i];
    }
    const f32 k = rsqrt(df_mean_square(red, s, 8) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) xn[i * 256 + l] = hv[i] * k * a.wx[i * 256 + l];
}

struct DfSwigluArgs { const f32* gu; f32* mid; };
KERNEL WG(256) void df_swiglu(DfSwigluArgs a) {
    const int t = gid(), l = tid();
    const f32* g = a.gu + (i64)t * 2 * MID;
    const f32* u = g + MID;
    f32* m = a.mid + (i64)t * MID;
#pragma unroll
    for (int i = 0; i < MID / 256; ++i) {
        const int c = i * 256 + l;
        m[c] = silu(g[c]) * u[c];
    }
}

// ================================================================ QK-norm, NeoX RoPE, KV ring, Attention
DEV f32 df_rope(f32 v, LDS f32 (&buf)[HD], int pos, const double* inv, int d) {
    buf[d] = v;
    barrier();
    const double turn = (double)pos * inv[d & 63] * (1.0 / TWO_PI);
    const f32 angle = (f32)((turn - __builtin_floor(turn)) * TWO_PI);
    const f32 sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
    return d < 64 ? v * cs - buf[d + 64] * sn : v * cs + buf[d - 64] * sn;
}

struct DfPrepCtxArgs { const void* kv; const f32* wk; const double* inv; f16* k_ring; f16* v_ring; i32 pos; f32 eps; };
template <class InT> DEV void df_prep_ctx_impl(const DfPrepCtxArgs& a) {
    LDS f32 red[4], buf[HD];
    const int kh = gid(), t = gidy(), d = tid();
    const InT* row = (const InT*)a.kv + (i64)t * (2 * KV_HEADS * HD);
    const f32 x = (f32)row[kh * HD + d];
    f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) red[d >> 5] = s;
    barrier();
    const f32 k = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / HD) + a.eps);
    const f32 o = df_rope(x * k * a.wk[d], buf, a.pos + t, a.inv, d);
    const i64 slot = ((i64)((a.pos + t) % RING) * KV_HEADS + kh) * HD + d;
    a.k_ring[slot] = (f16)o;
    a.v_ring[slot] = (f16)(f32)row[(KV_HEADS + kh) * HD + d];
}
KERNEL WG(128) void df_prep_ctx_f32(DfPrepCtxArgs a) { df_prep_ctx_impl<f32>(a); }
KERNEL WG(128) void df_prep_ctx_f16(DfPrepCtxArgs a) { df_prep_ctx_impl<f16>(a); }

struct DfPrepBlkArgs { const f32* qkv; const f32* wq; const f32* wk; const double* inv; f32* q_blk; f32* k_blk; f32* v_blk; i32 pos; f32 eps; };
KERNEL WG(128) void df_prep_blk(DfPrepBlkArgs a) {
    LDS f32 red[4], buf[HD];
    const int g = gid(), b = gidy(), d = tid();
    const f32* row = a.qkv + (i64)b * QKV;
    const f32 x = row[g * HD + d];
    f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) red[d >> 5] = s;
    barrier();
    const f32 k = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / HD) + a.eps);
    if (g < HEADS) {
        const f32 o = df_rope(x * k * a.wq[d], buf, a.pos + b, a.inv, d);
        a.q_blk[((i64)b * HEADS + g) * HD + d] = o;
    } else {
        const int kh = g - HEADS;
        const f32 o = df_rope(x * k * a.wk[d], buf, a.pos + b, a.inv, d);
        const i64 dst = ((i64)b * KV_HEADS + kh) * HD + d;
        a.k_blk[dst] = o;
        a.v_blk[dst] = row[(HEADS + KV_HEADS + kh) * HD + d];
    }
}

struct DfAttnArgs {
    const f32* q_blk; const f16* k_ring; const f16* v_ring;
    const f32* k_blk; const f32* v_blk;
    f32* part; f32* dots; f32* att;
    i32 pos, seen_lo, B, causal;
};
// Grid: (KV_HEADS * DF_SPLIT, B), WG(256): 8 wave32s share one KV head (GQA 16:2),
// each lane holds 4 contiguous head dims -> zero barrier() and zero LDS inside the key loop.
KERNEL WG(256) void df_attn(DfAttnArgs a) {
    const int kh = gid() % KV_HEADS, sp = gid() / KV_HEADS, b = gidy();
    const int wave = tid() >> 5, lane = tid() & 31;
    const int qh = kh * 8 + wave;
    const int wlo = a.pos > WINDOW - 1 ? a.pos - (WINDOW - 1) : 0;
    const int lo = a.seen_lo > wlo ? a.seen_lo : wlo;
    const int nctx = a.pos > lo ? a.pos - lo : 0;
    const int nkeys = nctx + (a.causal ? b + 1 : a.B);
    const int span = (nkeys + DF_SPLIT - 1) / DF_SPLIT;
    const int k0 = sp * span;
    const int k1 = nkeys < k0 + span ? nkeys : k0 + span;
    const i64 out_at = ((i64)b * HEADS + qh) * DF_SPLIT + sp;
    if (k0 >= k1) {
        if (lane == 0) { a.dots[out_at * 2] = -3.4e38f; a.dots[out_at * 2 + 1] = 0.0f; }
        ((f32x4*)(a.part + out_at * HD))[lane] = {0.0f, 0.0f, 0.0f, 0.0f};
        return;
    }
    const f32x4 qv = ((const f32x4*)(a.q_blk + ((i64)b * HEADS + qh) * HD))[lane] * 0.08838834764831845f; // rsqrt(128)
    f32 m = -3.4e38f, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
    for (int k = k0; k < k1; ++k) {
        const bool from_ctx = k < nctx;
        const i64 slot = from_ctx ? ((i64)((lo + k) % RING) * KV_HEADS + kh) * HD : ((i64)(k - nctx) * KV_HEADS + kh) * HD;
        f32 k0v, k1v, k2v, k3v, v0v, v1v, v2v, v3v;
        if (from_ctx) {
            const f16x4 kv = ((const f16x4*)(a.k_ring + slot))[lane];
            const f16x4 vv = ((const f16x4*)(a.v_ring + slot))[lane];
            k0v = (f32)kv.x; k1v = (f32)kv.y; k2v = (f32)kv.z; k3v = (f32)kv.w;
            v0v = (f32)vv.x; v1v = (f32)vv.y; v2v = (f32)vv.z; v3v = (f32)vv.w;
        } else {
            const f32x4 kv = ((const f32x4*)(a.k_blk + slot))[lane];
            const f32x4 vv = ((const f32x4*)(a.v_blk + slot))[lane];
            k0v = kv.x; k1v = kv.y; k2v = kv.z; k3v = kv.w;
            v0v = vv.x; v1v = vv.y; v2v = vv.z; v3v = vv.w;
        }
        const f32 dot = lane_sum<32>(qv.x * k0v + qv.y * k1v + qv.z * k2v + qv.w * k3v);
        const f32 mn = __builtin_fmaxf(m, dot);
        const f32 alpha = __ocml_exp_f32(m - mn);
        const f32 p = __ocml_exp_f32(dot - mn);
        a0 = a0 * alpha + p * v0v;
        a1 = a1 * alpha + p * v1v;
        a2 = a2 * alpha + p * v2v;
        a3 = a3 * alpha + p * v3v;
        l = l * alpha + p;
        m = mn;
    }
    ((f32x4*)(a.part + out_at * HD))[lane] = {a0, a1, a2, a3};
    if (lane == 0) { a.dots[out_at * 2] = m; a.dots[out_at * 2 + 1] = l; }
}

// Grid: (HEADS, B), WG(128)
KERNEL WG(128) void df_join(DfAttnArgs a) {
    const int qh = gid(), b = gidy(), d = tid();
    const i64 base = ((i64)b * HEADS + qh) * DF_SPLIT;
    f32 mx = -3.4e38f;
#pragma unroll
    for (int s = 0; s < DF_SPLIT; ++s) mx = __builtin_fmaxf(mx, a.dots[(base + s) * 2]);
    f32 sum = 0.0f, o = 0.0f;
#pragma unroll
    for (int s = 0; s < DF_SPLIT; ++s) {
        const f32 l = a.dots[(base + s) * 2 + 1];
        if (l > 0.0f) {
            const f32 w = __ocml_exp_f32(a.dots[(base + s) * 2] - mx);
            sum += w * l;
            o += w * a.part[(base + s) * HD + d];
        }
    }
    a.att[((i64)b * HEADS + qh) * HD + d] = sum > 0.0f ? o / sum : 0.0f;
}

// ================================================================ candidate top-16 & bilinear path selector
DEV u64 df_key_of(f32 v, u32 id) { const u32 u = as_u32(v); return (u64)(u ^ ((u32)((i32)u >> 31) | 0x80000000u)) << 32 | (u32)~id; }
DEV f32 df_key_score(u64 k) { const u32 u = (u32)(k >> 32); return as_f32(u & 0x80000000u ? u ^ 0x80000000u : ~u); }
DEV u64 df_max_of(u64 a, u32 hi, u32 lo) { const u64 b = (u64)hi << 32 | lo; return a > b ? a : b; }
template <int M> DEV u64 df_max_with(u64 k) { return df_max_of(k, xmask<M>((u32)(k >> 32)), xmask<M>((u32)k)); }

template <int N, class F> DEV void df_best16(u64 (&r)[2][8], const u64 (&k)[N], F store) {
    u64 last = ~0ull;
#pragma unroll 1
    for (int j = 0; j < PICKS; ++j) {
        u64 m = 0;
#pragma unroll
        for (int i = 0; i < N; ++i) if (k[i] < last && k[i] > m) m = k[i];
        m = df_max_with<8>(df_max_with<4>(df_max_with<2>(df_max_with<1>(m))));
        m = df_max_of(m, swap16((u32)(m >> 32)), swap16((u32)m));
        if ((tid() & 31) == 0) r[j & 1][tid() >> 5] = m;
        barrier();
        m = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[j & 1][i] > m) m = r[j & 1][i];
        store(j, m);
        last = m;
    }
}

struct DfPickArgs {
    const f32* logits; u64* seg; u32* cand; f32* unary;
    const f32* gate; const u8* prev_cb; const u8* next_cb;
    u32* host_ids; f32* host_probs; u32* flag;
    u32 anchor, seq; i32 most; i32 vocab;
};

// Grid: (segs, most), WG(256)
KERNEL WG(256) void df_top(DfPickArgs a) {
    LDS u64 r[2][8];
    const int g = gid(), t = gidy(), l = tid();
    const f32* v = a.logits + (i64)t * LOGITS;
    u64 k[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int id = g * 8192 + i * 256 + l;
        k[i] = id < a.vocab ? df_key_of(v[id], id) : 0;
    }
    df_best16(r, k, [&](int j, u64 m) { if (l == 0) a.seg[((i64)t * SEGS + g) * PICKS + j] = m; });
}

// Grid: (most, 1), WG(256)
KERNEL WG(256) void df_pick(DfPickArgs a) {
    LDS u64 r[2][8];
    const int t = gid(), l = tid();
    const int segs = (a.vocab + 8191) / 8192;
    u64 k[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = i * 256 + l;
        k[i] = idx < segs * PICKS ? a.seg[(i64)t * SEGS * PICKS + idx] : 0;
    }
    df_best16(r, k, [&](int j, u64 m) {
        if (l == 0) {
            a.cand[t * PICKS + j] = ~(u32)m;
            a.unary[t * PICKS + j] = df_key_score(m);
        }
    });
}

// Greedy bilinear chain selector matching RadixArk/Qwen4-35B-A3B-Dflash2:
// Grid: (1, 1), WG(256). Reads predecessor/successor codebooks from page-locked RAM.
template <bool Q4> DEV void df_select_impl(const DfPickArgs& a) {
    LDS f32 vp[RANK];
    LDS f32 sc[PICKS];
    LDS u32 prev;
    const int l = tid(), wave = l >> 5, lane = l & 31;
    if (l == 0) { prev = a.anchor; a.host_ids[0] = a.anchor; }
    barrier();
#pragma unroll 1
    for (int i = 0; i < a.most; ++i) {
        const u32 ptok = prev;
        f32 pv;
        if constexpr (Q4) {
            const int blk = l >> 5, e = l & 31;
            const u8 byte = a.prev_cb[(i64)ptok * 128 + blk * 16 + (e & 15)];
            const f32 scale = (f32)((const f16*)(a.prev_cb + (i64)VOCAB * 128))[(i64)ptok * 8 + blk];
            pv = (f32)((i32)((byte >> ((e >> 4) * 4)) & 15) - 8) * scale;
        } else {
            const u16 b = ((const u16*)a.prev_cb)[(i64)ptok * RANK + l];
            pv = as_f32((u32)b << 16);
        }
        vp[l] = pv * a.gate[(i64)i * RANK + l];
        barrier();
#pragma unroll
        for (int j = wave * 2; j < wave * 2 + 2; ++j) {
            const u32 ctok = a.cand[i * PICKS + j];
            f32 acc = 0.0f;
            if constexpr (Q4) {
                const u8* row = a.next_cb + (i64)ctok * 128;
                const f16* scales = (const f16*)(a.next_cb + (i64)VOCAB * 128) + (i64)ctok * 8;
#pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    const u8 byte = row[blk * 16 + (lane & 15)];
                    const f32 scale = (f32)scales[blk];
                    const f32 sv = (f32)((i32)((byte >> ((lane >> 4) * 4)) & 15) - 8) * scale;
                    acc += sv * vp[blk * 32 + lane];
                }
            } else {
                const u16* row = (const u16*)a.next_cb + (i64)ctok * RANK;
#pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    const u16 b = row[blk * 32 + lane];
                    acc += as_f32((u32)b << 16) * vp[blk * 32 + lane];
                }
            }
            acc = lane_sum<32>(acc);
            if (lane == 0) sc[j] = a.unary[i * PICKS + j] + acc;
        }
        barrier();
        if (l == 0) {
            int bj = 0;
            f32 bv = sc[0];
            for (int j = 1; j < PICKS; ++j) if (sc[j] > bv) { bv = sc[j]; bj = j; }
            f32 z = 0.0f;
            for (int j = 0; j < PICKS; ++j) z += __ocml_exp_f32(sc[j] - bv);
            const u32 tok = a.cand[i * PICKS + bj];
            a.host_ids[1 + i] = tok;
            a.host_probs[i] = 1.0f / z;
            prev = tok;
        }
        barrier();
    }
    if (l == 0) host_store(a.flag, a.seq);
}
KERNEL WG(256) void df_select_bf16(DfPickArgs a) { df_select_impl<false>(a); }
KERNEL WG(256) void df_select_q4(DfPickArgs a) { df_select_impl<true>(a); }
