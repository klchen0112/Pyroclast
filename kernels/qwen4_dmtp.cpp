// Pyroclast GPU kernels for Qwen4 35B-A3B DMTP speculative decoding (RDNA 2, 3, 3.5 and 4, wave32).
// Compiled into qwen4m-{chip}.co and loaded as its own HIP module so kernels/qwen4.cpp stays untouched.
//
// Architecture (Piggy12/Qwen4-35B-A3B-dmtp):
// - Target taps: post_next_hc_mix of layers [0, 10, 20, 30, 39] (blocks 1/11/21/31 amix + final head_mix).
// - 5-layer bidirectional (is_causal=false) 4-stream Hyper-Connection backbone (WIDE=8192, LOW=256, MID=512).
// - Layers 0..3: sliding-window attention (WINDOW=2048, RING=2080). Layer 4: dynamic paged full attention (PAGE=4096).
// - Head dim 256, 16Q/2KV, sigmoid output_gate_proj, 64-dim partial NeoX RoPE, grouped 2-tap dynamic convs.
// - Rank-256 linear T1 residual injection from native MTP head hidden state into all 4 streams of slot 1.
// - Bilinear candidate selector reusing top-16 extraction over the target lm_head logits.
#include "gemm.h"
#include "mulv.h"

extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);

static constexpr int H = 2048;
static constexpr int STREAMS = 4;
static constexpr int WIDE = STREAMS * H; // 8192
static constexpr int LOW = 256;
static constexpr int MID = 512;
static constexpr int HEADS = 16;
static constexpr int KV_HEADS = 2;
static constexpr int HD = 256;
static constexpr int ROPE_DIM = 64;
static constexpr int LAYERS = 5;
static constexpr int WINDOW = 2048;
static constexpr int RING = WINDOW + 32; // 2080, multiple of 16
static constexpr int PAGE = 4096;
static constexpr int PAGE_SHIFT = 12;
static constexpr int PAGE_MASK = PAGE - 1;
static constexpr int CONVS = H / 16; // 128
static constexpr int QKV_GATE = (HEADS + 2 * KV_HEADS + HEADS) * HD; // 9216
static constexpr int GATE_OFF = (HEADS + 2 * KV_HEADS) * HD; // 5120
static constexpr int RANK = 256;
static constexpr int PICKS = 16;
static constexpr int VOCAB = 248320;
static constexpr int LOGITS = 262144;
static constexpr int DM_SPLIT = 16;
static constexpr int SEGS = (VOCAB + 8191) / 8192; // 31
static constexpr double TWO_PI = 6.283185307179586476925286766559;

DEV int dm_mix_row(int s, int h) { return (h >> 4) * 64 + s * 16 + (h & 15); }

DEV f32 dm_mean_square(f32 (&red)[8], f32 s, int waves) {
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
struct DmTapF32Args { const f32* xa; f16* dst; i32 slot, tap_row, stride_f16; };
KERNEL WG(256) void dm_tap_f32(DmTapF32Args a) {
    const int t = gid(), l = tid();
    const f32* src = a.xa + (i64)t * H;
    f16* dst = a.dst + (i64)(a.tap_row + t) * a.stride_f16 + a.slot * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 256 + l] = (f16)src[i * 256 + l];
}

struct DmTapF16Args { const f16* xa; f16* dst; i32 slot, first_off, dst_base; };
KERNEL WG(256) void dm_tap_f16(DmTapF16Args a) {
    const int t = gid(), l = tid();
    const f16* src = a.xa + (i64)(a.first_off + t) * H;
    f16* dst = a.dst + ((i64)(a.dst_base + t) * LAYERS + a.slot) * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 256 + l] = src[i * 256 + l];
}

DEV u16 dm_to_bf16(f32 v) { const u32 u = as_u32(v); return (u + 0x7FFFu + ((u >> 16) & 1)) >> 16; }

// ================================================================ BF16 matrix products
struct DmMulArgs { const u8* w; const void* x; f32* y; i32 in_stride, out_stride, n; };

// Generic BF16 GEMV for T tokens per gidy() slice (T <= 6 keeps VGPRs well under 256 without spilling).
// Streams weights in two 16-element halves to limit live weight VGPRs. For B = 8 blocks, launch with T = 4 and grid.y = 2.
template <int T, int NW, int RW, class InT>
DEV void dm_mul_bf16(const DmMulArgs& a) {
    constexpr int K = NW * 1024;
    LDS f32 part[NW][RW][T];
    const int l = tid(), lane = l & 31, wave = l >> 5, blk = wave * 32 + lane;
    const i64 r0 = (i64)gid() * RW;
    const i64 t0 = (i64)gidy() * T;
    InT xr[T][32];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const InT* row = (const InT*)a.x + (t0 + t) * a.in_stride + blk * 32;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (sizeof(InT) == 2) {
                const f16x8 v = ((const f16x8*)row)[i];
#pragma unroll
                for (int j = 0; j < 8; ++j) xr[t][i * 8 + j] = v[j];
            } else {
                const f32x4 v0 = ((const f32x4*)row)[i * 2];
                const f32x4 v1 = ((const f32x4*)row)[i * 2 + 1];
                xr[t][i * 8 + 0] = v0.x; xr[t][i * 8 + 1] = v0.y; xr[t][i * 8 + 2] = v0.z; xr[t][i * 8 + 3] = v0.w;
                xr[t][i * 8 + 4] = v1.x; xr[t][i * 8 + 5] = v1.y; xr[t][i * 8 + 6] = v1.z; xr[t][i * 8 + 7] = v1.w;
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
            const u32x4* wp = (const u32x4*)(a.w + (row * K + blk * 32) * 2);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const u32x4 w0 = wp[half * 2], w1 = wp[half * 2 + 1];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const u32 v = i < 4 ? w0[i & 3] : w1[i & 3];
                    const f32 q0 = as_f32(v << 16);
                    const f32 q1 = as_f32(v & 0xFFFF0000u);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const InT* xb = xr[t] + half * 16 + i * 2;
                        acc[t] += q0 * (f32)xb[0];
                        acc[t] += q1 * (f32)xb[1];
                    }
                }
            }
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
            a.y[(t0 + t) * a.out_stride + r0 + r] = v;
        }
    }
}

// Single-wave sub-1024-K BF16 GEMV (K = LPR * 32, RPP = 32 / LPR rows per wave).
template <int T, int LPR, int RW>
DEV void dm_mul_bf16_small(const DmMulArgs& a) {
    constexpr int K = LPR * 32;
    constexpr int RPP = 32 / LPR;
    const int lane = tid(), blk = lane & (LPR - 1), ri = lane / LPR;
    const i64 r0 = (i64)gid() * RW;
    const i64 t0 = (i64)gidy() * T;
    f32 xr[T][32];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const f32x4* xp = (const f32x4*)((const f32*)a.x + (t0 + t) * a.in_stride + blk * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32x4 v = xp[i];
            xr[t][i * 4 + 0] = v.x; xr[t][i * 4 + 1] = v.y;
            xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
        }
    }
#pragma unroll 1
    for (int rb = 0; rb < RW; rb += RPP) {
        const i64 row = r0 + rb + ri;
        f32 acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
        if (row < a.n) {
            const u32x4* wp = (const u32x4*)(a.w + (row * K + blk * 32) * 2);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const u32x4 w0 = wp[half * 2], w1 = wp[half * 2 + 1];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const u32 v = i < 4 ? w0[i & 3] : w1[i & 3];
                    const f32 q0 = as_f32(v << 16);
                    const f32 q1 = as_f32(v & 0xFFFF0000u);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        acc[t] += q0 * xr[t][half * 16 + i * 2 + 0];
                        acc[t] += q1 * xr[t][half * 16 + i * 2 + 1];
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const f32 v = lane_sum<LPR>(acc[t]);
            if (blk == 0 && row < a.n) a.y[(t0 + t) * a.out_stride + row] = v;
        }
    }
}

KERNEL WG(32) void dm_mul_256_t1(DmMulArgs a) { dm_mul_bf16_small<1, 8, 4>(a); }
KERNEL WG(32) void dm_mul_512_t4(DmMulArgs a) { dm_mul_bf16_small<4, 16, 4>(a); }

#define DM_MULS(T)                                                                           \
    KERNEL WG(64) void dm_mul_2048_t##T(DmMulArgs a) { dm_mul_bf16<T, 2, 4, f32>(a); }       \
    KERNEL WG(320) void dm_mul_10240_f16_t##T(DmMulArgs a) { dm_mul_bf16<T, 10, 4, f16>(a); }
DM_MULS(1) DM_MULS(2) DM_MULS(3) DM_MULS(4) DM_MULS(5) DM_MULS(6)

KERNEL WG(128) void dm_mul_4096_t4(DmMulArgs a) { dm_mul_bf16<4, 4, 4, f32>(a); }

struct DmGemmArgs { const u8* w; const f16* x; f16* y; i32 T, K, N, stride, rows; };
KERNEL WG(128) void dm_gemm_bf16(DmGemmArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = (a.rows ? gidy() : gid()) * 128, r0 = (a.rows ? gid() : gidy()) * 128;
    Acc<4, 4> c;
    gemm<BF16P, 2, 2, 4, 4, 32>(m, a.w, 0, a.K, r0, a.N, a.T - t0, [&](int t, int k) {
        const f16x8 v = *(const f16x8*)(a.x + (i64)(t0 + t) * a.K + k);
        typedef u16 u16x8 __attribute__((ext_vector_type(8)));
        u16x8 o;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = dm_to_bf16((f32)v[i]);
        return __builtin_bit_cast(f16x8, o);
    }, c);
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) {
        if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.stride + r0 + r] = (f16)v;
    });
}

// ================================================================ norms & T1 residual injection
struct DmNormArgs { const void* x; const f32* w; void* y; f32 eps; };
KERNEL WG(256) void dm_norm_f32(DmNormArgs a) {
    LDS f32 red[8];
    const int t = gid(), l = tid();
    const f32* x = (const f32*)a.x + (i64)t * H;
    f32* y = (f32*)a.y + (i64)t * H;
    f32 v[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = x[i * 256 + l]; s += v[i] * v[i]; }
    const f32 k = rsqrt(dm_mean_square(red, s, 8) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i * 256 + l] = v[i] * k * a.w[i * 256 + l];
}
KERNEL WG(256) void dm_norm_f16(DmNormArgs a) {
    LDS f32 red[8];
    const int t = gid(), l = tid();
    const f16* x = (const f16*)a.x + (i64)t * H;
    f16* y = (f16*)a.y + (i64)t * H;
    f32 v[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = (f32)x[i * 256 + l]; s += v[i] * v[i]; }
    const f32 k = rsqrt(dm_mean_square(red, s, 8) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i * 256 + l] = (f16)(v[i] * k * a.w[i * 256 + l]);
}

// Adds delta[0..H] to all 4 residual streams of slot 1 (T1) in st[B][4*H].
struct DmAddT1Args { f32* st; const f32* delta; };
KERNEL WG(256) void dm_add_t1_res(DmAddT1Args a) {
    const int l = tid();
    f32* row = a.st + WIDE;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l;
        const f32 d = a.delta[c];
#pragma unroll
        for (int s = 0; s < STREAMS; ++s) row[s * H + c] += d;
    }
}

// ================================================================ 4-stream Hyper-Connections
// Matches GatedResidual in sglang/srt/layers/hyperconnection.py and d_enter / d_low / d_mix in qwen4.cpp.
struct DmHcEnterArgs {
    f32* st; const f32* u; const f32* inj; const f32* norm; const f32* winj; f32* xn; f32* inj2; f32 eps;
};
// Grid: (B, 1), WG(256). norm already has (1.0 + gamma) folded in.
KERNEL WG(256) void dm_hc_enter(DmHcEnterArgs a) {
    LDS f32 sums[8][4];
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const i64 t = gid();
    f32* st = a.st + t * WIDE;
    f32 x[STREAMS][8];
#pragma unroll
    for (int s = 0; s < STREAMS; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) x[s][i] = st[s * H + i * 256 + l];
    if (a.u && a.inj) {
        f32 uv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) uv[i] = a.u[t * H + i * 256 + l];
#pragma unroll
        for (int s = 0; s < STREAMS; ++s) {
            const f32 k = a.inj[t * 4 + s];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[s][i] += uv[i] * k;
        }
#pragma unroll
        for (int s = 0; s < STREAMS; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) st[s * H + i * 256 + l] = x[s][i];
    }
    if (!a.norm) return;
#pragma unroll
    for (int s = 0; s < STREAMS; ++s) {
        f32 q = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) q += x[s][i] * x[s][i];
        q = lane_sum<32>(q);
        if (lane == 0) sums[wave][s] = q;
    }
    barrier();
#pragma unroll
    for (int s = 0; s < STREAMS; ++s) {
        f32 q = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) q += sums[i][s];
        const f32 r = rsqrt(q * (1.0f / H) + a.eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = s * H + i * 256 + l;
            x[s][i] *= r * a.norm[idx];
            a.xn[t * WIDE + idx] = x[s][i];
        }
    }
    if (!a.winj || !a.inj2) return;
    barrier();
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        f32 q = 0.0f;
#pragma unroll
        for (int s = 0; s < STREAMS; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = s * H + i * 256 + l;
                q += x[s][i] * a.winj[j * WIDE + idx];
            }
        q = lane_sum<32>(q);
        if (lane == 0) sums[wave][j] = q;
    }
    barrier();
    if (l < 4) {
        f32 q = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) q += sums[i][l];
        a.inj2[t * 4 + l] = 2.0f * sigmoid(q * 0.25f);
    }
}

// HC squeeze: [B][8192] -> [B][256] with silu(dot * 0.25). Grid: (LOW / 2, 2), WG(256).
struct DmLowArgs { const u8* w; const f32* x; f32* y; };
KERNEL WG(256) void dm_hc_low_t4(DmLowArgs a) {
    constexpr int T = 4;
    const i64 r0 = (i64)gid() * 2;
    const i64 t0 = (i64)gidy() * T;
    mulv<BF16P, T, 32, WIDE / 1024, 2>(a.x + t0 * WIDE, WIDE, [&](int q) {
        return Row{a.w + (r0 + q) * WIDE * 2, 0};
    }, [&](auto sum) {
        const int j = tid();
        if (j < 2 * T) a.y[(t0 + (j % T)) * LOW + r0 + j / T] = silu(sum(j / T, j % T) * 0.25f);
    });
}

// HC mix up: [B][256] + xn[B][8192] -> y[B][2048]. Grid: (H, 2), WG(32).
// `w` is stored in dm_mix_row(s, h) order as BF16.
struct DmMixArgs { const u8* w; const f32* lo; const f32* xn; f32* y; };
KERNEL WG(32) void dm_hc_mix_t4(DmMixArgs a) {
    constexpr int T = 4;
    const int h = gid(), lane = tid(), sub = lane & 7, st = lane >> 3, row = dm_mix_row(st, h);
    const i64 t0 = (i64)gidy() * T;
    const u32x4* wp = (const u32x4*)(a.w + ((i64)row * LOW + sub * 32) * 2);
    f32 xr[T][32], xv[T], acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
        xv[t] = a.xn[(t0 + t) * WIDE + st * H + h];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32x4 v = ((const f32x4*)(a.lo + (t0 + t) * LOW + sub * 32))[i];
            xr[t][i * 4 + 0] = v.x; xr[t][i * 4 + 1] = v.y;
            xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const u32x4 q0 = wp[half * 2], q1 = wp[half * 2 + 1];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const u32 word = i < 4 ? q0[i & 3] : q1[i & 3];
            const f32 w0 = as_f32(word << 16);
            const f32 w1 = as_f32(word & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] += w0 * xr[t][half * 16 + i * 2 + 0];
                acc[t] += w1 * xr[t][half * 16 + i * 2 + 1];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const f32 v = sigmoid(lane_sum<8>(acc[t])) * xv[t];
        const f32 m = lane_sum<32>(sub == 0 ? v : 0.0f);
        if (lane == 0) a.y[(t0 + t) * H + h] = m * 0.25f;
    }
}

// ================================================================ grouped dynamic 2-tap conv & SwiGLU
struct DmConvArgs { const f32* x; const f32* dyn; const f32* base; f32* o; f32 clip; };
KERNEL WG(256) void dm_conv_in(DmConvArgs a) {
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

KERNEL WG(256) void dm_conv_out(DmConvArgs a) {
    const int t = gid(), l = tid();
    const f32* dyn = a.dyn + ((i64)t * 4 + 2) * CONVS;
    const f32* y0 = a.x + (i64)t * H;
    const f32* y1 = a.x + (i64)(t - 1) * H;
    f32* o = a.o + (i64)t * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l, g = c >> 4;
        f32 v = (a.base[2 * H + c] + dyn[g]) * y0[c];
        if (t > 0) v += (a.base[3 * H + c] + dyn[CONVS + g]) * y1[c];
        if (a.clip > 0.0f) v = __builtin_fminf(__builtin_fmaxf(v, -a.clip), a.clip);
        o[c] = v;
    }
}

struct DmSwigluArgs { const f32* gu; f32* mid; };
KERNEL WG(256) void dm_swiglu(DmSwigluArgs a) {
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

// ================================================================ 64-dim partial NeoX RoPE, KV & Attention
// For text-only tokens all 3 MRoPE axes equal `pos`, so interleaved MRoPE reduces to standard partial NeoX RoPE on 0..64.
DEV f32 dm_rope(f32 v, LDS f32 (&buf)[ROPE_DIM], int pos, const double* inv, int d) {
    if (d < ROPE_DIM) buf[d] = v;
    barrier();
    if (d < ROPE_DIM) {
        const double turn = (double)pos * inv[d & 31] * (1.0 / TWO_PI);
        const f32 angle = (f32)((turn - __builtin_floor(turn)) * TWO_PI);
        const f32 sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
        return d < 32 ? v * cs - buf[d + 32] * sn : v * cs + buf[d - 32] * sn;
    }
    return v;
}

DEV f32 dm_hd_norm(f32 x, const f32* w, LDS f32 (&red)[8], f32 eps, int d) {
    f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) red[d >> 5] = s;
    barrier();
    f32 tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    return x * rsqrt(tot * (1.0f / HD) + eps) * w[d];
}

struct DmPrepCtxArgs {
    const void* kv; const f32* wk; const double* inv;
    f16* k_ring; f16* v_ring;
    f16* const* k_pages; f16* const* v_pages;
    i32 pos; f32 eps;
};
template <class InT, bool FULL> DEV void dm_prep_ctx_impl(const DmPrepCtxArgs& a) {
    LDS f32 red[8], buf[ROPE_DIM];
    const int kh = gid(), t = gidy(), d = tid();
    const InT* row = (const InT*)a.kv + (i64)t * (2 * KV_HEADS * HD);
    const f32 o = dm_rope(dm_hd_norm((f32)row[kh * HD + d], a.wk, red, a.eps, d), buf, a.pos + t, a.inv, d);
    const f32 vv = (f32)row[(KV_HEADS + kh) * HD + d];
    const int p = a.pos + t;
    if constexpr (FULL) {
        const int pg = p >> PAGE_SHIFT;
        const i64 slot = ((i64)(p & PAGE_MASK) * KV_HEADS + kh) * HD + d;
        a.k_pages[pg][slot] = (f16)o;
        a.v_pages[pg][slot] = (f16)vv;
    } else {
        const i64 slot = ((i64)(p % RING) * KV_HEADS + kh) * HD + d;
        a.k_ring[slot] = (f16)o;
        a.v_ring[slot] = (f16)vv;
    }
}
KERNEL WG(256) void dm_prep_ctx_swa_f32(DmPrepCtxArgs a) { dm_prep_ctx_impl<f32, false>(a); }
KERNEL WG(256) void dm_prep_ctx_swa_f16(DmPrepCtxArgs a) { dm_prep_ctx_impl<f16, false>(a); }
KERNEL WG(256) void dm_prep_ctx_full_f32(DmPrepCtxArgs a) { dm_prep_ctx_impl<f32, true>(a); }
KERNEL WG(256) void dm_prep_ctx_full_f16(DmPrepCtxArgs a) { dm_prep_ctx_impl<f16, true>(a); }

struct DmPrepBlkArgs {
    const f32* qkv_gate; const f32* wq; const f32* wk; const double* inv;
    f32* q_blk; f32* k_blk; f32* v_blk; i32 pos; f32 eps;
};
// Grid: (HEADS + KV_HEADS, B), WG(256). Reads QKV from qkv_gate (stride 9216).
KERNEL WG(256) void dm_prep_blk(DmPrepBlkArgs a) {
    LDS f32 red[8], buf[ROPE_DIM];
    const int g = gid(), b = gidy(), d = tid();
    const f32* row = a.qkv_gate + (i64)b * QKV_GATE;
    if (g < HEADS) {
        const f32 o = dm_rope(dm_hd_norm(row[g * HD + d], a.wq, red, a.eps, d), buf, a.pos + b, a.inv, d);
        a.q_blk[((i64)b * HEADS + g) * HD + d] = o;
    } else {
        const int kh = g - HEADS;
        const f32 o = dm_rope(dm_hd_norm(row[g * HD + d], a.wk, red, a.eps, d), buf, a.pos + b, a.inv, d);
        const i64 dst = ((i64)b * KV_HEADS + kh) * HD + d;
        a.k_blk[dst] = o;
        a.v_blk[dst] = row[(HEADS + KV_HEADS + kh) * HD + d];
    }
}

struct DmAttnArgs {
    const f32* q_blk;
    const f16* k_ring; const f16* v_ring;
    const f16* const* k_pages; const f16* const* v_pages;
    const f32* k_blk; const f32* v_blk;
    const f32* qkv_gate;
    f32* part; f32* dots; f32* att;
    i32 ctx_len, B;
};

// Grid: (HEADS * DM_SPLIT, B / 4), WG(32): zero-barrier, zero-LDS single-wave32 flash split.
// Each lane owns 8 contiguous dimensions and processes Q_PER_WAVE = 4 block tokens per key load.
// Always bidirectional (is_causal = false) across the B block tokens.
template <bool FULL> DEV void dm_attn_split_impl(const DmAttnArgs& a) {
    constexpr int Q_PER_WAVE = 4;
    const int qh = gid() % HEADS, sp = gid() / HEADS, b0 = gidy() * Q_PER_WAVE, lane = tid();
    const int kh = qh >> 3; // 16 / 2 = 8
    const int ctx_start = FULL ? 0 : (a.ctx_len > WINDOW ? a.ctx_len - WINDOW : 0);
    const int nctx = a.ctx_len - ctx_start;
    const int nkeys = nctx + a.B;
    const int span = (nkeys + DM_SPLIT - 1) / DM_SPLIT;
    const int k0 = sp * span;
    const int k1 = nkeys < k0 + span ? nkeys : k0 + span;
    const int d0 = lane * 8;
    if (k0 >= k1) {
        const f32x4 z = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int t = 0; t < Q_PER_WAVE; ++t) {
            const i64 out_at = ((i64)(b0 + t) * HEADS + qh) * DM_SPLIT + sp;
            f32x4* po = (f32x4*)(a.part + out_at * HD + d0);
            po[0] = z; po[1] = z;
            if (lane == 0) { a.dots[out_at * 2] = -3.4e38f; a.dots[out_at * 2 + 1] = 0.0f; }
        }
        return;
    }
    f32 qv[Q_PER_WAVE][8];
    f32 m[Q_PER_WAVE], l[Q_PER_WAVE];
    f32 acc[Q_PER_WAVE][8];
#pragma unroll
    for (int t = 0; t < Q_PER_WAVE; ++t) {
        const f32x4* qp = (const f32x4*)(a.q_blk + ((i64)(b0 + t) * HEADS + qh) * HD + d0);
        const f32x4 q0 = qp[0], q1 = qp[1];
        qv[t][0] = q0.x * 0.0625f; qv[t][1] = q0.y * 0.0625f; qv[t][2] = q0.z * 0.0625f; qv[t][3] = q0.w * 0.0625f;
        qv[t][4] = q1.x * 0.0625f; qv[t][5] = q1.y * 0.0625f; qv[t][6] = q1.z * 0.0625f; qv[t][7] = q1.w * 0.0625f;
        m[t] = -3.4e38f;
        l[t] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    }
#pragma unroll 1
    for (int k = k0; k < k1; ++k) {
        f32 kd[8], vd[8];
        if (k < nctx) {
            const int p = ctx_start + k;
            f16x8 kv, vv;
            if constexpr (FULL) {
                const int pg = p >> PAGE_SHIFT;
                const i64 off = ((i64)(p & PAGE_MASK) * KV_HEADS + kh) * HD + d0;
                kv = *(const f16x8*)(a.k_pages[pg] + off);
                vv = *(const f16x8*)(a.v_pages[pg] + off);
            } else {
                const i64 off = ((i64)(p % RING) * KV_HEADS + kh) * HD + d0;
                kv = *(const f16x8*)(a.k_ring + off);
                vv = *(const f16x8*)(a.v_ring + off);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { kd[i] = (f32)kv[i]; vd[i] = (f32)vv[i]; }
        } else {
            const i64 off = ((i64)(k - nctx) * KV_HEADS + kh) * HD + d0;
            const f32x4* kp = (const f32x4*)(a.k_blk + off);
            const f32x4* vp = (const f32x4*)(a.v_blk + off);
            const f32x4 k0v = kp[0], k1v = kp[1], v0v = vp[0], v1v = vp[1];
            kd[0] = k0v.x; kd[1] = k0v.y; kd[2] = k0v.z; kd[3] = k0v.w;
            kd[4] = k1v.x; kd[5] = k1v.y; kd[6] = k1v.z; kd[7] = k1v.w;
            vd[0] = v0v.x; vd[1] = v0v.y; vd[2] = v0v.z; vd[3] = v0v.w;
            vd[4] = v1v.x; vd[5] = v1v.y; vd[6] = v1v.z; vd[7] = v1v.w;
        }
#pragma unroll
        for (int t = 0; t < Q_PER_WAVE; ++t) {
            f32 dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot += qv[t][i] * kd[i];
            dot = lane_sum<32>(dot);
            const f32 mn = __builtin_fmaxf(m[t], dot);
            const f32 alpha = __ocml_exp_f32(m[t] - mn);
            const f32 pw = __ocml_exp_f32(dot - mn);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t][i] = acc[t][i] * alpha + pw * vd[i];
            l[t] = l[t] * alpha + pw;
            m[t] = mn;
        }
    }
#pragma unroll
    for (int t = 0; t < Q_PER_WAVE; ++t) {
        const i64 out_at = ((i64)(b0 + t) * HEADS + qh) * DM_SPLIT + sp;
        f32x4* po = (f32x4*)(a.part + out_at * HD + d0);
        po[0] = (f32x4){acc[t][0], acc[t][1], acc[t][2], acc[t][3]};
        po[1] = (f32x4){acc[t][4], acc[t][5], acc[t][6], acc[t][7]};
        if (lane == 0) { a.dots[out_at * 2] = m[t]; a.dots[out_at * 2 + 1] = l[t]; }
    }
}
KERNEL WG(32) void dm_attn_split_swa(DmAttnArgs a) { dm_attn_split_impl<false>(a); }
KERNEL WG(32) void dm_attn_split_full(DmAttnArgs a) { dm_attn_split_impl<true>(a); }

// Merges DM_SPLIT partials and applies sigmoid output gate from qkv_gate. Grid: (HEADS, B), WG(256).
KERNEL WG(256) void dm_attn_merge_gate(DmAttnArgs a) {
    const int qh = gid(), b = gidy(), d = tid();
    const i64 base = ((i64)b * HEADS + qh) * DM_SPLIT;
    f32 mx = -3.4e38f;
#pragma unroll
    for (int s = 0; s < DM_SPLIT; ++s) mx = __builtin_fmaxf(mx, a.dots[(base + s) * 2]);
    f32 sum = 0.0f, o = 0.0f;
#pragma unroll
    for (int s = 0; s < DM_SPLIT; ++s) {
        const f32 l = a.dots[(base + s) * 2 + 1];
        if (l > 0.0f) {
            const f32 w = __ocml_exp_f32(a.dots[(base + s) * 2] - mx);
            sum += w * l;
            o += w * a.part[(base + s) * HD + d];
        }
    }
    const f32 val = sum > 0.0f ? o / sum : 0.0f;
    const f32 gate = a.qkv_gate[(i64)b * QKV_GATE + GATE_OFF + qh * HD + d];
    a.att[((i64)b * HEADS + qh) * HD + d] = val * sigmoid(gate);
}

// ================================================================ candidate top-16 & bilinear path selector
DEV u64 dm_key_of(f32 v, u32 id) { const u32 u = as_u32(v); return (u64)(u ^ ((u32)((i32)u >> 31) | 0x80000000u)) << 32 | (u32)~id; }
DEV f32 dm_key_score(u64 k) { const u32 u = (u32)(k >> 32); return as_f32(u & 0x80000000u ? u ^ 0x80000000u : ~u); }
DEV u64 dm_max_of(u64 a, u32 hi, u32 lo) { const u64 b = (u64)hi << 32 | lo; return a > b ? a : b; }
template <int M> DEV u64 dm_max_with(u64 k) { return dm_max_of(k, xmask<M>((u32)(k >> 32)), xmask<M>((u32)k)); }

template <int N, class F> DEV void dm_best16(u64 (&r)[2][8], const u64 (&k)[N], F store) {
    u64 last = ~0ull;
#pragma unroll 1
    for (int j = 0; j < PICKS; ++j) {
        u64 m = 0;
#pragma unroll
        for (int i = 0; i < N; ++i) if (k[i] < last && k[i] > m) m = k[i];
        m = dm_max_with<8>(dm_max_with<4>(dm_max_with<2>(dm_max_with<1>(m))));
        m = dm_max_of(m, swap16((u32)(m >> 32)), swap16((u32)m));
        if ((tid() & 31) == 0) r[j & 1][tid() >> 5] = m;
        barrier();
        m = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[j & 1][i] > m) m = r[j & 1][i];
        store(j, m);
        last = m;
    }
}

struct DmPickArgs {
    const f32* logits; u64* seg; u32* cand; f32* unary;
    const f32* gate; const u8* prev_cb; const u8* next_cb;
    u32* host_ids; f32* host_probs; u32* flag;
    u32 anchor, seq; i32 most; i32 pad;
};

// Grid: (SEGS, most), WG(256)
KERNEL WG(256) void dm_top(DmPickArgs a) {
    LDS u64 r[2][8];
    const int g = gid(), t = gidy(), l = tid();
    const f32* v = a.logits + (i64)t * LOGITS;
    u64 k[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int id = g * 8192 + i * 256 + l;
        k[i] = id < VOCAB ? dm_key_of(v[id], id) : 0;
    }
    dm_best16(r, k, [&](int j, u64 m) { if (l == 0) a.seg[((i64)t * SEGS + g) * PICKS + j] = m; });
}

// Grid: (most, 1), WG(256)
KERNEL WG(256) void dm_pick(DmPickArgs a) {
    LDS u64 r[2][8];
    const int t = gid(), l = tid();
    u64 k[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = i * 256 + l;
        k[i] = idx < SEGS * PICKS ? a.seg[(i64)t * SEGS * PICKS + idx] : 0;
    }
    dm_best16(r, k, [&](int j, u64 m) {
        if (l == 0) {
            a.cand[t * PICKS + j] = ~(u32)m;
            a.unary[t * PICKS + j] = dm_key_score(m);
        }
    });
}

// Grid: (1, 1), WG(256). Reads BF16 predecessor/successor codebooks from page-locked RAM.
KERNEL WG(256) void dm_select_bf16(DmPickArgs a) {
    LDS f32 vp[RANK];
    LDS f32 sc[PICKS];
    LDS u32 prev;
    const int l = tid(), wave = l >> 5, lane = l & 31;
    if (l == 0) { prev = a.anchor; a.host_ids[0] = a.anchor; }
    barrier();
#pragma unroll 1
    for (int i = 0; i < a.most; ++i) {
        const u32 ptok = prev;
        const u16 b = ((const u16*)a.prev_cb)[(i64)ptok * RANK + l];
        vp[l] = as_f32((u32)b << 16) * a.gate[(i64)i * RANK + l];
        barrier();
#pragma unroll
        for (int j = wave * 2; j < wave * 2 + 2; ++j) {
            const u32 ctok = a.cand[i * PICKS + j];
            const u16* row = (const u16*)a.next_cb + (i64)ctok * RANK;
            f32 acc = 0.0f;
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                const u16 bb = row[blk * 32 + lane];
                acc += as_f32((u32)bb << 16) * vp[blk * 32 + lane];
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
