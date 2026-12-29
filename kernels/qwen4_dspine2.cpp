// Pyroclast GPU kernels for Qwen4 35B-A3B DSpine2 speculative decoding (RDNA 2, 3, 3.5 and 4, wave32).
// Compiled into qwen4s-{chip}.co and loaded as its own HIP module so kernels/qwen4.cpp stays untouched.
//
// Checkpoint: tencent/Qwen4-35B-A3B-DSpine2-b8 (qsp_minimal_spine: true, causal 5-layer drafter,
// block_size=8, num_proposals=7). Zero draft KV cache and zero draft prefill: reads target QSA KV
// (layers 5..9, target blocks [23, 27, 31, 35, 39]) and target GDN SSM states (gi=26, 29; target
// blocks 34, 38) directly, mapping HF grouped GDN heads to GGUF tiled head order:
//   h_gguf = ((h_hf & 1) << 4) | (h_hf >> 1).
#include "gemm.h"
#include "mulv.h"
#include "sample.h"

extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);

static constexpr int H = 2048;
static constexpr int HEADS = 16;
static constexpr int KV_HEADS = 2;
static constexpr int HD = 256;
static constexpr int ROPE_DIM = 64;
static constexpr int CONVS = H / 16; // 128 groups of 16 channels
static constexpr int GDN_HK = 16;
static constexpr int GDN_HV = 32;
static constexpr int GDN_D = 128;
static constexpr int GDN_KDIM = GDN_HK * GDN_D; // 2048
static constexpr int GDN_VDIM = GDN_HV * GDN_D; // 4096
static constexpr int GDN_KVDIM = GDN_KDIM + GDN_VDIM; // 6144
static constexpr int CORE_K = 8192;
static constexpr int TOP_M = 16;
static constexpr int SPINE_DIM = 512;
static constexpr int SPINE_NH = 8;
static constexpr int SPINE_HD = SPINE_DIM / SPINE_NH; // 64
static constexpr int K_SEL = 2048;
static constexpr int W_LOC = 512;
static constexpr int SPARSE_CAP = K_SEL - W_LOC; // 1536
static constexpr int TOPB = 512;
static constexpr int ATTNS = 10;
static constexpr int ID = 128;
static constexpr int IH = 4;
static constexpr u32 KV_POS = 4096u;
static constexpr int QSA_SPLIT = 8;
static constexpr int MAX_B = 7;

// Pass-1 top-1024 shortlist over target LM head logits (exact radix select from sample.h).
TOP(ds, 1024, 1)

// Exact top-512 block selector for sparse QSA (single workgroup for any nb; used when a > K_SEL).
KERNEL WG(256) void ds_idx_top(TopArgs a) { top_row<512>(a.v, a.out, a.n0); }

// GGUF reorders Qwen4's 32 GDN value heads via _LinearAttentionVReorderBase.
// Target state[ring] stores tiled order (hk = h_gguf % 16); DSpine2 weights use HF grouped order (hk = h_hf / 2).
DEV int ds_h_gguf(int h_hf) { return ((h_hf & 1) << 4) | (h_hf >> 1); }

DEV f32 ds_mean_square(f32 (&red)[8], f32 s, int waves) {
    const int l = tid(), lane = l & 31, wave = l >> 5;
    s = lane_sum<32>(s);
    if (lane == 0) red[wave] = s;
    barrier();
    f32 tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < waves) tot += red[i];
    return tot * (1.0f / H);
}

DEV f32 ds_mean_sq_256(f32 (&red)[8], f32 s) {
    const int l = tid(), lane = l & 31, wave = l >> 5;
    s = lane_sum<32>(s);
    if (lane == 0) red[wave] = s;
    barrier();
    return (red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) * (1.0f / HD);
}

DEV u16 ds_to_bf16(f32 v) { const u32 u = as_u32(v); return (u + 0x7FFFu + ((u >> 16) & 1)) >> 16; }

DEV f32 ds_bf16_f32(u16 b) { return as_f32((u32)b << 16); }

// ================================================================ target KV layout (mirrors kernels/qwen4.cpp byte-for-byte)
enum { DS_KF16 = 0, DS_KNV4 = 1, DS_KQ4 = 2, DS_KI8 = 3 };

static constexpr u32 DS_KV_LAYER = KV_POS * 2u * (2u * KV_HEADS * HD + ID + ID / 4u);
static constexpr u64 DS_KV_BLOCK = (u64)ATTNS * DS_KV_LAYER;

DEV const f16* ds_kv_block_f16(const u8* end, int layer, u32 pos) {
    return (const f16*)(end - ((pos / KV_POS) + 1) * DS_KV_BLOCK + (u64)layer * DS_KV_LAYER);
}
DEV const f16* ds_kv_k_f16(const u8* end, int layer, u32 pos) {
    return ds_kv_block_f16(end, layer, pos) + (pos % KV_POS) * (KV_HEADS * HD);
}
DEV const f16* ds_kv_v4_f16(const u8* end, int layer, u32 pos) {
    return ds_kv_block_f16(end, layer, pos) + KV_POS * KV_HEADS * HD + (pos % KV_POS / 4) * (4 * KV_HEADS * HD);
}
DEV const f16* ds_kv_blk_f16(const u8* end, int layer, u32 blk) {
    return ds_kv_block_f16(end, layer, blk * 4) + KV_POS * (2 * KV_HEADS * HD + ID) + (blk % (KV_POS / 4)) * ID;
}

template <int KV> constexpr int DS_KQ_EL = KV == DS_KI8 ? HD : HD / 2;
template <int KV> constexpr int DS_KQ_HEAD = DS_KQ_EL<KV> + (KV == DS_KI8 ? 8 : 16);
template <int KV> constexpr u32 DS_KQ_LAYER = KV_POS * (2u * KV_HEADS * DS_KQ_HEAD<KV> + 2u * ID + ID / 2u);

template <int KV> DEV const u8* ds_kq_block(const u8* end, int layer, u32 pos) {
    return end - ((pos / KV_POS) + 1) * ((u64)ATTNS * DS_KQ_LAYER<KV>) + (u64)layer * DS_KQ_LAYER<KV>;
}
template <int KV> DEV const u8* ds_kq_k(const u8* end, int layer, u32 pos) {
    return ds_kq_block<KV>(end, layer, pos) + (pos % KV_POS) * (KV_HEADS * DS_KQ_HEAD<KV>);
}
template <int KV> DEV const u8* ds_kq_v4(const u8* end, int layer, u32 pos) {
    return ds_kq_block<KV>(end, layer, pos) + KV_POS * KV_HEADS * DS_KQ_HEAD<KV> + (pos % KV_POS / 4) * (4 * KV_HEADS * DS_KQ_HEAD<KV>);
}
template <int KV> DEV const f16* ds_kv_blk(const u8* end, int layer, u32 blk) {
    if constexpr (KV == DS_KF16) return ds_kv_blk_f16(end, layer, blk);
    else return (const f16*)(ds_kq_block<KV>(end, layer, blk * 4) + KV_POS * (2 * KV_HEADS * DS_KQ_HEAD<KV> + 2 * ID)) + (blk % (KV_POS / 4)) * ID;
}

DEV f32 ds_ue4m3(u32 c) { return c < 8 ? (f32)c * (1.0f / 1024.0f) : as_f32((c << 20) + 0x3B800000u); }

DEV f32 ds_kv4_deq(u8 byte, int hi, f32 sc, bool is_nv4) {
    const u32 m = (hi ? (byte >> 4) : byte) & 15u;
    if (is_nv4) {
        static constexpr f32 MAG[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
        const f32 v = MAG[m & 7u] * sc;
        return (m & 8u) ? -v : v;
    }
    return ((f32)((i32)m - 8)) * sc;
}

template <int KV> DEV f32 ds_read_k(const u8* end, int layer, u32 pos, int kh, int d) {
    if constexpr (KV == DS_KF16) {
        return (f32)ds_kv_k_f16(end, layer, pos)[kh * HD + d];
    } else if constexpr (KV == DS_KI8) {
        const u8* head = ds_kq_k<DS_KI8>(end, layer, pos) + kh * DS_KQ_HEAD<DS_KI8>;
        const f32 q = (f32)((i32)head[d] - 128);
        const f32 sc = (f32)((const f16*)(head + HD))[d >> 6];
        return q * sc;
    } else {
        const u8* head = ds_kq_k<KV>(end, layer, pos) + kh * DS_KQ_HEAD<KV>;
        const int j = (d >> 3) * 4 + (d & 3);
        const int hi = (d >> 2) & 1;
        const f32 sc = KV == DS_KNV4 ? (f32)(f16)ds_ue4m3(head[HD / 2 + (d >> 4)]) : (f32)((const f16*)(head + HD / 2))[d >> 5];
        return ds_kv4_deq(head[j], hi, sc, KV == DS_KNV4);
    }
}

template <int KV> DEV f32 ds_read_v(const u8* end, int layer, u32 pos, int kh, int d) {
    if constexpr (KV == DS_KF16) {
        return (f32)ds_kv_v4_f16(end, layer, pos)[(kh * HD + d) * 4 + (pos & 3)];
    } else if constexpr (KV == DS_KI8) {
        const u8* head = ds_kq_v4<DS_KI8>(end, layer, pos) + kh * (4 * DS_KQ_HEAD<DS_KI8>);
        const int p4 = pos & 3;
        const f32 q = (f32)((i32)head[d * 4 + p4] - 128);
        const f32 sc = (f32)((const f16*)(head + 4 * HD))[(d >> 6) * 4 + p4];
        return q * sc;
    } else {
        const u8* head = ds_kq_v4<KV>(end, layer, pos) + kh * (4 * DS_KQ_HEAD<KV>);
        const int p4 = pos & 3;
        const int j = (d >> 3) * 4 + (d & 3);
        const int hi = (d >> 2) & 1;
        const f32 sc = KV == DS_KNV4 ? (f32)(f16)ds_ue4m3(head[2 * HD + (d >> 4) * 4 + p4]) : (f32)((const f16*)(head + 2 * HD))[(d >> 5) * 4 + p4];
        return ds_kv4_deq(head[j * 4 + p4], hi, sc, KV == DS_KNV4);
    }
}

// Writes a single u32 value asynchronously on the GPU stream (avoids copying stack pointers via copy_h2d).
struct DsSetU32Args { u32* dst; u32 val; };
KERNEL WG(1) void ds_set_u32(DsSetU32Args a) { *a.dst = a.val; }

// ================================================================ target tap capture
// Copies [n, H] (f32 or f16) into dst[(dst_row + t) * H].
struct DsTapArgs { const void* src; f32* dst; i32 src_row, dst_row; };
KERNEL WG(256) void ds_tap_f32(DsTapArgs a) {
    const int t = gid(), l = tid();
    const f32* src = (const f32*)a.src + (i64)(a.src_row + t) * H;
    f32* dst = a.dst + (i64)(a.dst_row + t) * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 256 + l] = src[i * 256 + l];
}
KERNEL WG(256) void ds_tap_f16(DsTapArgs a) {
    const int t = gid(), l = tid();
    const f16* src = (const f16*)a.src + (i64)(a.src_row + t) * H;
    f32* dst = a.dst + (i64)(a.dst_row + t) * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 256 + l] = (f32)src[i * 256 + l];
}

// Copies [n, 512] f32 indexer queries into dst[(dst_row + t) * 512].
struct DsTapIqArgs { const f32* src; f32* dst; i32 src_row, dst_row; };
KERNEL WG(256) void ds_tap_iq(DsTapIqArgs a) {
    const int t = gid(), l = tid();
    const f32* src = a.src + (i64)(a.src_row + t) * 512;
    f32* dst = a.dst + (i64)(a.dst_row + t) * 512;
    dst[l] = src[l];
    dst[256 + l] = src[256 + l];
}

// Commits staged decode taps for `used` accepted tokens starting at `base_row`:
// - slot.aux[5][H], slot.h_prev[H], slot.qsa_iq[5][512] <- row (base_row + used - 1)
// - slot.gdn_bnd[2][3][H] <- shifted left by min(3, used), then last min(3, used) rows appended.
struct DsCommitArgs {
    const f32* st_aux; const f32* st_h; const f32* st_bnd; const f32* st_iq;
    f32* aux; f32* h_prev; f32* bnd; f32* iq;
    i32 base_row, used, vt;
};
// Grid: (12, 1), WG(256):
//   gid 0..4: aux[gid]
//   gid 5:    h_prev
//   gid 6..7: gdn_bnd[gid-6] (3 rows shift)
//   gid 8..11: qsa_iq (gid 8 handles all 5 layers x 512)
KERNEL WG(256) void ds_commit(DsCommitArgs a) {
    const int g = gid(), l = tid();
    const int anc = a.base_row + a.used - 1;
    if (g < 5) {
        const f32* src = a.st_aux + ((i64)g * a.vt + anc) * H;
        f32* dst = a.aux + (i64)g * H;
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i * 256 + l] = src[i * 256 + l];
    } else if (g == 5) {
        const f32* src = a.st_h + (i64)anc * H;
        f32* dst = a.h_prev;
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i * 256 + l] = src[i * 256 + l];
    } else if (g < 8) {
        const int s = g - 6;
        const int k = a.used < 3 ? a.used : 3;
        const f32* st = a.st_bnd + (i64)s * a.vt * H;
        f32* dst = a.bnd + (i64)s * 3 * H;
        // Shift old rows left safely into registers first
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = i * 256 + l;
            f32 old[3];
            old[0] = dst[0 * H + c];
            old[1] = dst[1 * H + c];
            old[2] = dst[2 * H + c];
            f32 out[3];
            for (int r = 0; r < 3; ++r) {
                if (r < 3 - k) out[r] = old[r + k];
                else {
                    const int src_row = a.base_row + a.used - (3 - r);
                    out[r] = st[(i64)src_row * H + c];
                }
            }
            dst[0 * H + c] = out[0];
            dst[1 * H + c] = out[1];
            dst[2 * H + c] = out[2];
        }
    } else if (g == 8) {
        for (int li = 0; li < 5; ++li) {
            const f32* src = a.st_iq + ((i64)li * a.vt + anc) * 512;
            f32* dst = a.iq + (i64)li * 512;
            dst[l] = src[l];
            dst[256 + l] = src[256 + l];
        }
    }
}

// Shifts k (1..=3) prefill rows [src_len - k .. src_len] of src into slot.gdn_bnd[s][0..3][H].
struct DsShiftBndArgs { const f32* src; f32* dst; i32 s, k; };
KERNEL WG(256) void ds_shift_bnd(DsShiftBndArgs a) {
    const int l = tid();
    f32* dst = a.dst + (i64)a.s * 3 * H;
    const int k = a.k < 3 ? a.k : 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l;
        f32 old[3] = { dst[c], dst[H + c], dst[2 * H + c] };
        f32 out[3];
        for (int r = 0; r < 3; ++r) {
            if (r < 3 - k) out[r] = old[r + k];
            else out[r] = a.src[(i64)(r - (3 - k)) * H + c];
        }
        dst[c] = out[0];
        dst[H + c] = out[1];
        dst[2 * H + c] = out[2];
    }
}

// ================================================================ BF16 matrix-vector products (T <= 4, zero spills)
struct DsMulArgs { const u8* w; const f32* x; f32* y; i32 in_stride, out_stride, n; };

template <int T, int NW, int RW>
DEV void ds_mul_bf16(const DsMulArgs& a) {
    constexpr int K = NW * 1024;
    LDS f32 part[NW][RW][T];
    const int l = tid(), lane = l & 31, wave = l >> 5, blk = wave * 32 + lane;
    const i64 r0 = (i64)gid() * RW;
    f32 xr[T][32];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const f32x4* xp = (const f32x4*)(a.x + (i64)t * a.in_stride + blk * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32x4 v = xp[i];
            xr[t][i * 4 + 0] = v.x; xr[t][i * 4 + 1] = v.y;
            xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
        }
    }
#pragma unroll 1
    for (int r = 0; r < RW; ++r) {
        const i64 row = r0 + r;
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

template <int T, int LPR, int RW>
DEV void ds_mul_bf16_small(const DsMulArgs& a) {
    constexpr int K = LPR * 32;
    constexpr int RPP = 32 / LPR;
    const int lane = tid(), blk = lane & (LPR - 1), ri = lane / LPR;
    const i64 r0 = (i64)gid() * RW;
    f32 xr[T][32];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const f32x4* xp = (const f32x4*)(a.x + (i64)t * a.in_stride + blk * 32);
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
            if (blk == 0 && row < a.n) a.y[(i64)t * a.out_stride + row] = v;
        }
    }
}

#define DS_MUL_T(T)                                                                    \
    KERNEL WG(32) void ds_mul_256_t##T(DsMulArgs a) { ds_mul_bf16_small<T, 8, 4>(a); } \
    KERNEL WG(32) void ds_mul_512_t##T(DsMulArgs a) { ds_mul_bf16_small<T, 16, 4>(a); }\
    KERNEL WG(64) void ds_mul_2048_t##T(DsMulArgs a) { ds_mul_bf16<T, 2, 4>(a); }      \
    KERNEL WG(128) void ds_mul_4096_t##T(DsMulArgs a) { ds_mul_bf16<T, 4, 4>(a); }     \
    KERNEL WG(192) void ds_mul_6144_t##T(DsMulArgs a) { ds_mul_bf16<T, 6, 4>(a); }
DS_MUL_T(1) DS_MUL_T(2) DS_MUL_T(3) DS_MUL_T(4)

KERNEL WG(320) void ds_mul_10240_t1(DsMulArgs a) { ds_mul_bf16<1, 10, 4>(a); }
KERNEL WG(384) void ds_mul_12288_t1(DsMulArgs a) { ds_mul_bf16<1, 12, 4>(a); }

// ================================================================ norms, entry, conv2, swiglu
struct DsNormArgs { const f32* x; const u16* w; f32* y; i32 stride_in, stride_out; f32 eps; };
KERNEL WG(256) void ds_norm(DsNormArgs a) {
    LDS f32 red[8];
    const int t = gid(), l = tid();
    const f32* x = a.x + (i64)t * a.stride_in;
    f32* y = a.y + (i64)t * a.stride_out;
    f32 v[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = x[i * 256 + l]; s += v[i] * v[i]; }
    const f32 k = rsqrt(ds_mean_square(red, s, 8) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i * 256 + l] = v[i] * k * ds_bf16_f32(a.w[i * 256 + l]);
}

// Entry step 1: aux_cat[5*H] = concat rms(aux[i], aux_norm_w[i]); taps6[6*H] = [aux[0..5], h_prev]
struct DsAuxArgs { const f32* aux; const f32* h_prev; const u16* nw; f32* aux_cat; f32* taps6; f32 eps; i32 valid; };
KERNEL WG(256) void ds_aux5_norm(DsAuxArgs a) {
    LDS f32 red[8];
    const int g = gid(), l = tid();
    if (g == 5) {
        f32* d = a.taps6 + 5 * H;
#pragma unroll
        for (int i = 0; i < 8; ++i) d[i * 256 + l] = a.valid ? a.h_prev[i * 256 + l] : 0.0f;
        return;
    }
    const f32* x = a.aux + (i64)g * H;
    f32* c = a.aux_cat + (i64)g * H;
    f32* t6 = a.taps6 + (i64)g * H;
    const u16* w = a.nw + (i64)g * H;
    f32 v[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = a.valid ? x[i * 256 + l] : 0.0f; t6[i * 256 + l] = v[i]; s += v[i] * v[i]; }
    const f32 k = rsqrt(ds_mean_square(red, s, 8) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i * 256 + l] = a.valid ? v[i] * k * ds_bf16_f32(w[i * 256 + l]) : 0.0f;
}

struct DsSiluArgs { f32* x; i32 n; };
KERNEL WG(256) void ds_silu_ip(DsSiluArgs a) {
    const int i = gid() * 256 + tid();
    if (i < a.n) a.x[i] = silu(a.x[i]);
}

// Entry step 2: raw_e = emb_st[0..H] (stream 0 of d_embed stride 4*H); h_fused = h_prev + aux_delta;
// mtp_cat = [rms(raw_e, mtp_ew), rms(h_fused, mtp_hw)]; si_cat = [rms(raw_e, si_ew), rms(h_fused, si_hw)];
// anc_rms = sqrt(max(mean(raw_e^2), 1e-6))
struct DsEntryFuseArgs {
    const f32* emb_st; const f32* h_prev; const f32* aux_delta;
    const u16* mtp_ew; const u16* mtp_hw; const u16* si_ew; const u16* si_hw;
    f32* raw_e; f32* mtp_cat; f32* si_cat; f32* anc_rms;
    f32 eps; i32 valid;
};
KERNEL WG(256) void ds_entry_fuse(DsEntryFuseArgs a) {
    LDS f32 red[8];
    const int l = tid();
    f32 ev[8], hv[8], es = 0.0f, hs = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l;
        ev[i] = a.emb_st[c];
        a.raw_e[c] = ev[i];
        es += ev[i] * ev[i];
        hv[i] = a.h_prev[c] + a.aux_delta[c];
        hs += hv[i] * hv[i];
    }
    const f32 e_ms = ds_mean_square(red, es, 8);
    const f32 ek = rsqrt(e_ms + a.eps);
    barrier();
    const f32 h_ms = ds_mean_square(red, hs, 8);
    const f32 hk = rsqrt(h_ms + a.eps);
    if (l == 0) *a.anc_rms = __builtin_sqrtf(e_ms > 1e-6f ? e_ms : 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l;
        a.mtp_cat[c] = ev[i] * ek * ds_bf16_f32(a.mtp_ew[c]);
        a.si_cat[c] = ev[i] * ek * ds_bf16_f32(a.si_ew[c]);
        a.mtp_cat[H + c] = a.valid ? hv[i] * hk * ds_bf16_f32(a.mtp_hw[c]) : 0.0f;
        a.si_cat[H + c] = a.valid ? hv[i] * hk * ds_bf16_f32(a.si_hw[c]) : 0.0f;
    }
}

// Entry step 3: raw_ctx[l, c] = base_ctx[c] + sum_{k=0..5} probs_5x6[l, k] * taps6[k, c]; ctx5[l] = rms(raw_ctx[l], ctx_norm_w)
struct DsCtxFuseArgs { const f32* base_ctx; const f32* taps6; const f32* probs; const u16* nw; f32* ctx5; f32 eps; };
KERNEL WG(256) void ds_ctx_fuse(DsCtxFuseArgs a) {
    LDS f32 red[8];
    const int li = gid(), l = tid();
    const f32* p = a.probs + li * 6;
    f32 v[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l;
        f32 r = a.base_ctx[c];
#pragma unroll
        for (int k = 0; k < 6; ++k) r += p[k] * a.taps6[(i64)k * H + c];
        v[i] = r;
        s += r * r;
    }
    const f32 k = rsqrt(ds_mean_square(red, s, 8) + a.eps);
    f32* out = a.ctx5 + (i64)li * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l;
        out[c] = v[i] * k * ds_bf16_f32(a.nw[c]);
    }
}

// Entry step 4: assemble h[0..B] = [raw_e + mtp_delta, anc_rms * (si_embed[j] + tail_delta[j])] + ctx_delta[0]
struct DsAssembleArgs {
    const f32* raw_e; const f32* mtp_delta; const f32* anc_rms;
    const u16* si_embed; const f32* tail_delta; const f32* ctx_delta0;
    f32* h; i32 valid;
};
KERNEL WG(256) void ds_slot_assemble(DsAssembleArgs a) {
    const int b = gid(), l = tid();
    const f32 rms = *a.anc_rms;
    f32* out = a.h + (i64)b * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l;
        f32 v;
        if (b == 0) v = a.valid ? (a.raw_e[c] + a.mtp_delta[c]) : a.raw_e[c];
        else v = rms * (ds_bf16_f32(a.si_embed[(i64)(b - 1) * H + c]) + a.tail_delta[(i64)(b - 1) * H + c]);
        if (a.valid) v += a.ctx_delta0[c];
        out[c] = v;
    }
}

// Grouped 2-tap causal conv:
// mode=0 (prep): y[t][c] = (base[0,c] + ak[t,g]) * x[t][c] + (t>0 ? (base[1,c] + ak[t,128+g]) * x[t-1][c] : 0)
// mode=1 (finish): res[t][c] += (base[2,c] + ak[t,256+g]) * x[t][c] + (t>0 ? (base[3,c] + ak[t,384+g]) * x[t-1][c] : 0)
struct DsConv2Args { const f32* x; const f32* ak; const u16* base; f32* y; i32 finish; };
KERNEL WG(256) void ds_conv2(DsConv2Args a) {
    const int t = gid(), l = tid();
    const f32* ak = a.ak + (i64)t * 512 + (a.finish ? 256 : 0);
    const u16* b0 = a.base + (a.finish ? 2 * H : 0);
    const u16* b1 = b0 + H;
    const f32* x0 = a.x + (i64)t * H;
    const f32* x1 = a.x + (i64)(t - 1) * H;
    f32* out = a.y + (i64)t * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l, g = c >> 4;
        f32 v = (ds_bf16_f32(b0[c]) + ak[g]) * x0[c];
        if (t > 0) v += (ds_bf16_f32(b1[c]) + ak[CONVS + g]) * x1[c];
        if (a.finish) out[c] += v;
        else out[c] = v;
    }
}

struct DsSwigluArgs { const f32* g; const f32* u; f32* y; i32 n, stride_g, stride_u, stride_y; };
KERNEL WG(256) void ds_swiglu(DsSwigluArgs a) {
    const int t = gid(), i = gidy() * 256 + tid();
    if (i < a.n) a.y[(i64)t * a.stride_y + i] = silu(a.g[(i64)t * a.stride_g + i]) * a.u[(i64)t * a.stride_u + i];
}

struct DsAddArgs { f32* dst; const f32* src; i32 n, dst_stride, src_stride, bcast_src; };
KERNEL WG(256) void ds_add(DsAddArgs a) {
    const int t = gid(), i = gidy() * 256 + tid();
    if (i < a.n) a.dst[(i64)t * a.dst_stride + i] += a.src[(i64)(a.bcast_src ? 0 : t) * a.src_stride + i];
}

// ================================================================ QSA shared-KV reader
// QSA prep: q_raw_gate [B, 16, 512] -> q_out [B, 16, 256], k_raw [B, 2, 256] -> k_out [B, 2, 256].
// ONLY q_norm, k_norm, and q_scale are zero-centered (1.0 + w). Partial NeoX RoPE over first 64 dims.
struct DsQsaPrepArgs {
    const f32* qg; const f32* k; const u16* qn; const u16* kn; const u16* qs; const f32* rot;
    f32* q_out; f32* k_out; i32 pos; i32 shift; f32 eps;
};
DEV void ds_turn(const f32* rot, u32 pos, int i, f32& c, f32& s) {
    const f32* a = rot + ((pos & 1023) * 32 + i) * 2;
    const f32* b = rot + ((1024 + (pos >> 10)) * 32 + i) * 2;
    c = a[0] * b[0] - a[1] * b[1];
    s = a[0] * b[1] + a[1] * b[0];
}
KERNEL WG(256) void ds_qsa_prep(DsQsaPrepArgs a) {
    LDS f32 red[8];
    LDS f32 first[64];
    const int g = gid(), b = gidy(), l = tid();
    const bool is_q = g < HEADS;
    const int h = is_q ? g : (g - HEADS);
    const f32* src = is_q ? (a.qg + ((i64)b * HEADS + h) * 512) : (a.k + ((i64)b * KV_HEADS + h) * HD);
    const f32 x = src[l];
    const f32 r = rsqrt(ds_mean_sq_256(red, x * x) + a.eps);
    f32 v = x * r * (1.0f + ds_bf16_f32((is_q ? a.qn : a.kn)[l]));
    if (l < ROPE_DIM) first[l] = v;
    barrier();
    if (l < ROPE_DIM) {
        f32 c, s;
        const int p = a.pos + b - a.shift;
        ds_turn(a.rot, p >= 0 ? (u32)p : 0u, l & 31, c, s);
        const f32 p0 = first[l & 31], p1 = first[32 + (l & 31)];
        v = l < 32 ? (p0 * c - p1 * s) : (p0 * s + p1 * c);
    }
    if (is_q) {
        v *= (1.0f + ds_bf16_f32(a.qs[h * HD + l])) * (1.0f / 16.0f);
        a.q_out[((i64)b * HEADS + h) * HD + l] = v;
    } else {
        a.k_out[((i64)b * KV_HEADS + h) * HD + l] = v;
    }
}

// Scores nb = a / 4 blocks using target's kv_blk and captured qsa_iq[li] (already scaled by 1/sqrt(128)).
struct DsIdxScoreArgs { const u8* kv_end; const f32* iq; f32* score; i32 layer, nb; };
template <int KV> DEV void ds_qsa_idx_score_impl(const DsIdxScoreArgs& a) {
    const int lane = tid(), b = gid() * 16 + (lane >> 4), sub = lane & 15;
    if (b >= a.nb) return;
    const f16* bk = ds_kv_blk<KV>(a.kv_end, a.layer, (u32)b) + sub * 8;
    const f16x8 kv = *(const f16x8*)bk;
    f32 s = 0.0f;
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        const f32* q = a.iq + h * ID + sub * 8;
        f32 d = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) d += q[i] * (f32)kv[i];
        d = lane_sum<16>(d);
        if (d > 0.0f) s += d;
    }
    if (sub == 0) a.score[b] = s;
}
KERNEL WG(256) void ds_qsa_idx_score_f16(DsIdxScoreArgs a) { ds_qsa_idx_score_impl<DS_KF16>(a); }
KERNEL WG(256) void ds_qsa_idx_score_nv4(DsIdxScoreArgs a) { ds_qsa_idx_score_impl<DS_KNV4>(a); }
KERNEL WG(256) void ds_qsa_idx_score_q4(DsIdxScoreArgs a) { ds_qsa_idx_score_impl<DS_KQ4>(a); }
KERNEL WG(256) void ds_qsa_idx_score_i8(DsIdxScoreArgs a) { ds_qsa_idx_score_impl<DS_KI8>(a); }

// Given top-512 block indices from ds_idx_top, sorts them descending by (score[b], -b),
// expands each to 4 positions, keeps the first 1536 positions < a - 512, and appends a - 512 .. a.
struct DsQsaPackArgs { const f32* score; const i32* top_blk; i32* sel_pos; i32* sel_len; i32 a, nb; };
KERNEL WG(512) void ds_qsa_pack(DsQsaPackArgs arg) {
    LDS f32 sc[TOPB];
    LDS i32 id[TOPB];
    const int l = tid();
    const int kb = arg.nb < TOPB ? arg.nb : TOPB;
    if (l < kb) { const i32 b = arg.top_blk[l]; sc[l] = arg.score[b]; id[l] = b; }
    else { sc[l] = -__builtin_inff(); id[l] = 0x7FFFFFFF; }
    barrier();
    // Bitonic sort descending by sc, ascending by id on tie (512 elements).
    for (int k = 2; k <= TOPB; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = l ^ j;
            if (ixj > l) {
                const bool desc = (l & k) == 0;
                const bool swap_cond = desc
                    ? (sc[l] < sc[ixj] || (sc[l] == sc[ixj] && id[l] > id[ixj]))
                    : (sc[l] > sc[ixj] || (sc[l] == sc[ixj] && id[l] < id[ixj]));
                if (swap_cond) {
                    const f32 ts = sc[l]; sc[l] = sc[ixj]; sc[ixj] = ts;
                    const i32 ti = id[l]; id[l] = id[ixj]; id[ixj] = ti;
                }
            }
            barrier();
        }
    }
    if (l == 0) {
        const i32 tail_start = arg.a - W_LOC;
        int n = 0;
        for (int i = 0; i < kb && n < SPARSE_CAP; ++i) {
            const i32 b = id[i];
            for (int r = 0; r < 4 && n < SPARSE_CAP; ++r) {
                const i32 p = b * 4 + r;
                if (p < tail_start) arg.sel_pos[n++] = p;
            }
        }
        for (i32 p = tail_start; p < arg.a; ++p) arg.sel_pos[n++] = p;
        *arg.sel_len = n;
    }
}

// Split-K prefix attention over target KV cache (n_pre <= 2048).
// Grid: (HEADS * QSA_SPLIT, B), WG(256): one thread per head dim d.
struct DsQsaAttnArgs {
    const f32* q; const u8* kv_end; const i32* sel_pos; const i32* sel_len;
    f32* part_o; f32* part_ml; i32 layer, n_pre_direct;
};
template <int KV> DEV void ds_qsa_split_impl(const DsQsaAttnArgs& a) {
    LDS f32 red[8];
    const int qh = gid() % HEADS, sp = gid() / HEADS, b = gidy(), d = tid();
    const int kh = qh >> 3; // 16Q / 2KV = 8
    const int n_pre = a.sel_pos ? *a.sel_len : a.n_pre_direct;
    const int chunk = (n_pre + QSA_SPLIT - 1) / QSA_SPLIT;
    const int i0 = sp * chunk;
    const int i1 = i0 + chunk < n_pre ? i0 + chunk : n_pre;
    const i64 out_idx = ((i64)b * HEADS + qh) * QSA_SPLIT + sp;
    if (i0 >= i1) {
        if (d == 0) { a.part_ml[out_idx * 2] = -__builtin_inff(); a.part_ml[out_idx * 2 + 1] = 0.0f; }
        a.part_o[out_idx * HD + d] = 0.0f;
        return;
    }
    const f32 qd = a.q[((i64)b * HEADS + qh) * HD + d];
    f32 m = -__builtin_inff(), sum = 0.0f, acc = 0.0f;
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.sel_pos ? (u32)a.sel_pos[i] : (u32)i;
        const f32 kd = ds_read_k<KV>(a.kv_end, a.layer, p, kh, d);
        f32 s = lane_sum<32>(qd * kd);
        if ((d & 31) == 0) red[d >> 5] = s;
        barrier();
        const f32 dot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
        barrier();
        const f32 vd = ds_read_v<KV>(a.kv_end, a.layer, p, kh, d);
        if (dot > m) {
            const f32 alpha = __ocml_exp_f32(m - dot);
            acc = acc * alpha + vd;
            sum = sum * alpha + 1.0f;
            m = dot;
        } else {
            const f32 w = __ocml_exp_f32(dot - m);
            acc += w * vd;
            sum += w;
        }
    }
    if (d == 0) { a.part_ml[out_idx * 2] = m; a.part_ml[out_idx * 2 + 1] = sum; }
    a.part_o[out_idx * HD + d] = acc;
}
KERNEL WG(256) void ds_qsa_split_f16(DsQsaAttnArgs a) { ds_qsa_split_impl<DS_KF16>(a); }
KERNEL WG(256) void ds_qsa_split_nv4(DsQsaAttnArgs a) { ds_qsa_split_impl<DS_KNV4>(a); }
KERNEL WG(256) void ds_qsa_split_q4(DsQsaAttnArgs a) { ds_qsa_split_impl<DS_KQ4>(a); }
KERNEL WG(256) void ds_qsa_split_i8(DsQsaAttnArgs a) { ds_qsa_split_impl<DS_KI8>(a); }

// Merges QSA prefix splits with causal block attention (0..=b) and sink_logits[qh], then multiplies by sigmoid(gate).
// Grid: (HEADS, B), WG(256): one thread per d.
struct DsQsaMergeArgs {
    const f32* q; const f32* k_blk; const f32* v_blk; const f32* qg; const f32* sink;
    const f32* part_o; const f32* part_ml; f32* ao_heads; i32 has_pre;
};
KERNEL WG(256) void ds_qsa_merge(DsQsaMergeArgs a) {
    LDS f32 red[8];
    const int qh = gid(), b = gidy(), d = tid();
    const int kh = qh >> 3;
    const f32 qd = a.q[((i64)b * HEADS + qh) * HD + d];
    f32 m = a.sink[qh];
    f32 sum = 1.0f;
    f32 acc = 0.0f;
    // Merge prefix splits
    if (a.has_pre) {
        const i64 base = ((i64)b * HEADS + qh) * QSA_SPLIT;
        for (int s = 0; s < QSA_SPLIT; ++s) {
            const f32 ms = a.part_ml[(base + s) * 2];
            const f32 ss = a.part_ml[(base + s) * 2 + 1];
            if (ss <= 0.0f) continue;
            const f32 os = a.part_o[(base + s) * HD + d];
            if (ms > m) {
                const f32 al = __ocml_exp_f32(m - ms);
                acc = acc * al + os;
                sum = sum * al + ss;
                m = ms;
            } else {
                const f32 al = __ocml_exp_f32(ms - m);
                acc += os * al;
                sum += ss * al;
            }
        }
    }
    // Causal block attention over j = 0..=b (q is already scaled by 1/16)
    for (int j = 0; j <= b; ++j) {
        const f32 kd = a.k_blk[((i64)j * KV_HEADS + kh) * HD + d];
        f32 s = lane_sum<32>(qd * kd);
        if ((d & 31) == 0) red[d >> 5] = s;
        barrier();
        const f32 dot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
        barrier();
        const f32 vd = a.v_blk[((i64)j * KV_HEADS + kh) * HD + d];
        if (dot > m) {
            const f32 al = __ocml_exp_f32(m - dot);
            acc = acc * al + vd;
            sum = sum * al + 1.0f;
            m = dot;
        } else {
            const f32 w = __ocml_exp_f32(dot - m);
            acc += w * vd;
            sum += w;
        }
    }
    const f32 gate = a.qg[((i64)b * HEADS + qh) * 512 + 256 + d];
    a.ao_heads[((i64)b * HEADS + qh) * HD + d] = (acc / sum) * sigmoid(gate);
}

// ================================================================ GDN reader (layers 2: readonly, 3/4: inblock_wy)
// 4-tap causal conv over [bnd(3), cur(B)] with bnd_len zero-padding, SiLU, optional L2 norm (128-dim per head).
// Grid: (C / 256, 1), WG(256).
struct DsGdnConvArgs {
    const f32* bnd; const f32* cur; const f32* conv_w; f32* out;
    i32 C, bnd_len, B, stride_bnd, stride_cur, stride_out, off_bnd, off_cur, off_out;
};
KERNEL WG(256) void ds_gdn_conv4(DsGdnConvArgs a) {
    const int c = gid() * 256 + tid();
    if (c >= a.C) return;
    const f32* w = a.conv_w + (i64)c * 4;
    auto at = [&](int idx) -> f32 {
        // idx in [0, 3 + B)
        if (idx < 3) {
            if (idx < 3 - a.bnd_len) return 0.0f;
            return a.bnd[(i64)idx * a.stride_bnd + a.off_bnd + c];
        }
        return a.cur[(i64)(idx - 3) * a.stride_cur + a.off_cur + c];
    };
    for (int t = 0; t < a.B; ++t) {
        const f32 v = w[0] * at(t) + w[1] * at(t + 1) + w[2] * at(t + 2) + w[3] * at(t + 3);
        a.out[(i64)t * a.stride_out + a.off_out + c] = silu(v);
    }
}

// L2-normalizes GDN q or k heads [B, 16, 128] in place: x *= rsqrt(sum(x^2) + 1e-6).
struct DsL2Args { f32* x; i32 stride; };
KERNEL WG(32) void ds_gdn_l2(DsL2Args a) {
    const int h = gid(), t = gidy(), lane = tid();
    f32x4* p = (f32x4*)(a.x + (i64)t * a.stride + h * GDN_D + lane * 4);
    const f32x4 v = *p;
    const f32 s = lane_sum<32>(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const f32 k = rsqrt(s + 1e-6f);
    *p = v * k;
}

// Readonly GDN reader (layer 2): o[t, h_hf, v] = (q[t, h_hf/2] . S[h_gguf, v]) * (1/sqrt(128))
// Grid: (GDN_HV, B), WG(128): 1 thread per Dv=128 output channel.
struct DsGdnReadArgs {
    const f32* q; const f32* ssm; const f32* z; const f32* norm_w; f32* out;
    i32 valid; f32 eps;
};
KERNEL WG(128) void ds_gdn_readonly(DsGdnReadArgs a) {
    LDS f32 red[4];
    const int h_hf = gid(), t = gidy(), v = tid();
    const int hk = h_hf >> 1;
    const int h_gguf = ds_h_gguf(h_hf);
    f32 o = 0.0f;
    if (a.valid) {
        const f32* qp = a.q + ((i64)t * GDN_HK + hk) * GDN_D;
        const f32* sr = a.ssm + ((i64)h_gguf * GDN_D + v) * GDN_D;
        f32 acc = 0.0f;
#pragma unroll 4
        for (int k = 0; k < GDN_D; ++k) acc += qp[k] * sr[k];
        o = acc * 0.08838834764831845f; // 1/sqrt(128)
    }
    f32 s = lane_sum<32>(o * o);
    if ((v & 31) == 0) red[v >> 5] = s;
    barrier();
    const f32 inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / GDN_D) + a.eps);
    const f32 z = a.z[((i64)t * GDN_HV + h_hf) * GDN_D + v];
    a.out[((i64)t * GDN_HV + h_hf) * GDN_D + v] = o * inv * a.norm_w[v] * sigmoid(z);
}

// In-block WY GDN reader (layers 3 & 4): exact B<=7 Neumann inverse ((I-L)(I+L^2))(I+L^4).
// Reads target SSM state with HF->GGUF head mapping h_gguf = ((h_hf & 1) << 4) | (h_hf >> 1).
// Grid: (GDN_HV, 1), WG(128): 1 thread per Dv=128 output channel.
struct DsGdnWyArgs {
    const f32* q; const f32* k; const f32* v;
    const f32* ga; const f32* gb; const f32* a_log; const f32* dt_bias;
    const f32* ssm; const f32* z; const f32* norm_w; f32* out;
    i32 B, valid, stride_q, stride_k, stride_v; f32 eps;
};
KERNEL WG(128) void ds_gdn_wy(DsGdnWyArgs a) {
    LDS f32 cg[MAX_B];
    LDS f32 ecg[MAX_B];
    LDS f32 beta[MAX_B];
    LDS f32 pd[MAX_B][MAX_B];
    LDS f32 qkT[MAX_B][MAX_B];
    LDS f32 L[MAX_B][MAX_B];
    LDS f32 L2[MAX_B][MAX_B];
    LDS f32 T1[MAX_B][MAX_B];
    LDS f32 T2[MAX_B][MAX_B];
    LDS f32 T3[MAX_B][MAX_B];
    LDS f32 inv[MAX_B][MAX_B];
    LDS f32 red[4];

    const int h_hf = gid(), dv = tid();
    const int hk = h_hf >> 1;
    const int h_gguf = ds_h_gguf(h_hf);
    const int B = a.B;
    const f32 scale = 0.08838834764831845f; // 1/sqrt(128)

    if (dv == 0) {
        const f32 neg_exp_a = -__ocml_exp_f32(a.a_log[h_hf]);
        const f32 dtb = a.dt_bias[h_hf];
        f32 sum_g = 0.0f;
        for (int t = 0; t < B; ++t) {
            const f32 gg = neg_exp_a * softplus(a.ga[t * GDN_HV + h_hf] + dtb);
            sum_g += gg;
            cg[t] = sum_g;
            ecg[t] = __ocml_exp_f32(sum_g);
            beta[t] = sigmoid(a.gb[t * GDN_HV + h_hf]);
        }
    }
    barrier();

    // Compute kkT, qkT, pd, L for (t, i) with dv < B*B
    if (dv < B * B) {
        const int t = dv / B, i = dv % B;
        const f32* kt = a.k + (i64)t * a.stride_k + hk * GDN_D;
        const f32* ki = a.k + (i64)i * a.stride_k + hk * GDN_D;
        const f32* qt = a.q + (i64)t * a.stride_q + hk * GDN_D;
        f32 kk = 0.0f, qk = 0.0f;
        for (int c = 0; c < GDN_D; ++c) {
            kk += kt[c] * ki[c];
            qk += qt[c] * ki[c];
        }
        const f32 p = t > i ? __ocml_exp_f32(cg[t] - cg[i]) : 0.0f;
        pd[t][i] = p;
        qkT[t][i] = qk * scale;
        L[t][i] = kk * beta[t] * p;
    }
    barrier();

    // L2 = L @ L
    if (dv < B * B) {
        const int t = dv / B, i = dv % B;
        f32 s = 0.0f;
        for (int m = 0; m < B; ++m) s += L[t][m] * L[m][i];
        L2[t][i] = s;
        T1[t][i] = (t == i ? 1.0f : 0.0f) - L[t][i];
        T2[t][i] = (t == i ? 1.0f : 0.0f) + s;
    }
    barrier();

    // T3 = T1 @ T2 = (I - L)(I + L^2); also L4 = L2 @ L2 in inv temporarily
    if (dv < B * B) {
        const int t = dv / B, i = dv % B;
        f32 s3 = 0.0f, s4 = 0.0f;
        for (int m = 0; m < B; ++m) {
            s3 += T1[t][m] * T2[m][i];
            s4 += L2[t][m] * L2[m][i];
        }
        T3[t][i] = s3;
        L[t][i] = (t == i ? 1.0f : 0.0f) + s4; // I + L^4
    }
    barrier();

    // inv = T3 @ (I + L^4)
    if (dv < B * B) {
        const int t = dv / B, i = dv % B;
        f32 s = 0.0f;
        for (int m = 0; m < B; ++m) s += T3[t][m] * L[m][i];
        inv[t][i] = s;
    }
    barrier();

    // Per-channel dv: read target SSM row sr[0..128], compute r_q, r_k, rhs, delta, intra, o.
    // All inner loops over t use compile-time MAX_B with `if (t < B)` so arrays stay in registers.
    f32 r_q[MAX_B], r_k[MAX_B];
#pragma unroll
    for (int t = 0; t < MAX_B; ++t) { r_q[t] = 0.0f; r_k[t] = 0.0f; }
    if (a.valid) {
        const f32* sr = a.ssm + ((i64)h_gguf * GDN_D + dv) * GDN_D;
        for (int c = 0; c < GDN_D; ++c) {
            const f32 sv = sr[c];
#pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    r_q[t] += a.q[(i64)t * a.stride_q + hk * GDN_D + c] * sv;
                    r_k[t] += a.k[(i64)t * a.stride_k + hk * GDN_D + c] * sv;
                }
            }
        }
    }

    f32 rhs[MAX_B], delta[MAX_B];
#pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            const f32 vt = a.v[(i64)t * a.stride_v + h_hf * GDN_D + dv];
            rhs[t] = (vt - r_k[t] * ecg[t]) * beta[t];
        } else {
            rhs[t] = 0.0f;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        f32 s = 0.0f;
        if (t < B) {
#pragma unroll
            for (int m = 0; m < MAX_B; ++m) if (m < B) s += inv[t][m] * rhs[m];
        }
        delta[t] = s;
    }
    for (int t = 0; t < B; ++t) {
        f32 intra = 0.0f;
#pragma unroll
        for (int m = 0; m < MAX_B; ++m) {
            if (m < B) {
                const f32 p = pd[t][m] + (t == m ? 1.0f : 0.0f);
                intra += (qkT[t][m] * p) * delta[m];
            }
        }
        f32 rq_t = 0.0f;
#pragma unroll
        for (int m = 0; m < MAX_B; ++m) if (m == t) rq_t = r_q[m];
        const f32 o = rq_t * scale * ecg[t] + intra;
        f32 s = lane_sum<32>(o * o);
        if ((dv & 31) == 0) red[dv >> 5] = s;
        barrier();
        const f32 r = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / GDN_D) + a.eps);
        barrier();
        const f32 z = a.z[((i64)t * GDN_HV + h_hf) * GDN_D + dv];
        a.out[((i64)t * GDN_HV + h_hf) * GDN_D + dv] = o * r * a.norm_w[dv] * sigmoid(z);
    }
}

// ================================================================ QSP bridge (minimal spine: core-8192 top-16)
// For each row b in 0..B-2: finds top-16 of logits[b, 0..8192], computes p = softmax(top16 * beta),
// and writes e_in[b+1] = sum_m p[m] * emb_core[id[m]]. Also copies raw_e -> e_in[0].
// Grid: (B, 1), WG(256).
struct DsBridgeTopArgs {
    const f32* raw_e; const f32* logits; const u16* emb_core; f32* e_in; f32 beta;
};
KERNEL WG(256) void ds_bridge_top16(DsBridgeTopArgs a) {
    const int row = gid(), l = tid();
    if (row == 0) {
        f32* out = a.e_in;
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i * 256 + l] = a.raw_e[i * 256 + l];
        return;
    }
    LDS f32 ws[256];
    LDS i32 wi[256];
    LDS f32 topv[TOP_M];
    LDS i32 topi[TOP_M];
    const f32* lg = a.logits + (i64)(row - 1) * CORE_K;
    // Iteratively pick global top-16 (16 * 32-thread scan in LDS)
    // Track picked flags by storing selected indices in topi[0..k]
    for (int k = 0; k < TOP_M; ++k) {
        f32 bm = -__builtin_inff();
        i32 bi = 0x7FFFFFFF;
        for (int i = l; i < CORE_K; i += 256) {
            bool skip = false;
            for (int p = 0; p < k; ++p) if (topi[p] == i) { skip = true; break; }
            if (skip) continue;
            const f32 v = lg[i];
            if (v > bm || (v == bm && i < bi)) { bm = v; bi = i; }
        }
        ws[l] = bm; wi[l] = bi;
        barrier();
        for (int s = 128; s > 0; s >>= 1) {
            if (l < s) {
                if (ws[l + s] > ws[l] || (ws[l + s] == ws[l] && wi[l + s] < wi[l])) {
                    ws[l] = ws[l + s]; wi[l] = wi[l + s];
                }
            }
            barrier();
        }
        if (l == 0) { topv[k] = ws[0]; topi[k] = wi[0]; }
        barrier();
    }
    if (l == 0) {
        const f32 m = topv[0] * a.beta;
        f32 sum = 0.0f;
        for (int k = 0; k < TOP_M; ++k) { topv[k] = __ocml_exp_f32(topv[k] * a.beta - m); sum += topv[k]; }
        const f32 inv = 1.0f / sum;
        for (int k = 0; k < TOP_M; ++k) topv[k] *= inv;
    }
    barrier();
    f32* out = a.e_in + (i64)row * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l;
        f32 acc = 0.0f;
        for (int k = 0; k < TOP_M; ++k) acc += topv[k] * ds_bf16_f32(a.emb_core[(i64)topi[k] * H + c]);
        out[c] = acc;
    }
}

// 8-head causal ALiBi spine attention (dim=512, hd=64).
// q: [B, 512], kv: [B, 1024] ([K 512 | V 512]), u: [B, 512].
// Grid: (SPINE_NH, B), WG(64).
struct DsSpineArgs { const f32* q; const f32* kv; f32* u; };
KERNEL WG(64) void ds_bridge_spine(DsSpineArgs a) {
    LDS f32 sc[MAX_B];
    LDS f32 red[2];
    const int nh = gid(), b = gidy(), d = tid();
    const f32 qd = a.q[(i64)b * SPINE_DIM + nh * SPINE_HD + d];
    const f32 slope = -0.25f * __ocml_exp_f32((f32)nh * (0.6931471805599453f / (f32)(SPINE_NH - 1)));
    f32 m = -__builtin_inff();
    for (int j = 0; j <= b; ++j) {
        const f32 kd = a.kv[(i64)j * (2 * SPINE_DIM) + nh * SPINE_HD + d];
        f32 s = lane_sum<32>(qd * kd);
        if ((d & 31) == 0) red[d >> 5] = s;
        barrier();
        const f32 v = (red[0] + red[1]) * 0.125f + slope * (f32)(b - j); // 1/sqrt(64) = 0.125
        if (d == 0) sc[j] = v;
        if (v > m) m = v;
        barrier();
    }
    f32 sum = 0.0f;
    for (int j = 0; j <= b; ++j) {
        const f32 w = __ocml_exp_f32(sc[j] - m);
        sum += w;
        if (d == 0) sc[j] = w;
    }
    barrier();
    f32 acc = 0.0f;
    for (int j = 0; j <= b; ++j) {
        acc += sc[j] * a.kv[(i64)j * (2 * SPINE_DIM) + SPINE_DIM + nh * SPINE_HD + d];
    }
    a.u[(i64)b * SPINE_DIM + nh * SPINE_HD + d] = acc / sum;
}

// h[b] += sqrt(max(mean(h[b]^2), 1e-30)) * write_scale * delta[b]
struct DsBridgeWriteArgs { f32* h; const f32* delta; f32 write_scale; };
KERNEL WG(256) void ds_bridge_write(DsBridgeWriteArgs a) {
    LDS f32 red[8];
    const int b = gid(), l = tid();
    f32* h = a.h + (i64)b * H;
    const f32* d = a.delta + (i64)b * H;
    f32 v[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = h[i * 256 + l]; s += v[i] * v[i]; }
    const f32 ms = ds_mean_square(red, s, 8);
    const f32 scale = __builtin_sqrtf(ms > 1e-30f ? ms : 1e-30f) * a.write_scale;
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i * 256 + l] = v[i] + scale * d[i * 256 + l];
}

// ================================================================ causal tail corrector
// Concatenates [h_tail[s], rms(e_cur, tail_en)] into tail_cat[4096].
struct DsTailInArgs { const f32* h_tail; const f32* emb_st; const u16* en; f32* tail_cat; f32 eps; };
KERNEL WG(256) void ds_tail_in(DsTailInArgs a) {
    LDS f32 red[8];
    const int l = tid();
    f32 ev[8], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { ev[i] = a.emb_st[i * 256 + l]; s += ev[i] * ev[i]; }
    const f32 k = rsqrt(ds_mean_square(red, s, 8) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + l;
        a.tail_cat[c] = a.h_tail[c];
        a.tail_cat[H + c] = ev[i] * k * ds_bf16_f32(a.en[c]);
    }
}

struct DsTailAddArgs { const f32* h_raw; const f32* sw; f32* x; };
KERNEL WG(256) void ds_tail_add(DsTailAddArgs a) {
    const int l = tid();
#pragma unroll
    for (int i = 0; i < 8; ++i) { const int c = i * 256 + l; a.x[c] = a.h_raw[c] + a.sw[c]; }
}

// Gather-dot on target lm_head for CAND_K=1024 candidate rows.
// Reuses mulv<FMT, 1, 32, 2, 4>: 256 groups x 64 threads = 1024 rows.
struct DsHeadGatherArgs {
    const u8* w; const u8* s; const f32* x; const i32* cand; f32* scores; i32 n_vocab; f32 scale;
};
DEV Row ds_head_row(const DsHeadGatherArgs& a, int fmt, int row) {
    if (fmt == K6) {
        const i64 r = row;
        const KParts p = kq_parts(a.w, (i64)a.n_vocab * H);
        return { p.low + r * (H / 2), (const u8*)p.sc + r * (H / 16), p.sup + r * (H / 64), (const u8*)p.ext + r * (H / 4) };
    }
    if (fmt == Q8) {
        return { a.w + (i64)row * H, a.s + (i64)row * (H / 16), 0, 0 };
    }
    return { a.w + (i64)row * H * 2, 0, 0, 0 };
}
#define DS_HEAD_GATHER(NAME, FMT)                                                                    \
    KERNEL WG(64) void NAME(DsHeadGatherArgs a) {                                                    \
        const int g = gid(), l = tid();                                                              \
        mulv<FMT, 1, 32, 2, 4>(a.x, H,                                                               \
            [&](int q) { return ds_head_row(a, FMT, a.cand[g * 4 + q]); },                           \
            [&](auto sum) { if (l < 4) a.scores[g * 4 + l] = sum(l, 0) * a.scale; });                \
    }
DS_HEAD_GATHER(ds_head_gather_k6, K6)
DS_HEAD_GATHER(ds_head_gather_q8, Q8)
DS_HEAD_GATHER(ds_head_gather_f16, F16P)

// Gather-dot for K-format / IQ4_XS heads (KR4, KR5, XR4) matching mulv.h mulk layout.
template <int FMT> DEV Row ds_head_krow(const u8* w, i32 n_vocab, int row) {
    const i64 r = row;
    const KParts p = kq_parts(w, (i64)n_vocab * H);
    return { p.low + r * (H / 2), (const u8*)p.sc + r * (H / 16), p.sup + r * (H / 64), (const u8*)p.ext + r * (FMT == K6 ? H / 4 : H / 8) };
}
#define DS_HEAD_GATHER_K(NAME, FMT)                                                                  \
    KERNEL WG(64) void NAME(DsHeadGatherArgs a) {                                                    \
        const int g = gid(), l = tid();                                                              \
        mulv<FMT, 1, 32, 2, 4>(a.x, H,                                                               \
            [&](int q) { return ds_head_krow<FMT>(a.w, a.n_vocab, a.cand[g * 4 + q]); },             \
            [&](auto sum) { if (l < 4) a.scores[g * 4 + l] = sum(l, 0); });                          \
    }
DS_HEAD_GATHER_K(ds_head_gather_kr4, KR4)
DS_HEAD_GATHER_K(ds_head_gather_kr5, KR5)
DS_HEAD_GATHER_K(ds_head_gather_xr4, XR4)

// Fallback: gathers CAND_K scores from a full vocab logit row.
struct DsGatherLogitsArgs { const f32* logits; const i32* cand; f32* scores; };
KERNEL WG(256) void ds_gather_logits(DsGatherLogitsArgs a) {
    const int l = tid();
#pragma unroll
    for (int i = 0; i < 4; ++i) a.scores[i * 256 + l] = a.logits[a.cand[i * 256 + l]];
}

// Coherent output struct read by host ONCE after step B-1 finishes.
struct DsOut { u32 toks[8]; f32 probs[8]; volatile u32 flag; };

// Greedy argmax + softmax max prob over CAND_K=1024 scores.
// Writes next anchor token into cur_id_dev[0], saves (tok, prob) in out->toks[s] / out->probs[s],
// and if last != 0, publishes out->flag = seq.
struct DsTailPickArgs {
    const f32* scores; const i32* cand; u32* cur_id; DsOut* out;
    i32 step, last; u32 seq;
};
KERNEL WG(256) void ds_tail_pick(DsTailPickArgs a) {
    LDS f32 wm[256];
    LDS i32 wi[256];
    LDS f32 ms;
    LDS f32 ws[8];
    const int l = tid();
    f32 bm = -__builtin_inff();
    i32 bi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = i * 256 + l;
        const f32 v = a.scores[idx];
        if (v > bm || (v == bm && idx < bi)) { bm = v; bi = idx; }
    }
    wm[l] = bm; wi[l] = bi;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (l < s) {
            if (wm[l + s] > wm[l] || (wm[l + s] == wm[l] && wi[l + s] < wi[l])) {
                wm[l] = wm[l + s]; wi[l] = wi[l + s];
            }
        }
        barrier();
    }
    if (l == 0) ms = wm[0];
    barrier();
    f32 sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum += __ocml_exp_f32(a.scores[i * 256 + l] - ms);
    sum = lane_sum<32>(sum);
    if ((l & 31) == 0) ws[l >> 5] = sum;
    barrier();
    if (l == 0) {
        const f32 tot = ws[0] + ws[1] + ws[2] + ws[3] + ws[4] + ws[5] + ws[6] + ws[7];
        const u32 tok = (u32)a.cand[wi[0]];
        *a.cur_id = tok;
        a.out->toks[a.step] = tok;
        a.out->probs[a.step] = 1.0f / tot;
        if (a.last) {
            __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
            host_store(&a.out->flag, a.seq);
        }
    }
}
