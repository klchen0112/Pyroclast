// Gemma 4's picture reader: 27 layers of width 1152 in which all patches of a picture see each other; 3 x 3 of them, 48 x 48 pixels, become the
// input of one token. Included by gemmad.cpp, for both models. As in the other readers everything stays in f32 between the layers.
#pragma once
#define EYES_BIAS                                          // v_mul adds something: here zeros
#define VQ 256                                             // patches that look in one batch
#define VK 128                                             // room for a head's numbers; 72 are used
#define VSCALE 1.0f                                        // queries and keys are normed, their products are not scaled
#include "eyes.h"
#include "eyesmul.h"
#define VD 1152
#define VHD 72
#define VF 4320                                            // 4304, filled up with zeros
// y = norm(x) w, or y += that
struct VNormArgs { const f32* x; const f32* w; f32* y; i32 add; f32 eps; };
DEV f32 v_length(f32 (&sums)[4], f32 s) {                  // the sum over a group of 128
    s = lane_sum<32>(s);
    if ((tid() & 31) == 0) sums[tid() >> 5] = s;
    barrier();
    return sums[0] + sums[1] + sums[2] + sums[3];
}
KERNEL WG(128) void v_norm(VNormArgs a) {
    LDS f32 sums[4];
    const int l = tid();
    const i64 o = (i64)gid() * VD;
    f32 v[VD / 128], s = 0;
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) { v[i] = a.x[o + i * 128 + l]; s += v[i] * v[i]; }
    const f32 r = rsqrt(v_length(sums, s) / VD + a.eps);
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) { f32& y = a.y[o + i * 128 + l]; y = v[i] * r * a.w[i * 128 + l] + (a.add ? y : 0.0f); }
}
// x = [patch][queries | keys | values], each head normed by itself, queries and keys weighed and turned: number i with number i + 18, the first 36 by
// the column, the others by the row. They go to [head][patch][128], values to [head][128][patch]. What the rounding to f16 left over follows
// behind each of them. One group per patch and head.
struct VSplitArgs { const f32* x; const f32* rot; const f32* qn; const f32* kn; f16* q; f16* k; f16* v; i32 n, np, gw; f32 eps; };
KERNEL WG(128) void v_split(VSplitArgs a) {
    LDS f32 sums[3][4], kept[2][128];
    const int t = gid(), h = gidy(), i = tid();
    const bool in = i < VHD;
    const f32* x = a.x + (i64)t * 3 * VD + h * VHD;
    f32 q = in ? x[i] : 0.0f, k = in ? x[VD + i] : 0.0f, v = in ? x[2 * VD + i] : 0.0f;
    const f32 sq = v_length(sums[0], q * q), sk = v_length(sums[1], k * k), sv = v_length(sums[2], v * v);
    q *= rsqrt(sq / VHD + a.eps); k *= rsqrt(sk / VHD + a.eps); v *= rsqrt(sv / VHD + a.eps);
    if (in) { q *= a.qn[i]; k *= a.kn[i]; }
    kept[0][i] = q; kept[1][i] = k;
    barrier();
    if (in) {
        const int f = i % 36, mate = i - f + (f + 18) % 36;
        const f32* r = a.rot + ((i < 36 ? t % a.gw : t / a.gw) * 18 + f % 18) * 2;
        const f32 s = f < 18 ? -r[1] : r[1];
        q = q * r[0] + kept[0][mate] * s;
        k = k * r[0] + kept[1][mate] * s;
        f16* y = a.v + (i64)(h * VK + i) * a.np + t;
        y[0] = (f16)v; y[(i64)a.np * 16 * VK] = (f16)(v - (f32)(f16)v);
    }
    const i64 at = ((i64)h * a.n + t) * VK + i, left = (i64)a.n * 16 * VK;
    a.q[at] = (f16)q; a.q[at + left] = (f16)(q - (f32)(f16)q);
    a.k[at] = (f16)k; a.k[at + left] = (f16)(k - (f32)(f16)k);
}
KERNEL WG(128) void v_sum(VLookArgs a) {
    const int h = gidy(), t = gid(), l = tid();
    if (l >= VHD) return;
    f32 v = 0;
#pragma unroll 4
    for (int i = 0; i < a.parts; ++i) v += a.part[((i64)(h * VQ + t) * a.parts + i) * 128 + l];
    a.o[(i64)(a.q0 + t) * VD + h * VHD + l] = v * a.z[h * VQ + t];
}
// x = [patch][gate | up]
struct VGateArgs { const f32* x; f32* y; };
KERNEL WG(256) void v_gate(VGateArgs a) {
    const i64 t = gid();
#pragma unroll 1
    for (int i = tid(); i < VF; i += 256) a.y[t * VF + i] = gelu(a.x[t * 2 * VF + i]) * a.x[t * 2 * VF + VF + i];
}
// The middle of 3 x 3 patches, moved and stretched, normed.
struct VFoldArgs { const f32* x; const f32* bias; const f32* scale; f32* y; i32 gw; f32 eps; };
KERNEL WG(128) void v_fold(VFoldArgs a) {
    LDS f32 sums[4];
    const int m = gid(), w = a.gw / 3, l = tid();
    const i64 at = (i64)(m / w * 3) * a.gw + m % w * 3;
    f32 v[VD / 128], s = 0;
#pragma unroll
    for (int c = 0; c < VD / 128; ++c) {
        const int e = c * 128 + l;
        f32 all = 0;
#pragma unroll
        for (int i = 0; i < 9; ++i) all += a.x[(at + i / 3 * a.gw + i % 3) * VD + e];
        v[c] = (all * (33.94112549695428f / 9.0f) - a.bias[e]) * a.scale[e];
        s += v[c] * v[c];
    }
    const f32 r = rsqrt(v_length(sums, s) / VD + a.eps);
#pragma unroll
    for (int c = 0; c < VD / 128; ++c) a.y[(i64)m * VD + c * 128 + l] = v[c] * r;
}
