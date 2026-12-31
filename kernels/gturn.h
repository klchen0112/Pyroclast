// What Gemma 4's kernels (gemma.cpp) and those of its draft model (gemmad.cpp) share: the activation, and the step between the halves of a layer.
#pragma once
// The activation in the form that also holds far below 0: x (1 + tanh u) / 2.
DEV f32 gelu(f32 x) { return x / (1.0f + __ocml_exp_f32(-1.5957691216057308f * (x + 0.044715f * x * x * x))); }
DEV f32 bend(f32 v) { return 30.0f * __ocml_tanh_f32(v * (1.0f / 30.0f)); }                 // the scores end up in -30 .. 30
#define MID 0.0625f                                        // the middle of the feed-forward goes through f16 this much smaller

// ================================================================ the stream between the layers
// Ends one half of a layer and begins the next: h = (h + norm(y) wy) scale; x = norm(h) wx. y or wx may be 0; `parts`: shares of y, 16 tokens
// apart. A lane has pieces of 4 values TURN_LANES apart, so that a wave reads and writes whole lines.
#define TURN_ROWS (WIDE / 4 / TURN_LANES)
static_assert(TURN_ROWS * TURN_LANES * 4 == WIDE);
#ifdef MIX_SUMS                                            // sx: where the sums of x go, see mix.h, or 0
struct TurnArgs { const f32* y; const f32* wy; f32* h; const f32* wx; f16* x; f32 scale; i32 parts; f32* sx; };
#else
struct TurnArgs { const f32* y; const f32* wy; f32* h; const f32* wx; f16* x; f32 scale; i32 parts; };
#endif
KERNEL WG(TURN_LANES) void g_turn(TurnArgs a) {
    LDS f32 r[TURN_LANES / 32];
    const int t = gid(), l = tid(), at = l * 4;
    f32x4* hp = (f32x4*)(a.h + (i64)t * WIDE + at);
    auto norm = [&](const f32x4 (&v)[TURN_ROWS]) {
        f32 s = 0;
#pragma unroll
        for (int j = 0; j < TURN_ROWS; ++j) s += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
        s = lane_sum<32>(s);
        if ((l & 31) == 0) r[l >> 5] = s;
        barrier();
        s = 0;
#pragma unroll
        for (int i = 0; i < TURN_LANES / 32; ++i) s += r[i];
        barrier();
        return rsqrt(s * (1.0f / WIDE) + 1e-6f);
    };
    f32x4 h[TURN_ROWS];
#pragma unroll
    for (int j = 0; j < TURN_ROWS; ++j) h[j] = hp[j * TURN_LANES];
    if (a.y) {
        const f32x4 *yp = (const f32x4*)(a.y + (i64)t * WIDE + at), *wy = (const f32x4*)(a.wy + at);
        f32x4 y[TURN_ROWS];
#pragma unroll
        for (int j = 0; j < TURN_ROWS; ++j) y[j] = yp[j * TURN_LANES];
#pragma unroll 1
        for (int p = 1; p < a.parts; ++p)
#pragma unroll
            for (int j = 0; j < TURN_ROWS; ++j) y[j] += yp[(i64)p * 4 * WIDE + j * TURN_LANES];
        const f32 k = norm(y);
#pragma unroll
        for (int j = 0; j < TURN_ROWS; ++j) { h[j] = (h[j] + y[j] * k * wy[j * TURN_LANES]) * a.scale; hp[j * TURN_LANES] = h[j]; }
    }
    if (!a.wx) return;
    const f32 k = norm(h);
    const f32x4* wx = (const f32x4*)(a.wx + at);
#pragma unroll
    for (int j = 0; j < TURN_ROWS; ++j) { const f32x4 v = h[j] * k * wx[j * TURN_LANES]; ((f16x4*)(a.x + (i64)t * WIDE + at))[j * TURN_LANES] = (f16x4){(f16)v.x, (f16)v.y, (f16)v.z, (f16)v.w};
#ifdef MIX_SUMS
        h[j] = v;
#endif
    }
#ifdef MIX_SUMS
    if (a.sx)
#pragma unroll
        for (int j = 0; j < TURN_ROWS; ++j) {
            const f32 s = lane_sum<8>((f32)(f16)h[j].x + (f32)(f16)h[j].y + (f32)(f16)h[j].z + (f32)(f16)h[j].w);
            if ((l & 7) == 0) a.sx[(j * TURN_LANES + l) / 8 * 16 + t] = s;
        }
#endif
}
