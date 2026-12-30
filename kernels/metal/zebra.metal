// SPDX-License-Identifier: GPL-3.0-only
// Zebra's Metal compute kernels (Metal Shading Language). The engine compiles this
// text when it starts; nothing here is a prebuilt binary.
//
// Weights stay quantised in memory and are read once per pass. Every block of a
// K-quant row is `scale * q + bias` per sub-block, so a dot product with x is
//     scale * sum(x * q) + bias * sum(x)
// with q the raw 4- or 6-bit integers: no dequantised copy is ever written.
//
// Thread layout of the matrix kernels: a SIMD group (32 threads) walks ROWS rows
// together, each thread owning 8 of every 256 columns; the activations are loaded
// once per block and reused for all rows and (in the batched variants) for 4 tokens,
// so a prompt reads each weight once per 4 tokens.
#include <metal_stdlib>
using namespace metal;

#define ROWS 2 // rows per SIMD group
#define ROWS_MULTI 2 // rows per SIMD group in the several-token kernels
#define SGS 4  // SIMD groups per thread group

struct MatArgs {
    uint cols;      // columns (the activation width)
    uint rows;      // rows (the result width)
    uint n_tok;     // tokens in this pass
    uint acc;       // 1: y += W x, 0: y = W x
    uint row_words; // 32-bit words per packed row (K-quants)
    uint silu;      // 1: the input is silu(x) * x2 (the gated feed-forward)
    uint pad0;
    uint pad1;
};

// One thread's 8 activations for token `t`: columns `c0..c0+4` and `c1..c1+4`.
inline void load8(const device float* x, const device float* x2, constant MatArgs& a, uint t, uint c0, uint c1, thread float4& lo, thread float4& hi) {
    const device float* p = x + t * a.cols;
    lo = float4(p[c0], p[c0 + 1], p[c0 + 2], p[c0 + 3]);
    hi = float4(p[c1], p[c1 + 1], p[c1 + 2], p[c1 + 3]);
    if (a.silu != 0) {
        const device float* g = x2 + t * a.cols;
        float4 ul = float4(g[c0], g[c0 + 1], g[c0 + 2], g[c0 + 3]);
        float4 uh = float4(g[c1], g[c1 + 1], g[c1 + 2], g[c1 + 3]);
        lo = lo / (1.0f + exp(-lo)) * ul;
        hi = hi / (1.0f + exp(-hi)) * uh;
    }
}

template <int NT, uint RW = ROWS>
inline void store(device float* y, constant MatArgs& a, thread float* acc, uint row0, uint tok0, uint lid) {
    for (uint r = 0; r < RW; r++) {
        for (uint k = 0; k < NT; k++) {
            float v = simd_sum(acc[r * NT + k]);
            uint row = row0 + r, t = tok0 + k;
            if (lid == 0 && row < a.rows && t < a.n_tok) {
                uint at = t * a.rows + row;
                y[at] = a.acc != 0 ? y[at] + v : v;
            }
        }
    }
}

// Q4_K rows repacked as 37 words per 256 columns:
//   word 0      d (half, low 16 bits), dmin (half, high 16 bits)
//   words 1..4  per 64 columns: scale(lo 32), scale(hi 32), min(lo 32), min(hi 32), a byte each
//   words 5..36 the 128 nibble bytes as ggml stores them (low nibbles = first 32
//               columns of each 64, high nibbles = the next 32)
// QW words a lane: one token reads 4 (a quarter SIMD group a block), several 1 (2
// ran out of registers with 4 tokens: the check pass of drafting got 40% slower).
// Words a lane in the one- and two-token kernels of each block format (the two-token
// ones must match the one-token ones to keep shared steps bit-exact).
#define Q4QW 2
// Words a lane in the several-token (4) kernels: drafting checks, shared steps.
#define MULTI_QW 1
#define Q6QW 2

template <int NT, int QWV = (NT == 1 ? Q4QW : MULTI_QW)>
inline void q4k_impl(const device uint* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    #pragma clang fp contract(off)
    constexpr uint RW = NT == 1 ? ROWS : ROWS_MULTI;
    constexpr uint QW = QWV;
    constexpr uint LANES = 32 / QW; // lanes a block
    uint row0 = tg.y * (RW * SGS) + sg * RW;
    if (row0 >= a.rows) {
        return;
    }
    uint tok0 = tg.x * NT;
    // Lane l of its block owns words QW*l .. QW*l + QW - 1 of the 32 nibble words:
    // 4*QW columns of 64-column group j and the 4*QW columns 32 further.
    uint l = lid % LANES;
    uint j = (QW * l) / 8;
    uint c0 = j * 64 + (QW * l % 8) * 4;
    uint nb = a.cols / 256;
    float acc[RW * NT];
    for (uint i = 0; i < RW * NT; i++) {
        acc[i] = 0.0f;
    }
    for (uint b = lid / LANES; b < nb; b += QW) {
        float4 xl[NT][QW], xh[NT][QW];
        float sl[NT];
        float sh[NT];
        for (uint k = 0; k < NT; k++) {
            uint t = min(tok0 + k, a.n_tok - 1);
            float4 lo = 0.0f, hi = 0.0f;
            for (uint u = 0; u < QW; u++) {
                load8(x, x2, a, t, b * 256 + c0 + 4 * u, b * 256 + c0 + 32 + 4 * u, xl[k][u], xh[k][u]);
                lo += xl[k][u];
                hi += xh[k][u];
            }
            sl[k] = lo.x + lo.y + lo.z + lo.w;
            sh[k] = hi.x + hi.y + hi.z + hi.w;
        }
        for (uint r = 0; r < RW; r++) {
            uint row = min(row0 + r, a.rows - 1);
            const device uint* blk = w + row * a.row_words + b * 37;
            uint h = blk[0];
            float d = float(as_type<half>(ushort(h & 0xffffu)));
            float dmin = float(as_type<half>(ushort(h >> 16)));
            uint sc = blk[1 + j];
            float s_lo = d * float(sc & 0xffu);
            float s_hi = d * float((sc >> 8) & 0xffu);
            float b_lo = -dmin * float((sc >> 16) & 0xffu);
            float b_hi = -dmin * float(sc >> 24);
            float4 ql[QW], qh[QW];
            for (uint u = 0; u < QW; u++) {
                uint q = blk[5 + QW * l + u];
                ql[u] = float4((uint4(q) >> uint4(0, 8, 16, 24)) & uint4(15));
                qh[u] = float4((uint4(q) >> uint4(4, 12, 20, 28)) & uint4(15));
            }
            for (uint k = 0; k < NT; k++) {
                float dl = 0.0f, dh = 0.0f;
                for (uint u = 0; u < QW; u++) {
                    dl += dot(xl[k][u], ql[u]);
                    dh += dot(xh[k][u], qh[u]);
                }
                acc[r * NT + k] += s_lo * dl + s_hi * dh + b_lo * sl[k] + b_hi * sh[k];
            }
        }
    }
    store<NT, RW>(y, a, acc, row0, tok0, lid);
}

// Q6_K rows repacked as 53 words per 256 columns:
//   word 0        d as a float
//   words 1..4    16 signed byte scales, one per 16 columns
//   words 5..36   the low 4 bits of every value, column i at nibble i
//   words 37..52  the high 2 bits of every value, column i at bits 2*(i % 16) of word 37 + i / 16
// A value is d * scale * (q - 32).
// Several tokens: one low word (8 columns) a lane, one block at a time.
template <int NT>
inline void q6k_impl(const device uint* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    constexpr uint RW = NT == 1 ? ROWS : ROWS_MULTI;
    uint row0 = tg.y * (RW * SGS) + sg * RW;
    if (row0 >= a.rows) {
        return;
    }
    uint tok0 = tg.x * NT;
    uint c0 = lid * 8;
    uint nb = a.cols / 256;
    float acc[RW * NT];
    for (uint i = 0; i < RW * NT; i++) {
        acc[i] = 0.0f;
    }
    for (uint b = 0; b < nb; b++) {
        float4 xl[NT];
        float4 xh[NT];
        float sx[NT];
        for (uint k = 0; k < NT; k++) {
            uint t = min(tok0 + k, a.n_tok - 1);
            load8(x, x2, a, t, b * 256 + c0, b * 256 + c0 + 4, xl[k], xh[k]);
            sx[k] = xl[k].x + xl[k].y + xl[k].z + xl[k].w + xh[k].x + xh[k].y + xh[k].z + xh[k].w;
        }
        for (uint r = 0; r < RW; r++) {
            uint row = min(row0 + r, a.rows - 1);
            const device uint* blk = w + row * a.row_words + b * 53;
            float d = as_type<float>(blk[0]);
            uint sw = blk[1 + (lid >> 3)];
            int sci = int((sw >> (((lid >> 1) & 3) * 8)) & 0xffu);
            sci = sci > 127 ? sci - 256 : sci;
            float s = d * float(sci);
            uint lo = blk[5 + lid];
            uint hi = (blk[37 + (lid >> 1)] >> ((lid & 1) * 16)) & 0xffffu;
            uint4 l0 = (uint4(lo) >> uint4(0, 4, 8, 12)) & uint4(15);
            uint4 l1 = (uint4(lo) >> uint4(16, 20, 24, 28)) & uint4(15);
            uint4 h0 = (uint4(hi) >> uint4(0, 2, 4, 6)) & uint4(3);
            uint4 h1 = (uint4(hi) >> uint4(8, 10, 12, 14)) & uint4(3);
            float4 q0 = float4(l0 | (h0 << uint4(4)));
            float4 q1 = float4(l1 | (h1 << uint4(4)));
            for (uint k = 0; k < NT; k++) {
                acc[r * NT + k] += s * (dot(xl[k], q0) + dot(xh[k], q1) - 32.0f * sx[k]);
            }
        }
    }
    store<NT, RW>(y, a, acc, row0, tok0, lid);
}

// One token: QW = 4 low words a lane (8 columns each), a quarter SIMD group a block.
template <int NT>
inline void q6k_wide(const device uint* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    #pragma clang fp contract(off)
    constexpr uint RW = NT == 1 ? ROWS : ROWS_MULTI;
    constexpr uint QW = Q6QW;
    constexpr uint LANES = 32 / QW; // lanes a block
    uint row0 = tg.y * (RW * SGS) + sg * RW;
    if (row0 >= a.rows) {
        return;
    }
    uint tok0 = tg.x * NT;
    uint m0 = (lid % LANES) * QW; // first low word (and 8-column group) of this lane
    uint nb = a.cols / 256;
    float acc[RW * NT];
    for (uint i = 0; i < RW * NT; i++) {
        acc[i] = 0.0f;
    }
    for (uint b = lid / LANES; b < nb; b += QW) {
        float4 xl[NT][QW], xh[NT][QW];
        float sx[NT][QW / 2];
        for (uint k = 0; k < NT; k++) {
            uint t = min(tok0 + k, a.n_tok - 1);
            for (uint u = 0; u < QW; u++) {
                uint c = b * 256 + (m0 + u) * 8;
                load8(x, x2, a, t, c, c + 4, xl[k][u], xh[k][u]);
            }
            // Sums of x per 16-column sub-block (one scale each).
            for (uint v = 0; v < QW / 2; v++) {
                float4 t4 = xl[k][2 * v] + xh[k][2 * v] + xl[k][2 * v + 1] + xh[k][2 * v + 1];
                sx[k][v] = t4.x + t4.y + t4.z + t4.w;
            }
        }
        for (uint r = 0; r < RW; r++) {
            uint row = min(row0 + r, a.rows - 1);
            const device uint* blk = w + row * a.row_words + b * 53;
            float d = as_type<float>(blk[0]);
            for (uint v = 0; v < QW / 2; v++) {
                uint sub = m0 / 2 + v; // 16-column sub-block 0..15
                int sci = int((blk[1 + (sub >> 2)] >> ((sub & 3) * 8)) & 0xffu);
                sci = sci > 127 ? sci - 256 : sci;
                float s = d * float(sci);
                uint hi = blk[37 + sub];
                float4 q[4];
                for (uint u = 0; u < 2; u++) {
                    uint lo = blk[5 + 2 * sub + u];
                    uint hu = hi >> (16 * u);
                    q[2 * u] = float4(((uint4(lo) >> uint4(0, 4, 8, 12)) & uint4(15)) | (((uint4(hu) >> uint4(0, 2, 4, 6)) & uint4(3)) << uint4(4)));
                    q[2 * u + 1] = float4(((uint4(lo) >> uint4(16, 20, 24, 28)) & uint4(15)) | (((uint4(hu) >> uint4(8, 10, 12, 14)) & uint4(3)) << uint4(4)));
                }
                for (uint k = 0; k < NT; k++) {
                    float dq = dot(xl[k][2 * v], q[0]) + dot(xh[k][2 * v], q[1]) + dot(xl[k][2 * v + 1], q[2]) + dot(xh[k][2 * v + 1], q[3]);
                    acc[r * NT + k] += s * (dq - 32.0f * sx[k][v]);
                }
            }
        }
    }
    store<NT, RW>(y, a, acc, row0, tok0, lid);
}

// Plain float and half rows, `cols` values each (any width).
template <typename W, int NT>
inline void dense_impl(const device W* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    constexpr uint RW = NT == 1 ? ROWS : ROWS_MULTI;
    uint row0 = tg.y * (RW * SGS) + sg * RW;
    if (row0 >= a.rows) {
        return;
    }
    uint tok0 = tg.x * NT;
    float acc[RW * NT];
    for (uint i = 0; i < RW * NT; i++) {
        acc[i] = 0.0f;
    }
    for (uint c = lid * 4; c < a.cols; c += 128) {
        // Columns past the end read column `cols - 1` with weight zero.
        uint4 ci = min(uint4(c, c + 1, c + 2, c + 3), uint4(a.cols - 1));
        float4 live = select(float4(0.0f), float4(1.0f), uint4(c, c + 1, c + 2, c + 3) < uint4(a.cols));
        float4 xv[NT];
        for (uint k = 0; k < NT; k++) {
            uint t = min(tok0 + k, a.n_tok - 1);
            const device float* p = x + t * a.cols;
            xv[k] = float4(p[ci.x], p[ci.y], p[ci.z], p[ci.w]);
            if (a.silu != 0) {
                const device float* g = x2 + t * a.cols;
                xv[k] = xv[k] / (1.0f + exp(-xv[k])) * float4(g[ci.x], g[ci.y], g[ci.z], g[ci.w]);
            }
            xv[k] *= live;
        }
        for (uint r = 0; r < RW; r++) {
            uint row = min(row0 + r, a.rows - 1);
            const device W* wr = w + row * a.cols;
            float4 wv = float4(float(wr[ci.x]), float(wr[ci.y]), float(wr[ci.z]), float(wr[ci.w]));
            for (uint k = 0; k < NT; k++) {
                acc[r * NT + k] += dot(xv[k], wv);
            }
        }
    }
    store<NT, RW>(y, a, acc, row0, tok0, lid);
}

// MLX 4-bit rows as they come (A4_64): 9 words per 64 columns, word 0 the scale and
// bias halves, words 1..8 the nibbles (weight i at bits 4 * (i % 8) of word 1 + i / 8);
// a weight is scale * q + bias. QW words a lane (8 consecutive columns each): one
// token reads 4 (two lanes a block, 16 blocks a SIMD group at once), several 1.
#define A4QW 2

template <int NT, int QWV = (NT == 1 ? A4QW : MULTI_QW)>
inline void a4_impl(const device uint* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    #pragma clang fp contract(off)
    constexpr uint RW = NT == 1 ? ROWS : ROWS_MULTI;
    constexpr uint QW = QWV;
    constexpr uint LB = 8 / QW;  // lanes a block
    constexpr uint BI = 32 / LB; // blocks a SIMD group takes at once
    uint row0 = tg.y * (RW * SGS) + sg * RW;
    if (row0 >= a.rows) {
        return;
    }
    uint tok0 = tg.x * NT;
    uint l = lid % LB;
    uint nblk = a.cols / 64;
    float acc[RW * NT];
    for (uint i = 0; i < RW * NT; i++) {
        acc[i] = 0.0f;
    }
    for (uint g = lid / LB; g < nblk; g += BI) {
        uint c0 = g * 64 + l * QW * 8;
        float4 xl[NT][QW], xh[NT][QW];
        float sx[NT];
        for (uint k = 0; k < NT; k++) {
            uint t = min(tok0 + k, a.n_tok - 1);
            float4 s4 = 0.0f;
            for (uint u = 0; u < QW; u++) {
                load8(x, x2, a, t, c0 + 8 * u, c0 + 8 * u + 4, xl[k][u], xh[k][u]);
                s4 += xl[k][u] + xh[k][u];
            }
            sx[k] = s4.x + s4.y + s4.z + s4.w;
        }
        for (uint r = 0; r < RW; r++) {
            uint row = min(row0 + r, a.rows - 1);
            const device uint* blk = w + row * a.row_words + g * 9;
            uint h = blk[0];
            float sc = float(as_type<half>(ushort(h & 0xffffu)));
            float bi = float(as_type<half>(ushort(h >> 16)));
            float4 q0[QW], q1[QW];
            for (uint u = 0; u < QW; u++) {
                uint q = blk[1 + l * QW + u];
                q0[u] = float4((uint4(q) >> uint4(0, 4, 8, 12)) & uint4(15));
                q1[u] = float4((uint4(q) >> uint4(16, 20, 24, 28)) & uint4(15));
            }
            for (uint k = 0; k < NT; k++) {
                float dq = 0.0f;
                for (uint u = 0; u < QW; u++) {
                    dq += dot(xl[k][u], q0[u]) + dot(xh[k][u], q1[u]);
                }
                acc[r * NT + k] += sc * dq + bi * sx[k];
            }
        }
    }
    store<NT, RW>(y, a, acc, row0, tok0, lid);
}

#define MAT_KERNEL(NAME, WT, CALL)                                                                                   \
    kernel void NAME(const device WT* w [[buffer(0)]], const device float* x [[buffer(1)]],                          \
                     const device float* x2 [[buffer(2)]], device float* y [[buffer(3)]],                            \
                     constant MatArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint sg [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {           \
        CALL(w, x, x2, y, a, tg, sg, lid);                                                                           \
    }

MAT_KERNEL(mat_q4k_1, uint, q4k_impl<1>)
MAT_KERNEL(mat_q4k_4, uint, q4k_impl<4>)
MAT_KERNEL(mat_q6k_1, uint, q6k_wide<1>)
MAT_KERNEL(mat_q6k_4, uint, q6k_impl<4>)
MAT_KERNEL(mat_a4_1, uint, a4_impl<1>)
MAT_KERNEL(mat_a4_4, uint, a4_impl<4>)

// Mixture of experts: one product per token and routed expert (`sel`, k a token) in
// one dispatch, thread group (token, rows, slot). Each runs the one-token kernel on
// its expert's rows, so every token is exactly what it would be alone. The input is
// one row a token (gate and up) or, with `per_slot`, one a token and slot (down);
// the output is [slot][token][rows].
struct MoeArgs {
    uint k;        // experts a token
    uint stride;   // weight elements (words, halves or floats) an expert
    uint per_slot; // the input holds one row per token and slot
    uint pad0;
};

#define MOE_KERNEL(NAME, WT, CALL)                                                                                   \
    kernel void NAME(const device WT* w [[buffer(0)]], const device float* x [[buffer(1)]],                          \
                     const device float* x2 [[buffer(2)]], device float* y [[buffer(3)]],                            \
                     constant MatArgs& a [[buffer(4)]], const device uint* sel [[buffer(5)]],                        \
                     constant MoeArgs& m [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint sg [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {           \
        uint s = tg.z;                                                                                               \
        const device WT* we = w + sel[tg.x * m.k + s] * m.stride;                                                    \
        uint xo = m.per_slot != 0 ? s * a.n_tok * a.cols : 0;                                                        \
        CALL(we, x + xo, x2 + xo, y + s * a.n_tok * a.rows, a, uint3(tg.x, tg.y, 0), sg, lid);                       \
    }

MOE_KERNEL(moe_q4k, uint, q4k_impl<1>)
MOE_KERNEL(moe_q6k, uint, q6k_wide<1>)
MOE_KERNEL(moe_a4, uint, a4_impl<1>)
inline void dense_f32_1(const device float* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    dense_impl<float, 1>(w, x, x2, y, a, tg, sg, lid);
}
inline void dense_f16_1(const device half* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    dense_impl<half, 1>(w, x, x2, y, a, tg, sg, lid);
}
MOE_KERNEL(moe_f32, float, dense_f32_1)
MOE_KERNEL(moe_f16, half, dense_f16_1)

struct RouteArgs {
    uint experts;
    uint k;    // at most 8
    uint norm; // 1: the k weights are divided by their sum
    uint pad0;
};

// The router's choice for each token (one SIMD group a token): the k largest logits,
// ties to the lower expert as on the CPU, each weighted by its softmax probability.
kernel void moe_route(const device float* logits [[buffer(0)]], device uint* sel [[buffer(1)]],
                      device float* wt [[buffer(2)]], constant RouteArgs& a [[buffer(3)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_simdgroup]]) {
    uint t = tg.x;
    const device float* l = logits + t * a.experts;
    float mx = -INFINITY;
    for (uint e = lid; e < a.experts; e += 32) {
        mx = max(mx, l[e]);
    }
    mx = simd_max(mx);
    float sum = 0.0f;
    for (uint e = lid; e < a.experts; e += 32) {
        sum += exp(l[e] - mx);
    }
    sum = simd_sum(sum);
    uint picked[8];
    float p[8];
    float total = 0.0f;
    for (uint j = 0; j < a.k; j++) {
        float bv = -INFINITY;
        uint be = 0xffffffffu;
        for (uint e = lid; e < a.experts; e += 32) {
            bool taken = false;
            for (uint i = 0; i < j; i++) {
                taken = taken || picked[i] == e;
            }
            float v = l[e];
            if (!taken && (v > bv || (v == bv && e < be))) {
                bv = v;
                be = e;
            }
        }
        float m2 = simd_max(bv);
        picked[j] = simd_min(bv == m2 ? be : 0xffffffffu);
        p[j] = exp(m2 - mx) / sum;
        total += p[j];
    }
    if (lid == 0) {
        for (uint j = 0; j < a.k; j++) {
            sel[t * a.k + j] = picked[j];
            wt[t * a.k + j] = a.norm != 0 ? p[j] / total : p[j];
        }
    }
}

// x += the routed experts' outputs, weighted, added in the order they were picked.
kernel void moe_sum(device float* x [[buffer(0)]], const device float* out [[buffer(1)]],
                    const device float* wt [[buffer(2)]], constant uint4& a [[buffer(3)]],
                    uint3 gid [[thread_position_in_grid]]) {
    uint d = a.x, k = a.y, n = a.z;
    uint i = gid.x, t = gid.y;
    if (i >= d) {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0; s < k; s++) {
        acc += wt[t * k + s] * out[(s * n + t) * d + i];
    }
    x[t * d + i] += acc;
}

// Two tokens with exactly the one-token arithmetic (same lanes, same order): the
// check passes of exact drafting, whose results must equal plain decoding's.
inline void q4k_x2(const device uint* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    q4k_impl<2, Q4QW>(w, x, x2, y, a, tg, sg, lid);
}
inline void a4_x2(const device uint* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    a4_impl<2, A4QW>(w, x, x2, y, a, tg, sg, lid);
}
MAT_KERNEL(mat_q4k_x2, uint, q4k_x2)
MAT_KERNEL(mat_q6k_x2, uint, q6k_wide<2>)
MAT_KERNEL(mat_a4_x2, uint, a4_x2)

// Two products of the same input in one dispatch (gate and up, query and key):
// thread groups 0..split-1 do w0 -> y0, the rest w1 -> y1 with rows1 rows. One token.
#define PAIR_KERNEL(NAME, WT, CALL)                                                                                  \
    kernel void NAME(const device WT* w0 [[buffer(0)]], const device float* x [[buffer(1)]],                         \
                     const device float* x2 [[buffer(2)]], device float* y0 [[buffer(3)]],                           \
                     constant MatArgs& a [[buffer(4)]], const device WT* w1 [[buffer(5)]],                           \
                     device float* y1 [[buffer(6)]], constant MatArgs& a1 [[buffer(7)]],                             \
                     uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],          \
                     uint lid [[thread_index_in_simdgroup]]) {                                                       \
        uint split = (a.rows + ROWS * SGS - 1) / (ROWS * SGS);                                                       \
        if (tg.y < split) {                                                                                          \
            CALL(w0, x, x2, y0, a, tg, sg, lid);                                                                     \
        } else {                                                                                                     \
            CALL(w1, x, x2, y1, a1, uint3(tg.x, tg.y - split, tg.z), sg, lid);                                       \
        }                                                                                                            \
    }

// Three products of the same input in one dispatch (query, key and value): thread
// groups split between them in order. One token.
#define TRIPLE_KERNEL(NAME, WT, CALL)                                                                                \
    kernel void NAME(const device WT* w0 [[buffer(0)]], const device float* x [[buffer(1)]],                         \
                     const device float* x2 [[buffer(2)]], device float* y0 [[buffer(3)]],                           \
                     constant MatArgs& a [[buffer(4)]], const device WT* w1 [[buffer(5)]],                           \
                     device float* y1 [[buffer(6)]], constant MatArgs& a1 [[buffer(7)]],                             \
                     const device WT* w2 [[buffer(8)]], device float* y2 [[buffer(9)]],                              \
                     constant MatArgs& a2 [[buffer(10)]],                                                            \
                     uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],          \
                     uint lid [[thread_index_in_simdgroup]]) {                                                       \
        uint s0 = (a.rows + ROWS * SGS - 1) / (ROWS * SGS);                                                          \
        uint s1 = s0 + (a1.rows + ROWS * SGS - 1) / (ROWS * SGS);                                                    \
        if (tg.y < s0) {                                                                                             \
            CALL(w0, x, x2, y0, a, tg, sg, lid);                                                                     \
        } else if (tg.y < s1) {                                                                                      \
            CALL(w1, x, x2, y1, a1, uint3(tg.x, tg.y - s0, tg.z), sg, lid);                                          \
        } else {                                                                                                     \
            CALL(w2, x, x2, y2, a2, uint3(tg.x, tg.y - s1, tg.z), sg, lid);                                          \
        }                                                                                                            \
    }

TRIPLE_KERNEL(triple_q4k_1, uint, q4k_impl<1>)
TRIPLE_KERNEL(triple_q6k_1, uint, q6k_wide<1>)
TRIPLE_KERNEL(triple_a4_1, uint, a4_impl<1>)

PAIR_KERNEL(pair_q4k_1, uint, q4k_impl<1>)
PAIR_KERNEL(pair_q6k_1, uint, q6k_wide<1>)
PAIR_KERNEL(pair_a4_1, uint, a4_impl<1>)

#define DENSE_KERNEL(NAME, WT, NT)                                                                                   \
    kernel void NAME(const device WT* w [[buffer(0)]], const device float* x [[buffer(1)]],                          \
                     const device float* x2 [[buffer(2)]], device float* y [[buffer(3)]],                            \
                     constant MatArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint sg [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {           \
        dense_impl<WT, NT>(w, x, x2, y, a, tg, sg, lid);                                                             \
    }

DENSE_KERNEL(mat_f32_1, float, 1)
DENSE_KERNEL(mat_f32_4, float, 4)
DENSE_KERNEL(mat_f16_1, half, 1)
DENSE_KERNEL(mat_f16_4, half, 4)

// Mixture of experts in a prompt pass, grouped by expert: each expert's weights are
// read once per 4 of the (token, slot) entries that picked it instead of once per
// entry. `moe_plan` sorts the entries by expert (each expert's run padded to whole
// tiles of 4), `moe_gather` copies their inputs into that order, `moe_grp_*` runs
// the 4-token kernels a tile at a time on the tile's expert, and `moe_sum_grp` adds
// each token's outputs back in its pick order.
#define MOE_TILE 4
#define MOE_PLAN_MAX 512 // experts `moe_plan` can sort (more: the per-token path)
#define MOE_NONE 0xffffffffu

struct PlanArgs {
    uint entries; // tokens * k
    uint experts;
    uint cap;     // room in `perm` (a multiple of `tile`)
    uint tile;    // entries a tile: MOE_TILE, or GM / 16 for the tiled kernels
};

// One thread group of 256. perm[p]: the entry (token * k + slot) at sorted position
// p, MOE_NONE for padding; pos[entry]: its sorted position; tile_e[i]: tile i's
// expert, MOE_NONE for an empty tile. Each expert's run is padded to whole tiles.
kernel void moe_plan(const device uint* sel [[buffer(0)]], device uint* perm [[buffer(1)]],
                     device uint* pos [[buffer(2)]], device uint* tile_e [[buffer(3)]],
                     constant PlanArgs& a [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]]) {
    threadgroup uint start[MOE_PLAN_MAX + 1];
    threadgroup uint count[MOE_PLAN_MAX];
    for (uint e = tid; e < a.experts; e += nt) {
        uint c = 0;
        for (uint i = 0; i < a.entries; i++) {
            c += sel[i] == e ? 1u : 0u;
        }
        count[e] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint at = 0;
        for (uint e = 0; e < a.experts; e++) {
            start[e] = at;
            at += (count[e] + a.tile - 1) / a.tile * a.tile;
        }
        start[a.experts] = at;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < a.experts; e += nt) {
        uint p = start[e];
        for (uint i = 0; i < a.entries; i++) {
            if (sel[i] == e) {
                perm[p] = i;
                pos[i] = p;
                p++;
            }
        }
        for (; p < start[e + 1]; p++) {
            perm[p] = MOE_NONE;
        }
        for (uint t = start[e] / a.tile; t < start[e + 1] / a.tile; t++) {
            tile_e[t] = e;
        }
    }
    for (uint p = start[a.experts] + tid; p < a.cap; p += nt) {
        perm[p] = MOE_NONE;
        if (p % a.tile == 0) {
            tile_e[p / a.tile] = MOE_NONE;
        }
    }
}

// xs[p] = the input row of sorted entry p (zeros for padding): grid (dim, cap).
kernel void moe_gather(const device float* x [[buffer(0)]], device float* xs [[buffer(1)]],
                       const device uint* perm [[buffer(2)]], constant uint4& a [[buffer(3)]],
                       uint3 gid [[thread_position_in_grid]]) {
    uint d = a.x, k = a.y;
    uint i = gid.x, p = gid.y;
    if (i >= d) {
        return;
    }
    uint e = perm[p];
    xs[p * d + i] = e == MOE_NONE ? 0.0f : x[(e / k) * d + i];
}

inline void dense_f32_4(const device float* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    dense_impl<float, 4>(w, x, x2, y, a, tg, sg, lid);
}
inline void dense_f16_4(const device half* w, const device float* x, const device float* x2, device float* y, constant MatArgs& a, uint3 tg, uint sg, uint lid) {
    dense_impl<half, 4>(w, x, x2, y, a, tg, sg, lid);
}

// Thread group (tile, rows): the 4 sorted entries of tile tg.x through their expert.
#define MOE_GRP_KERNEL(NAME, WT, CALL)                                                                               \
    kernel void NAME(const device WT* w [[buffer(0)]], const device float* x [[buffer(1)]],                          \
                     const device float* x2 [[buffer(2)]], device float* y [[buffer(3)]],                            \
                     constant MatArgs& a [[buffer(4)]], const device uint* tile_e [[buffer(5)]],                     \
                     constant MoeArgs& m [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint sg [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {           \
        uint e = tile_e[tg.x];                                                                                       \
        if (e == MOE_NONE) {                                                                                         \
            return;                                                                                                  \
        }                                                                                                            \
        CALL(w + e * m.stride, x, x2, y, a, tg, sg, lid);                                                            \
    }

MOE_GRP_KERNEL(moe_grp_q4k, uint, q4k_impl<MOE_TILE>)
MOE_GRP_KERNEL(moe_grp_q6k, uint, q6k_impl<MOE_TILE>)
MOE_GRP_KERNEL(moe_grp_a4, uint, a4_impl<MOE_TILE>)
MOE_GRP_KERNEL(moe_grp_f32, float, dense_f32_4)
MOE_GRP_KERNEL(moe_grp_f16, half, dense_f16_4)

// x += the routed experts' outputs (rows at their sorted positions), weighted, added
// in the order they were picked.
kernel void moe_sum_grp(device float* x [[buffer(0)]], const device float* out [[buffer(1)]],
                        const device float* wt [[buffer(2)]], const device uint* pos [[buffer(3)]],
                        constant uint4& a [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
    uint d = a.x, k = a.y;
    uint i = gid.x, t = gid.y;
    if (i >= d) {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0; s < k; s++) {
        acc += wt[t * k + s] * out[pos[t * k + s] * d + i];
    }
    x[t * d + i] += acc;
}

// x = silu(x) * g, element by element: the feed-forward's middle, computed once
// before a tiled down projection instead of once per tile of rows.
kernel void silu_mul(device float* x [[buffer(0)]], const device float* g [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + exp(-v)) * g[i];
    }
}

struct HalfArgs {
    uint n;    // values
    uint silu; // 1: y = silu(x) * x2
};

// The activations of a tiled Metal 4 product as halves, once a product instead of
// once a tile of rows; with silu the feed-forward's middle on the way.
kernel void to_half(const device float* x [[buffer(0)]], const device float* x2 [[buffer(1)]],
                    device half* y [[buffer(2)]], constant HalfArgs& a [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < a.n) {
        float v = x[i];
        y[i] = half(a.silu != 0 ? v / (1.0f + exp(-v)) * x2[i] : v);
    }
}

struct LoraArgs {
    uint cols;   // the matrix's columns (the input width)
    uint rows;   // the matrix's rows (the result width)
    uint rank;
    uint silu;   // 1: the input is silu(x) * x2 (the gated feed-forward)
    float scale;
    uint pad0;
    uint pad1;
    uint pad2;
};

// A LoRA adapter's side path next to a matrix product: y += scale * B (A x), with
// A `rank` rows of `cols` and B `rows` rows of `rank`, both plain floats. The
// quantised matrix is not touched: its product is in y already. One thread group a
// token, and every token goes through the same arithmetic in the same order
// whatever the pass (one token, a prompt chunk, a check pass, a shared step), so
// the term a token gets does not depend on the kind of pass that computed it.
#define LORA_THREADS 1024
#define LORA_STEP 16   // ranks reduced between two barriers
#define LORA_RANK 256  // most ranks an adapter may have here

kernel void lora(const device float* x [[buffer(0)]], const device float* x2 [[buffer(1)]],
                 const device float* fa [[buffer(2)]], const device float* fb [[buffer(3)]],
                 device float* y [[buffer(4)]], constant LoraArgs& a [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]],
                 uint sgi [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float part[LORA_STEP * (LORA_THREADS / 32)];
    threadgroup float z[LORA_RANK];
    const device float* xp = x + tg.x * a.cols;
    const device float* gp = x2 + tg.x * a.cols;
    // z = scale * A x: each thread a stride of the columns, then the SIMD groups'
    // sums added in order.
    for (uint r0 = 0; r0 < a.rank; r0 += LORA_STEP) {
        for (uint k = 0; k < LORA_STEP; k++) {
            uint r = r0 + k;
            float s = 0.0f;
            if (r < a.rank) {
                const device float* row = fa + r * a.cols;
                for (uint i = tix; i < a.cols; i += LORA_THREADS) {
                    float v = xp[i];
                    if (a.silu != 0) {
                        v = v / (1.0f + exp(-v)) * gp[i];
                    }
                    s += row[i] * v;
                }
            }
            s = simd_sum(s);
            if (lid == 0) {
                part[k * (LORA_THREADS / 32) + sgi] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tix < LORA_STEP && r0 + tix < a.rank) {
            float s = 0.0f;
            for (uint g = 0; g < LORA_THREADS / 32; g++) {
                s += part[tix * (LORA_THREADS / 32) + g];
            }
            z[r0 + tix] = a.scale * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // y += B z, each thread a stride of the rows.
    device float* yp = y + tg.x * a.rows;
    for (uint o = tix; o < a.rows; o += LORA_THREADS) {
        const device float* row = fb + o * a.rank;
        float s = 0.0f;
        for (uint r = 0; r < a.rank; r++) {
            s += row[r] * z[r];
        }
        yp[o] += s;
    }
}

// The same side path for a pass over several sequences whose tokens carry
// different adapters (zebra serve --parallel, chats with different crafts): one
// dispatch for every token of the pass instead of one a token and adapter. Each
// token reads its own `per` entries of the table (entries of rank 0 are empty),
// in order, with exactly the arithmetic of `lora`, so a token's term is the same
// as when it runs alone. The factors are reached by address (each adapter's
// buffer is made resident for the pass), so adapters need not share a buffer.
struct LoraEnt {
    const device float* a;
    const device float* b;
    uint rank;
    float scale;
};

struct LoraMixArgs {
    uint cols;
    uint rows;
    uint silu;
    uint per;
};

kernel void lora_mix(const device float* x [[buffer(0)]], const device float* x2 [[buffer(1)]],
                     const device LoraEnt* ents [[buffer(2)]], device float* y [[buffer(3)]],
                     constant LoraMixArgs& a [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]],
                     uint sgi [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float part[LORA_STEP * (LORA_THREADS / 32)];
    threadgroup float z[LORA_RANK];
    const device float* xp = x + tg.x * a.cols;
    const device float* gp = x2 + tg.x * a.cols;
    device float* yp = y + tg.x * a.rows;
    for (uint j = 0; j < a.per; j++) {
        LoraEnt e = ents[tg.x * a.per + j];
        if (e.rank == 0) {
            continue;
        }
        for (uint r0 = 0; r0 < e.rank; r0 += LORA_STEP) {
            for (uint k = 0; k < LORA_STEP; k++) {
                uint r = r0 + k;
                float s = 0.0f;
                if (r < e.rank) {
                    const device float* row = e.a + r * a.cols;
                    for (uint i = tix; i < a.cols; i += LORA_THREADS) {
                        float v = xp[i];
                        if (a.silu != 0) {
                            v = v / (1.0f + exp(-v)) * gp[i];
                        }
                        s += row[i] * v;
                    }
                }
                s = simd_sum(s);
                if (lid == 0) {
                    part[k * (LORA_THREADS / 32) + sgi] = s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tix < LORA_STEP && r0 + tix < e.rank) {
                float s = 0.0f;
                for (uint g = 0; g < LORA_THREADS / 32; g++) {
                    s += part[tix * (LORA_THREADS / 32) + g];
                }
                z[r0 + tix] = e.scale * s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint o = tix; o < a.rows; o += LORA_THREADS) {
            const device float* row = e.b + o * e.rank;
            float s = 0.0f;
            for (uint r = 0; r < e.rank; r++) {
                s += row[r] * z[r];
            }
            yp[o] += s;
        }
        // The next entry reuses z; every thread's reads of it are done first. The
        // next entry's first reads of y come after its own barriers.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// Greedy decoding chained on the GPU: the next token is the first largest logit,
// and its embedding is read from the (tied) output matrix, so the pass after it can
// start before the CPU has seen the logits. The rows are dequantised with exactly
// the CPU's arithmetic, so the CPU can check the GPU's choice bit for bit.
#define ARGMAX_THREADS 1024

kernel void argmax(const device float* l [[buffer(0)]], device uint* tok [[buffer(1)]],
                   constant uint& n [[buffer(2)]], uint tix [[thread_index_in_threadgroup]],
                   uint sgi [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float bv[ARGMAX_THREADS / 32];
    threadgroup uint bi[ARGMAX_THREADS / 32];
    float v = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint i = tix; i < n; i += ARGMAX_THREADS) {
        if (l[i] > v) {
            v = l[i];
            idx = i;
        }
    }
    for (uint o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_down(v, o);
        uint oi = simd_shuffle_down(idx, o);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    if (lid == 0) {
        bv[sgi] = v;
        bi[sgi] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tix == 0) {
        for (uint s = 1; s < ARGMAX_THREADS / 32; s++) {
            if (bv[s] > v || (bv[s] == v && bi[s] < idx)) {
                v = bv[s];
                idx = bi[s];
            }
        }
        tok[0] = idx;
    }
}

// Per-row top-1 token index and (top1 - top2) logit margin for `n` rows of width
// `vocab` (matching `tree::argmax_and_margin`: strictly first index on ties).
// Outputs `n` pairs `(uint idx, float margin)` (8 B/row vs `4 * vocab` B/row!).
struct Top2Pair {
    uint idx;
    float margin;
};

kernel void argmax_top2_rows(const device float* l [[buffer(0)]], device Top2Pair* out [[buffer(1)]],
                             constant uint& n [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                             uint tix [[thread_index_in_threadgroup]],
                             uint sgi [[simdgroup_index_in_threadgroup]],
                             uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float bv1[ARGMAX_THREADS / 32];
    threadgroup uint bi1[ARGMAX_THREADS / 32];
    threadgroup float bv2[ARGMAX_THREADS / 32];
    const device float* lr = l + size_t(row) * size_t(n);
    float v1 = -INFINITY, v2 = -INFINITY;
    uint i1 = 0xffffffffu;
    for (uint i = tix; i < n; i += ARGMAX_THREADS) {
        float x = lr[i];
        if (x > v1) {
            v2 = v1;
            v1 = x;
            i1 = i;
        } else if (x > v2) {
            v2 = x;
        }
    }
    for (uint o = 16; o > 0; o >>= 1) {
        float ov1 = simd_shuffle_down(v1, o);
        uint oi1 = simd_shuffle_down(i1, o);
        float ov2 = simd_shuffle_down(v2, o);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
            v2 = max(v1, ov2);
            v1 = ov1;
            i1 = oi1;
        } else {
            v2 = max(v2, ov1);
        }
    }
    if (lid == 0) {
        bv1[sgi] = v1;
        bi1[sgi] = i1;
        bv2[sgi] = v2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tix == 0) {
        for (uint s = 1; s < ARGMAX_THREADS / 32; s++) {
            float ov1 = bv1[s];
            uint oi1 = bi1[s];
            float ov2 = bv2[s];
            if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
                v2 = max(v1, ov2);
                v1 = ov1;
                i1 = oi1;
            } else {
                v2 = max(v2, ov1);
            }
        }
        out[row] = Top2Pair{i1 == 0xffffffffu ? 0u : i1, v1 - v2};
    }
}

struct GatherArgs {
    uint cols;
    uint row_words;
};

// Row tok[0] of a repacked Q6_K matrix: d * scale * (q - 32), as the CPU does it.
kernel void gather_q6k(const device uint* w [[buffer(0)]], const device uint* tok [[buffer(1)]],
                       device float* x [[buffer(2)]], device float* emb [[buffer(3)]],
                       constant GatherArgs& a [[buffer(4)]], uint tix [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    const device uint* row = w + tok[0] * a.row_words;
    for (uint c = tix; c < a.cols; c += 256) {
        const device uint* blk = row + (c / 256) * 53;
        uint i = c % 256;
        float d = as_type<float>(blk[0]);
        int sc = int((blk[1 + i / 64] >> ((i / 16 % 4) * 8)) & 0xffu);
        sc = sc > 127 ? sc - 256 : sc;
        uint q = ((blk[5 + i / 8] >> (4 * (i % 8))) & 15u) | (((blk[37 + i / 16] >> (2 * (i % 16))) & 3u) << 4);
        float v = d * float(sc) * float(int(q) - 32);
        x[c] = v;
        emb[c] = v;
    }
}

// Row tok[0] of an MLX 4-bit (A4_64) matrix: scale * q + bias, as the CPU does it.
kernel void gather_a4(const device uint* w [[buffer(0)]], const device uint* tok [[buffer(1)]],
                      device float* x [[buffer(2)]], device float* emb [[buffer(3)]],
                      constant GatherArgs& a [[buffer(4)]], uint tix [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    const device uint* row = w + tok[0] * a.row_words;
    for (uint c = tix; c < a.cols; c += 256) {
        const device uint* blk = row + (c / 64) * 9;
        uint i = c % 64;
        uint h = blk[0];
        float sc = float(as_type<half>(ushort(h & 0xffffu)));
        float bi = float(as_type<half>(ushort(h >> 16)));
        float v = sc * float((blk[1 + i / 8] >> (4 * (i % 8))) & 15u) + bi;
        x[c] = v;
        emb[c] = v;
    }
}

// Flat topological draft-tree node matching `zebra::tree::TreeNode` (16 B std430 ABI).
struct TreeNode {
    uint token;
    int parent;
    uint depth;
    uint ancestors;
};

// Batched embedding gather for `TreeNode[tg.x].token` on tied Q6_K output/embed matrix.
kernel void gather_q6k_tree(const device uint* w [[buffer(0)]], const device TreeNode* nodes [[buffer(1)]],
                            device float* x [[buffer(2)]], constant GatherArgs& a [[buffer(3)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint t = tg.x;
    const device uint* row = w + nodes[t].token * a.row_words;
    device float* dst = x + t * a.cols;
    for (uint c = tix; c < a.cols; c += 256) {
        const device uint* blk = row + (c / 256) * 53;
        uint i = c % 256;
        float d = as_type<float>(blk[0]);
        int sc = int((blk[1 + i / 64] >> ((i / 16 % 4) * 8)) & 0xffu);
        sc = sc > 127 ? sc - 256 : sc;
        uint q = ((blk[5 + i / 8] >> (4 * (i % 8))) & 15u) | (((blk[37 + i / 16] >> (2 * (i % 16))) & 3u) << 4);
        dst[c] = d * float(sc) * float(int(q) - 32);
    }
}

// Batched embedding gather for `TreeNode[tg.x].token` on tied A4_64 output/embed matrix.
kernel void gather_a4_tree(const device uint* w [[buffer(0)]], const device TreeNode* nodes [[buffer(1)]],
                           device float* x [[buffer(2)]], constant GatherArgs& a [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint t = tg.x;
    const device uint* row = w + nodes[t].token * a.row_words;
    device float* dst = x + t * a.cols;
    for (uint c = tix; c < a.cols; c += 256) {
        const device uint* blk = row + (c / 64) * 9;
        uint i = c % 64;
        uint h = blk[0];
        float sc = float(as_type<half>(ushort(h & 0xffffu)));
        float bi = float(as_type<half>(ushort(h >> 16)));
        dst[c] = sc * float((blk[1 + i / 8] >> (4 * (i % 8))) & 15u) + bi;
    }
}

struct NormArgs {
    uint n;    // width
    float eps;
    uint pad0;
    uint pad1;
};

// y = x * w / sqrt(mean(x^2) + eps), one thread group of NORM_THREADS per token: a
// single SIMD group walking 3072 values one after another made every norm a long
// serial wait while generating, 57 times a token.
#define NORM_THREADS 256

kernel void rmsnorm(const device float* x [[buffer(0)]], const device float* w [[buffer(1)]],
                    device float* y [[buffer(2)]], constant NormArgs& a [[buffer(3)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]],
                    uint sgi [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float part[NORM_THREADS / 32];
    const device float* xp = x + tg.x * a.n;
    device float* yp = y + tg.x * a.n;
    float ss = 0.0f;
    for (uint i = tix; i < a.n; i += NORM_THREADS) {
        ss += xp[i] * xp[i];
    }
    ss = simd_sum(ss);
    if (lid == 0) {
        part[sgi] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < NORM_THREADS / 32; i++) {
        ss += part[i];
    }
    float inv = 1.0f / sqrt(ss / float(a.n) + a.eps);
    for (uint i = tix; i < a.n; i += NORM_THREADS) {
        yp[i] = xp[i] * inv * w[i];
    }
}

// Attention biases and per-head q/k norms (Qwen 2 and 3), in place on the fresh q, k
// and v of every token, before the rotation: one SIMD group per head and token.
// Layers without either never dispatch this.
struct PrepArgs {
    uint heads;    // query heads
    uint kv_heads;
    uint hd;       // head width
    uint flags;    // 1: biases, 2: q norm, 4: k norm
    float eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

// x += b, then x = x * w / sqrt(mean(x^2) + eps) over the head, as asked.
static inline void prep_head(device float* x, const device float* b, const device float* w,
                             uint hd, bool bias, bool norm, float eps, uint lid) {
    float ss = 0.0f;
    for (uint i = lid; i < hd; i += 32) {
        float v = x[i];
        if (bias) {
            v += b[i];
            x[i] = v;
        }
        ss += v * v;
    }
    if (norm) {
        ss = simd_sum(ss);
        float inv = 1.0f / sqrt(ss / float(hd) + eps);
        for (uint i = lid; i < hd; i += 32) {
            x[i] = x[i] * (inv * w[i]);
        }
    }
}

// `bias` holds the q, k and v biases one after another, `nw` the q and the k norm.
kernel void qkv_prep(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
                     device float* v [[buffer(2)]], const device float* bias [[buffer(3)]],
                     const device float* nw [[buffer(4)]], constant PrepArgs& a [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
    uint head = tg.x, t = tg.y;
    uint qd = a.heads * a.hd, kvd = a.kv_heads * a.hd;
    bool bias_on = (a.flags & 1) != 0;
    prep_head(q + t * qd + head * a.hd, bias + head * a.hd, nw, a.hd, bias_on, (a.flags & 2) != 0, a.eps, lid);
    if (head < a.kv_heads) {
        prep_head(k + t * kvd + head * a.hd, bias + qd + head * a.hd, nw + a.hd, a.hd, bias_on, (a.flags & 4) != 0, a.eps, lid);
        if (bias_on) {
            prep_head(v + t * kvd + head * a.hd, bias + qd + kvd + head * a.hd, nw, a.hd, true, false, a.eps, lid);
        }
    }
}

struct RopeArgs {
    uint heads;    // query heads
    uint kv_heads;
    uint hd;       // head width
    uint rot;      // rotated dimensions per head
    uint neox;     // 1: halves (i, i + rot/2), 0: adjacent pairs
    uint pos0;     // position of token 0
    uint kvd;      // kv_heads * hd
    uint pad0;
};

// Rotates the queries in place, and writes the rotated keys and the values as halves
// into the cache at their positions. `tab` holds (cos, sin) per token and frequency,
// computed on the CPU in double precision.
static inline void rope_store_impl(device float* q, const device float* k, const device float* v,
                                   device half* kc, device half* vc, const device float* tab,
                                   RopeArgs a, uint3 gid) {
    uint half_hd = a.hd / 2;
    uint qd = a.heads * a.hd;
    if (gid.x >= a.heads * half_hd) {
        return;
    }
    uint t = gid.y;
    uint head = gid.x / half_hd;
    uint p = gid.x % half_hd;
    uint ia = 2 * p, ib = 2 * p + 1;
    float c = 1.0f, s = 0.0f;
    if (p < a.rot / 2) {
        c = tab[(t * half_hd + p) * 2];
        s = tab[(t * half_hd + p) * 2 + 1];
        if (a.neox != 0) {
            ia = p;
            ib = p + a.rot / 2;
        }
    }
    device float* qh = q + t * qd + head * a.hd;
    float x0 = qh[ia], x1 = qh[ib];
    qh[ia] = x0 * c - x1 * s;
    qh[ib] = x0 * s + x1 * c;
    if (head < a.kv_heads) {
        const device float* kh = k + t * a.kvd + head * a.hd;
        const device float* vh = v + t * a.kvd + head * a.hd;
        uint at = (a.pos0 + t) * a.kvd + head * a.hd;
        float k0 = kh[ia], k1 = kh[ib];
        kc[at + ia] = half(k0 * c - k1 * s);
        kc[at + ib] = half(k0 * s + k1 * c);
        vc[at + 2 * p] = half(vh[2 * p]);
        vc[at + 2 * p + 1] = half(vh[2 * p + 1]);
    }
}

kernel void rope_store(device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
                       const device float* v [[buffer(2)]], device half* kc [[buffer(3)]],
                       device half* vc [[buffer(4)]], const device float* tab [[buffer(5)]],
                       constant RopeArgs& a [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {
    rope_store_impl(q, k, v, kc, vc, tab, a, gid);
}

// Symmetric per-head int8 KV store matching Vulkan's kv_store_int8.comp format:
// char[hd] quantized values (scale = max(|x|) / 127.0) + one f32 scale per (pos, kv_head).
// One SIMD group (32 threads) per (head, token); handles hd <= 128, hd % 4 == 0, both
// adjacent and neox RoPE layouts, and partial rot < hd.
kernel void rope_store_i8(device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
                          const device float* v [[buffer(2)]], device char* kc_q [[buffer(3)]],
                          device char* vc_q [[buffer(4)]], const device float* tab [[buffer(5)]],
                          constant RopeArgs& a [[buffer(6)]], device float* kc_s [[buffer(7)]],
                          device float* vc_s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float kbuf[128];
    threadgroup float vbuf[128];
    uint head = tg.x, t = tg.y;
    uint half_hd = a.hd / 2;
    uint qd = a.heads * a.hd;
    device float* qh = q + t * qd + head * a.hd;
    for (uint p = lid; p < half_hd; p += 32) {
        uint ia = 2 * p, ib = 2 * p + 1;
        float c = 1.0f, s = 0.0f;
        if (p < a.rot / 2) {
            c = tab[(t * half_hd + p) * 2];
            s = tab[(t * half_hd + p) * 2 + 1];
            if (a.neox != 0) {
                ia = p;
                ib = p + a.rot / 2;
            }
        }
        float x0 = qh[ia], x1 = qh[ib];
        qh[ia] = x0 * c - x1 * s;
        qh[ib] = x0 * s + x1 * c;
        if (head < a.kv_heads) {
            const device float* kh = k + t * a.kvd + head * a.hd;
            const device float* vh = v + t * a.kvd + head * a.hd;
            float k0 = kh[ia], k1 = kh[ib];
            kbuf[ia] = k0 * c - k1 * s;
            kbuf[ib] = k0 * s + k1 * c;
            vbuf[2 * p] = vh[2 * p];
            vbuf[2 * p + 1] = vh[2 * p + 1];
        }
    }
    if (head >= a.kv_heads) {
        return;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float kmax = 0.0f, vmax = 0.0f;
    for (uint i = lid; i < a.hd; i += 32) {
        kmax = max(kmax, abs(kbuf[i]));
        vmax = max(vmax, abs(vbuf[i]));
    }
    kmax = simd_max(kmax);
    vmax = simd_max(vmax);
    float ks = kmax / 127.0f;
    float vs = vmax / 127.0f;
    float kinv = kmax == 0.0f ? 0.0f : (127.0f / kmax);
    float vinv = vmax == 0.0f ? 0.0f : (127.0f / vmax);
    uint q_at = (a.pos0 + t) * a.kvd + head * a.hd;
    uint s_at = (a.pos0 + t) * a.kv_heads + head;
    if (lid == 0) {
        kc_s[s_at] = ks;
        vc_s[s_at] = vs;
    }
    uint g4 = a.hd / 4;
    if (lid < g4) {
        uint e = lid * 4;
        char4 kq, vq;
        for (uint u = 0; u < 4; u++) {
            float kp = kbuf[e + u] * kinv;
            int ki = kmax == 0.0f ? 0 : clamp(kp >= 0.0f ? int(kp + 0.5f) : int(kp - 0.5f), -127, 127);
            float vp = vbuf[e + u] * vinv;
            int vi = vmax == 0.0f ? 0 : clamp(vp >= 0.0f ? int(vp + 0.5f) : int(vp - 0.5f), -127, 127);
            kq[u] = char(ki);
            vq[u] = char(vi);
        }
        *(device char4*)(kc_q + q_at + e) = kq;
        *(device char4*)(vc_q + q_at + e) = vq;
    }
}

// A step shared by several sequences (up to 4, zebra serve --parallel): token t's
// cache, position and scratch are its own sequence's. One dispatch for all of them,
// each doing exactly what its own one-token dispatch does.
struct Members {
    uint pos0[4];
    uint ctx[4];
    uint n;
    uint pad0, pad1, pad2;
};

#define PICK(z, a0, a1, a2, a3) ((z) == 0 ? (a0) : (z) == 1 ? (a1) : (z) == 2 ? (a2) : (a3))

kernel void rope_store_m(device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
                         const device float* v [[buffer(2)]], const device float* tab [[buffer(5)]],
                         constant RopeArgs& a [[buffer(6)]], constant Members& mb [[buffer(7)]],
                         device half* kc0 [[buffer(10)]], device half* kc1 [[buffer(11)]],
                         device half* kc2 [[buffer(12)]], device half* kc3 [[buffer(13)]],
                         device half* vc0 [[buffer(14)]], device half* vc1 [[buffer(15)]],
                         device half* vc2 [[buffer(16)]], device half* vc3 [[buffer(17)]],
                         uint3 gid [[thread_position_in_grid]]) {
    uint t = gid.y;
    if (t >= mb.n) {
        return;
    }
    RopeArgs b = a;
    // The one-token form stores at row pos0 + t: pos0 - t wraps and comes back.
    b.pos0 = mb.pos0[t] - t;
    rope_store_impl(q, k, v, PICK(t, kc0, kc1, kc2, kc3), PICK(t, vc0, vc1, vc2, vc3), tab, b, gid);
}

struct AttArgs {
    uint heads;
    uint group;  // query heads per key head
    uint hd;
    uint kvd;
    uint pos0;
    uint ctx;    // scores row length
    float scale;
    uint ntok;   // tokens in the pass (attend_tile)
};

#define ATT_THREADS 256

// One thread group per (head, token): scores over every key so far, softmax, and the
// weighted sum of the values. `sc` is scratch, `[token][head][ctx]`.
// The body of `attend`, with the scores `s` in thread group or device memory.
template <typename S>
inline void attend_impl(const device float* q, const device half* kc, const device half* vc, S s,
                        device float* out, constant AttArgs& a, uint3 tg, uint tix, uint sgi, uint lid, uint nsg,
                        threadgroup float* red_max, threadgroup float* red_sum, threadgroup float* qs,
                        threadgroup float4* part) {
    uint h = tg.x, t = tg.y;
    uint n = a.pos0 + t + 1;
    uint qd = a.heads * a.hd;
    const device float* qh = q + t * qd + h * a.hd;
    uint ko = (h / a.group) * a.hd;

    // The query in thread group memory (heads up to 256 wide), read by every key.
    bool fast = a.hd <= 256 && a.hd % 4 == 0 && ATT_THREADS % (a.hd / 4) == 0;
    if (fast) {
        for (uint i = tix; i < a.hd; i += ATT_THREADS) {
            qs[i] = qh[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mx = -3.0e38f;
    for (uint j = tix; j < n; j += ATT_THREADS) {
        const device half* kj = kc + j * a.kvd + ko;
        float d = 0.0f;
        if (fast) {
            for (uint i = 0; i < a.hd; i += 4) {
                d += dot(float4(qs[i], qs[i + 1], qs[i + 2], qs[i + 3]), float4(*(const device half4*)(kj + i)));
            }
        } else {
            for (uint i = 0; i < a.hd; i += 4) {
                d += dot(float4(qh[i], qh[i + 1], qh[i + 2], qh[i + 3]), float4(float(kj[i]), float(kj[i + 1]), float(kj[i + 2]), float(kj[i + 3])));
            }
        }
        d *= a.scale;
        s[j] = d;
        mx = max(mx, d);
    }
    mx = simd_max(mx);
    if (lid == 0) {
        red_max[sgi] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red_max[0];
    for (uint i = 1; i < nsg; i++) {
        mx = max(mx, red_max[i]);
    }

    float sum = 0.0f;
    for (uint j = tix; j < n; j += ATT_THREADS) {
        float e = exp(s[j] - mx);
        s[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lid == 0) {
        red_sum[sgi] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = 0.0f;
    for (uint i = 0; i < nsg; i++) {
        sum += red_sum[i];
    }
    float inv = 1.0f / sum;

    if (fast) {
        // Every thread sums four dimensions over one slice of the keys (slice k takes
        // keys k, k + slices, ...); the slices are added in thread group memory.
        uint groups = a.hd / 4, slices = ATT_THREADS / groups;
        uint g = tix % groups, k = tix / groups;
        const device half* vp = vc + ko + g * 4;
        float4 o = 0.0f;
        for (uint j = k; j < n; j += slices) {
            o += s[j] * float4(*(const device half4*)(vp + j * a.kvd));
        }
        part[tix] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k == 0) {
            for (uint i = 1; i < slices; i++) {
                o += part[i * groups + g];
            }
            *(device float4*)(out + t * qd + h * a.hd + g * 4) = o * inv;
        }
        return;
    }
    for (uint e = tix; e < a.hd; e += ATT_THREADS) {
        const device half* vp = vc + ko + e;
        float o = 0.0f;
        for (uint j = 0; j < n; j++) {
            o += s[j] * float(vp[j * a.kvd]);
        }
        out[t * qd + h * a.hd + e] = o * inv;
    }
}

// Prompts up to ATT_TG_KEYS keys keep the scores in thread group memory.
#define ATT_TG_KEYS 4096

kernel void attend(const device float* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                   const device half* vc [[buffer(2)]], device float* sc [[buffer(3)]],
                   device float* out [[buffer(4)]], constant AttArgs& a [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]],
                   uint sgi [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]],
                   uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red_max[ATT_THREADS / 32];
    threadgroup float red_sum[ATT_THREADS / 32];
    threadgroup float qs[256];
    threadgroup float4 part[ATT_THREADS];
    threadgroup float st[ATT_TG_KEYS];
    uint n = a.pos0 + tg.y + 1;
    if (n <= ATT_TG_KEYS) {
        attend_impl(q, kc, vc, (threadgroup float*)st, out, a, tg, tix, sgi, lid, nsg, red_max, red_sum, qs, part);
    } else {
        attend_impl(q, kc, vc, sc + (tg.y * a.heads + tg.x) * a.ctx, out, a, tg, tix, sgi, lid, nsg, red_max, red_sum, qs, part);
    }
}

// One generated token's attention split over chunks of DCH keys and grouped by KV
// head: each thread group takes one (kv_head, chunk), loads every key and value once
// as coalesced half4 across up to 4 query heads sharing that KV head, and accumulates
// online softmax in registers (exp2, zero per-key barriers, zero sc[] buffer). Parts
// stay in the exact [head][chunk][hd], [head][chunk] max, [head][chunk] sum layout;
// attend_join caches exp(m[c] - mx) once per chunk and reads float4 coalesced.
// Heads up to 128 wide, a multiple of 32.
#define DCH 256
#define ATT_LOG2E 1.4426950408889634f

static inline void attend_part_impl(const device float* q, const device half* kc, const device half* vc,
                                    device float* part, AttArgs a, uint3 tg, uint sgi, uint lid,
                                    threadgroup float* rm, threadgroup float* rl, threadgroup float4* ro) {
    uint kvh = tg.x, c = tg.y;
    uint n = a.pos0 + 1;
    uint chunks = (n + DCH - 1) / DCH;
    uint j0 = c * DCH, j1 = min(n, j0 + DCH);
    uint ko = kvh * a.hd;
    bool active = (lid * 4) < a.hd;
    const float sc2 = a.scale * ATT_LOG2E;
    for (uint g0 = 0; g0 < a.group; g0 += 4) {
        uint gn = min(4u, a.group - g0);
        float4 qr[4], acc[4];
        float mm[4], ll[4];
        for (uint g = 0; g < 4; g++) {
            uint h = kvh * a.group + g0 + g;
            qr[g] = (active && g < gn) ? (*(const device float4*)(q + h * a.hd + lid * 4)) * sc2 : float4(0.0f);
            acc[g] = float4(0.0f);
            mm[g] = -3.0e38f;
            ll[g] = 0.0f;
        }
        for (uint j = j0 + sgi; j < j1; j += 8) {
            uint off = j * a.kvd + ko + lid * 4;
            float4 kv = active ? float4(*(const device half4*)(kc + off)) : float4(0.0f);
            float4 vv = active ? float4(*(const device half4*)(vc + off)) : float4(0.0f);
            if (gn == 3) {
                float s0 = simd_sum(dot(qr[0], kv));
                float s1 = simd_sum(dot(qr[1], kv));
                float s2 = simd_sum(dot(qr[2], kv));
                float m0 = max(mm[0], s0), p0 = exp2(s0 - m0), a0 = exp2(mm[0] - m0);
                ll[0] = ll[0] * a0 + p0; acc[0] = acc[0] * a0 + vv * p0; mm[0] = m0;
                float m1 = max(mm[1], s1), p1 = exp2(s1 - m1), a1 = exp2(mm[1] - m1);
                ll[1] = ll[1] * a1 + p1; acc[1] = acc[1] * a1 + vv * p1; mm[1] = m1;
                float m2 = max(mm[2], s2), p2 = exp2(s2 - m2), a2 = exp2(mm[2] - m2);
                ll[2] = ll[2] * a2 + p2; acc[2] = acc[2] * a2 + vv * p2; mm[2] = m2;
            } else {
                for (uint g = 0; g < gn; g++) {
                    float s = simd_sum(dot(qr[g], kv));
                    float mn = max(mm[g], s), p = exp2(s - mn), al = exp2(mm[g] - mn);
                    ll[g] = ll[g] * al + p;
                    acc[g] = acc[g] * al + vv * p;
                    mm[g] = mn;
                }
            }
        }
        for (uint g = 0; g < gn; g++) {
            uint h = kvh * a.group + g0 + g;
            if (lid == 0) {
                rm[sgi] = mm[g];
                rl[sgi] = ll[g];
            }
            ro[sgi * 32 + lid] = acc[g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0) {
                float mx = rm[0];
                for (uint s = 1; s < 8; s++) {
                    mx = max(mx, rm[s]);
                }
                float sum = 0.0f;
                float4 o = float4(0.0f);
                for (uint s = 0; s < 8; s++) {
                    float w = exp2(rm[s] - mx);
                    sum += w * rl[s];
                    o += w * ro[s * 32 + lid];
                }
                if (active) {
                    *(device float4*)(part + (h * chunks + c) * a.hd + lid * 4) = o;
                }
                if (lid == 0) {
                    part[a.heads * chunks * a.hd + h * chunks + c] = mx * (1.0f / ATT_LOG2E);
                    part[a.heads * chunks * (a.hd + 1) + h * chunks + c] = sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void attend_part(const device float* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                        const device half* vc [[buffer(2)]], device float* part [[buffer(3)]],
                        constant AttArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
                        uint sgi [[simdgroup_index_in_threadgroup]],
                        uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float rm[8];
    threadgroup float rl[8];
    threadgroup float4 ro[256];
    attend_part_impl(q, kc, vc, part, a, tg, sgi, lid, rm, rl, ro);
}

// Symmetric per-head int8 KV short/fallback attention (mirrors `attend`, reads char4
// K/V + one f32 scale per (pos, kv_head)).
template <typename S>
inline void attend_i8_impl(const device float* q, const device char* kc_q, const device char* vc_q,
                           const device float* kc_s, const device float* vc_s, S s,
                           device float* out, constant AttArgs& a, uint3 tg, uint tix, uint sgi, uint lid, uint nsg,
                           threadgroup float* red_max, threadgroup float* red_sum, threadgroup float* qs,
                           threadgroup float4* part) {
    uint h = tg.x, t = tg.y;
    uint n = a.pos0 + t + 1;
    uint qd = a.heads * a.hd;
    uint kv_heads = a.heads / a.group;
    uint kvh = h / a.group;
    uint ko = kvh * a.hd;
    const device float* qh = q + t * qd + h * a.hd;
    for (uint i = tix; i < a.hd; i += ATT_THREADS) {
        qs[i] = qh[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = -3.0e38f;
    for (uint j = tix; j < n; j += ATT_THREADS) {
        const device char* kj = kc_q + j * a.kvd + ko;
        float ks = kc_s[j * kv_heads + kvh];
        float d = 0.0f;
        for (uint i = 0; i < a.hd; i += 4) {
            d += dot(float4(qs[i], qs[i + 1], qs[i + 2], qs[i + 3]), float4(*(const device char4*)(kj + i)));
        }
        d *= ks * a.scale;
        s[j] = d;
        mx = max(mx, d);
    }
    mx = simd_max(mx);
    if (lid == 0) {
        red_max[sgi] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red_max[0];
    for (uint i = 1; i < nsg; i++) {
        mx = max(mx, red_max[i]);
    }

    float sum = 0.0f;
    for (uint j = tix; j < n; j += ATT_THREADS) {
        float e = exp(s[j] - mx);
        s[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lid == 0) {
        red_sum[sgi] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = 0.0f;
    for (uint i = 0; i < nsg; i++) {
        sum += red_sum[i];
    }
    float inv = 1.0f / sum;

    bool fast = a.hd <= 128 && a.hd % 4 == 0 && ATT_THREADS % (a.hd / 4) == 0;
    if (fast) {
        uint groups = a.hd / 4, slices = ATT_THREADS / groups;
        uint g = tix % groups, k = tix / groups;
        const device char* vp = vc_q + ko + g * 4;
        float4 o = 0.0f;
        for (uint j = k; j < n; j += slices) {
            float vs = vc_s[j * kv_heads + kvh];
            o += (s[j] * vs) * float4(*(const device char4*)(vp + j * a.kvd));
        }
        part[tix] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k == 0) {
            for (uint i = 1; i < slices; i++) {
                o += part[i * groups + g];
            }
            *(device float4*)(out + t * qd + h * a.hd + g * 4) = o * inv;
        }
        return;
    }
    for (uint e = tix; e < a.hd; e += ATT_THREADS) {
        const device char* vp = vc_q + ko + e;
        float o = 0.0f;
        for (uint j = 0; j < n; j++) {
            o += (s[j] * vc_s[j * kv_heads + kvh]) * float(vp[j * a.kvd]);
        }
        out[t * qd + h * a.hd + e] = o * inv;
    }
}

kernel void attend_i8(const device float* q [[buffer(0)]], const device char* kc_q [[buffer(1)]],
                      const device char* vc_q [[buffer(2)]], device float* sc [[buffer(3)]],
                      device float* out [[buffer(4)]], constant AttArgs& a [[buffer(5)]],
                      const device float* kc_s [[buffer(6)]], const device float* vc_s [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]],
                      uint sgi [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]],
                      uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red_max[ATT_THREADS / 32];
    threadgroup float red_sum[ATT_THREADS / 32];
    threadgroup float qs[128];
    threadgroup float4 part[ATT_THREADS];
    threadgroup float st[ATT_TG_KEYS];
    uint n = a.pos0 + tg.y + 1;
    if (n <= ATT_TG_KEYS) {
        attend_i8_impl(q, kc_q, vc_q, kc_s, vc_s, (threadgroup float*)st, out, a, tg, tix, sgi, lid, nsg, red_max, red_sum, qs, part);
    } else {
        attend_i8_impl(q, kc_q, vc_q, kc_s, vc_s, sc + (tg.y * a.heads + tg.x) * a.ctx, out, a, tg, tix, sgi, lid, nsg, red_max, red_sum, qs, part);
    }
}

// GQA-grouped online-softmax split attention over symmetric per-head int8 KV cache
// (~1.94x smaller DRAM traffic than f16 at hd=128).
// Uses DCH_I8 = 512 so each threadgroup covers the same ~KV byte footprint as f16 DCH = 256,
// and specializes register arrays via template <GN> (eliminating AGX register spill on g=3).
#define DCH_I8 512

template <uint GN>
static inline void attend_part_i8_impl(const device float* q, const device char* kc_q, const device char* vc_q,
                                       device float* part, constant AttArgs& a, const device float* kc_s,
                                       const device float* vc_s, uint3 tg, uint sgi, uint lid,
                                       threadgroup float* rm, threadgroup float* rl, threadgroup float4* ro) {
    uint kvh = tg.x, c = tg.y;
    uint kv_heads = a.heads / a.group;
    uint n = a.pos0 + 1;
    uint chunks = (n + DCH_I8 - 1) / DCH_I8;
    uint j0 = c * DCH_I8, j1 = min(n, j0 + DCH_I8);
    uint ko = kvh * a.hd;
    bool active = (lid * 4) < a.hd;
    const float sc2 = a.scale * ATT_LOG2E;
    for (uint g0 = 0; g0 < a.group; g0 += GN) {
        float4 qr[GN], acc[GN];
        float mm[GN], ll[GN];
        for (uint g = 0; g < GN; g++) {
            uint h = kvh * a.group + min(g0 + g, a.group - 1);
            qr[g] = (active && (g0 + g < a.group)) ? (*(const device float4*)(q + h * a.hd + lid * 4)) * sc2 : float4(0.0f);
            acc[g] = float4(0.0f);
            mm[g] = -3.0e38f;
            ll[g] = 0.0f;
        }
        for (uint j = j0 + sgi; j < j1; j += 8) {
            uint off = j * a.kvd + ko + lid * 4;
            uint s_idx = j * kv_heads + kvh;
            float4 kv = active ? float4(*(const device char4*)(kc_q + off)) : float4(0.0f);
            float4 vv = active ? float4(*(const device char4*)(vc_q + off)) : float4(0.0f);
            float ks = kc_s[s_idx];
            float vs = vc_s[s_idx];
            for (uint g = 0; g < GN; g++) {
                float s = simd_sum(dot(qr[g], kv)) * ks;
                float mn = max(mm[g], s), p = exp2(s - mn), al = exp2(mm[g] - mn);
                ll[g] = ll[g] * al + p;
                acc[g] = acc[g] * al + vv * (vs * p);
                mm[g] = mn;
            }
        }
        for (uint g = 0; g < GN; g++) {
            if (g0 + g >= a.group) {
                break;
            }
            uint h = kvh * a.group + g0 + g;
            if (lid == 0) {
                rm[sgi] = mm[g];
                rl[sgi] = ll[g];
            }
            ro[sgi * 32 + lid] = acc[g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0) {
                float mx = rm[0];
                for (uint s = 1; s < 8; s++) {
                    mx = max(mx, rm[s]);
                }
                float sum = 0.0f;
                float4 o = float4(0.0f);
                for (uint s = 0; s < 8; s++) {
                    float w = exp2(rm[s] - mx);
                    sum += w * rl[s];
                    o += w * ro[s * 32 + lid];
                }
                if (active) {
                    *(device float4*)(part + (h * chunks + c) * a.hd + lid * 4) = o;
                }
                if (lid == 0) {
                    part[a.heads * chunks * a.hd + h * chunks + c] = mx * (1.0f / ATT_LOG2E);
                    part[a.heads * chunks * (a.hd + 1) + h * chunks + c] = sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void attend_part_i8(const device float* q [[buffer(0)]], const device char* kc_q [[buffer(1)]],
                           const device char* vc_q [[buffer(2)]], device float* part [[buffer(3)]],
                           constant AttArgs& a [[buffer(5)]], const device float* kc_s [[buffer(6)]],
                           const device float* vc_s [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint sgi [[simdgroup_index_in_threadgroup]],
                           uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float rm[8];
    threadgroup float rl[8];
    threadgroup float4 ro[256];
    attend_part_i8_impl<4>(q, kc_q, vc_q, part, a, kc_s, vc_s, tg, sgi, lid, rm, rl, ro);
}

kernel void attend_part_i8_g3(const device float* q [[buffer(0)]], const device char* kc_q [[buffer(1)]],
                              const device char* vc_q [[buffer(2)]], device float* part [[buffer(3)]],
                              constant AttArgs& a [[buffer(5)]], const device float* kc_s [[buffer(6)]],
                              const device float* vc_s [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                              uint sgi [[simdgroup_index_in_threadgroup]],
                              uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float rm[8];
    threadgroup float rl[8];
    threadgroup float4 ro[256];
    attend_part_i8_impl<3>(q, kc_q, vc_q, part, a, kc_s, vc_s, tg, sgi, lid, rm, rl, ro);
}

// Several sequences' tokens (see Members): thread groups (kv_head, chunk, token).
kernel void attend_part_m(const device float* q [[buffer(0)]], constant AttArgs& a [[buffer(5)]],
                          constant Members& mb [[buffer(7)]],
                          const device half* kc0 [[buffer(10)]], const device half* kc1 [[buffer(11)]],
                          const device half* kc2 [[buffer(12)]], const device half* kc3 [[buffer(13)]],
                          const device half* vc0 [[buffer(14)]], const device half* vc1 [[buffer(15)]],
                          const device half* vc2 [[buffer(16)]], const device half* vc3 [[buffer(17)]],
                          device float* sc0 [[buffer(18)]], device float* sc1 [[buffer(19)]],
                          device float* sc2 [[buffer(20)]], device float* sc3 [[buffer(21)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint sgi [[simdgroup_index_in_threadgroup]],
                          uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float rm[8];
    threadgroup float rl[8];
    threadgroup float4 ro[256];
    uint t = tg.z;
    AttArgs b = a;
    b.pos0 = mb.pos0[t];
    b.ctx = mb.ctx[t];
    if (t >= mb.n || tg.y >= (b.pos0 + DCH) / DCH) {
        return;
    }
    attend_part_impl(q + t * a.heads * a.hd, PICK(t, kc0, kc1, kc2, kc3), PICK(t, vc0, vc1, vc2, vc3),
                     PICK(t, sc0, sc1, sc2, sc3), b, tg, sgi, lid, rm, rl, ro);
}

template <uint DCH_V>
static inline void attend_join_impl(const device float* part, device float* out, AttArgs a, uint3 tg,
                                    uint tix, uint sgi, uint lid, threadgroup float* red, threadgroup float* ws) {
    uint h = tg.x;
    uint n = a.pos0 + 1;
    uint chunks = (n + DCH_V - 1) / DCH_V;
    const device float* m = part + a.heads * chunks * a.hd + h * chunks;
    const device float* l = part + a.heads * chunks * (a.hd + 1) + h * chunks;
    float mx = -3.0e38f;
    for (uint c = tix; c < chunks; c += 256) {
        mx = max(mx, m[c]);
    }
    mx = simd_max(mx);
    if (lid == 0) {
        red[sgi] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    for (uint i = 1; i < 8; i++) {
        mx = max(mx, red[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint c = tix; c < chunks; c += 256) {
        float w = exp(m[c] - mx);
        if (c < 512) {
            ws[c] = w;
        }
        sum += w * l[c];
    }
    sum = simd_sum(sum);
    if (lid == 0) {
        red[sgi] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint i = 0; i < 8; i++) {
        sum += red[i];
    }
    float inv = 1.0f / sum;
    uint g4 = a.hd / 4;
    if (tix < g4) {
        float4 o = float4(0.0f);
        for (uint c = 0; c < chunks; c++) {
            float w = (c < 512) ? ws[c] : exp(m[c] - mx);
            o += w * (*(const device float4*)(part + (h * chunks + c) * a.hd + tix * 4));
        }
        *(device float4*)(out + h * a.hd + tix * 4) = o * inv;
    }
}

kernel void attend_join(const device float* part [[buffer(3)]], device float* out [[buffer(4)]],
                        constant AttArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
                        uint tix [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                        uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    threadgroup float ws[512];
    attend_join_impl<DCH>(part, out, a, tg, tix, sgi, lid, red, ws);
}

kernel void attend_join_i8(const device float* part [[buffer(3)]], device float* out [[buffer(4)]],
                           constant AttArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint tix [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                           uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    threadgroup float ws[512];
    attend_join_impl<DCH_I8>(part, out, a, tg, tix, sgi, lid, red, ws);
}

kernel void attend_join_m(device float* out [[buffer(4)]], constant AttArgs& a [[buffer(5)]],
                          constant Members& mb [[buffer(7)]],
                          const device float* sc0 [[buffer(18)]], const device float* sc1 [[buffer(19)]],
                          const device float* sc2 [[buffer(20)]], const device float* sc3 [[buffer(21)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]],
                          uint sgi [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    threadgroup float ws[512];
    uint t = tg.z;
    if (t >= mb.n) {
        return;
    }
    AttArgs b = a;
    b.pos0 = mb.pos0[t];
    b.ctx = mb.ctx[t];
    attend_join_impl<DCH>(PICK(t, sc0, sc1, sc2, sc3), out + t * a.heads * a.hd, b, tg, tix, sgi, lid, red, ws);
}

// Draft-tree masked attention (F16 or symmetric per-head int8 KV): one thread group
// (256 threads = 8 SIMD groups) per (head, node). Attends unconditionally to prefix
// `0..a.pos0` plus scratch slots `a.pos0 + c` where `(nodes[t].ancestors >> c) & 1 != 0`.
// Online softmax in registers (exp2, zero sc[] buffer, no context-length limit).
// Handles hd % 4 == 0 && hd <= 128.
template <bool I8>
static inline void attend_tree_impl(const device float* q, const device char* kc, const device char* vc,
                                    const device float* kc_s, const device float* vc_s,
                                    const device TreeNode* nodes, device float* out, constant AttArgs& a,
                                    uint3 tg, uint sgi, uint lid,
                                    threadgroup float* rm, threadgroup float* rl, threadgroup float4* ro) {
    uint h = tg.x, t = tg.y;
    uint kv_heads = a.heads / a.group;
    uint kvh = h / a.group;
    uint ko = kvh * a.hd;
    uint qd = a.heads * a.hd;
    bool active = (lid * 4) < a.hd;
    float sc2 = a.scale * ATT_LOG2E;
    float4 qr = active ? (*(const device float4*)(q + t * qd + h * a.hd + lid * 4)) * sc2 : float4(0.0f);
    float4 acc = float4(0.0f);
    float mm = -3.0e38f;
    float ll = 0.0f;
    uint mask = nodes[t].ancestors;

    for (uint j = sgi; j < a.pos0; j += 8) {
        float4 kv, vv;
        float ks = 1.0f, vs = 1.0f;
        if (I8) {
            uint off = j * a.kvd + ko + lid * 4;
            uint si = j * kv_heads + kvh;
            kv = active ? float4(*(const device char4*)(kc + off)) : float4(0.0f);
            vv = active ? float4(*(const device char4*)(vc + off)) : float4(0.0f);
            ks = kc_s[si];
            vs = vc_s[si];
        } else {
            uint off = j * a.kvd + ko + lid * 4;
            kv = active ? float4(*(const device half4*)(((const device half*)kc) + off)) : float4(0.0f);
            vv = active ? float4(*(const device half4*)(((const device half*)vc) + off)) : float4(0.0f);
        }
        float s = simd_sum(dot(qr, kv)) * (I8 ? ks : 1.0f);
        float mn = max(mm, s), p = exp2(s - mn), al = exp2(mm - mn);
        ll = ll * al + p;
        acc = acc * al + vv * (I8 ? vs * p : p);
        mm = mn;
    }
    for (uint c = sgi; c < a.ntok; c += 8) {
        if (((mask >> c) & 1u) != 0u) {
            uint j = a.pos0 + c;
            float4 kv, vv;
            float ks = 1.0f, vs = 1.0f;
            if (I8) {
                uint off = j * a.kvd + ko + lid * 4;
                uint si = j * kv_heads + kvh;
                kv = active ? float4(*(const device char4*)(kc + off)) : float4(0.0f);
                vv = active ? float4(*(const device char4*)(vc + off)) : float4(0.0f);
                ks = kc_s[si];
                vs = vc_s[si];
            } else {
                uint off = j * a.kvd + ko + lid * 4;
                kv = active ? float4(*(const device half4*)(((const device half*)kc) + off)) : float4(0.0f);
                vv = active ? float4(*(const device half4*)(((const device half*)vc) + off)) : float4(0.0f);
            }
            float s = simd_sum(dot(qr, kv)) * (I8 ? ks : 1.0f);
            float mn = max(mm, s), p = exp2(s - mn), al = exp2(mm - mn);
            ll = ll * al + p;
            acc = acc * al + vv * (I8 ? vs * p : p);
            mm = mn;
        }
    }
    if (lid == 0) {
        rm[sgi] = mm;
        rl[sgi] = ll;
    }
    ro[sgi * 32 + lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float mx = -3.0e38f;
        for (uint s = 0; s < 8; s++) {
            if (rl[s] > 0.0f) {
                mx = max(mx, rm[s]);
            }
        }
        float sum = 0.0f;
        float4 o = float4(0.0f);
        for (uint s = 0; s < 8; s++) {
            if (rl[s] > 0.0f) {
                float w = exp2(rm[s] - mx);
                sum += w * rl[s];
                o += w * ro[s * 32 + lid];
            }
        }
        if (active) {
            *(device float4*)(out + t * qd + h * a.hd + lid * 4) = o * (1.0f / sum);
        }
    }
}

kernel void attend_tree(const device float* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                        const device half* vc [[buffer(2)]], device float* out [[buffer(4)]],
                        constant AttArgs& a [[buffer(5)]], const device TreeNode* nodes [[buffer(8)]],
                        uint3 tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]],
                        uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float rm[8];
    threadgroup float rl[8];
    threadgroup float4 ro[256];
    attend_tree_impl<false>(q, (const device char*)kc, (const device char*)vc, nullptr, nullptr, nodes, out, a, tg, sgi, lid, rm, rl, ro);
}

kernel void attend_tree_i8(const device float* q [[buffer(0)]], const device char* kc_q [[buffer(1)]],
                           const device char* vc_q [[buffer(2)]], device float* out [[buffer(4)]],
                           constant AttArgs& a [[buffer(5)]], const device float* kc_s [[buffer(6)]],
                           const device float* vc_s [[buffer(7)]], const device TreeNode* nodes [[buffer(8)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]],
                           uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float rm[8];
    threadgroup float rl[8];
    threadgroup float4 ro[256];
    attend_tree_impl<true>(q, kc_q, vc_q, kc_s, vc_s, nodes, out, a, tg, sgi, lid, rm, rl, ro);
}

// ---------------------------------------------------------------------------------
// Prompt reading: Y[token][row] = sum over columns of X[token][col] * W[row][col] as a
// tiled matrix product (the shape of MLX's "steel" kernels). A thread group of four
// SIMD groups owns a 32-token by 32-row tile of Y. For every 64 columns it
//   1. loads the 32 x 64 activations into thread group memory,
//   2. dequantises the 32 rows x 64 columns of weights into thread group memory
//      (each weight is unpacked once per 32 tokens),
//   3. multiplies with 8x8 SIMD group matrices, each SIMD group owning 16 x 16 of Y.
// ---------------------------------------------------------------------------------
#define GM 32 // tokens per tile
#define GN 32 // rows per tile
#define GK 64 // columns per step

// Thread `tix` (0..127) writes 16 weights of rows `tix / 4`, `tix / 4 + 32`, ... below
// NN: Q4_K. The tile `B` is [64 columns][NN rows] of T, or with NK [NN rows][64 columns].
template <typename T, uint NN, bool NK = false>
inline void gemm_load_q4k(const device uint* w, constant MatArgs& a, uint row0, uint b, uint j, uint tix, threadgroup T* B) {
    for (uint n = tix >> 2; n < NN; n += 32) {
        uint row = min(row0 + n, a.rows - 1);
        const device uint* blk = w + row * a.row_words + b * 37;
        uint h = blk[0];
        float d = float(as_type<half>(ushort(h & 0xffffu)));
        float dmin = float(as_type<half>(ushort(h >> 16)));
        uint sc = blk[1 + j];
        float s_lo = d * float(sc & 0xffu);
        float s_hi = d * float((sc >> 8) & 0xffu);
        float b_lo = -dmin * float((sc >> 16) & 0xffu);
        float b_hi = -dmin * float(sc >> 24);
        for (uint u = 0; u < 2; u++) {
            uint wi = (tix & 3) * 2 + u; // word 0..7 of this group's 32 bytes
            uint q = blk[5 + j * 8 + wi];
            for (uint i = 0; i < 4; i++) {
                uint k = wi * 4 + i;
                B[NK ? n * 64 + k : k * NN + n] = T(s_lo * float((q >> (8 * i)) & 15u) + b_lo);
                B[NK ? n * 64 + k + 32 : (k + 32) * NN + n] = T(s_hi * float((q >> (8 * i + 4)) & 15u) + b_hi);
            }
        }
    }
}

// The same for Q6_K: thread `tix` writes columns 16 * (tix % 4) .. + 16 of rows
// `tix / 4`, `tix / 4 + 32`, ...
template <typename T, uint NN, bool NK = false>
inline void gemm_load_q6k(const device uint* w, constant MatArgs& a, uint row0, uint b, uint j, uint tix, threadgroup T* B) {
    uint qd = tix & 3;
    uint sub = j * 4 + qd; // 16-column sub-block 0..15
    for (uint n = tix >> 2; n < NN; n += 32) {
        uint row = min(row0 + n, a.rows - 1);
        const device uint* blk = w + row * a.row_words + b * 53;
        float d = as_type<float>(blk[0]);
        int sci = int((blk[1 + (sub >> 2)] >> ((sub & 3) * 8)) & 0xffu);
        sci = sci > 127 ? sci - 256 : sci;
        float s = d * float(sci);
        uint hi = blk[37 + sub];
        for (uint u = 0; u < 2; u++) {
            uint lo = blk[5 + sub * 2 + u];
            for (uint i = 0; i < 8; i++) {
                uint e = u * 8 + i;
                uint q = ((lo >> (4 * i)) & 15u) | (((hi >> (2 * e)) & 3u) << 4);
                B[NK ? n * 64 + qd * 16 + e : (qd * 16 + e) * NN + n] = T(s * (float(q) - 32.0f));
            }
        }
    }
}

// The same for MLX 4-bit (A4_64): the 64 columns of step j of block b are one block;
// thread `tix` writes columns 16 * (tix % 4) .. + 16 of rows `tix / 4`, `tix / 4 + 32`, ...
template <typename T, uint NN, bool NK = false, uint KS = 64>
inline void gemm_load_a4(const device uint* w, constant MatArgs& a, uint row0, uint b, uint j, uint tix, threadgroup T* B, uint koff = 0) {
    uint qq = tix & 3;
    for (uint n = tix >> 2; n < NN; n += 32) {
        uint row = min(row0 + n, a.rows - 1);
        const device uint* blk = w + row * a.row_words + (b * 4 + j) * 9;
        uint h = blk[0];
        float sc = float(as_type<half>(ushort(h & 0xffffu)));
        float bi = float(as_type<half>(ushort(h >> 16)));
        for (uint u = 0; u < 2; u++) {
            uint q = blk[1 + 2 * qq + u];
            for (uint i = 0; i < 8; i++) {
                uint k = 16 * qq + 8 * u + i;
                T v = T(sc * float((q >> (4 * i)) & 15u) + bi);
                if (NK) {
                    B[n * KS + koff + k] = v;
                } else {
                    B[k * NN + n] = v;
                }
            }
        }
    }
}

// The tile's body; `w` is the matrix (an expert's, in `moe_gemm_*`).
#define GEMM_BODY(LOAD)                                                                                              \
        threadgroup float A[GM * GK];                                                                                \
        threadgroup float B[GK * GN];                                                                                \
        uint row0 = tg.x * GN;                                                                                       \
        uint tok0 = tg.y * GM;                                                                                       \
        uint sm = (sg >> 1) * 16, sn = (sg & 1) * 16;                                                                \
        simdgroup_float8x8 C[4];                                                                                     \
        for (uint i = 0; i < 4; i++) {                                                                               \
            C[i] = simdgroup_float8x8(0.0f);                                                                         \
        }                                                                                                            \
        uint am = tix >> 2;                                                                                          \
        uint at = min(tok0 + am, a.n_tok - 1);                                                                       \
        uint ak = (tix & 3) * 16;                                                                                    \
        uint nb = a.cols / 256;                                                                                      \
        for (uint b = 0; b < nb; b++) {                                                                              \
            for (uint j = 0; j < 4; j++) {                                                                           \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                                     \
                const device float* xp = x + at * a.cols + b * 256 + j * 64 + ak;                                    \
                if (a.silu != 0) {                                                                                   \
                    const device float* gp = x2 + at * a.cols + b * 256 + j * 64 + ak;                               \
                    for (uint i = 0; i < 16; i++) {                                                                  \
                        float v = xp[i];                                                                             \
                        A[am * GK + ak + i] = v / (1.0f + exp(-v)) * gp[i];                                          \
                    }                                                                                                \
                } else {                                                                                             \
                    for (uint i = 0; i < 16; i++) {                                                                  \
                        A[am * GK + ak + i] = xp[i];                                                                 \
                    }                                                                                                \
                }                                                                                                    \
                LOAD<float, GN>(w, a, row0, b, j, tix, B);                                                                      \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                                     \
                for (uint kk = 0; kk < GK / 8; kk++) {                                                               \
                    simdgroup_float8x8 a0, a1, b0, b1;                                                               \
                    simdgroup_load(a0, A + sm * GK + kk * 8, GK);                                                    \
                    simdgroup_load(a1, A + (sm + 8) * GK + kk * 8, GK);                                              \
                    simdgroup_load(b0, B + kk * 8 * GN + sn, GN);                                                    \
                    simdgroup_load(b1, B + kk * 8 * GN + sn + 8, GN);                                                \
                    simdgroup_multiply_accumulate(C[0], a0, b0, C[0]);                                               \
                    simdgroup_multiply_accumulate(C[1], a0, b1, C[1]);                                               \
                    simdgroup_multiply_accumulate(C[2], a1, b0, C[2]);                                               \
                    simdgroup_multiply_accumulate(C[3], a1, b1, C[3]);                                               \
                }                                                                                                    \
            }                                                                                                        \
        }                                                                                                            \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                             \
        /* Results go through thread group memory so edge tiles can be clipped. */                                   \
        simdgroup_store(C[0], A + sm * GN + sn, GN);                                                                 \
        simdgroup_store(C[1], A + sm * GN + sn + 8, GN);                                                             \
        simdgroup_store(C[2], A + (sm + 8) * GN + sn, GN);                                                           \
        simdgroup_store(C[3], A + (sm + 8) * GN + sn + 8, GN);                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                             \
        uint t = tok0 + (tix >> 2);                                                                                  \
        if (t < a.n_tok) {                                                                                           \
            for (uint i = 0; i < 8; i++) {                                                                           \
                uint n = (tix & 3) * 8 + i;                                                                          \
                uint row = row0 + n;                                                                                 \
                if (row < a.rows) {                                                                                  \
                    float v = A[(tix >> 2) * GN + n];                                                                \
                    uint o = t * a.rows + row;                                                                       \
                    y[o] = a.acc != 0 ? y[o] + v : v;                                                                \
                }                                                                                                    \
            }                                                                                                        \
        }

#define GEMM_KERNEL(NAME, LOAD, WORDS)                                                                               \
    kernel void NAME(const device uint* w [[buffer(0)]], const device float* x [[buffer(1)]],                        \
                     const device float* x2 [[buffer(2)]], device float* y [[buffer(3)]],                            \
                     constant MatArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint tix [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {         \
        GEMM_BODY(LOAD)                                                                                              \
    }

// Mixture of experts, grouped by expert with GM-entry tiles (`moe_plan` with tile
// GM): thread group (rows, tile) runs the tile's entries through its expert's rows.
#define MOE_GEMM_KERNEL(NAME, LOAD)                                                                                  \
    kernel void NAME(const device uint* w0 [[buffer(0)]], const device float* x [[buffer(1)]],                       \
                     const device float* x2 [[buffer(2)]], device float* y [[buffer(3)]],                            \
                     constant MatArgs& a [[buffer(4)]], const device uint* tile_e [[buffer(5)]],                     \
                     constant MoeArgs& m [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint tix [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {         \
        uint e = tile_e[tg.y];                                                                                       \
        if (e == MOE_NONE) {                                                                                         \
            return;                                                                                                  \
        }                                                                                                            \
        const device uint* w = w0 + e * m.stride;                                                                    \
        GEMM_BODY(LOAD)                                                                                              \
    }

GEMM_KERNEL(gemm_q4k, gemm_load_q4k, 37)
GEMM_KERNEL(gemm_q6k, gemm_load_q6k, 53)
GEMM_KERNEL(gemm_a4, gemm_load_a4, 36)
MOE_GEMM_KERNEL(moe_gemm_q4k, gemm_load_q4k)
MOE_GEMM_KERNEL(moe_gemm_q6k, gemm_load_q6k)
MOE_GEMM_KERNEL(moe_gemm_a4, gemm_load_a4)

// ---------------------------------------------------------------------------------
// The same product on the matrix units of Metal 4 (the M5's neural accelerators),
// through MetalPerformancePrimitives' matmul2d: the weights are unpacked to halves
// in thread group memory by the loaders above (row by row, the matmul reading them
// transposed), the activations rounded to halves, and
// the products summed in floats. Thread groups of four SIMD groups own an MM-token
// by MN-row tile. Older systems compile without these kernels and keep `gemm_*`.
// ---------------------------------------------------------------------------------
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define MPP_TOKS 128 // tokens per tile
#define MN 32 // rows per tile
#define MK 64 // columns per step

#define MPP_BODY(LOAD, MM)                                                                                           \
        threadgroup half B[MK * MN];                                                                                 \
        uint row0 = tg.x * MN;                                                                                       \
        uint tok0 = tg.y * MM;                                                                                       \
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(                                                  \
            MM, MN, MK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);       \
        mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;                                                 \
        auto tb = tensor<threadgroup half, extents<int32_t, MK, MN>, tensor_inline>(B, extents<int32_t, MK, MN>());  \
        /* The activations are read straight from device memory, as halves (to_half). */                           \
        /* Rows past the last token read the buffer's spare rows and are not stored. */                              \
        const device half* xt = x + tok0 * a.cols;                                                                   \
        using ATensor = tensor<device half, extents<int32_t, MK, MM>, tensor_inline>;                                \
        auto c = op.get_destination_cooperative_tensor<ATensor, decltype(tb), float>();                              \
        for (uint16_t i = 0; i < c.get_capacity(); i++) {                                                            \
            c[i] = 0.0f;                                                                                             \
        }                                                                                                            \
        uint nb = a.cols / 256;                                                                                      \
        for (uint b = 0; b < nb; b++) {                                                                              \
            for (uint j = 0; j < 4; j++) {                                                                           \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                                     \
                LOAD<half, MN, true>(w, a, row0, b, j, tix, B);                                                            \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                                     \
                ATensor ta((device half*)(xt + b * 256 + j * 64), extents<int32_t, MK, MM>(), array<int32_t, 2>{1, int32_t(a.cols)}); \
                op.run(ta, tb, c);                                                                                   \
            }                                                                                                        \
        }                                                                                                            \
        for (uint16_t i = 0; i < c.get_capacity(); i++) {                                                            \
            if (c.is_valid_element(i)) {                                                                             \
                auto ix = c.get_multidimensional_index(i);                                                           \
                uint row = row0 + uint(ix[0]), t = tok0 + uint(ix[1]);                                               \
                if (row < a.rows && t < a.n_tok) {                                                                   \
                    uint o = t * a.rows + row;                                                                       \
                    y[o] = a.acc != 0 ? y[o] + c[i] : c[i];                                                          \
                }                                                                                                    \
            }                                                                                                        \
        }

#define MPP_KERNEL(NAME, LOAD, MM)                                                                                     \
    kernel void NAME(const device uint* w [[buffer(0)]], const device half* x [[buffer(1)]],                         \
                     device float* y [[buffer(3)]],                                                                  \
                     constant MatArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint tix [[thread_index_in_threadgroup]]) {                                                     \
        MPP_BODY(LOAD, MM)                                                                                           \
    }

// Mixture of experts grouped by expert, MM-entry tiles (see MOE_GEMM_KERNEL).
#define MOE_MPP_KERNEL(NAME, LOAD, MM)                                                                                 \
    kernel void NAME(const device uint* w0 [[buffer(0)]], const device half* x [[buffer(1)]],                        \
                     device float* y [[buffer(3)]],                                                                  \
                     constant MatArgs& a [[buffer(4)]], const device uint* tile_e [[buffer(5)]],                     \
                     constant MoeArgs& m [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint tix [[thread_index_in_threadgroup]]) {                                                     \
        uint e = tile_e[tg.y];                                                                                       \
        if (e == MOE_NONE) {                                                                                         \
            return;                                                                                                  \
        }                                                                                                            \
        const device uint* w = w0 + e * m.stride;                                                                    \
        MPP_BODY(LOAD, MM)                                                                                           \
    }

MPP_KERNEL(mpp_q4k, gemm_load_q4k, MPP_TOKS)
// Short passes (the check pass of drafting): 16-token tiles.
MPP_KERNEL(mpp_q4k_s, gemm_load_q4k, 16)
MPP_KERNEL(mpp_q6k, gemm_load_q6k, MPP_TOKS)
MPP_KERNEL(mpp_q6k_s, gemm_load_q6k, 16)
MPP_KERNEL(mpp_a4, gemm_load_a4, MPP_TOKS)
MPP_KERNEL(mpp_a4_s, gemm_load_a4, 16)
MOE_MPP_KERNEL(moe_mpp_q4k, gemm_load_q4k, 16)
MOE_MPP_KERNEL(moe_mpp_q6k, gemm_load_q6k, 16)
MOE_MPP_KERNEL(moe_mpp_a4, gemm_load_a4, 16)

// Direct zero-barrier A4_64 kernel for 2..=8 tokens (reads `half` activations from
// `to_half`, unpacks nibbles via IEEE fp16 `0x6400 - 1024.0h`, accumulates in float).
// Measured 97.0 GB/s on Apple M5 (1.53x faster than `mpp_a4_s`).
kernel void a4_hb_8(const device uint* w [[buffer(0)]], const device half* x [[buffer(1)]],
                    device float* y [[buffer(3)]], constant MatArgs& a [[buffer(4)]],
                    uint3 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lid [[thread_index_in_simdgroup]]) {
    uint row0 = tg.x * 8 + sg * 2;
    if (row0 >= a.rows) {
        return;
    }
    uint nblk = a.cols / 64;
    uint l = lid & 7;
    float acc[16];
    for (uint i = 0; i < 16; i++) {
        acc[i] = 0.0f;
    }
    for (uint g = lid >> 3; g < nblk; g += 4) {
        uint c0 = g * 64 + l * 8;
        half4 xl[8], xh[8];
        for (uint k = 0; k < 8; k++) {
            uint t = min(k, a.n_tok - 1);
            xl[k] = *(const device half4*)(x + t * a.cols + c0);
            xh[k] = *(const device half4*)(x + t * a.cols + c0 + 4);
        }
        for (uint r = 0; r < 2; r++) {
            uint row = min(row0 + r, a.rows - 1);
            const device uint* blk = w + row * a.row_words + g * 9;
            uint h = blk[0];
            half2 sb = as_type<half2>(h);
            uint q = blk[1 + l];
            half4 q0 = as_type<half4>(ushort4((q & 0xfu) | 0x6400u, ((q >> 4) & 0xfu) | 0x6400u,
                                              ((q >> 8) & 0xfu) | 0x6400u, ((q >> 12) & 0xfu) | 0x6400u)) - 1024.0h;
            half4 q1 = as_type<half4>(ushort4(((q >> 16) & 0xfu) | 0x6400u, ((q >> 20) & 0xfu) | 0x6400u,
                                              ((q >> 24) & 0xfu) | 0x6400u, ((q >> 28) & 0xfu) | 0x6400u)) - 1024.0h;
            half4 w0 = fma(q0, half4(sb.x), half4(sb.y));
            half4 w1 = fma(q1, half4(sb.x), half4(sb.y));
            for (uint k = 0; k < 8; k++) {
                acc[r * 8 + k] += float(dot(xl[k], w0) + dot(xh[k], w1));
            }
        }
    }
    for (uint r = 0; r < 2; r++) {
        uint row = row0 + r;
        for (uint k = 0; k < 8; k++) {
            float v = simd_sum(acc[r * 8 + k]);
            if (lid == 0 && row < a.rows && k < a.n_tok) {
                uint o = k * a.rows + row;
                y[o] = a.acc != 0 ? y[o] + v : v;
            }
        }
    }
}

// Two-block contiguous (72 B/row) double-buffered A4_64 Metal 4 kernels (`MN=16`,
// `execution_simdgroups<2>`, requires `a.cols % 128 == 0`): halves barrier count and
// eliminates the MM=128 over-dispatch at `n = 17..32` (1.42x faster than `mppw_a4`).
#define MPP_A4_P2_KERNEL(NAME, MM, USE_H4)                                                                           \
    kernel void NAME(const device uint* w [[buffer(0)]], const device half* x [[buffer(1)]],                         \
                     device float* y [[buffer(3)]], constant MatArgs& a [[buffer(4)]],                               \
                     uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]]) {          \
        threadgroup half B[2][64 * 16];                                                                              \
        uint row0 = tg.x * 16, tok0 = tg.y * MM, steps = a.cols / 64;                                                \
        uint qq = tix & 3, n = tix >> 2;                                                                             \
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(                                                  \
            MM, 16, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);        \
        mpp::tensor_ops::matmul2d<desc, execution_simdgroups<2>> op;                                                 \
        using BT = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>;                                \
        using AT = tensor<device half, extents<int32_t, 64, MM>, tensor_inline>;                                     \
        BT tb0(B[0], extents<int32_t, 64, 16>()), tb1(B[1], extents<int32_t, 64, 16>());                             \
        const device half* xt = x + tok0 * a.cols;                                                                   \
        auto c = op.get_destination_cooperative_tensor<AT, BT, float>();                                             \
        for (uint16_t i = 0; i < c.get_capacity(); i++) {                                                            \
            c[i] = 0.0f;                                                                                             \
        }                                                                                                            \
        const device uint* base = w + min(row0 + n, a.rows - 1) * a.row_words;                                       \
        for (uint s = 0; s < steps; s += 2) {                                                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                         \
            const device uint* b0 = base + s * 9;                                                                    \
            uint h0 = b0[0], q00 = b0[1 + 2 * qq], q01 = b0[2 + 2 * qq];                                             \
            uint h1 = b0[9], q10 = b0[10 + 2 * qq], q11 = b0[11 + 2 * qq];                                           \
            if (USE_H4) {                                                                                            \
                half2 s0 = as_type<half2>(h0), s1 = as_type<half2>(h1);                                              \
                threadgroup half* p0 = B[0] + n * 64 + 16 * qq;                                                      \
                threadgroup half* p1 = B[1] + n * 64 + 16 * qq;                                                      \
                *(threadgroup half4*)(p0)      = fma(as_type<half4>(ushort4((q00 & 0xfu) | 0x6400u, ((q00 >> 4) & 0xfu) | 0x6400u, ((q00 >> 8) & 0xfu) | 0x6400u, ((q00 >> 12) & 0xfu) | 0x6400u)) - 1024.0h, half4(s0.x), half4(s0.y)); \
                *(threadgroup half4*)(p0 + 4)  = fma(as_type<half4>(ushort4(((q00 >> 16) & 0xfu) | 0x6400u, ((q00 >> 20) & 0xfu) | 0x6400u, ((q00 >> 24) & 0xfu) | 0x6400u, ((q00 >> 28) & 0xfu) | 0x6400u)) - 1024.0h, half4(s0.x), half4(s0.y)); \
                *(threadgroup half4*)(p0 + 8)  = fma(as_type<half4>(ushort4((q01 & 0xfu) | 0x6400u, ((q01 >> 4) & 0xfu) | 0x6400u, ((q01 >> 8) & 0xfu) | 0x6400u, ((q01 >> 12) & 0xfu) | 0x6400u)) - 1024.0h, half4(s0.x), half4(s0.y)); \
                *(threadgroup half4*)(p0 + 12) = fma(as_type<half4>(ushort4(((q01 >> 16) & 0xfu) | 0x6400u, ((q01 >> 20) & 0xfu) | 0x6400u, ((q01 >> 24) & 0xfu) | 0x6400u, ((q01 >> 28) & 0xfu) | 0x6400u)) - 1024.0h, half4(s0.x), half4(s0.y)); \
                *(threadgroup half4*)(p1)      = fma(as_type<half4>(ushort4((q10 & 0xfu) | 0x6400u, ((q10 >> 4) & 0xfu) | 0x6400u, ((q10 >> 8) & 0xfu) | 0x6400u, ((q10 >> 12) & 0xfu) | 0x6400u)) - 1024.0h, half4(s1.x), half4(s1.y)); \
                *(threadgroup half4*)(p1 + 4)  = fma(as_type<half4>(ushort4(((q10 >> 16) & 0xfu) | 0x6400u, ((q10 >> 20) & 0xfu) | 0x6400u, ((q10 >> 24) & 0xfu) | 0x6400u, ((q10 >> 28) & 0xfu) | 0x6400u)) - 1024.0h, half4(s1.x), half4(s1.y)); \
                *(threadgroup half4*)(p1 + 8)  = fma(as_type<half4>(ushort4((q11 & 0xfu) | 0x6400u, ((q11 >> 4) & 0xfu) | 0x6400u, ((q11 >> 8) & 0xfu) | 0x6400u, ((q11 >> 12) & 0xfu) | 0x6400u)) - 1024.0h, half4(s1.x), half4(s1.y)); \
                *(threadgroup half4*)(p1 + 12) = fma(as_type<half4>(ushort4(((q11 >> 16) & 0xfu) | 0x6400u, ((q11 >> 20) & 0xfu) | 0x6400u, ((q11 >> 24) & 0xfu) | 0x6400u, ((q11 >> 28) & 0xfu) | 0x6400u)) - 1024.0h, half4(s1.x), half4(s1.y)); \
            } else {                                                                                                 \
                float sc0 = float(as_type<half>(ushort(h0 & 0xffffu))), bi0 = float(as_type<half>(ushort(h0 >> 16)));\
                float sc1 = float(as_type<half>(ushort(h1 & 0xffffu))), bi1 = float(as_type<half>(ushort(h1 >> 16)));\
                for (uint i = 0; i < 8; i++) {                                                                       \
                    B[0][n * 64 + 16 * qq + i]     = half(sc0 * float((q00 >> (4 * i)) & 15u) + bi0);                \
                    B[0][n * 64 + 16 * qq + 8 + i] = half(sc0 * float((q01 >> (4 * i)) & 15u) + bi0);                \
                    B[1][n * 64 + 16 * qq + i]     = half(sc1 * float((q10 >> (4 * i)) & 15u) + bi1);                \
                    B[1][n * 64 + 16 * qq + 8 + i] = half(sc1 * float((q11 >> (4 * i)) & 15u) + bi1);                \
                }                                                                                                    \
            }                                                                                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                         \
            AT ta0((device half*)(xt + s * 64), extents<int32_t, 64, MM>(), array<int32_t, 2>{1, int32_t(a.cols)});  \
            op.run(ta0, tb0, c);                                                                                     \
            AT ta1((device half*)(xt + (s + 1) * 64), extents<int32_t, 64, MM>(), array<int32_t, 2>{1, int32_t(a.cols)}); \
            op.run(ta1, tb1, c);                                                                                     \
        }                                                                                                            \
        for (uint16_t i = 0; i < c.get_capacity(); i++) {                                                            \
            if (c.is_valid_element(i)) {                                                                             \
                auto ix = c.get_multidimensional_index(i);                                                           \
                uint row = row0 + uint(ix[0]), t = tok0 + uint(ix[1]);                                               \
                if (row < a.rows && t < a.n_tok) {                                                                   \
                    uint o = t * a.rows + row;                                                                       \
                    y[o] = a.acc != 0 ? y[o] + c[i] : c[i];                                                          \
                }                                                                                                    \
            }                                                                                                        \
        }                                                                                                            \
    }

MPP_A4_P2_KERNEL(mpp_a4_p2_16, 16, 0)
MPP_A4_P2_KERNEL(mpp_a4_p2_32, 32, 1)

// Deterministic Split-K=4 variants of `mpp_a4_p2_{16,32}` for small/wide A4_64 matrices
// (Q/K/V/O/down, where MN=16 alone under-occupies M5 cores): cuts Q/O/K/V/down by
// 1.37x-1.71x. Requires `a.cols % 512 == 0` so each split owns an even number of blocks.
#define MPP_A4_P2_SK4_KERNEL(NAME, MM)                                                                               \
    kernel void NAME(const device uint* w [[buffer(0)]], const device half* x [[buffer(1)]],                         \
                     device float* part [[buffer(3)]], constant MatArgs& a [[buffer(4)]],                            \
                     uint3 tg [[threadgroup_position_in_grid]], uint tix [[thread_index_in_threadgroup]]) {          \
        threadgroup half B[2][64 * 16];                                                                              \
        uint row0 = tg.x * 16, tok0 = tg.y * MM;                                                                     \
        uint steps = a.cols / 64;                                                                                    \
        uint chunk = steps / 4;                                                                                      \
        uint s0 = tg.z * chunk, s1 = s0 + chunk;                                                                     \
        uint qq = tix & 3, n = tix >> 2;                                                                             \
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(                                                  \
            MM, 16, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);        \
        mpp::tensor_ops::matmul2d<desc, execution_simdgroups<2>> op;                                                 \
        using BT = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>;                                \
        using AT = tensor<device half, extents<int32_t, 64, MM>, tensor_inline>;                                     \
        BT tb0(B[0], extents<int32_t, 64, 16>()), tb1(B[1], extents<int32_t, 64, 16>());                             \
        const device half* xt = x + tok0 * a.cols;                                                                   \
        auto c = op.get_destination_cooperative_tensor<AT, BT, float>();                                             \
        for (uint16_t i = 0; i < c.get_capacity(); i++) {                                                            \
            c[i] = 0.0f;                                                                                             \
        }                                                                                                            \
        const device uint* base = w + min(row0 + n, a.rows - 1) * a.row_words;                                       \
        for (uint s = s0; s < s1; s += 2) {                                                                          \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                         \
            const device uint* b0 = base + s * 9;                                                                    \
            uint h0 = b0[0], q00 = b0[1 + 2 * qq], q01 = b0[2 + 2 * qq];                                             \
            uint h1 = b0[9], q10 = b0[10 + 2 * qq], q11 = b0[11 + 2 * qq];                                           \
            half2 p0 = as_type<half2>(h0), p1 = as_type<half2>(h1);                                                  \
            threadgroup half* d0 = B[0] + n * 64 + 16 * qq;                                                          \
            threadgroup half* d1 = B[1] + n * 64 + 16 * qq;                                                          \
            *(threadgroup half4*)(d0)      = fma(as_type<half4>(ushort4((q00 & 0xfu) | 0x6400u, ((q00 >> 4) & 0xfu) | 0x6400u, ((q00 >> 8) & 0xfu) | 0x6400u, ((q00 >> 12) & 0xfu) | 0x6400u)) - 1024.0h, half4(p0.x), half4(p0.y)); \
            *(threadgroup half4*)(d0 + 4)  = fma(as_type<half4>(ushort4(((q00 >> 16) & 0xfu) | 0x6400u, ((q00 >> 20) & 0xfu) | 0x6400u, ((q00 >> 24) & 0xfu) | 0x6400u, ((q00 >> 28) & 0xfu) | 0x6400u)) - 1024.0h, half4(p0.x), half4(p0.y)); \
            *(threadgroup half4*)(d0 + 8)  = fma(as_type<half4>(ushort4((q01 & 0xfu) | 0x6400u, ((q01 >> 4) & 0xfu) | 0x6400u, ((q01 >> 8) & 0xfu) | 0x6400u, ((q01 >> 12) & 0xfu) | 0x6400u)) - 1024.0h, half4(p0.x), half4(p0.y)); \
            *(threadgroup half4*)(d0 + 12) = fma(as_type<half4>(ushort4(((q01 >> 16) & 0xfu) | 0x6400u, ((q01 >> 20) & 0xfu) | 0x6400u, ((q01 >> 24) & 0xfu) | 0x6400u, ((q01 >> 28) & 0xfu) | 0x6400u)) - 1024.0h, half4(p0.x), half4(p0.y)); \
            *(threadgroup half4*)(d1)      = fma(as_type<half4>(ushort4((q10 & 0xfu) | 0x6400u, ((q10 >> 4) & 0xfu) | 0x6400u, ((q10 >> 8) & 0xfu) | 0x6400u, ((q10 >> 12) & 0xfu) | 0x6400u)) - 1024.0h, half4(p1.x), half4(p1.y)); \
            *(threadgroup half4*)(d1 + 4)  = fma(as_type<half4>(ushort4(((q10 >> 16) & 0xfu) | 0x6400u, ((q10 >> 20) & 0xfu) | 0x6400u, ((q10 >> 24) & 0xfu) | 0x6400u, ((q10 >> 28) & 0xfu) | 0x6400u)) - 1024.0h, half4(p1.x), half4(p1.y)); \
            *(threadgroup half4*)(d1 + 8)  = fma(as_type<half4>(ushort4((q11 & 0xfu) | 0x6400u, ((q11 >> 4) & 0xfu) | 0x6400u, ((q11 >> 8) & 0xfu) | 0x6400u, ((q11 >> 12) & 0xfu) | 0x6400u)) - 1024.0h, half4(p1.x), half4(p1.y)); \
            *(threadgroup half4*)(d1 + 12) = fma(as_type<half4>(ushort4(((q11 >> 16) & 0xfu) | 0x6400u, ((q11 >> 20) & 0xfu) | 0x6400u, ((q11 >> 24) & 0xfu) | 0x6400u, ((q11 >> 28) & 0xfu) | 0x6400u)) - 1024.0h, half4(p1.x), half4(p1.y)); \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                         \
            AT ta0((device half*)(xt + s * 64), extents<int32_t, 64, MM>(), array<int32_t, 2>{1, int32_t(a.cols)});  \
            op.run(ta0, tb0, c);                                                                                     \
            AT ta1((device half*)(xt + (s + 1) * 64), extents<int32_t, 64, MM>(), array<int32_t, 2>{1, int32_t(a.cols)}); \
            op.run(ta1, tb1, c);                                                                                     \
        }                                                                                                            \
        device float* yp = part + size_t(tg.z) * size_t(a.n_tok) * size_t(a.rows);                                   \
        for (uint16_t i = 0; i < c.get_capacity(); i++) {                                                            \
            if (c.is_valid_element(i)) {                                                                             \
                auto ix = c.get_multidimensional_index(i);                                                           \
                uint row = row0 + uint(ix[0]), t = tok0 + uint(ix[1]);                                               \
                if (row < a.rows && t < a.n_tok) {                                                                   \
                    yp[t * a.rows + row] = c[i];                                                                     \
                }                                                                                                    \
            }                                                                                                        \
        }                                                                                                            \
    }

MPP_A4_P2_SK4_KERNEL(mpp_a4_p2_16_sk4, 16)
MPP_A4_P2_SK4_KERNEL(mpp_a4_p2_32_sk4, 32)

// Deterministic float4 reduction across 4 Split-K partial planes (`p = (len4, acc, 0, 0)`).
kernel void reduce_sk4(const device float4* part [[buffer(0)]], device float4* y [[buffer(1)]],
                       constant uint4& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.x) {
        return;
    }
    size_t stride = size_t(p.x);
    float4 s = (part[i] + part[stride + i]) + (part[2 * stride + i] + part[3 * stride + i]);
    y[i] = p.y != 0 ? y[i] + s : s;
}

// Long passes: the same product with the unpacking overlapped (eight SIMD groups).
#define MPPW_WM 4 // SIMD groups along the tokens of a tile
#define MPPW_WN 1 // ... and along its rows (MPPW_WM * MPPW_WN = 4)

#define MPPW_KERNEL(NAME, LOAD)                                                                                      \
    kernel void NAME(const device uint* w [[buffer(0)]], const device half* x [[buffer(1)]],                         \
                     device float* y [[buffer(3)]],                                                                  \
                     constant MatArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint tix [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {         \
        threadgroup half B[2][MK * MN];                                                                              \
        uint row0 = tg.x * MN;                                                                                       \
        uint tok0 = tg.y * MPP_TOKS;                                                                                 \
        uint steps = a.cols / 64;                                                                                    \
        /* SIMD groups 4..7 unpack step s + 1 while 0..3 multiply step s, a quarter of */                            \
        /* the tokens each; one barrier a step. */                                                                   \
        if (sg >= 4) {                                                                                               \
            LOAD<half, MN, true>(w, a, row0, 0, 0, tix - 128, B[0]);                                                 \
        }                                                                                                            \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                             \
        constexpr uint QT = MPP_TOKS / MPPW_WM, QN = MN / MPPW_WN; /* a SIMD group's tokens, rows */                 \
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(                                                  \
            QT, QN, MK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);        \
        mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;                                                     \
        using BTensor = tensor<threadgroup half, extents<int32_t, MK, QN>, tensor_inline>;                           \
        using ATensor = tensor<device half, extents<int32_t, MK, QT>, tensor_inline>;                                \
        uint sm = (sg & 3) / MPPW_WN, sn = (sg & 3) % MPPW_WN;                                                       \
        BTensor tb0(B[0] + sn * QN * MK, extents<int32_t, MK, QN>());                                                \
        BTensor tb1(B[1] + sn * QN * MK, extents<int32_t, MK, QN>());                                                \
        auto c = op.get_destination_cooperative_tensor<ATensor, BTensor, float>();                                   \
        uint t0 = tok0 + sm * QT;                                                                                    \
        const device half* xt = x + t0 * a.cols;                                                                     \
        for (uint16_t i = 0; i < c.get_capacity(); i++) {                                                            \
            c[i] = 0.0f;                                                                                             \
        }                                                                                                            \
        for (uint s = 0; s < steps; s++) {                                                                           \
            /* A SIMD group whose tokens all lie past the pass skips its products. */                                \
            if (sg < 4 && t0 < a.n_tok) {                                                                            \
                ATensor ta((device half*)(xt + s * 64), extents<int32_t, MK, QT>(), array<int32_t, 2>{1, int32_t(a.cols)});\
                if ((s & 1) == 0) {                                                                                  \
                    op.run(ta, tb0, c);                                                                              \
                } else {                                                                                             \
                    op.run(ta, tb1, c);                                                                              \
                }                                                                                                    \
            } else if (s + 1 < steps) {                                                                              \
                LOAD<half, MN, true>(w, a, row0, (s + 1) / 4, (s + 1) % 4, tix - 128, B[(s + 1) & 1]);               \
            }                                                                                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                         \
        }                                                                                                            \
        if (sg < 4 && t0 < a.n_tok) {                                                                                \
            for (uint16_t i = 0; i < c.get_capacity(); i++) {                                                        \
                if (c.is_valid_element(i)) {                                                                         \
                    auto ix = c.get_multidimensional_index(i);                                                       \
                    uint row = row0 + sn * QN + uint(ix[0]), t = t0 + uint(ix[1]);                                   \
                    if (row < a.rows && t < a.n_tok) {                                                               \
                        uint o = t * a.rows + row;                                                                   \
                        y[o] = a.acc != 0 ? y[o] + c[i] : c[i];                                                      \
                    }                                                                                                \
                }                                                                                                    \
            }                                                                                                        \
        }                                                                                                            \
    }

MPPW_KERNEL(mppw_q4k, gemm_load_q4k)
MPPW_KERNEL(mppw_q6k, gemm_load_q6k)
MPPW_KERNEL(mppw_a4, gemm_load_a4)
// ---------------------------------------------------------------------------------
// Attention of a prompt pass on the matrix units, for heads 64 or 128 wide: a thread group
// of four SIMD groups takes AQ queries of one head and walks the keys in blocks of AK
// (flash attention): S = Q Kᵀ by matmul2d, the causal mask and a running softmax in
// thread group memory, then O += P V by matmul2d with O rescaled as the maximum
// grows. Queries and probabilities are halves, sums floats.
// ---------------------------------------------------------------------------------
#define AQ 32
#define AK 64

template <uint AHD>
inline void attend_tile_impl(const device float* q, const device half* kc, const device half* vc, device float* out,
                             constant AttArgs& a, uint3 tg, uint tix, threadgroup half* Q, threadgroup float* S,
                             threadgroup half* P, threadgroup float* mrow, threadgroup float* lrow, threadgroup float* arow) {
    uint h = tg.x, t0 = tg.y * AQ;
    uint qd = a.heads * AHD;
    uint ko = (h / a.group) * AHD;
    uint ntok = a.ntok;
    for (uint i = tix; i < AQ * AHD; i += 128) {
        uint r = i / AHD, e = i % AHD;
        uint t = t0 + r;
        Q[i] = t < ntok ? half(q[t * qd + h * AHD + e]) : half(0.0f);
    }
    if (tix < AQ) {
        mrow[tix] = -3.0e38f;
        lrow[tix] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto dqk = mpp::tensor_ops::matmul2d_descriptor(AQ, AK, AHD, false, true, false);
    mpp::tensor_ops::matmul2d<dqk, execution_simdgroups<4>> opqk;
    constexpr auto dpv = mpp::tensor_ops::matmul2d_descriptor(AQ, AHD, AK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<dpv, execution_simdgroups<4>> oppv;
    auto tq = tensor<threadgroup half, extents<int32_t, AHD, AQ>, tensor_inline>(Q, extents<int32_t, AHD, AQ>());
    auto ts = tensor<threadgroup float, extents<int32_t, AK, AQ>, tensor_inline>(S, extents<int32_t, AK, AQ>());
    auto tp = tensor<threadgroup half, extents<int32_t, AK, AQ>, tensor_inline>(P, extents<int32_t, AK, AQ>());
    using KT = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto o = oppv.template get_destination_cooperative_tensor<decltype(tp), KT, float>();
    for (uint16_t i = 0; i < o.get_capacity(); i++) {
        o[i] = 0.0f;
    }
    uint t_last = min(t0 + AQ, ntok) - 1;
    uint nk = a.pos0 + t_last + 1; // keys the last query of the tile sees
    uint row = tix >> 2, quad = tix & 3;
    uint limit = a.pos0 + t0 + row; // last key this row may see
    for (uint j0 = 0; j0 < nk; j0 += AK) {
        int32_t cnt = int32_t(min(uint(AK), nk - j0));
        KT tk((device half*)(kc + j0 * a.kvd + ko), dextents<int32_t, 2>(AHD, cnt), array<int32_t, 2>{1, int32_t(a.kvd)});
        auto sc = opqk.template get_destination_cooperative_tensor<decltype(tq), KT, float>();
        opqk.run(tq, tk, sc);
        sc.store(ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A quarter of a row a thread: mask, maximum, exponentials, sums.
        float v[AK / 4];
        float mx = -3.0e38f;
        for (uint c = 0; c < AK / 4; c++) {
            uint col = quad * (AK / 4) + c;
            uint j = j0 + col;
            float x = (j <= limit && int32_t(col) < cnt) ? S[row * AK + col] * a.scale : -3.0e38f;
            v[c] = x;
            mx = max(mx, x);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        float m_old = mrow[row];
        float m_new = max(m_old, mx);
        float sum = 0.0f;
        for (uint c = 0; c < AK / 4; c++) {
            float e = v[c] > -1.0e38f ? exp(v[c] - m_new) : 0.0f;
            P[row * AK + quad * (AK / 4) + c] = half(e);
            sum += e;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (quad == 0) {
            float al = exp(m_old - m_new);
            arow[row] = al;
            mrow[row] = m_new;
            lrow[row] = lrow[row] * al + sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < o.get_capacity(); i++) {
            if (o.is_valid_element(i)) {
                o[i] *= arow[o.get_multidimensional_index(i)[1]];
            }
        }
        KT tv((device half*)(vc + j0 * a.kvd + ko), dextents<int32_t, 2>(AHD, cnt), array<int32_t, 2>{1, int32_t(a.kvd)});
        oppv.run(tp, tv, o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < o.get_capacity(); i++) {
        if (o.is_valid_element(i)) {
            auto ix = o.get_multidimensional_index(i);
            uint e = uint(ix[0]), r = uint(ix[1]);
            uint t = t0 + r;
            if (t < ntok) {
                out[t * qd + h * AHD + e] = o[i] / lrow[r];
            }
        }
    }
}

#define ATT_TILE_KERNEL(NAME, HD)                                                                                    \
    kernel void NAME(const device float* q [[buffer(0)]], const device half* kc [[buffer(1)]],                       \
                     const device half* vc [[buffer(2)]], device float* out [[buffer(4)]],                           \
                     constant AttArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     uint tix [[thread_index_in_threadgroup]]) {                                                     \
        threadgroup half Q[AQ * HD];                                                                                 \
        threadgroup float S[AQ * AK];                                                                                \
        threadgroup half P[AQ * AK];                                                                                 \
        threadgroup float mrow[AQ], lrow[AQ], arow[AQ];                                                              \
        attend_tile_impl<HD>(q, kc, vc, out, a, tg, tix, Q, S, P, mrow, lrow, arow);                                 \
    }

ATT_TILE_KERNEL(attend_tile_64, 64)
ATT_TILE_KERNEL(attend_tile_128, 128)

// Prompt attention on Metal 4 matrix units over symmetric per-head int8 KV cache.
// Uses AK_I8 = 32 so Q (8 KiB) + S (4 KiB) + P (2 KiB) + shared KV tile (8 KiB) = 22 KiB
// stays comfortably under Apple Metal's 32 KiB threadgroup cap at AHD = 128.
#define AK_I8 32

template <uint AHD>
inline void attend_tile_i8_impl(const device float* q, const device char* kc_q, const device char* vc_q,
                                const device float* kc_s, const device float* vc_s, device float* out,
                                constant AttArgs& a, uint3 tg, uint tix,
                                threadgroup half* Q, threadgroup half* KV, threadgroup float* S,
                                threadgroup half* P, threadgroup float* mrow, threadgroup float* lrow,
                                threadgroup float* arow) {
    uint h = tg.x, t0 = tg.y * AQ;
    uint qd = a.heads * AHD;
    uint kv_heads = a.heads / a.group;
    uint kvh = h / a.group;
    uint ko = kvh * AHD;
    uint ntok = a.ntok;
    for (uint i = tix; i < AQ * AHD; i += 128) {
        uint r = i / AHD, e = i % AHD;
        uint t = t0 + r;
        Q[i] = t < ntok ? half(q[t * qd + h * AHD + e]) : half(0.0f);
    }
    if (tix < AQ) {
        mrow[tix] = -3.0e38f;
        lrow[tix] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto dqk = mpp::tensor_ops::matmul2d_descriptor(AQ, AK_I8, AHD, false, true, false);
    mpp::tensor_ops::matmul2d<dqk, execution_simdgroups<4>> opqk;
    constexpr auto dpv = mpp::tensor_ops::matmul2d_descriptor(AQ, AHD, AK_I8, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<dpv, execution_simdgroups<4>> oppv;
    auto tq = tensor<threadgroup half, extents<int32_t, AHD, AQ>, tensor_inline>(Q, extents<int32_t, AHD, AQ>());
    auto tk = tensor<threadgroup half, extents<int32_t, AHD, AK_I8>, tensor_inline>(KV, extents<int32_t, AHD, AK_I8>());
    auto tv = tensor<threadgroup half, extents<int32_t, AHD, AK_I8>, tensor_inline>(KV, extents<int32_t, AHD, AK_I8>());
    auto ts = tensor<threadgroup float, extents<int32_t, AK_I8, AQ>, tensor_inline>(S, extents<int32_t, AK_I8, AQ>());
    auto tp = tensor<threadgroup half, extents<int32_t, AK_I8, AQ>, tensor_inline>(P, extents<int32_t, AK_I8, AQ>());
    auto o = oppv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    for (uint16_t i = 0; i < o.get_capacity(); i++) {
        o[i] = 0.0f;
    }
    uint t_last = min(t0 + AQ, ntok) - 1;
    uint nk = a.pos0 + t_last + 1;
    uint row = tix >> 2, quad = tix & 3;
    uint limit = a.pos0 + t0 + row;
    for (uint j0 = 0; j0 < nk; j0 += AK_I8) {
        uint cnt = min(uint(AK_I8), nk - j0);
        for (uint idx = tix; idx < AK_I8 * AHD; idx += 128) {
            uint r = idx / AHD, e = idx % AHD;
            if (r < cnt) {
                uint j = j0 + r;
                float ks = kc_s[j * kv_heads + kvh];
                KV[idx] = half(float(kc_q[j * a.kvd + ko + e]) * ks);
            } else {
                KV[idx] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sc = opqk.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
        opqk.run(tq, tk, sc);
        sc.store(ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v[AK_I8 / 4];
        float mx = -3.0e38f;
        for (uint c = 0; c < AK_I8 / 4; c++) {
            uint col = quad * (AK_I8 / 4) + c;
            uint j = j0 + col;
            float x = (j <= limit && col < cnt) ? S[row * AK_I8 + col] * a.scale : -3.0e38f;
            v[c] = x;
            mx = max(mx, x);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        float m_old = mrow[row];
        float m_new = max(m_old, mx);
        float sum = 0.0f;
        for (uint c = 0; c < AK_I8 / 4; c++) {
            float e = v[c] > -1.0e38f ? exp(v[c] - m_new) : 0.0f;
            P[row * AK_I8 + quad * (AK_I8 / 4) + c] = half(e);
            sum += e;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (quad == 0) {
            float al = exp(m_old - m_new);
            arow[row] = al;
            mrow[row] = m_new;
            lrow[row] = lrow[row] * al + sum;
        }
        // Wait for `opqk` reads of KV to complete before refilling KV with V.
        for (uint idx = tix; idx < AK_I8 * AHD; idx += 128) {
            uint r = idx / AHD, e = idx % AHD;
            if (r < cnt) {
                uint j = j0 + r;
                float vs = vc_s[j * kv_heads + kvh];
                KV[idx] = half(float(vc_q[j * a.kvd + ko + e]) * vs);
            } else {
                KV[idx] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < o.get_capacity(); i++) {
            if (o.is_valid_element(i)) {
                o[i] *= arow[o.get_multidimensional_index(i)[1]];
            }
        }
        oppv.run(tp, tv, o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < o.get_capacity(); i++) {
        if (o.is_valid_element(i)) {
            auto ix = o.get_multidimensional_index(i);
            uint e = uint(ix[0]), r = uint(ix[1]);
            uint t = t0 + r;
            if (t < ntok) {
                out[t * qd + h * AHD + e] = o[i] / lrow[r];
            }
        }
    }
}

#define ATT_TILE_I8_KERNEL(NAME, HD)                                                                                 \
    kernel void NAME(const device float* q [[buffer(0)]], const device char* kc_q [[buffer(1)]],                     \
                     const device char* vc_q [[buffer(2)]], device float* out [[buffer(4)]],                         \
                     constant AttArgs& a [[buffer(5)]], const device float* kc_s [[buffer(6)]],                      \
                     const device float* vc_s [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],              \
                     uint tix [[thread_index_in_threadgroup]]) {                                                     \
        threadgroup half Q[AQ * HD];                                                                                 \
        threadgroup half KV[AK_I8 * HD];                                                                             \
        threadgroup float S[AQ * AK_I8];                                                                             \
        threadgroup half P[AQ * AK_I8];                                                                              \
        threadgroup float mrow[AQ], lrow[AQ], arow[AQ];                                                              \
        attend_tile_i8_impl<HD>(q, kc_q, vc_q, kc_s, vc_s, out, a, tg, tix, Q, KV, S, P, mrow, lrow, arow);          \
    }

ATT_TILE_I8_KERNEL(attend_tile_i8_64, 64)
ATT_TILE_I8_KERNEL(attend_tile_i8_128, 128)

#endif
