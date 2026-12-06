// SPDX-License-Identifier: GPL-3.0-only
// Zebra's long-prompt products for MLX 4-bit weights (A4_64) on the Metal 4 matrix
// units, in a library of their own: if this text does not compile on a system, the
// engine keeps the kernels of zebra.metal and says why.
//
// The schedule follows MLX's `qmm_t_nax_staged` (ml-explore/mlx, MIT licence,
// Copyright 2025 Apple Inc.), which reads Llama 3.2 3B prompts ~30% faster than
// Zebra's `mppw_a4` on an M5:
// - a thread group of four SIMD groups owns BM tokens x 64 rows; each SIMD group
//   multiplies SM tokens by all 64 rows in 16x32x16 register fragments;
// - every thread both unpacks weights and multiplies: the next 64-column step of
//   weights is fetched into registers before the products of this step and written,
//   unpacked, into the other half of a double buffer after them; one barrier a step;
// - unpacked weight rows are 64 + 8 halves apart (no bank conflicts) and written 8
//   halves at a time;
// - activations go straight from device memory into registers, one step ahead.
// Weights are unpacked exactly as zebra.metal does (float scale * q + bias, rounded to
// a half), and the products are summed in floats.
#include <metal_stdlib>
using namespace metal;
// Older systems compile this to nothing (no matrix units), and the engine keeps zebra.metal.
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct MatArgs {
    uint cols;
    uint rows;
    uint n_tok;
    uint acc;
    uint row_words;
    uint silu;
    uint pad0;
    uint pad1;
};

#define PS_UNROLL _Pragma("clang loop unroll(full)")
#define PS_BN 64 // weight rows a thread group
#define PS_BK 64 // columns a step (one A4_64 block)
#define PS_BKP 72 // halves between unpacked rows

// Where a thread's values lie in a 16x16 fragment: rows c.y and c.y + 8, columns
// c.x .. c.x + 3 (the matrix units' register layout, as MLX's BaseNAXFrag uses it).
inline short2 ps_coord(ushort lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | short((lane >> 1) & 3));
    const short fn = short(((qid & 2) | short(lane & 1)) * 4);
    return short2(fn, fm);
}

// c0 | c1 (16 x 32) += a (16 x 16) * b (16 x 32). TB: b0 and b1 hold bᵀ's rows 0-15 and
// 16-31 (each 16 x 16, rows by columns); else b's columns 0-15 and 16-31.
// TA: the type of a (half, or float for attention's probabilities as MLX passes them).
template <bool TB = true, typename TA = half>
inline void ps_mma(thread vec<float, 8>& c0, thread vec<float, 8>& c1, thread const vec<TA, 8>& a,
                   thread const vec<half, 8>& b0, thread const vec<half, 8>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, TB, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<TA, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<TA, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                    metal::remove_addrspace_t<decltype(cb)>, float>();
    PS_UNROLL
    for (short i = 0; i < 8; i++) {
        ca[i] = a[i];
        cb[i] = b0[i];
        cb[8 + i] = b1[i];
        cc[i] = c0[i];
        cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
    PS_UNROLL
    for (short i = 0; i < 8; i++) {
        c0[i] = cc[i];
        c1[i] = cc[8 + i];
    }
}

// TM: 16-token fragments a SIMD group (BM = 64 * TM tokens a thread group).
template <short TM>
inline void ps_a4(const device uint* w, const device half* x, device float* y, constant MatArgs& a, uint3 tg,
                  ushort sg, ushort lane, threadgroup half* Ws) {
    constexpr short SM = 16 * TM;
    constexpr short BM = 4 * SM;
    constexpr uint TILE = PS_BN * PS_BKP;
    const uint row0 = tg.x * PS_BN;
    const uint tok0 = tg.y * BM;
    const uint steps = a.cols / PS_BK;

    // Unpacking: thread `tid` owns half `lh` (32 columns) of row `lr` of each step.
    const uint tid = uint(sg) * 32 + lane;
    const uint lr = tid >> 1, lh = tid & 1;
    const device uint* wr = w + min(row0 + lr, a.rows - 1) * a.row_words;
    threadgroup half* dst0 = Ws + lr * PS_BKP + lh * 32;
    uint raw[4];
    uint hdr;

    // This SIMD group's tokens; past the pass they read its last token and store nothing.
    const int tile_rows = min(int(BM), int(a.n_tok) - int(tok0));
    const int sm = SM * int(sg);
    const int my_rows = min(int(SM), tile_rows - sm);
    const short2 sc = ps_coord(lane);
    const device half* x0[TM];
    const device half* x1[TM];
    PS_UNROLL
    for (short m = 0; m < TM; m++) {
        int r0 = min(sm + m * 16 + int(sc.y), tile_rows - 1);
        int r1 = min(sm + m * 16 + int(sc.y) + 8, tile_rows - 1);
        x0[m] = x + (tok0 + uint(r0)) * a.cols + uint(sc.x);
        x1[m] = x + (tok0 + uint(r1)) * a.cols + uint(sc.x);
    }

    vec<float, 8> D[TM][4];
    PS_UNROLL
    for (short m = 0; m < TM; m++) {
        PS_UNROLL
        for (short j = 0; j < 4; j++) {
            D[m][j] = vec<float, 8>(0.0f);
        }
    }
    half4 a_cur[4][TM][2];
    half4 a_next[4][TM][2];

    // Step 0.
    {
        const device uint* blk = wr;
        hdr = blk[0];
        PS_UNROLL
        for (short i = 0; i < 4; i++) {
            raw[i] = blk[1 + 4 * lh + i];
        }
        float s = float(as_type<half>(ushort(hdr & 0xffffu)));
        float b = float(as_type<half>(ushort(hdr >> 16)));
        PS_UNROLL
        for (short i = 0; i < 4; i++) {
            vec<half, 8> v;
            PS_UNROLL
            for (short k = 0; k < 8; k++) {
                v[k] = half(s * float((raw[i] >> (4 * k)) & 15u) + b);
            }
            *(threadgroup vec<half, 8>*)(dst0 + 8 * i) = v;
        }
    }
    if (my_rows > 0) {
        PS_UNROLL
        for (short s = 0; s < 4; s++) {
            PS_UNROLL
            for (short m = 0; m < TM; m++) {
                a_cur[s][m][0] = *(const device half4*)(x0[m] + s * 16);
                a_cur[s][m][1] = *(const device half4*)(x1[m] + s * 16);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < steps; k++) {
        const bool more = k + 1 < steps;
        if (more) {
            const device uint* blk = wr + (k + 1) * 9;
            hdr = blk[0];
            PS_UNROLL
            for (short i = 0; i < 4; i++) {
                raw[i] = blk[1 + 4 * lh + i];
            }
        }
        if (my_rows > 0) {
            const uint kn = (more ? k + 1 : k) * PS_BK;
            PS_UNROLL
            for (short s = 0; s < 4; s++) {
                PS_UNROLL
                for (short m = 0; m < TM; m++) {
                    a_next[s][m][0] = *(const device half4*)(x0[m] + kn + s * 16);
                    a_next[s][m][1] = *(const device half4*)(x1[m] + kn + s * 16);
                }
            }
            const threadgroup half* ws = Ws + (k & 1) * TILE + uint(sc.y) * PS_BKP + uint(sc.x);
            PS_UNROLL
            for (short s = 0; s < 4; s++) {
                PS_UNROLL
                for (short j = 0; j < 4; j += 2) {
                    const threadgroup half* p0 = ws + (j * 16) * PS_BKP + s * 16;
                    const threadgroup half* p1 = p0 + 16 * PS_BKP;
                    vec<half, 8> b0, b1;
                    PS_UNROLL
                    for (short h = 0; h < 2; h++) {
                        half4 u0 = *(const threadgroup half4*)(p0 + h * 8 * PS_BKP);
                        half4 u1 = *(const threadgroup half4*)(p1 + h * 8 * PS_BKP);
                        PS_UNROLL
                        for (short c = 0; c < 4; c++) {
                            b0[h * 4 + c] = u0[c];
                            b1[h * 4 + c] = u1[c];
                        }
                    }
                    PS_UNROLL
                    for (short m = 0; m < TM; m++) {
                        vec<half, 8> av;
                        PS_UNROLL
                        for (short c = 0; c < 4; c++) {
                            av[c] = a_cur[s][m][0][c];
                            av[4 + c] = a_cur[s][m][1][c];
                        }
                        ps_mma<true, half>(D[m][j], D[m][j + 1], av, b0, b1);
                    }
                }
            }
            PS_UNROLL
            for (short s = 0; s < 4; s++) {
                PS_UNROLL
                for (short m = 0; m < TM; m++) {
                    a_cur[s][m][0] = a_next[s][m][0];
                    a_cur[s][m][1] = a_next[s][m][1];
                }
            }
        }
        if (more) {
            float s = float(as_type<half>(ushort(hdr & 0xffffu)));
            float b = float(as_type<half>(ushort(hdr >> 16)));
            threadgroup half* dst = dst0 + ((k + 1) & 1) * TILE;
            PS_UNROLL
            for (short i = 0; i < 4; i++) {
                vec<half, 8> v;
                PS_UNROLL
                for (short c = 0; c < 8; c++) {
                    v[c] = half(s * float((raw[i] >> (4 * c)) & 15u) + b);
                }
                *(threadgroup vec<half, 8>*)(dst + 8 * i) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (my_rows <= 0) {
        return;
    }
    // Fragment (m, j): tokens sm + 16m + c.y (+ 8), rows row0 + 16j + c.x .. + 3.
    PS_UNROLL
    for (short m = 0; m < TM; m++) {
        PS_UNROLL
        for (short i = 0; i < 2; i++) {
            int r = sm + m * 16 + int(sc.y) + 8 * i;
            if (r >= tile_rows) {
                continue;
            }
            device float* yr = y + (tok0 + uint(r)) * a.rows + row0 + uint(sc.x);
            PS_UNROLL
            for (short j = 0; j < 4; j++) {
                float4 v = float4(D[m][j][4 * i], D[m][j][4 * i + 1], D[m][j][4 * i + 2], D[m][j][4 * i + 3]);
                device float4* p = (device float4*)(yr + 16 * j);
                *p = a.acc != 0 ? *p + v : v;
            }
        }
    }
}

// 64 tokens a thread group (16 a SIMD group), as MLX.
kernel void mpps_a4(const device uint* w [[buffer(0)]], const device half* x [[buffer(1)]],
                    device float* y [[buffer(3)]], constant MatArgs& a [[buffer(4)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half Ws[2 * PS_BN * PS_BKP];
    ps_a4<1>(w, x, y, a, tg, sg, lane, Ws);
}

// 128 tokens a thread group (32 a SIMD group): each unpacked weight serves twice the
// tokens, at twice the registers.
kernel void mpps2_a4(const device uint* w [[buffer(0)]], const device half* x [[buffer(1)]],
                     device float* y [[buffer(3)]], constant MatArgs& a [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half Ws[2 * PS_BN * PS_BKP];
    ps_a4<2>(w, x, y, a, tg, sg, lane, Ws);
}

// ---------------------------------------------------------------------------------
// A prompt pass's attention (flash attention) in registers, after MLX's
// `attention_nax` (same licence note as above): a thread group of four SIMD groups
// takes 64 queries of one head, each SIMD group 16 of them, and walks the keys in
// blocks of 32 with no thread group memory and no barriers: S = Q Kᵀ in 16x32x16
// fragments, the causal mask and a running softmax (base 2) in registers, P rounded
// to halves, O += P V. Queries are read from the float activations and rounded to
// halves; keys and values are the half cache.
// ---------------------------------------------------------------------------------
struct AttArgs {
    uint heads;
    uint group;
    uint hd;
    uint kvd;
    uint pos0;
    uint ctx;
    float scale;
    uint ntok;
};

#define PA_NEG (-3.0e38f)

// BAR: a SIMD-group barrier halfway through O += P V (MLX's register-pressure hint);
// PF: P goes to the matrix units as floats, as MLX does, instead of halves.
template <short HD, bool BAR = false, bool PF = false>
inline void pa_impl(const device float* q, const device half* kc, const device half* vc, device float* out,
                    constant AttArgs& a, uint3 tg, ushort sg, ushort lane) {
    constexpr short TD = HD / 16;
    const int ntok = int(a.ntok);
    const int t0 = int(tg.y) * 64 + 16 * int(sg); // this SIMD group's first query of the pass
    if (t0 >= ntok) {
        return;
    }
    const uint h = tg.x;
    const uint qd = a.heads * HD;
    const uint ko = (h / a.group) * HD;
    const uint kvd = a.kvd;
    const short2 sc = ps_coord(lane);
    const float scale2 = a.scale * 1.44269504089f;
    const int pos0 = int(a.pos0);

    // This thread's two query rows: sc.y and sc.y + 8 of the SIMD group's 16.
    const device float* qr[2];
    int qpos[2];
    PS_UNROLL
    for (short i = 0; i < 2; i++) {
        int t = t0 + int(sc.y) + 8 * i;
        qpos[i] = pos0 + t;
        qr[i] = q + uint(min(t, ntok - 1)) * qd + h * HD + uint(sc.x);
    }
    const int t_last = min(t0 + 15, ntok - 1);
    const int nk = pos0 + t_last + 1; // keys the last query sees
    const int nkb = (nk + 31) / 32;
    const int kb_mask = (pos0 + t0) / 32; // first block the causal mask cuts

    vec<float, 8> O[TD];
    PS_UNROLL
    for (short d = 0; d < TD; d++) {
        O[d] = vec<float, 8>(0.0f);
    }
    float mx[2] = {PA_NEG, PA_NEG};
    float sm[2] = {0.0f, 0.0f};

    for (int kb = 0; kb < nkb; kb++) {
        const int j0 = kb * 32;
        const bool tail = j0 + 32 > nk;
        vec<float, 8> S0 = vec<float, 8>(0.0f), S1 = vec<float, 8>(0.0f);
        const device half* kb_ptr = kc + uint(j0) * kvd + ko + uint(sc.x);
#pragma clang loop unroll_count(4)
        for (short d = 0; d < TD; d++) {
            vec<half, 8> qa, k0, k1;
            PS_UNROLL
            for (short i = 0; i < 2; i++) {
                float4 qv = *(const device float4*)(qr[i] + d * 16);
                int r0 = int(sc.y) + 8 * i;
                half4 u0 = (!tail || j0 + r0 < nk) ? *(const device half4*)(kb_ptr + uint(r0) * kvd + d * 16) : half4(0.0h);
                half4 u1 = (!tail || j0 + r0 + 16 < nk) ? *(const device half4*)(kb_ptr + uint(r0 + 16) * kvd + d * 16) : half4(0.0h);
                PS_UNROLL
                for (short c = 0; c < 4; c++) {
                    qa[i * 4 + c] = half(qv[c]);
                    k0[i * 4 + c] = u0[c];
                    k1[i * 4 + c] = u1[c];
                }
            }
            ps_mma<true, half>(S0, S1, qa, k0, k1);
        }
        PS_UNROLL
        for (short c = 0; c < 8; c++) {
            S0[c] *= scale2;
            S1[c] *= scale2;
        }
        if (kb >= kb_mask) {
            PS_UNROLL
            for (short i = 0; i < 2; i++) {
                PS_UNROLL
                for (short c = 0; c < 4; c++) {
                    int col = j0 + int(sc.x) + c;
                    S0[i * 4 + c] = col > qpos[i] ? PA_NEG : S0[i * 4 + c];
                    S1[i * 4 + c] = col + 16 > qpos[i] ? PA_NEG : S1[i * 4 + c];
                }
            }
        }
        // Running softmax, a row at a time; a row's 32 scores lie on 4 lanes (xor 1, 8).
        float fac[2];
        PS_UNROLL
        for (short i = 0; i < 2; i++) {
            float m = max(max(max(S0[i * 4], S0[i * 4 + 1]), max(S0[i * 4 + 2], S0[i * 4 + 3])),
                          max(max(S1[i * 4], S1[i * 4 + 1]), max(S1[i * 4 + 2], S1[i * 4 + 3])));
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            float mn = max(mx[i], m);
            fac[i] = fast::exp2(mx[i] - mn);
            mx[i] = mn;
            float sum = 0.0f;
            PS_UNROLL
            for (short c = 0; c < 4; c++) {
                float e0 = fast::exp2(S0[i * 4 + c] - mn);
                float e1 = fast::exp2(S1[i * 4 + c] - mn);
                S0[i * 4 + c] = e0;
                S1[i * 4 + c] = e1;
                sum += e0 + e1;
            }
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(8));
            sm[i] = sm[i] * fac[i] + sum;
        }
        PS_UNROLL
        for (short d = 0; d < TD; d++) {
            PS_UNROLL
            for (short i = 0; i < 2; i++) {
                PS_UNROLL
                for (short c = 0; c < 4; c++) {
                    O[d][i * 4 + c] *= fac[i];
                }
            }
        }
        vec<half, 8> P0, P1;
        if (!PF) {
            PS_UNROLL
            for (short c = 0; c < 8; c++) {
                P0[c] = half(S0[c]);
                P1[c] = half(S1[c]);
            }
        }
        simdgroup_barrier(mem_flags::mem_none);
        const device half* vb_ptr = vc + uint(j0) * kvd + ko + uint(sc.x);
        PS_UNROLL
        for (short d = 0; d < TD; d += 2) {
            if (BAR && d == TD / 2) {
                simdgroup_barrier(mem_flags::mem_none);
            }
            PS_UNROLL
            for (short f = 0; f < 2; f++) {
                vec<half, 8> v0, v1;
                PS_UNROLL
                for (short i = 0; i < 2; i++) {
                    int r = 16 * f + int(sc.y) + 8 * i;
                    bool ok = !tail || j0 + r < nk;
                    half4 u0 = ok ? *(const device half4*)(vb_ptr + uint(r) * kvd + d * 16) : half4(0.0h);
                    half4 u1 = ok ? *(const device half4*)(vb_ptr + uint(r) * kvd + (d + 1) * 16) : half4(0.0h);
                    PS_UNROLL
                    for (short c = 0; c < 4; c++) {
                        v0[i * 4 + c] = u0[c];
                        v1[i * 4 + c] = u1[c];
                    }
                }
                if (PF) {
                    ps_mma<false, float>(O[d], O[d + 1], f == 0 ? S0 : S1, v0, v1);
                } else {
                    ps_mma<false, half>(O[d], O[d + 1], f == 0 ? P0 : P1, v0, v1);
                }
            }
        }
    }

    PS_UNROLL
    for (short i = 0; i < 2; i++) {
        int t = t0 + int(sc.y) + 8 * i;
        if (t >= ntok) {
            continue;
        }
        float r = 1.0f / sm[i];
        device float* o = out + uint(t) * qd + h * HD + uint(sc.x);
        PS_UNROLL
        for (short d = 0; d < TD; d++) {
            *(device float4*)(o + d * 16) = float4(O[d][i * 4], O[d][i * 4 + 1], O[d][i * 4 + 2], O[d][i * 4 + 3]) * r;
        }
    }
}

kernel void attend_nax_64(const device float* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                          const device half* vc [[buffer(2)]], device float* out [[buffer(4)]],
                          constant AttArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    pa_impl<64>(q, kc, vc, out, a, tg, sg, lane);
}

kernel void attend_nax_128(const device float* q [[buffer(0)]], const device half* kc [[buffer(1)]],
                           const device half* vc [[buffer(2)]], device float* out [[buffer(4)]],
                           constant AttArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    pa_impl<128>(q, kc, vc, out, a, tg, sg, lane);
}

#define PA_VARIANT(NAME, BAR, PF)                                                                                    \
    kernel void NAME(const device float* q [[buffer(0)]], const device half* kc [[buffer(1)]],                       \
                     const device half* vc [[buffer(2)]], device float* out [[buffer(4)]],                           \
                     constant AttArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {     \
        pa_impl<128, BAR, PF>(q, kc, vc, out, a, tg, sg, lane);                                                      \
    }

// Variants for examples/prefill_att (head width 128 only).
PA_VARIANT(attend_naxb_128, true, false)
PA_VARIANT(attend_naxf_128, false, true)
PA_VARIANT(attend_naxbf_128, true, true)


// ---------------------------------------------------------------------------------
// The same, with each 32-key block of keys and values staged once per thread group in
// thread group memory (rows padded to HD + 8 halves), read from there by all four SIMD
// groups: the cache's rows of one head lie kv_heads * HD halves apart (a power of two),
// which direct fragment loads from device memory serve badly (attend_nax: ~2 TFLOPS).
// Queries are rounded to halves into registers once. Every SIMD group takes part in
// each block's loads and barriers; one past its own last key skips the products.
// ---------------------------------------------------------------------------------
template <short HD>
inline void pas_impl(const device float* q, const device half* kc, const device half* vc, device float* out,
                     constant AttArgs& a, uint3 tg, ushort sg, ushort lane, threadgroup half* Ks, threadgroup half* Vs) {
    constexpr short TD = HD / 16;
    constexpr short RP = HD + 8; // halves between staged rows
    const int ntok = int(a.ntok);
    const int tg0 = int(tg.y) * 64;
    const int t0 = tg0 + 16 * int(sg);
    const bool live = t0 < ntok;
    const uint h = tg.x;
    const uint qd = a.heads * HD;
    const uint ko = (h / a.group) * HD;
    const uint kvd = a.kvd;
    const short2 sc = ps_coord(lane);
    const float scale2 = a.scale * 1.44269504089f;
    const int pos0 = int(a.pos0);

    int qpos[2];
    vec<half, 8> Q[TD];
    PS_UNROLL
    for (short i = 0; i < 2; i++) {
        int t = t0 + int(sc.y) + 8 * i;
        qpos[i] = pos0 + t;
        const device float* qr = q + uint(clamp(t, 0, ntok - 1)) * qd + h * HD + uint(sc.x);
        PS_UNROLL
        for (short d = 0; d < TD; d++) {
            float4 qv = *(const device float4*)(qr + d * 16);
            PS_UNROLL
            for (short c = 0; c < 4; c++) {
                Q[d][i * 4 + c] = half(qv[c]);
            }
        }
    }
    const int nk_tg = pos0 + min(tg0 + 63, ntok - 1) + 1; // keys the thread group's last query sees
    const int nkb = (nk_tg + 31) / 32;
    const int nk = pos0 + min(t0 + 15, ntok - 1) + 1; // ... and this SIMD group's
    const int kb_mask = (pos0 + t0) / 32;

    // Staging: thread `tid` copies HD / 4 halves of key row tid / 4 (and of its value row).
    const uint tid = uint(sg) * 32 + lane;
    const uint sr = tid >> 2;
    constexpr uint SEG = HD / 4;
    const uint sc0 = (tid & 3) * SEG;

    vec<float, 8> O[TD];
    PS_UNROLL
    for (short d = 0; d < TD; d++) {
        O[d] = vec<float, 8>(0.0f);
    }
    float mx[2] = {PA_NEG, PA_NEG};
    float sm[2] = {0.0f, 0.0f};

    for (int kb = 0; kb < nkb; kb++) {
        const int j0 = kb * 32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const int r = j0 + int(sr);
            const bool ok = r < nk_tg;
            const device half* kp = kc + uint(r) * kvd + ko + sc0;
            const device half* vp = vc + uint(r) * kvd + ko + sc0;
            PS_UNROLL
            for (uint u = 0; u < SEG; u += 8) {
                vec<half, 8> kv = ok ? *(const device vec<half, 8>*)(kp + u) : vec<half, 8>(0.0h);
                vec<half, 8> vv = ok ? *(const device vec<half, 8>*)(vp + u) : vec<half, 8>(0.0h);
                *(threadgroup vec<half, 8>*)(Ks + sr * RP + sc0 + u) = kv;
                *(threadgroup vec<half, 8>*)(Vs + sr * RP + sc0 + u) = vv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!live || j0 >= nk) {
            continue;
        }
        vec<float, 8> S0 = vec<float, 8>(0.0f), S1 = vec<float, 8>(0.0f);
        const threadgroup half* kt = Ks + uint(sc.y) * RP + uint(sc.x);
        PS_UNROLL
        for (short d = 0; d < TD; d++) {
            vec<half, 8> k0, k1;
            PS_UNROLL
            for (short i = 0; i < 2; i++) {
                half4 u0 = *(const threadgroup half4*)(kt + (8 * i) * RP + d * 16);
                half4 u1 = *(const threadgroup half4*)(kt + (16 + 8 * i) * RP + d * 16);
                PS_UNROLL
                for (short c = 0; c < 4; c++) {
                    k0[i * 4 + c] = u0[c];
                    k1[i * 4 + c] = u1[c];
                }
            }
            ps_mma<true, half>(S0, S1, Q[d], k0, k1);
        }
        PS_UNROLL
        for (short c = 0; c < 8; c++) {
            S0[c] *= scale2;
            S1[c] *= scale2;
        }
        if (kb >= kb_mask) {
            PS_UNROLL
            for (short i = 0; i < 2; i++) {
                PS_UNROLL
                for (short c = 0; c < 4; c++) {
                    int col = j0 + int(sc.x) + c;
                    S0[i * 4 + c] = col > qpos[i] ? PA_NEG : S0[i * 4 + c];
                    S1[i * 4 + c] = col + 16 > qpos[i] ? PA_NEG : S1[i * 4 + c];
                }
            }
        }
        float fac[2];
        PS_UNROLL
        for (short i = 0; i < 2; i++) {
            float m = max(max(max(S0[i * 4], S0[i * 4 + 1]), max(S0[i * 4 + 2], S0[i * 4 + 3])),
                          max(max(S1[i * 4], S1[i * 4 + 1]), max(S1[i * 4 + 2], S1[i * 4 + 3])));
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            float mn = max(mx[i], m);
            fac[i] = fast::exp2(mx[i] - mn);
            mx[i] = mn;
            float sum = 0.0f;
            PS_UNROLL
            for (short c = 0; c < 4; c++) {
                float e0 = fast::exp2(S0[i * 4 + c] - mn);
                float e1 = fast::exp2(S1[i * 4 + c] - mn);
                S0[i * 4 + c] = e0;
                S1[i * 4 + c] = e1;
                sum += e0 + e1;
            }
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(8));
            sm[i] = sm[i] * fac[i] + sum;
        }
        vec<half, 8> P0, P1;
        PS_UNROLL
        for (short c = 0; c < 8; c++) {
            P0[c] = half(S0[c]);
            P1[c] = half(S1[c]);
        }
        PS_UNROLL
        for (short d = 0; d < TD; d++) {
            PS_UNROLL
            for (short i = 0; i < 2; i++) {
                PS_UNROLL
                for (short c = 0; c < 4; c++) {
                    O[d][i * 4 + c] *= fac[i];
                }
            }
        }
        const threadgroup half* vt = Vs + uint(sc.y) * RP + uint(sc.x);
        PS_UNROLL
        for (short d = 0; d < TD; d += 2) {
            PS_UNROLL
            for (short f = 0; f < 2; f++) {
                vec<half, 8> v0, v1;
                PS_UNROLL
                for (short i = 0; i < 2; i++) {
                    const threadgroup half* vr = vt + (16 * f + 8 * i) * RP;
                    half4 u0 = *(const threadgroup half4*)(vr + d * 16);
                    half4 u1 = *(const threadgroup half4*)(vr + (d + 1) * 16);
                    PS_UNROLL
                    for (short c = 0; c < 4; c++) {
                        v0[i * 4 + c] = u0[c];
                        v1[i * 4 + c] = u1[c];
                    }
                }
                ps_mma<false, half>(O[d], O[d + 1], f == 0 ? P0 : P1, v0, v1);
            }
        }
    }

    if (!live) {
        return;
    }
    PS_UNROLL
    for (short i = 0; i < 2; i++) {
        int t = t0 + int(sc.y) + 8 * i;
        if (t >= ntok) {
            continue;
        }
        float r = 1.0f / sm[i];
        device float* o = out + uint(t) * qd + h * HD + uint(sc.x);
        PS_UNROLL
        for (short d = 0; d < TD; d++) {
            *(device float4*)(o + d * 16) = float4(O[d][i * 4], O[d][i * 4 + 1], O[d][i * 4 + 2], O[d][i * 4 + 3]) * r;
        }
    }
}

#define PAS_KERNEL(NAME, HD)                                                                                         \
    kernel void NAME(const device float* q [[buffer(0)]], const device half* kc [[buffer(1)]],                       \
                     const device half* vc [[buffer(2)]], device float* out [[buffer(4)]],                           \
                     constant AttArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],                   \
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {     \
        threadgroup half Ks[32 * (HD + 8)];                                                                          \
        threadgroup half Vs[32 * (HD + 8)];                                                                          \
        pas_impl<HD>(q, kc, vc, out, a, tg, sg, lane, Ks, Vs);                                                       \
    }

PAS_KERNEL(attend_naxs_64, 64)
PAS_KERNEL(attend_naxs_128, 128)

#endif
