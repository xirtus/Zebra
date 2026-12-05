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
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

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

// c0 | c1 (16 x 32) += a (16 x 16) * (b0 | b1)ᵀ (each 16 x 16, rows by columns).
inline void ps_mma(thread vec<float, 8>& c0, thread vec<float, 8>& c1, thread const vec<half, 8>& a,
                   thread const vec<half, 8>& b0, thread const vec<half, 8>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto ca = op.get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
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
                        ps_mma(D[m][j], D[m][j + 1], av, b0, b1);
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
