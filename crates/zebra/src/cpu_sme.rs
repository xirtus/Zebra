// SPDX-License-Identifier: GPL-3.0-only
//! Prompt prefill on the Arm Scalable Matrix Extension (Apple M4 and later).
//!
//! Prefill is compute-bound: every weight meets every prompt token. SME's matrix unit
//! does a 16 x 16 f32 outer product per FMOPA instruction, about 1 TFLOP/s on one
//! Apple M5 core against roughly 0.1 for NEON SDOT. So instead of integer dot
//! products, a block of 32 weight rows is dequantised once to f32 and multiplied
//! against panels of 32 prompt tokens, k-step by k-step, into four ZA tiles.
//!
//! The activations stay f32 (no Q8 rounding), so results match the dequantised
//! reference ([`crate::quant::dot_dequant`]) to f32 rounding, not the integer paths
//! bit for bit.
//!
//! Needs a 512-bit streaming vector (SVL = 64 bytes): 16 f32 per Z register.

use crate::ops::{Mat, Pool};
use crate::quant::{self, Act};
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

/// Rows and tokens per block: two 16-lane Z registers each way, four ZA tiles.
const B: usize = 32;

#[cfg(target_os = "macos")]
fn sysctl_flag(name: &[u8]) -> bool {
    extern "C" {
        fn sysctlbyname(
            name: *const u8,
            oldp: *mut core::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const core::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut v: i32 = 0;
    let mut len = core::mem::size_of::<i32>();
    // SAFETY: `name` is NUL-terminated; `v` and `len` describe a valid i32 buffer.
    let r = unsafe {
        sysctlbyname(
            name.as_ptr(),
            &mut v as *mut i32 as *mut _,
            &mut len,
            core::ptr::null(),
            0,
        )
    };
    r == 0 && v != 0
}

/// Streaming vector length in bytes. Only call when SME is present.
fn svl_bytes() -> usize {
    let n: usize;
    // SAFETY: RDSVL only reads the streaming vector length; SME is present.
    unsafe {
        core::arch::asm!(".arch_extension sme", "rdsvl {0}, #1", out(reg) n, options(nomem, nostack, preserves_flags))
    };
    n
}

pub(crate) fn detect() -> bool {
    #[cfg(target_os = "macos")]
    let has = sysctl_flag(b"hw.optional.arm.FEAT_SME\0");
    #[cfg(all(target_os = "linux", feature = "std"))]
    let has = {
        extern "C" {
            fn getauxval(t: core::ffi::c_ulong) -> core::ffi::c_ulong;
        }
        const AT_HWCAP2: core::ffi::c_ulong = 26;
        const HWCAP2_SME: core::ffi::c_ulong = 1 << 23;
        // SAFETY: getauxval only reads the process's auxiliary vector.
        unsafe { getauxval(AT_HWCAP2) & HWCAP2_SME != 0 }
    };
    #[cfg(not(any(target_os = "macos", all(target_os = "linux", feature = "std"))))]
    let has = false;
    has && svl_bytes() == 64
}

/// `C[j][i] = sum_k A[k][i] * Bm[k][j]` for i, j < 32: `a` and `b` are k-major panels
/// of 32 floats per step; `c` is 32 x 32, token-major (each token's 32 row results
/// contiguous).
///
/// # Safety
/// SME with SVL = 512 bits; `a`, `b` hold `k * 32` floats; `c` holds 1024.
unsafe fn fmopa_32x32(a: *const f32, b: *const f32, k: usize, c: *mut f32) {
    core::arch::asm!(
        ".arch_extension sme",
        "smstart",
        "ptrue p0.s",
        "zero {{za}}",
        "cbz {k}, 2f",
        "1:",
        "ld1w {{z0.s}}, p0/z, [{a}]",
        "ld1w {{z1.s}}, p0/z, [{a}, #1, mul vl]",
        "ld1w {{z2.s}}, p0/z, [{b}]",
        "ld1w {{z3.s}}, p0/z, [{b}, #1, mul vl]",
        "fmopa za0.s, p0/m, p0/m, z0.s, z2.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z3.s",
        "fmopa za2.s, p0/m, p0/m, z1.s, z2.s",
        "fmopa za3.s, p0/m, p0/m, z1.s, z3.s",
        "add {a}, {a}, #128",
        "add {b}, {b}, #128",
        "subs {k}, {k}, #1",
        "b.ne 1b",
        "2:",
        // Vertical slice j of a tile is token j's 16 row results.
        "mov w12, #0",
        "3:",
        "st1w {{za0v.s[w12, 0]}}, p0, [{c0}]",
        "st1w {{za1v.s[w12, 0]}}, p0, [{c1}]",
        "st1w {{za2v.s[w12, 0]}}, p0, [{c2}]",
        "st1w {{za3v.s[w12, 0]}}, p0, [{c3}]",
        "add {c0}, {c0}, #128",
        "add {c1}, {c1}, #128",
        "add {c2}, {c2}, #128",
        "add {c3}, {c3}, #128",
        "add w12, w12, #1",
        "cmp w12, #16",
        "b.ne 3b",
        "smstop",
        a = inout(reg) a => _,
        b = inout(reg) b => _,
        k = inout(reg) k => _,
        c0 = inout(reg) c => _,
        c1 = inout(reg) c.add(16 * B) => _,
        c2 = inout(reg) c.add(16) => _,
        c3 = inout(reg) c.add(16 * B + 16) => _,
        out("x12") _,
        // smstart/smstop zero the predicates and FFR; ptrue writes p0.
        out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _,
        out("p8") _, out("p9") _, out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _,
        out("ffr") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        options(nostack)
    );
}

#[derive(Clone, Copy)]
struct Ptr(*mut f32);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

/// `outs[t] = W xs[t]` (as [`crate::ops::matmat`]) on the matrix unit. Uses `acts[t].f`.
///
/// Panics unless `crate::cpu::features().sme` (SME with a 512-bit vector length):
/// elsewhere the instructions would fault or give wrong results. Streaming mode and
/// ZA are switched on and off around each block, so a caller must not hold live ZA
/// state (pure Rust never does).
pub fn matmat(pool: &dyn Pool, w: &Mat<'_>, acts: &[Act], outs: &mut [f32], stride: usize) {
    assert!(crate::cpu::features().sme, "sme::matmat needs SME with SVL 512");
    let (t, k) = (acts.len(), w.cols);
    assert!(stride >= w.rows && outs.len() >= t * stride);
    // Token panels, k-major: panel p holds tokens p*32.. as 32 floats per k.
    let panels = t.div_ceil(B);
    let mut bm = vec![0f32; panels * k * B];
    {
        let bp = Ptr(bm.as_mut_ptr());
        let pack = |p: usize| {
            let bp = bp;
            for j in 0..B.min(t - p * B) {
                let x = &acts[p * B + j].f;
                for kk in 0..k {
                    // SAFETY: panel p's slots only; inside `bm`.
                    unsafe { *bp.0.add((p * k + kk) * B + j) = x[kk] };
                }
            }
        };
        pool.for_each(panels, &pack);
    }
    let bm: &[f32] = &bm;
    let op = Ptr(outs.as_mut_ptr());
    let blocks = w.rows.div_ceil(B);
    // One scratch slot per thread (taken with a flag), so blocks do not allocate.
    let nslots = pool.threads().max(1);
    let per = k * B + k;
    let mut scratch = vec![0f32; nslots * per];
    let sp = Ptr(scratch.as_mut_ptr());
    let busy: Vec<AtomicBool> = (0..nslots).map(|_| AtomicBool::new(false)).collect();
    let task = |blk: usize| {
        let (op, sp) = (op, sp);
        let slot = loop {
            if let Some(i) = busy.iter().position(|b| {
                b.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            }) {
                break i;
            }
            core::hint::spin_loop();
        };
        // SAFETY: slot `slot` is ours until released below; it lies inside `scratch`.
        let a = unsafe { core::slice::from_raw_parts_mut(sp.0.add(slot * per), k * B) };
        let row = unsafe { core::slice::from_raw_parts_mut(sp.0.add(slot * per + k * B), k) };
        let r0 = blk * B;
        let nr = B.min(w.rows - r0);
        if nr < B {
            a.fill(0.0);
        }
        for i in 0..nr {
            quant::dequant_row(w.ty, w.row(r0 + i), row);
            for (kk, &v) in row.iter().enumerate() {
                a[kk * B + i] = v;
            }
        }
        let mut c = [0f32; B * B];
        for p in 0..panels {
            // SAFETY: SME present (checked by the caller); panels hold k * 32 floats.
            unsafe { fmopa_32x32(a.as_ptr(), bm.as_ptr().add(p * k * B), k, c.as_mut_ptr()) };
            for j in 0..B.min(t - p * B) {
                // SAFETY: this task owns rows r0..r0+nr of every output.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        c.as_ptr().add(j * B),
                        op.0.add((p * B + j) * stride + r0),
                        nr,
                    )
                };
            }
        }
        busy[slot].store(false, Ordering::Release);
    };
    pool.for_each(blocks, &task);
}
