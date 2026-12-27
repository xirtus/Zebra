// SPDX-License-Identifier: GPL-3.0-only
//! Runtime Vulkan compute dispatch selector (`no_std`).
//!
//! Mirrors [`crate::cpu`] for the Vulkan/Satin GPU path (`kernels/vulkan/*.spv`):
//! callers report device features from Vulkan 1.3 `shaderIntegerDotProduct` (or
//! `VK_KHR_shader_integer_dot_product`), subgroup width, and 16-bit storage support.
//! Pure selector functions choose DP4A (`OpSDot`), tiled `M=8xN=8` prefill GEMM,
//! fused SwiGLU `gate+up`, fused QKV, and symmetric per-head `int8` KV kernels when
//! capable, and fall back cleanly to the scalar f32-activation / f16-KV shaders
//! whenever those features are absent or disabled via [`force_scalar`].

use crate::quant::GgmlType;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Runtime Vulkan device capabilities relevant to Zebra's compute kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VulkanCaps {
    /// Vulkan 1.3 `PhysicalDeviceVulkan13Features.shaderIntegerDotProduct` or
    /// `VK_KHR_shader_integer_dot_product`.
    pub shader_integer_dot_product: bool,
    /// Native subgroup width reported by `PhysicalDeviceSubgroupProperties.subgroupSize`.
    /// All subgroup-reduction shaders in `kernels/vulkan/` assume 32-wide subgroups.
    pub subgroup_size: u32,
    /// `VK_KHR_16bit_storage` (`storageBuffer16BitAccess`) for f16 KV cache shaders.
    pub float16_storage: bool,
    /// Maximum push-constant block size in bytes (Satin cb0 cap is 128 B).
    pub max_push_constants: u32,
}

impl VulkanCaps {
    /// Constructs capability flags from Vulkan 1.3 / extension query results.
    pub const fn from_vulkan_features(
        shader_integer_dot_product: bool,
        subgroup_size: u32,
        float16_storage: bool,
    ) -> VulkanCaps {
        VulkanCaps {
            shader_integer_dot_product,
            subgroup_size,
            float16_storage,
            max_push_constants: 128,
        }
    }

    /// True when DP4A (`OpSDot`) 32-wide subgroup kernels may be dispatched.
    #[inline]
    pub const fn dp4a_enabled(self) -> bool {
        self.shader_integer_dot_product && self.subgroup_size == 32 && self.max_push_constants >= 20
    }

    /// True when tiled `M=8xN=8` prefill GEMM should be chosen over single-token matvec.
    #[inline]
    pub const fn prefill_gemm_enabled(self, tokens: usize) -> bool {
        self.dp4a_enabled() && tokens >= 2
    }

    /// Packs caps into a single `u32` for lock-free `no_std` storage.
    const fn pack(self) -> u32 {
        let dp4a = self.shader_integer_dot_product as u32;
        let f16s = (self.float16_storage as u32) << 1;
        let sg = (self.subgroup_size & 0xff) << 8;
        let pc = (if self.max_push_constants > 0xffff { 0xffff } else { self.max_push_constants }) << 16;
        dp4a | f16s | sg | pc
    }

    const fn unpack(bits: u32) -> VulkanCaps {
        VulkanCaps {
            shader_integer_dot_product: (bits & 1) != 0,
            float16_storage: (bits & 2) != 0,
            subgroup_size: (bits >> 8) & 0xff,
            max_push_constants: bits >> 16,
        }
    }
}

/// Default is `0` (conservative scalar fallback until the host driver calls [`set_caps`]).
static CAPS_BITS: AtomicU32 = AtomicU32::new(0);
static FORCE_SCALAR: AtomicBool = AtomicBool::new(false);

/// Publishes the active Vulkan device's capabilities (e.g. from Satin at startup).
pub fn set_caps(caps: VulkanCaps) {
    CAPS_BITS.store(caps.pack(), Ordering::Relaxed);
}

/// Returns the raw published [`VulkanCaps`].
#[inline]
pub fn caps() -> VulkanCaps {
    VulkanCaps::unpack(CAPS_BITS.load(Ordering::Relaxed))
}

/// Forces fallback to scalar f32-activation matvec kernels (for tests and A/B runs).
pub fn force_scalar(on: bool) {
    FORCE_SCALAR.store(on, Ordering::Relaxed);
}

/// Returns active capabilities after applying [`force_scalar`].
#[inline]
pub fn effective_caps() -> VulkanCaps {
    let mut c = caps();
    if FORCE_SCALAR.load(Ordering::Relaxed) {
        c.shader_integer_dot_product = false;
    }
    c
}

/// KV cache element storage format for Vulkan compute dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    /// Existing f16 KV cache (`kv_store.spv` + `attention.spv`), requires 16-bit storage.
    F16,
    /// Symmetric per-head packed signed `int8` + `f32` scale (`kv_store_int8.spv` + `kv_dequant_int8.spv`).
    Int8,
}

impl KvMode {
    /// Bytes stored per cached token position (both K and V combined).
    #[inline]
    pub const fn bytes_per_pos(self, kv_heads: usize, head_dim: usize) -> usize {
        match self {
            KvMode::F16 => 2 * kv_heads * head_dim * 2,
            KvMode::Int8 => 2 * kv_heads * (head_dim + 4),
        }
    }
}

/// Compression factor of [`KvMode::Int8`] relative to [`KvMode::F16`] for a given `head_dim`.
#[inline]
pub fn int8_kv_ratio_vs_f16(head_dim: usize) -> f32 {
    (head_dim * 2) as f32 / (head_dim + 4) as f32
}

/// Concrete SPIR-V kernel selection and dispatch geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelPlan {
    pub stem: &'static str,
    pub spv: &'static str,
    pub is_dp4a: bool,
    pub needs_q8k: bool,
    pub push_bytes: u32,
    pub tile_m: u32,
    pub tile_n: u32,
}

impl KernelPlan {
    /// Computes the Vulkan compute dispatch grid `[x, y, z]` for this kernel.
    #[inline]
    pub fn grid(&self, cols: usize, rows: usize, tokens: usize) -> [u32; 3] {
        match self.stem {
            "quantize_q8k" => [((tokens * cols).div_ceil(256)) as u32, 1, 1],
            "gemm_q4k_dp4a" | "gemm_q6k_dp4a" => [rows.div_ceil(8) as u32, tokens.div_ceil(8) as u32, 1],
            "matvec_q4k_dp4a" | "matvec_q6k_dp4a" => [rows.div_ceil(8) as u32, 1, 1],
            "matvec_q4k" | "matvec_q6k" | "matvec_a4" | "matvec_affine" => [rows.div_ceil(4) as u32, 1, 1],
            "swiglu_q4k_dp4a" | "swiglu_q6k_dp4a" | "qkv_q4k_dp4a" => [rows.div_ceil(4) as u32, 1, 1],
            "kv_store" => [(cols.div_ceil(64)) as u32, 1, 1],
            "kv_store_int8" => [rows as u32, 2, 1], // rows = kv_heads
            "kv_dequant_int8" => [(cols.div_ceil(256)) as u32, tokens as u32, 1], // cols = kv_dim
            _ => [1, 1, 1],
        }
    }
}

pub const QUANTIZE_Q8K: KernelPlan = KernelPlan {
    stem: "quantize_q8k",
    spv: "quantize_q8k.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 4,
    tile_m: 1,
    tile_n: 1,
};

pub const MATVEC_Q4K_SCALAR: KernelPlan = KernelPlan {
    stem: "matvec_q4k",
    spv: "matvec_q4k.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 8,
    tile_m: 1,
    tile_n: 4,
};

pub const MATVEC_Q6K_SCALAR: KernelPlan = KernelPlan {
    stem: "matvec_q6k",
    spv: "matvec_q6k.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 8,
    tile_m: 1,
    tile_n: 4,
};

pub const MATVEC_Q4K_DP4A: KernelPlan = KernelPlan {
    stem: "matvec_q4k_dp4a",
    spv: "matvec_q4k_dp4a.spv",
    is_dp4a: true,
    needs_q8k: true,
    push_bytes: 8,
    tile_m: 1,
    tile_n: 8,
};

pub const MATVEC_Q6K_DP4A: KernelPlan = KernelPlan {
    stem: "matvec_q6k_dp4a",
    spv: "matvec_q6k_dp4a.spv",
    is_dp4a: true,
    needs_q8k: true,
    push_bytes: 8,
    tile_m: 1,
    tile_n: 8,
};

pub const GEMM_Q4K_DP4A: KernelPlan = KernelPlan {
    stem: "gemm_q4k_dp4a",
    spv: "gemm_q4k_dp4a.spv",
    is_dp4a: true,
    needs_q8k: true,
    push_bytes: 16,
    tile_m: 8,
    tile_n: 8,
};

pub const GEMM_Q6K_DP4A: KernelPlan = KernelPlan {
    stem: "gemm_q6k_dp4a",
    spv: "gemm_q6k_dp4a.spv",
    is_dp4a: true,
    needs_q8k: true,
    push_bytes: 16,
    tile_m: 8,
    tile_n: 8,
};

pub const MATVEC_A4: KernelPlan = KernelPlan {
    stem: "matvec_a4",
    spv: "matvec_a4.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 8,
    tile_m: 1,
    tile_n: 4,
};

pub const MATVEC_AFFINE: KernelPlan = KernelPlan {
    stem: "matvec_affine",
    spv: "matvec_affine.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 20,
    tile_m: 1,
    tile_n: 4,
};

pub const SWIGLU_Q4K_DP4A: KernelPlan = KernelPlan {
    stem: "swiglu_q4k_dp4a",
    spv: "swiglu_q4k_dp4a.spv",
    is_dp4a: true,
    needs_q8k: true,
    push_bytes: 8,
    tile_m: 1,
    tile_n: 4,
};

pub const SWIGLU_Q6K_DP4A: KernelPlan = KernelPlan {
    stem: "swiglu_q6k_dp4a",
    spv: "swiglu_q6k_dp4a.spv",
    is_dp4a: true,
    needs_q8k: true,
    push_bytes: 8,
    tile_m: 1,
    tile_n: 4,
};

pub const QKV_Q4K_DP4A: KernelPlan = KernelPlan {
    stem: "qkv_q4k_dp4a",
    spv: "qkv_q4k_dp4a.spv",
    is_dp4a: true,
    needs_q8k: true,
    push_bytes: 20,
    tile_m: 1,
    tile_n: 4,
};

pub const KV_STORE_F16: KernelPlan = KernelPlan {
    stem: "kv_store",
    spv: "kv_store.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 8,
    tile_m: 1,
    tile_n: 1,
};

pub const KV_STORE_INT8: KernelPlan = KernelPlan {
    stem: "kv_store_int8",
    spv: "kv_store_int8.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 16,
    tile_m: 1,
    tile_n: 1,
};

pub const KV_DEQUANT_INT8: KernelPlan = KernelPlan {
    stem: "kv_dequant_int8",
    spv: "kv_dequant_int8.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 20,
    tile_m: 1,
    tile_n: 1,
};

/// Selects the decode matvec kernel for `ty`, using DP4A when capable and falling
/// back to the scalar f32-activation `.spv` otherwise.
#[inline]
pub const fn select_matvec(caps: VulkanCaps, ty: GgmlType) -> Option<KernelPlan> {
    let dp4a = caps.dp4a_enabled();
    match ty {
        GgmlType::Q4_K => Some(if dp4a { MATVEC_Q4K_DP4A } else { MATVEC_Q4K_SCALAR }),
        GgmlType::Q6_K => Some(if dp4a { MATVEC_Q6K_DP4A } else { MATVEC_Q6K_SCALAR }),
        GgmlType::A4_64 => Some(MATVEC_A4),
        GgmlType::Affine(_) => Some(MATVEC_AFFINE),
        _ => None,
    }
}

/// Selects tiled `M=8xN=8` DP4A prefill GEMM when `tokens >= 2` and DP4A is enabled;
/// otherwise falls back cleanly to [`select_matvec`].
#[inline]
pub const fn select_gemm(caps: VulkanCaps, ty: GgmlType, tokens: usize) -> Option<KernelPlan> {
    if caps.prefill_gemm_enabled(tokens) {
        match ty {
            GgmlType::Q4_K => return Some(GEMM_Q4K_DP4A),
            GgmlType::Q6_K => return Some(GEMM_Q6K_DP4A),
            _ => {}
        }
    }
    select_matvec(caps, ty)
}

/// Selects the fused SwiGLU `gate+up` shader when gate and up share a supported DP4A
/// format and DP4A is available; `None` signals the caller to run `matvec` (x2) +
/// `silu_mul.spv`.
#[inline]
pub const fn select_swiglu_gate_up(
    caps: VulkanCaps,
    gate_ty: GgmlType,
    up_ty: GgmlType,
) -> Option<KernelPlan> {
    if !caps.dp4a_enabled() {
        return None;
    }
    match (gate_ty, up_ty) {
        (GgmlType::Q4_K, GgmlType::Q4_K) => Some(SWIGLU_Q4K_DP4A),
        (GgmlType::Q6_K, GgmlType::Q6_K) => Some(SWIGLU_Q6K_DP4A),
        _ => None,
    }
}

/// Selects the fused QKV projection shader (`Wq`/`Wk` in `Q4_K`, `Wv` in `Q4_K` or
/// `Q6_K`) when DP4A is available; `None` signals fallback to three matvec calls.
#[inline]
pub const fn select_qkv(
    caps: VulkanCaps,
    q_ty: GgmlType,
    k_ty: GgmlType,
    v_ty: GgmlType,
) -> Option<KernelPlan> {
    if !caps.dp4a_enabled() {
        return None;
    }
    match (q_ty, k_ty, v_ty) {
        (GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q4_K | GgmlType::Q6_K) => Some(QKV_Q4K_DP4A),
        _ => None,
    }
}

/// Selects KV cache store kernel; falls back to `int8` when `float16_storage` is absent.
#[inline]
pub const fn select_kv_store(caps: VulkanCaps, mode: KvMode) -> KernelPlan {
    match mode {
        KvMode::Int8 => KV_STORE_INT8,
        KvMode::F16 if caps.float16_storage => KV_STORE_F16,
        KvMode::F16 => KV_STORE_INT8,
    }
}

/// Selects the KV cache dequantize kernel for `mode` (`None` for f16).
#[inline]
pub const fn select_kv_dequant(mode: KvMode) -> Option<KernelPlan> {
    match mode {
        KvMode::Int8 => Some(KV_DEQUANT_INT8),
        KvMode::F16 => None,
    }
}
