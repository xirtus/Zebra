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

use crate::lora::Mount;
use crate::model::{Accel, Config, GreedyBatchOutcome, StepTiming};
use crate::quant::GgmlType;
use crate::tree::{validate_tree, TreeNode, MAX_TREE_NODES};
use alloc::vec::Vec;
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
            "embed_tree" => [cols.div_ceil(256) as u32, tokens as u32, 1],
            "rope_store_tree" | "rope_store_tree_int8" => [rows as u32, tokens as u32, 1], // rows = max(heads, kv_heads)
            "attend_tree" | "attend_tree_int8" => [rows as u32, tokens as u32, 1], // rows = heads
            "compact_kv_tree" | "compact_kv_tree_int8" => [rows as u32, 1, 1], // rows = layers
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

// ============================================================================
// Speculative Draft-Tree Verify Kernels & Host Dispatch (ABI: docs/SPECULATIVE_TREE_VERIFY.md)
// ============================================================================

/// Default speculative draft-tree batch size (fits two `M=8` tiles of `gemm_*_dp4a`).
pub const DEFAULT_TREE_BATCH: usize = 16;

pub const EMBED_TREE: KernelPlan = KernelPlan {
    stem: "embed_tree",
    spv: "embed_tree.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 28,
    tile_m: 1,
    tile_n: 1,
};

pub const ROPE_STORE_TREE_F16: KernelPlan = KernelPlan {
    stem: "rope_store_tree",
    spv: "rope_store_tree.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 32,
    tile_m: 1,
    tile_n: 1,
};

pub const ROPE_STORE_TREE_INT8: KernelPlan = KernelPlan {
    stem: "rope_store_tree_int8",
    spv: "rope_store_tree_int8.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 36,
    tile_m: 1,
    tile_n: 1,
};

pub const ATTEND_TREE_F16: KernelPlan = KernelPlan {
    stem: "attend_tree",
    spv: "attend_tree.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 32,
    tile_m: 1,
    tile_n: 1,
};

pub const ATTEND_TREE_INT8: KernelPlan = KernelPlan {
    stem: "attend_tree_int8",
    spv: "attend_tree_int8.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 36,
    tile_m: 1,
    tile_n: 1,
};

pub const COMPACT_KV_TREE_F16: KernelPlan = KernelPlan {
    stem: "compact_kv_tree",
    spv: "compact_kv_tree.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 20,
    tile_m: 1,
    tile_n: 1,
};

pub const COMPACT_KV_TREE_INT8: KernelPlan = KernelPlan {
    stem: "compact_kv_tree_int8",
    spv: "compact_kv_tree_int8.spv",
    is_dp4a: false,
    needs_q8k: false,
    push_bytes: 28,
    tile_m: 1,
    tile_n: 1,
};

/// Resolves requested [`KvMode`] against device caps, falling back to `Int8` when
/// `float16_storage` is unavailable.
#[inline]
pub const fn resolve_kv_mode(caps: VulkanCaps, requested: KvMode) -> KvMode {
    match requested {
        KvMode::Int8 => KvMode::Int8,
        KvMode::F16 if caps.float16_storage => KvMode::F16,
        KvMode::F16 => KvMode::Int8,
    }
}

/// Maps a dense embedding [`GgmlType`] to `embed_tree.comp`'s `kind` push constant.
#[inline]
pub const fn embed_kind(ty: GgmlType) -> Option<u32> {
    match ty {
        GgmlType::Q4_K => Some(0),
        GgmlType::Q6_K => Some(1),
        GgmlType::A4_64 => Some(2),
        GgmlType::Affine(_) => Some(3),
        GgmlType::F16 => Some(4),
        GgmlType::F32 => Some(5),
        _ => None,
    }
}

/// Selects the fused tree-RoPE + KV-store kernel for `caps` and `mode`.
#[inline]
pub const fn select_rope_store_tree(caps: VulkanCaps, mode: KvMode) -> KernelPlan {
    match resolve_kv_mode(caps, mode) {
        KvMode::F16 => ROPE_STORE_TREE_F16,
        KvMode::Int8 => ROPE_STORE_TREE_INT8,
    }
}

/// Selects the causal tree-attention kernel for `caps` and `mode`.
#[inline]
pub const fn select_attend_tree(caps: VulkanCaps, mode: KvMode) -> KernelPlan {
    match resolve_kv_mode(caps, mode) {
        KvMode::F16 => ATTEND_TREE_F16,
        KvMode::Int8 => ATTEND_TREE_INT8,
    }
}

/// Selects the in-place ascending KV-compaction kernel for `caps` and `mode`.
#[inline]
pub const fn select_compact_kv_tree(caps: VulkanCaps, mode: KvMode) -> KernelPlan {
    match resolve_kv_mode(caps, mode) {
        KvMode::F16 => COMPACT_KV_TREE_F16,
        KvMode::Int8 => COMPACT_KV_TREE_INT8,
    }
}

/// Complete Vulkan kernel plan for multi-branch speculative draft-tree verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeVerifyPlan {
    pub kv_mode: KvMode,
    pub embed: KernelPlan,
    pub rope_store: KernelPlan,
    pub attend: KernelPlan,
    pub compact_kv: KernelPlan,
}

impl TreeVerifyPlan {
    /// Builds a tree-verify dispatch plan matching `caps` and `requested_kv`.
    #[inline]
    pub const fn select(caps: VulkanCaps, requested_kv: KvMode) -> TreeVerifyPlan {
        let kv_mode = resolve_kv_mode(caps, requested_kv);
        TreeVerifyPlan {
            kv_mode,
            embed: EMBED_TREE,
            rope_store: select_rope_store_tree(caps, kv_mode),
            attend: select_attend_tree(caps, kv_mode),
            compact_kv: select_compact_kv_tree(caps, kv_mode),
        }
    }

    /// Selects the linear projection kernel for `k_nodes` tree candidates, reusing
    /// tiled `M=8xN=8` DP4A prefill GEMM (`gemm_{q4k,q6k}_dp4a`) whenever `k_nodes >= 2`.
    #[inline]
    pub const fn linear(&self, caps: VulkanCaps, ty: GgmlType, k_nodes: usize) -> Option<KernelPlan> {
        select_gemm(caps, ty, k_nodes)
    }

    /// Maximum node count supported by the 32-bit `TreeNode::ancestors` mask.
    #[inline]
    pub const fn max_nodes(&self) -> usize {
        MAX_TREE_NODES
    }
}

/// Push-constant block for `embed_tree.comp` (28 B, Satin cb0 offset `0x10`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmbedTreePush {
    pub cols: u32,
    pub kind: u32,
    pub bits: u32,
    pub group: u32,
    pub head: u32,
    pub scale: f32,
    pub k_nodes: u32,
}

impl EmbedTreePush {
    /// Builds push constants for `embed_ty`, returning `None` if unsupported on GPU.
    #[inline]
    pub const fn new(embed_ty: GgmlType, cols: usize, scale: f32, k_nodes: usize) -> Option<Self> {
        let kind = match embed_kind(embed_ty) {
            Some(k) => k,
            None => return None,
        };
        let (bits, group, head) = match embed_ty {
            GgmlType::Affine(a) => (a.bits as u32, a.group as u32, a.head as u32),
            _ => (0, 0, 0),
        };
        Some(Self {
            cols: cols as u32,
            kind,
            bits,
            group,
            head,
            scale,
            k_nodes: k_nodes as u32,
        })
    }
}

/// Push-constant block for `rope_store_tree.comp` (32 B, F16 KV).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeStoreTreeF16Push {
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rot: u32,
    pub base_pos: u32,
    pub k_nodes: u32,
    pub mode: u32,
    pub kv_off: u32,
}

/// Push-constant block for `rope_store_tree_int8.comp` (36 B, Int8 KV).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeStoreTreeInt8Push {
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rot: u32,
    pub base_pos: u32,
    pub k_nodes: u32,
    pub mode: u32,
    pub q_off: u32,
    pub s_off: u32,
}

/// Push-constant block for `attend_tree.comp` (32 B, F16 KV).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttendTreeF16Push {
    pub head_dim: u32,
    pub group: u32,
    pub kv_dim: u32,
    pub base_pos: u32,
    pub k_nodes: u32,
    pub stride: u32,
    pub scale: f32,
    pub off: u32,
}

/// Push-constant block for `attend_tree_int8.comp` (36 B, Int8 KV).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttendTreeInt8Push {
    pub head_dim: u32,
    pub group: u32,
    pub kv_heads: u32,
    pub base_pos: u32,
    pub k_nodes: u32,
    pub stride: u32,
    pub scale: f32,
    pub q_off: u32,
    pub s_off: u32,
}

/// Push-constant block for `compact_kv_tree.comp` (20 B, F16 pairs copied as `uint`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactKvTreeF16Push {
    pub ctx: u32,
    pub kv_words: u32,
    pub base_pos: u32,
    pub path_len: u32,
    pub off_words: u32,
}

/// Push-constant block for `compact_kv_tree_int8.comp` (28 B, Int8 KV).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactKvTreeInt8Push {
    pub ctx: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub base_pos: u32,
    pub path_len: u32,
    pub q_off: u32,
    pub s_off: u32,
}

const _: () = assert!(core::mem::size_of::<EmbedTreePush>() == 28);
const _: () = assert!(core::mem::size_of::<RopeStoreTreeF16Push>() == 32);
const _: () = assert!(core::mem::size_of::<RopeStoreTreeInt8Push>() == 36);
const _: () = assert!(core::mem::size_of::<AttendTreeF16Push>() == 32);
const _: () = assert!(core::mem::size_of::<AttendTreeInt8Push>() == 36);
const _: () = assert!(core::mem::size_of::<CompactKvTreeF16Push>() == 20);
const _: () = assert!(core::mem::size_of::<CompactKvTreeInt8Push>() == 28);

/// Linear projection slot within a transformer layer or output head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

/// Weight element types for one dense decoder layer's linear projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerTypes {
    pub q: GgmlType,
    pub k: GgmlType,
    pub v: GgmlType,
    pub o: GgmlType,
    pub gate: GgmlType,
    pub up: GgmlType,
    pub down: GgmlType,
}

/// Low-level Vulkan/Satin command backend wrapped by [`VulkanTreeAccel`] to provide
/// plug-and-play [`Accel::verify_tree`] and [`Accel::kv_compact_tree`] dispatch.
pub trait VulkanTreeOps: Send {
    fn caps(&self) -> VulkanCaps;
    fn requested_kv_mode(&self) -> KvMode;
    fn config(&self) -> &Config;
    fn embed_type(&self) -> GgmlType;
    fn output_type(&self) -> GgmlType;
    fn layer_types(&self, layer: usize) -> LayerTypes;
    fn ctx_len(&self) -> usize;

    /// Dispatches `embed_tree.spv` for `nodes`.
    fn embed_tree(&mut self, plan: KernelPlan, push: EmbedTreePush, nodes: &[TreeNode]);
    /// Dispatches `rms_norm.spv` over `k_nodes` rows (`attn == true` for attention norm, else FFN norm).
    fn rms_norm(&mut self, layer: usize, attn: bool, k_nodes: usize);
    /// Dispatches `plan` (`gemm_*_dp4a` for `k_nodes >= 2`, else `matvec_*`).
    /// When `quantize_x` is `true` and `plan.needs_q8k`, runs `quantize_q8k.spv` first;
    /// when `false`, reuses the `Q8_K` buffer written by the previous sibling projection.
    fn project(&mut self, layer: usize, proj: Proj, plan: KernelPlan, k_nodes: usize, quantize_x: bool);
    /// Optional Q/K/V bias add and Qwen3 per-head Q/K RMSNorm prior to RoPE.
    fn post_qkv_norm_bias(&mut self, _layer: usize, _k_nodes: usize) {}
    /// Dispatches `rope_store_tree.spv` (F16) or `rope_store_tree_int8.spv` (Int8).
    fn rope_store_tree(&mut self, layer: usize, plan: KernelPlan, base_pos: usize, nodes: &[TreeNode]);
    /// Dispatches `attend_tree.spv` (F16) or `attend_tree_int8.spv` (Int8).
    fn attend_tree(&mut self, layer: usize, plan: KernelPlan, base_pos: usize, nodes: &[TreeNode]);
    /// Dispatches `silu_mul.spv` over `k_nodes * ff` elements.
    fn silu_mul(&mut self, k_nodes: usize);
    /// Dispatches `add.spv` (`x += xb`) over `k_nodes * dim` elements.
    fn residual_add(&mut self, k_nodes: usize);
    /// Dispatches `rms_norm.spv` for the final output norm over `k_nodes` rows.
    fn final_norm(&mut self, k_nodes: usize);
    /// Dispatches the output head projection (`plan`, `quantize_x` if `plan.needs_q8k`)
    /// and writes `k_nodes * vocab` logits to `all`.
    fn output_logits(&mut self, plan: KernelPlan, k_nodes: usize, all: &mut [f32]);
    /// Dispatches `compact_kv_tree.spv` (F16) or `compact_kv_tree_int8.spv` (Int8).
    fn compact_kv_tree(&mut self, plan: KernelPlan, base_pos: usize, path: &[usize]);

    // Delegated `Accel` hooks for single-token / prefill / KV persistence.
    fn run_linear(&mut self, pos: usize, x: &[f32], all: Option<&mut [f32]>, last: Option<&mut [f32]>);
    fn batch_size(&self) -> usize;
    fn kv_save(&self, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>);
    fn kv_restore(&mut self, saved_n: usize, n: usize, k: &[u16], v: &[u16]);
    fn kv_shape(&self) -> (usize, usize);
    fn kv_save_layer(&self, l: usize, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>);
    fn kv_restore_layer(&mut self, l: usize, n: usize, k: &[u16], v: &[u16]);
    fn mount(&mut self, set: &[Mount]) -> core::result::Result<(), &'static str> {
        if set.is_empty() { Ok(()) } else { Err("this device takes no adapters (start with --cpu)") }
    }
}

/// [`Accel`] adapter wiring [`TreeVerifyPlan`] (`embed_tree`, `gemm_*_dp4a`,
/// `rope_store_tree`, `attend_tree`, and `compact_kv_tree`) over any [`VulkanTreeOps`]
/// device (Satin on SexOS RTX 3070 or the deterministic CPU parity simulator).
pub struct VulkanTreeAccel<B: VulkanTreeOps> {
    backend: B,
    max_nodes: usize,
}

impl<B: VulkanTreeOps> VulkanTreeAccel<B> {
    /// Wraps `backend` with a tree verify limit clamped to `1..=MAX_TREE_NODES`.
    pub fn new(backend: B, max_nodes: usize) -> Self {
        Self {
            backend,
            max_nodes: max_nodes.clamp(1, MAX_TREE_NODES),
        }
    }

    /// Returns the active [`TreeVerifyPlan`] derived from backend caps and KV mode.
    #[inline]
    pub fn plan(&self) -> TreeVerifyPlan {
        TreeVerifyPlan::select(self.backend.caps(), self.backend.requested_kv_mode())
    }

    #[inline]
    pub fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    #[inline]
    pub fn into_inner(self) -> B {
        self.backend
    }
}

impl<B: VulkanTreeOps> Accel for VulkanTreeAccel<B> {
    fn run(&mut self, pos: usize, x: &[f32], all: Option<&mut [f32]>, last: Option<&mut [f32]>) {
        self.backend.run_linear(pos, x, all, last);
    }

    fn batch(&self) -> usize {
        self.backend.batch_size()
    }

    fn kv_save(&self, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        self.backend.kv_save(n, k, v);
    }

    fn kv_restore(&mut self, saved_n: usize, n: usize, k: &[u16], v: &[u16]) {
        self.backend.kv_restore(saved_n, n, k, v);
    }

    fn kv_shape(&self) -> (usize, usize) {
        self.backend.kv_shape()
    }

    fn kv_save_layer(&self, l: usize, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        self.backend.kv_save_layer(l, n, k, v);
    }

    fn kv_restore_layer(&mut self, l: usize, n: usize, k: &[u16], v: &[u16]) {
        self.backend.kv_restore_layer(l, n, k, v);
    }

    fn verify_tree(&mut self, pos: usize, nodes: &[TreeNode], all: &mut [f32]) -> bool {
        let k = nodes.len();
        if k > self.max_nodes || validate_tree(nodes).is_err() {
            return false;
        }
        let cfg = self.backend.config();
        let (layers, dim, vocab, ctx, experts, head_dim, embed_scale) = (
            cfg.layers,
            cfg.dim,
            cfg.vocab,
            self.backend.ctx_len(),
            cfg.experts,
            cfg.head_dim,
            cfg.embed_scale,
        );
        if experts > 0 || pos + k > ctx || all.len() != k * vocab {
            return false;
        }
        let caps = self.backend.caps();
        let plan = TreeVerifyPlan::select(caps, self.backend.requested_kv_mode());
        if plan.kv_mode == KvMode::Int8 && head_dim % 4 != 0 {
            return false;
        }
        let embed_push = match EmbedTreePush::new(self.backend.embed_type(), dim, embed_scale, k) {
            Some(p) => p,
            None => return false,
        };
        let out_plan = match plan.linear(caps, self.backend.output_type(), k) {
            Some(p) => p,
            None => return false,
        };
        // Pre-validate every layer's kernel availability before touching KV cache.
        for l in 0..layers {
            let lt = self.backend.layer_types(l);
            for ty in [lt.q, lt.k, lt.v, lt.o, lt.gate, lt.up, lt.down] {
                if plan.linear(caps, ty, k).is_none() {
                    return false;
                }
            }
        }

        self.backend.embed_tree(plan.embed, embed_push, nodes);
        for l in 0..layers {
            let lt = self.backend.layer_types(l);
            let q_plan = plan.linear(caps, lt.q, k).unwrap();
            let k_plan = plan.linear(caps, lt.k, k).unwrap();
            let v_plan = plan.linear(caps, lt.v, k).unwrap();
            let o_plan = plan.linear(caps, lt.o, k).unwrap();
            let g_plan = plan.linear(caps, lt.gate, k).unwrap();
            let u_plan = plan.linear(caps, lt.up, k).unwrap();
            let d_plan = plan.linear(caps, lt.down, k).unwrap();

            self.backend.rms_norm(l, true, k);
            // Share Q8_K activation quantization across Q/K/V and across Gate/Up.
            let mut have_q8k = false;
            for (proj, lp) in [(Proj::Q, q_plan), (Proj::K, k_plan), (Proj::V, v_plan)] {
                let qx = lp.needs_q8k && !have_q8k;
                if lp.needs_q8k {
                    have_q8k = true;
                }
                self.backend.project(l, proj, lp, k, qx);
            }
            self.backend.post_qkv_norm_bias(l, k);
            self.backend.rope_store_tree(l, plan.rope_store, pos, nodes);
            self.backend.attend_tree(l, plan.attend, pos, nodes);
            self.backend.project(l, Proj::O, o_plan, k, o_plan.needs_q8k);
            self.backend.residual_add(k);

            self.backend.rms_norm(l, false, k);
            let mut ffn_q8k = false;
            for (proj, lp) in [(Proj::Gate, g_plan), (Proj::Up, u_plan)] {
                let qx = lp.needs_q8k && !ffn_q8k;
                if lp.needs_q8k {
                    ffn_q8k = true;
                }
                self.backend.project(l, proj, lp, k, qx);
            }
            self.backend.silu_mul(k);
            self.backend.project(l, Proj::Down, d_plan, k, d_plan.needs_q8k);
            self.backend.residual_add(k);
        }
        self.backend.final_norm(k);
        self.backend.output_logits(out_plan, k, all);
        true
    }

    fn kv_compact_tree(&mut self, pos: usize, path: &[usize]) {
        let mut prev: Option<usize> = None;
        let ctx = self.backend.ctx_len();
        for (t, &idx) in path.iter().enumerate() {
            assert!(idx >= t, "kv_compact_tree: path[{t}]={idx} violates path[t] >= t");
            if let Some(p) = prev {
                assert!(idx > p, "kv_compact_tree: path must be strictly increasing");
            }
            assert!(pos + idx < ctx, "kv_compact_tree: slot out of bounds");
            prev = Some(idx);
        }
        let plan = self.plan();
        self.backend.compact_kv_tree(plan.compact_kv, pos, path);
    }

    fn mount(&mut self, set: &[Mount]) -> core::result::Result<(), &'static str> {
        self.backend.mount(set)
    }

    fn greedy_batch(&self) -> usize {
        0
    }

    fn run_greedy_batch(
        &mut self,
        _pos: usize,
        _first: u32,
        _steps: usize,
        _stop_ids: &[u32],
        _out: &mut Vec<u32>,
    ) -> Option<GreedyBatchOutcome> {
        None
    }

    fn set_timing(&mut self, _on: bool) {}

    fn take_timing(&mut self) -> StepTiming {
        StepTiming::default()
    }
}
