// SPDX-License-Identifier: GPL-3.0-only
//! Zebra on the Mac's GPU.
//!
//! The kernels are Metal Shading Language source this repository owns
//! (`kernels/metal/zebra.metal`), compiled by the system when the engine starts. The
//! Metal calls are bound by hand through the Objective-C runtime: no crates, no linked
//! engine. `repack` (the weight layouts and their reference arithmetic) builds on
//! every OS; the device code only on macOS.

pub mod repack;

#[cfg(target_os = "macos")]
mod objc;

#[cfg(target_os = "macos")]
mod gpu;

#[cfg(target_os = "macos")]
pub use gpu::{bench_att, bench_mat, probe_lora, probe_mat, probe_mat_with, MetalModel, MetalSeq};

/// The kernels' source text.
pub const KERNELS: &str = include_str!("../../../kernels/metal/zebra.metal");

/// The long-prompt products of MLX 4-bit weights, compiled as a library of their own
/// (Metal 4 only; without them the kernels of `KERNELS` are used).
pub const PREFILL_KERNELS: &str = include_str!("../../../kernels/metal/prefill.metal");
