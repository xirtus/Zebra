// SPDX-License-Identifier: GPL-3.0-only
//! Zebra: Zero External Binary Rust AI. SexOS's own local LLM engine.
//!
//! The whole engine is safe-ish `no_std` Rust over `alloc`: no linked C or C++, no
//! external binaries. A model is a GGUF file read in place: [`gguf::Gguf`] borrows the
//! file's bytes (on SexOS a sexfs mapping in the single address space, on a host a
//! buffer) and every weight is a view into them, so loading copies nothing.
//!
//! Layers:
//! - [`gguf`]: the container (header, metadata, tensor table) over `&[u8]`.
//! - [`quant`]: the ggml block formats, dequantising and the integer dot products
//!   (scalar reference plus AVX2 / AVX-512 paths picked at run time, see [`cpu`]).
//! - [`ops`]: RMSNorm, RoPE, softmax, SiLU, and the parallel matrix-vector product.
//! - [`model`]: the llama family (Llama 2/3, Mistral, Mixtral, Qwen 2/3, Qwen3 MoE)
//!   with a KV cache; MoE experts are separate views so a tiering layer can place
//!   each one in VRAM, RAM or on NVMe.
//! - [`lora`]: LoRA adapters kept apart from the weights, mounted per conversation.
//! - [`tokenizer`], [`sampler`]: text in, text out.
//! - [`logprob`]: log-probabilities of chosen tokens and their nearest rivals, and
//!   text embeddings from the last layer.
//!
//! Threads come from the caller through [`ops::Pool`], so the same code runs on SexOS
//! workers, on std threads on a host, or on one core.
#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

extern crate alloc;

pub mod chat;
pub mod cpu;
pub mod draft_tree;
pub mod f16;
pub mod gguf;
pub mod grammar;
pub mod json;
pub mod logprob;
pub mod lora;
pub mod model;
pub mod organ;
pub mod ops;
pub mod pack;
pub mod quant;
pub mod safetensors;
pub mod sampler;
pub mod session;
pub mod tokenizer;
pub mod tree;
pub mod vulkan;

#[cfg(feature = "std")]
pub mod host;

/// Why a model could not be read or run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The bytes are not a GGUF file this reader understands.
    Format(&'static str),
    /// A metadata key the model needs is missing or has the wrong type.
    Key(alloc::string::String),
    /// A tensor the model needs is missing or has the wrong shape.
    Tensor(alloc::string::String),
    /// A tensor uses a ggml type Zebra does not run (yet).
    Unsupported(u32),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Format(s) => write!(f, "not a GGUF file: {s}"),
            Error::Key(k) => write!(f, "metadata key missing or wrong type: {k}"),
            Error::Tensor(t) => write!(f, "tensor missing or wrong shape: {t}"),
            Error::Unsupported(t) => write!(f, "ggml type {t} is not supported"),
        }
    }
}

pub type Result<T> = core::result::Result<T, Error>;
