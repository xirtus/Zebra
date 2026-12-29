// SPDX-License-Identifier: GPL-3.0-only
//! A safetensors reader: an 8-byte little-endian header length, a JSON header of
//! `name: {dtype, shape, data_offsets}` plus an optional `__metadata__` table of
//! strings, then the raw little-endian data. Data only, no code, and the tensors can
//! be used in place (`Tensor::data` borrows from the file's bytes, so a mapped file
//! is read without copying).

use crate::json::Json;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub struct Tensor<'a> {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

impl Tensor<'_> {
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// The values as f32 (F32, F16 and BF16 tensors).
    pub fn f32s(&self) -> Result<Vec<f32>, String> {
        let n = self.elements();
        let width = match self.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            other => return Err(format!("{}: dtype {other} is not supported (F32, F16, BF16)", self.name)),
        };
        if self.data.len() != n * width {
            return Err(format!("{}: {} bytes for shape {:?}", self.name, self.data.len(), self.shape));
        }
        Ok(match self.dtype.as_str() {
            "F32" => self.data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            "F16" => self.data.chunks_exact(2).map(|b| crate::f16::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
            _ => self.data.chunks_exact(2).map(|b| crate::f16::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
        })
    }
}

pub struct File<'a> {
    pub tensors: Vec<Tensor<'a>>,
    /// The `__metadata__` table, in file order.
    pub metadata: Vec<(String, String)>,
}

impl<'a> File<'a> {
    pub fn tensor(&self, name: &str) -> Option<&Tensor<'a>> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
}

pub fn parse(bytes: &[u8]) -> Result<File<'_>, String> {
    let bad = || String::from("not a safetensors file");
    let len = u64::from_le_bytes(bytes.get(..8).ok_or_else(bad)?.try_into().unwrap());
    let len = usize::try_from(len).map_err(|_| bad())?;
    let end = 8usize.checked_add(len).ok_or_else(bad)?;
    let head = bytes.get(8..end).ok_or_else(bad)?;
    let data = &bytes[end..];
    let head = Json::parse(core::str::from_utf8(head).map_err(|_| bad())?).map_err(|_| bad())?;
    let Json::Obj(entries) = head else { return Err(bad()) };
    let mut out = File { tensors: Vec::new(), metadata: Vec::new() };
    for (name, t) in &entries {
        if name == "__metadata__" {
            if let Json::Obj(kv) = t {
                for (k, v) in kv {
                    if let Some(v) = v.str() {
                        out.metadata.push((k.clone(), v.to_string()));
                    }
                }
            }
            continue;
        }
        let dtype = t.get("dtype").and_then(|v| v.str()).ok_or_else(bad)?;
        let shape: Vec<usize> = t.get("shape").and_then(|v| v.arr()).ok_or_else(bad)?.iter().map(|v| v.num().unwrap_or(0.0) as usize).collect();
        let off = t.get("data_offsets").and_then(|v| v.arr()).ok_or_else(bad)?;
        let (s, e) = (off.first().and_then(|v| v.num()).ok_or_else(bad)? as usize, off.get(1).and_then(|v| v.num()).ok_or_else(bad)? as usize);
        let d = data.get(s..e).ok_or_else(|| format!("{name}: data runs past the end of the file"))?;
        out.tensors.push(Tensor { name: name.to_string(), dtype: dtype.into(), shape, data: d });
    }
    Ok(out)
}
