// SPDX-License-Identifier: GPL-3.0-only
//! GGUF (v2 and v3) read in place. Nothing is copied: strings, arrays and tensor data
//! are slices of the file's bytes, so a mapped model costs only the table below.

use crate::quant::GgmlType;
use crate::{Error, Result};
use alloc::vec::Vec;

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

/// One metadata value. Arrays stay raw until asked for.
#[derive(Clone, Copy, Debug)]
pub enum Value<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(&'a str),
    Array(Array<'a>),
}

impl<'a> Value<'a> {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::U64(v) => v,
            Value::I8(v) if v >= 0 => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::I64(v) if v >= 0 => v as u64,
            _ => return None,
        })
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => self.as_u64().map(|v| v as f32),
        }
    }
    pub fn as_str(&self) -> Option<&'a str> {
        if let Value::Str(s) = *self { Some(s) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => self.as_u64().map(|v| v != 0),
        }
    }
    pub fn as_array(&self) -> Option<Array<'a>> {
        if let Value::Array(a) = *self { Some(a) } else { None }
    }
}

/// A metadata array: element type, count, and the raw bytes holding the elements.
#[derive(Clone, Copy, Debug)]
pub struct Array<'a> {
    pub ty: u32,
    pub len: usize,
    raw: &'a [u8],
}

impl<'a> Array<'a> {
    /// Every element, decoded one at a time.
    pub fn iter(&self) -> ArrayIter<'a> {
        ArrayIter { cur: Cursor { b: self.raw, at: 0 }, ty: self.ty, left: self.len }
    }
    pub fn strings(&self) -> impl Iterator<Item = &'a str> + 'a {
        self.iter().map(|v| v.as_str().unwrap_or(""))
    }
    pub fn f32s(&self) -> impl Iterator<Item = f32> + 'a {
        self.iter().map(|v| v.as_f32().unwrap_or(0.0))
    }
    pub fn u64s(&self) -> impl Iterator<Item = u64> + 'a {
        self.iter().map(|v| v.as_u64().unwrap_or(0))
    }
}

pub struct ArrayIter<'a> {
    cur: Cursor<'a>,
    ty: u32,
    left: usize,
}

impl<'a> Iterator for ArrayIter<'a> {
    type Item = Value<'a>;
    fn next(&mut self) -> Option<Value<'a>> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        self.cur.value(self.ty).ok()
    }
}

/// One tensor's entry: `dims[0]` is the fastest-moving (row length), as in ggml.
#[derive(Clone, Debug)]
pub struct TensorInfo<'a> {
    pub name: &'a str,
    pub dims: [u64; 4],
    pub n_dims: usize,
    pub ty: GgmlType,
    /// Byte range of the data within the file.
    pub start: usize,
    pub len: usize,
}

impl TensorInfo<'_> {
    pub fn elements(&self) -> u64 {
        self.dims[..self.n_dims].iter().product()
    }
}

pub struct Gguf<'a> {
    pub bytes: &'a [u8],
    pub version: u32,
    pub kv: Vec<(&'a str, Value<'a>)>,
    pub tensors: Vec<TensorInfo<'a>>,
    pub data_start: usize,
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or(Error::Format("length overflow"))?;
        let s = self.b.get(self.at..end).ok_or(Error::Format("truncated"))?;
        self.at = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn str(&mut self) -> Result<&'a str> {
        let n = self.u64()? as usize;
        core::str::from_utf8(self.take(n)?).map_err(|_| Error::Format("string is not UTF-8"))
    }
    fn value(&mut self, ty: u32) -> Result<Value<'a>> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.str()?),
            9 => {
                let ety = self.u32()?;
                let len = self.u64()? as usize;
                let start = self.at;
                match fixed_size(ety) {
                    Some(sz) => {
                        self.take(len.checked_mul(sz).ok_or(Error::Format("array overflow"))?)?;
                    }
                    None => {
                        for _ in 0..len {
                            self.value(ety)?;
                        }
                    }
                }
                Value::Array(Array { ty: ety, len, raw: &self.b[start..self.at] })
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            _ => return Err(Error::Format("unknown metadata type")),
        })
    }
}

fn fixed_size(ty: u32) -> Option<usize> {
    Some(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return None,
    })
}

impl<'a> Gguf<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Gguf<'a>> {
        Self::parse_head(bytes, bytes.len())
    }

    /// The tables of a file of `len` bytes from its first bytes alone, to see where the
    /// tensors lie before reading them (`data` works only for what `head` holds).
    /// `Format("truncated")`: the tables go on past `head`.
    pub fn parse_head(head: &'a [u8], len: usize) -> Result<Gguf<'a>> {
        let bytes = head;
        let mut c = Cursor { b: bytes, at: 0 };
        if c.take(4)? != MAGIC {
            return Err(Error::Format("bad magic"));
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err(Error::Format("unsupported version"));
        }
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;
        if n_tensors > len || n_kv > len {
            return Err(Error::Format("counts larger than the file"));
        }
        // The counts are the file's word: room for them only as entries really come.
        let mut kv = Vec::with_capacity(n_kv.min(1 << 12));
        for _ in 0..n_kv {
            let k = c.str()?;
            let ty = c.u32()?;
            kv.push((k, c.value(ty)?));
        }
        let mut raw = Vec::with_capacity(n_tensors.min(1 << 12));
        for _ in 0..n_tensors {
            let name = c.str()?;
            let n_dims = c.u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(Error::Format("tensor rank"));
            }
            let mut dims = [1u64; 4];
            for d in dims.iter_mut().take(n_dims) {
                *d = c.u64()?;
            }
            let ty = c.u32()?;
            let off = c.u64()?;
            raw.push((name, dims, n_dims, ty, off));
        }
        let align = kv
            .iter()
            .find(|(k, _)| *k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(DEFAULT_ALIGNMENT)
            .max(1);
        let data_start = (c.at as u64).div_ceil(align) * align;
        let mut tensors = Vec::with_capacity(n_tensors);
        for (name, dims, n_dims, ty, off) in raw {
            let ty = GgmlType::from_u32(ty).ok_or(Error::Unsupported(ty))?;
            let elems: u64 = dims[..n_dims].iter().product();
            if dims[0] % ty.block_elems() as u64 != 0 {
                return Err(Error::Format("row length not a whole number of blocks"));
            }
            let size = elems / ty.block_elems() as u64 * ty.block_bytes() as u64;
            let start = data_start + off;
            let end = start.checked_add(size).ok_or(Error::Format("tensor overflow"))?;
            if end > len as u64 {
                return Err(Error::Format("tensor data past the end of the file"));
            }
            tensors.push(TensorInfo { name, dims, n_dims, ty, start: start as usize, len: size as usize });
        }
        Ok(Gguf { bytes, version, kv, tensors, data_start: data_start as usize })
    }

    pub fn get(&self, key: &str) -> Option<Value<'a>> {
        self.kv.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo<'a>> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn data(&self, t: &TensorInfo<'_>) -> &'a [u8] {
        &self.bytes[t.start..t.start + t.len]
    }
}
