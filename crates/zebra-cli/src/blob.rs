// SPDX-License-Identifier: GPL-3.0-only
//! The model file in memory. On Linux and macOS it is mapped, not read: loading is
//! instant, pages come in as they are used, and the pages of weights that were
//! packed can be handed back (`release`), so those weights live in memory once.
//! Elsewhere the file is read into an owned buffer, or, where the host's GPU reads the
//! weights from the file itself, only in part (`open_sparse`).

use std::io::{Read, Seek, SeekFrom};
use std::ops::{Deref, Range};
use zebra::gguf::{Gguf, TensorInfo};

pub struct Blob {
    ptr: *const u8,
    len: usize,
    #[allow(dead_code)]
    owned: Option<Vec<u8>>,
    sparse: Option<Sparse>,
}

/// Zeroed address space that takes memory only where it is written, for as long as the
/// program runs: `len` bytes, page aligned.
pub type Reserve = fn(len: usize) -> Option<*mut u8>;

/// A file of which only a part is in memory.
struct Sparse {
    path: String,
    at: *mut u8,
    holes: Vec<Range<usize>>,
    filled: std::sync::Once,
}

/// The unit of the file system's direct reads.
const BLOCK: usize = 4096;
/// Matrices smaller than this are read with the rest.
const HOLE_MIN: usize = 1 << 20;
/// Kept at both ends of the file: the prompt cache tells models apart by them.
const EDGE: usize = 1 << 16;

/// What of a GGUF file of `len` bytes can stay on the drive while a GPU runs the model:
/// the big matrices, except the token embedding, whose rows the CPU looks up. Whole
/// blocks, in file order. None at all for a mixture of experts, which no such GPU runs.
fn holes(g: &Gguf<'_>, len: usize) -> Vec<Range<usize>> {
    if g.tensors.iter().any(|t| t.name.contains("_exps.")) {
        return Vec::new();
    }
    let big = |t: &TensorInfo<'_>| t.n_dims == 2 && t.len >= HOLE_MIN && t.name != "token_embd.weight";
    let mut v: Vec<Range<usize>> = g
        .tensors
        .iter()
        .filter(|t| big(t))
        .map(|t| t.start.next_multiple_of(BLOCK)..(t.start + t.len).min(len.saturating_sub(EDGE)) / BLOCK * BLOCK)
        .filter(|r| r.start < r.end)
        .collect();
    v.sort_by_key(|r| r.start);
    // Tensors that share bytes with a hole: not a file any tool writes, so no holes.
    if g.tensors.iter().filter(|t| !big(t)).any(|t| v.iter().any(|h| t.start < h.end && h.start < t.start + t.len)) {
        return Vec::new();
    }
    v
}

/// The parts of `0..len` outside `holes` (sorted).
fn kept(holes: &[Range<usize>], len: usize) -> Vec<Range<usize>> {
    let mut v = Vec::new();
    let mut at = 0;
    for h in holes {
        if h.start > at {
            v.push(at..h.start);
        }
        at = at.max(h.end);
    }
    if at < len {
        v.push(at..len);
    }
    v
}

/// Reads `part` of the file to the same place from `at`, by way of `bounce`: the file
/// system can hand long reads to the drive only for ordinary, block-aligned memory.
///
/// # Safety
/// `at..at + part.end` is writable and nobody reads `part` of it meanwhile.
unsafe fn read_part(f: &mut std::fs::File, at: *mut u8, part: Range<usize>, bounce: &mut [u8]) -> std::io::Result<()> {
    f.seek(SeekFrom::Start(part.start as u64))?;
    let mut pos = part.start;
    while pos < part.end {
        // Back onto whole blocks after an odd start.
        let room = bounce.len() - pos % BLOCK;
        let n = (part.end - pos).min(room);
        f.read_exact(&mut bounce[..n])?;
        // SAFETY: the caller's word, and `n` stays inside `part`.
        unsafe { std::ptr::copy_nonoverlapping(bounce.as_ptr(), at.add(pos), n) };
        pos += n;
    }
    Ok(())
}

// SAFETY: the bytes are read-only for the blob's whole life. A sparse blob's holes are
// written once, under `Once`, before anyone reads them (`fill`).
unsafe impl Send for Blob {}
unsafe impl Sync for Blob {}

impl Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: `ptr..ptr+len` is mapped or owned while `self` lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod sys {
    use std::os::raw::{c_int, c_void};
    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    pub const MADV_DONTNEED: c_int = 4;
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
}

impl Blob {
    pub fn open(path: &str) -> std::io::Result<Blob> {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            use std::os::fd::AsRawFd;
            let f = std::fs::File::open(path)?;
            let len = f.metadata()?.len() as usize;
            if len > 0 && std::env::var_os("ZEBRA_NO_MMAP").is_none() {
                // SAFETY: a fresh private read-only mapping of the whole file.
                let p = unsafe { sys::mmap(std::ptr::null_mut(), len, sys::PROT_READ, sys::MAP_PRIVATE, f.as_raw_fd(), 0) };
                if p as isize != -1 {
                    return Ok(Blob { ptr: p as *const u8, len, owned: None, sparse: None });
                }
            }
        }
        let v = std::fs::read(path)?;
        Ok(Blob { ptr: v.as_ptr(), len: v.len(), owned: Some(v), sparse: None })
    }

    /// The file with its big matrices left on the drive, in memory from `reserve`: for a
    /// GPU that reads them there. `None`: this file or host has nothing to leave out, so
    /// `open` it. The holes read as zeroes until `fill`.
    pub fn open_sparse(path: &str, reserve: Reserve) -> std::io::Result<Option<Blob>> {
        let mut f = std::fs::File::open(path)?;
        let len = f.metadata()?.len() as usize;
        // The tables, from ever more of the file's start (a big vocabulary takes MiBs).
        let mut head = Vec::new();
        let holes = loop {
            let had = head.len();
            let want = (had * 4).max(4 << 20).min(len);
            head.resize(want, 0);
            f.read_exact(&mut head[had..])?;
            match Gguf::parse_head(&head, len) {
                Ok(g) => break holes(&g, len),
                Err(zebra::Error::Format("truncated")) if want < len => {}
                // `open` and the real parse say what is wrong.
                Err(_) => return Ok(None),
            }
        };
        if holes.is_empty() {
            return Ok(None);
        }
        let Some(at) = reserve(len) else { return Ok(None) };
        let mut bounce = vec![0u8; 8 << 20];
        for part in kept(&holes, len) {
            // SAFETY: `reserve` gave `len` bytes that only this function knows of yet.
            unsafe { read_part(&mut f, at, part, &mut bounce)? };
        }
        let sparse = Sparse { path: path.into(), at, holes, filled: std::sync::Once::new() };
        Ok(Some(Blob { ptr: at, len, owned: None, sparse: Some(sparse) }))
    }

    /// Bytes that were left on the drive.
    pub fn absent(&self) -> usize {
        match &self.sparse {
            Some(s) if !s.filled.is_completed() => s.holes.iter().map(|h| h.len()).sum(),
            _ => 0,
        }
    }

    /// Brings in what `open_sparse` left out; returns once it is all there. The program
    /// ends if the file cannot be read any more: there is no model without it.
    pub fn fill(&self) {
        let Some(s) = &self.sparse else { return };
        s.filled.call_once(|| {
            let t = std::time::Instant::now();
            let read = || -> std::io::Result<()> {
                let mut f = std::fs::File::open(&s.path)?;
                if f.metadata()?.len() as usize != self.len {
                    return Err(std::io::Error::other("the file changed"));
                }
                let mut bounce = vec![0u8; 8 << 20];
                for h in &s.holes {
                    // SAFETY: nobody reads a hole before `fill` returned, and `Once`
                    // lets one thread in.
                    unsafe { read_part(&mut f, s.at, h.clone(), &mut bounce)? };
                }
                Ok(())
            };
            if let Err(e) = read() {
                eprintln!("zebra: {}: {e}", s.path);
                std::process::exit(1)
            }
            let bytes: usize = s.holes.iter().map(|h| h.len()).sum();
            eprintln!("[zebra] read {} MiB more of {} for the CPU in {:.2}s", bytes >> 20, s.path, t.elapsed().as_secs_f32());
        });
    }

    pub fn mapped(&self) -> bool {
        self.owned.is_none() && self.sparse.is_none()
    }

    /// Tells the OS these parts of the file will not be read again, so their pages
    /// leave memory (a later read would just fetch them from the file again).
    /// Returns the bytes handed back.
    pub fn release(&self, parts: &[&[u8]]) -> usize {
        let mut freed = 0;
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if self.mapped() {
            const PAGE: usize = 16384; // covers 4 KiB and 16 KiB pages
            let base = self.ptr as usize;
            for p in parts {
                let (s, e) = (p.as_ptr() as usize, p.as_ptr() as usize + p.len());
                if s < base || e > base + self.len {
                    continue;
                }
                // Only whole pages inside the part, so neighbours stay intact.
                let (s, e) = (s.next_multiple_of(PAGE), e / PAGE * PAGE);
                // SAFETY: the range is inside our own read-only private mapping.
                if e > s && unsafe { sys::madvise(s as *mut _, e - s, sys::MADV_DONTNEED) } == 0 {
                    freed += e - s;
                }
            }
        }
        let _ = parts;
        freed
    }
}

impl Drop for Blob {
    fn drop(&mut self) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if self.mapped() {
            // SAFETY: unmapping our own mapping once.
            unsafe { sys::munmap(self.ptr as *mut _, self.len) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reserve(len: usize) -> Option<*mut u8> {
        let l = std::alloc::Layout::from_size_align(len, BLOCK).ok()?;
        // SAFETY: `len` is not 0. Never freed, as `Reserve` allows.
        Some(unsafe { std::alloc::alloc_zeroed(l) })
    }

    fn text(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    /// F32 matrices of the given names and rows (of 256), data all non-zero.
    fn gguf(mats: &[(&str, usize)], vocab: usize) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((mats.len() as u64).to_le_bytes());
        b.extend(1u64.to_le_bytes());
        text(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend((vocab as u64).to_le_bytes());
        (0..vocab).for_each(|i| text(&mut b, &format!("token number {i}")));
        let mut off = 0u64;
        for (name, rows) in mats {
            text(&mut b, name);
            b.extend(2u32.to_le_bytes());
            b.extend(256u64.to_le_bytes());
            b.extend((*rows as u64).to_le_bytes());
            b.extend(0u32.to_le_bytes());
            b.extend(off.to_le_bytes());
            off += *rows as u64 * 1024;
        }
        b.resize(b.len().next_multiple_of(32), 0);
        let data = b.len();
        b.extend((0..off as usize).map(|i| (i % 251) as u8 + 1));
        assert_eq!(b.len(), data + off as usize);
        b
    }

    fn file(name: &str, bytes: &[u8]) -> String {
        let p = std::env::temp_dir().join(format!("zebra-blob-{}-{name}.gguf", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn big_matrices_stay_on_the_drive_until_they_are_needed() {
        // The vocabulary makes the tables longer than the first try reads.
        let bytes = gguf(&[("token_embd.weight", 3000), ("blk.0.attn_q.weight", 2500), ("blk.0.small.weight", 20), ("blk.0.ffn_up.weight", 3000)], 300_000);
        let path = file("sparse", &bytes);
        let b = Blob::open_sparse(&path, reserve).unwrap().expect("holes");
        let g = Gguf::parse(&b).unwrap();
        assert!(b.absent() > 5_000_000 && !b.mapped());
        for t in &g.tensors {
            let (got, want) = (&b[t.start..t.start + t.len], &bytes[t.start..t.start + t.len]);
            if t.name.contains("attn_q") || t.name.contains("ffn_up") {
                assert!(got[BLOCK..BLOCK * 2].iter().all(|x| *x == 0), "{} was read", t.name);
            } else {
                assert!(got == want, "{}", t.name);
            }
        }
        // Outside the holes everything is there: the tables and both ends of the file.
        assert!(b[..g.data_start] == bytes[..g.data_start]);
        assert!(b[b.len() - EDGE..] == bytes[bytes.len() - EDGE..]);
        assert_eq!(crate::cache::model_key(&b, "gpu"), crate::cache::model_key(&bytes, "gpu"));
        std::thread::scope(|s| (0..4).for_each(|_| drop(s.spawn(|| { b.fill(); assert!(*b == *bytes); }))));
        assert_eq!(b.absent(), 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_file_with_nothing_to_leave_out_is_opened_whole() {
        for (name, bytes) in [
            ("small", gguf(&[("token_embd.weight", 3000), ("blk.0.attn_q.weight", 100)], 10)),
            ("experts", gguf(&[("token_embd.weight", 30), ("blk.0.ffn_up_exps.weight", 3000)], 10)),
            ("garbage", vec![7u8; 100_000]),
        ] {
            let path = file(name, &bytes);
            assert!(Blob::open_sparse(&path, reserve).unwrap().is_none(), "{name}");
            std::fs::remove_file(path).unwrap();
        }
    }
}
