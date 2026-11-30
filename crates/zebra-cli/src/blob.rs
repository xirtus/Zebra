// SPDX-License-Identifier: GPL-3.0-only
//! The model file in memory. On Linux and macOS it is mapped, not read: loading is
//! instant, pages come in as they are used, and the pages of weights that were
//! packed can be handed back (`release`), so those weights live in memory once.
//! Elsewhere the file is read into an owned buffer.

use std::ops::Deref;

pub struct Blob {
    ptr: *const u8,
    len: usize,
    #[allow(dead_code)]
    owned: Option<Vec<u8>>,
}

// SAFETY: the bytes are read-only for the blob's whole life.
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
                    return Ok(Blob { ptr: p as *const u8, len, owned: None });
                }
            }
        }
        let v = std::fs::read(path)?;
        Ok(Blob { ptr: v.as_ptr(), len: v.len(), owned: Some(v) })
    }

    pub fn mapped(&self) -> bool {
        self.owned.is_none()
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
        if self.owned.is_none() {
            // SAFETY: unmapping our own mapping once.
            unsafe { sys::munmap(self.ptr as *mut _, self.len) };
        }
    }
}
