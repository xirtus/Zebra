// SPDX-License-Identifier: GPL-3.0-only
//! Prompt starts kept on disk: the keys and values of a long prompt, written once
//! and put back whenever a prompt begins the same way, in this run or a later one.
//!
//! One file per start, in a folder per model and device:
//!
//! ```text
//! "ZKV1"  n  per  layers  stride      (u32 each, little endian)
//! n token ids                         (u32)
//! keys:   layers x n x stride halves
//! values: layers x n x stride halves
//! ```
//!
//! A prompt that shares only the first part of a file reads only that part of every
//! layer. The newest files stay; the oldest go when the folder passes its size.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;
use zebra::model::Saved;
use zebra::session::PrefixStore;

const MAGIC: &[u8; 4] = b"ZKV1";
const HEADER: u64 = 20;
/// A file is used when it gives at least this many tokens more than the cache has.
const MIN_GAIN: usize = 64;
/// A held start is written again, longer, only when this many tokens or more follow it.
const MIN_REWRITE: usize = 512;

struct Entry {
    path: PathBuf,
    toks: Vec<u32>,
    per: usize,
    layers: usize,
    stride: usize,
    bytes: u64,
    used: SystemTime,
}

pub struct DiskStore {
    dir: PathBuf,
    cap: u64,
    entries: Vec<Entry>,
    serial: u64,
}

fn u32_at(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn halves_as_bytes(h: &[u16]) -> &[u8] {
    // Little-endian hosts only (every target Zebra builds for).
    unsafe { std::slice::from_raw_parts(h.as_ptr().cast::<u8>(), h.len() * 2) }
}

fn halves_as_bytes_mut(h: &mut [u16]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr().cast::<u8>(), h.len() * 2) }
}

fn read_entry(path: &Path) -> Option<Entry> {
    let mut f = File::open(path).ok()?;
    let meta = f.metadata().ok()?;
    let mut h = [0u8; HEADER as usize];
    f.read_exact(&mut h).ok()?;
    if &h[..4] != MAGIC {
        return None;
    }
    let (n, per, layers, stride) = (u32_at(&h, 4), u32_at(&h, 8), u32_at(&h, 12), u32_at(&h, 16));
    let want = HEADER + n as u64 * 4 + 2 * (layers as u64 * n as u64 * stride as u64 * 2);
    if n == 0 || layers == 0 || stride == 0 || meta.len() != want {
        return None;
    }
    let mut tb = vec![0u8; n * 4];
    f.read_exact(&mut tb).ok()?;
    let toks = tb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Some(Entry { path: path.to_path_buf(), toks, per, layers, stride, bytes: meta.len(), used: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH) })
}

impl DiskStore {
    /// Opens (and makes) `dir`, holding at most `cap` bytes.
    pub fn open(dir: &Path, cap: u64) -> std::io::Result<DiskStore> {
        fs::create_dir_all(dir)?;
        let mut entries = Vec::new();
        for e in fs::read_dir(dir)?.flatten() {
            let p = e.path();
            match p.extension().and_then(|x| x.to_str()) {
                Some("zkv") => match read_entry(&p) {
                    Some(en) => entries.push(en),
                    // Cut short by a crash, or another format: of no use.
                    None => drop(fs::remove_file(&p)),
                },
                Some("tmp") => drop(fs::remove_file(&p)),
                _ => {}
            }
        }
        let mut s = DiskStore { dir: dir.to_path_buf(), cap, entries, serial: 0 };
        s.evict(0);
        Ok(s)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// Drops the oldest files until `extra` more bytes fit.
    fn evict(&mut self, extra: u64) {
        while !self.entries.is_empty() && self.bytes() + extra > self.cap {
            let (i, _) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.used).unwrap();
            let e = self.entries.swap_remove(i);
            let _ = fs::remove_file(&e.path);
        }
    }

    fn load(e: &Entry, n: usize) -> Option<Saved> {
        let mut f = File::open(&e.path).ok()?;
        let total = e.toks.len() as u64;
        let layer = total * e.stride as u64 * 2;
        let keys = HEADER + total * 4;
        let take = n * e.stride;
        let (mut k, mut v) = (vec![0u16; e.layers * take], vec![0u16; e.layers * take]);
        for (which, out) in [(0u64, &mut k), (1, &mut v)] {
            for l in 0..e.layers {
                f.seek(SeekFrom::Start(keys + (which * e.layers as u64 + l as u64) * layer)).ok()?;
                f.read_exact(halves_as_bytes_mut(&mut out[l * take..(l + 1) * take])).ok()?;
            }
        }
        Saved::from_parts(n, e.per, k, v)
    }

    fn write(&mut self, toks: &[u32], saved: &Saved) -> std::io::Result<Entry> {
        let (n, per, k, v) = saved.parts();
        let layers_stride = k.len() / n;
        // `per` halves per position in one layer; the layers follow one another.
        if per == 0 || layers_stride % per != 0 {
            return Err(std::io::Error::other("keys and values of an unknown shape"));
        }
        let (layers, stride) = (layers_stride / per, per);
        self.serial += 1;
        let stamp = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let name = format!("{stamp:x}-{}-{}", std::process::id(), self.serial);
        let tmp = self.dir.join(format!("{name}.tmp"));
        let path = self.dir.join(format!("{name}.zkv"));
        let mut f = File::create(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // Prompts are private: the token ids in here are the prompt's text.
            let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
        }
        let mut h = Vec::with_capacity(HEADER as usize + n * 4);
        h.extend_from_slice(MAGIC);
        for x in [n, per, layers, stride] {
            h.extend_from_slice(&(x as u32).to_le_bytes());
        }
        for t in &toks[..n] {
            h.extend_from_slice(&t.to_le_bytes());
        }
        let done = (|| {
            f.write_all(&h)?;
            f.write_all(halves_as_bytes(k))?;
            f.write_all(halves_as_bytes(v))?;
            f.flush()?;
            fs::rename(&tmp, &path)
        })();
        if let Err(e) = done {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        let bytes = HEADER + n as u64 * 4 + (k.len() + v.len()) as u64 * 2;
        Ok(Entry { path, toks: toks[..n].to_vec(), per, layers, stride, bytes, used: SystemTime::now() })
    }
}

impl PrefixStore for DiskStore {
    fn find(&mut self, ids: &[u32], have: usize) -> Option<(usize, Saved)> {
        // Never the whole prompt: its last token is read again for its logits.
        let limit = ids.len().saturating_sub(1);
        let (i, n) = self.entries.iter().enumerate().map(|(i, e)| (i, common(&e.toks, ids).min(limit))).max_by_key(|&(_, n)| n)?;
        if n < have + MIN_GAIN {
            return None;
        }
        let t0 = std::time::Instant::now();
        match DiskStore::load(&self.entries[i], n) {
            Some(saved) => {
                if std::env::var_os("ZEBRA_CACHE_LOG").is_some() {
                    eprintln!("[zebra] prompt cache: read {n} tokens ({} MiB) in {:.3}s", saved.bytes() >> 20, t0.elapsed().as_secs_f32());
                }
                let now = SystemTime::now();
                self.entries[i].used = now;
                if let Ok(f) = File::options().write(true).open(&self.entries[i].path) {
                    let _ = f.set_modified(now);
                }
                Some((n, saved))
            }
            None => {
                // Gone or damaged under us.
                let e = self.entries.swap_remove(i);
                let _ = fs::remove_file(&e.path);
                None
            }
        }
    }

    fn offer(&mut self, toks: &[u32], save: &mut dyn FnMut(usize) -> Saved) {
        if toks.is_empty() || self.entries.iter().any(|e| e.toks.starts_with(toks)) {
            return;
        }
        // A held file that lacks only a short end (a conversation's last reply, say)
        // is good enough: reading that end again costs about what writing it all
        // again would, and the write would come right before another request.
        if self.entries.iter().any(|e| toks.starts_with(&e.toks) && toks.len() - e.toks.len() < MIN_REWRITE) {
            return;
        }
        let t0 = std::time::Instant::now();
        let saved = save(toks.len());
        let t_save = t0.elapsed().as_secs_f32();
        let n = saved.len();
        if n == 0 || n > toks.len() {
            return;
        }
        let toks = &toks[..n];
        let need = HEADER + n as u64 * 4 + saved.bytes() as u64;
        if need > self.cap {
            return;
        }
        // Files that only hold a start of this one are of no more use.
        let mut i = 0;
        while i < self.entries.len() {
            if toks.starts_with(&self.entries[i].toks) {
                let e = self.entries.swap_remove(i);
                let _ = fs::remove_file(&e.path);
            } else {
                i += 1;
            }
        }
        self.evict(need);
        let t1 = std::time::Instant::now();
        match self.write(toks, &saved) {
            Ok(e) => {
                if std::env::var_os("ZEBRA_CACHE_LOG").is_some() {
                    eprintln!("[zebra] prompt cache: wrote {n} tokens ({} MiB): copy {t_save:.3}s, file {:.3}s", e.bytes >> 20, t1.elapsed().as_secs_f32());
                }
                self.entries.push(e)
            }
            Err(e) => eprintln!("[zebra] prompt cache: {e}"),
        }
    }
}

/// One store for every session of a server.
pub struct Shared(pub Arc<Mutex<DiskStore>>);

impl PrefixStore for Shared {
    fn find(&mut self, ids: &[u32], have: usize) -> Option<(usize, Saved)> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).find(ids, have)
    }

    fn offer(&mut self, toks: &[u32], save: &mut dyn FnMut(usize) -> Saved) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).offer(toks, save)
    }
}

/// Where prompt starts go when `--cache` names no folder: the user's cache folder,
/// or nowhere when there is none (SexOS programs, services without a home).
pub fn default_dir() -> Option<PathBuf> {
    if let Some(x) = std::env::var_os("XDG_CACHE_HOME").filter(|x| !x.is_empty()) {
        return Some(PathBuf::from(x).join("zebra"));
    }
    let home = PathBuf::from(std::env::var_os("HOME").filter(|x| !x.is_empty())?);
    Some(if cfg!(target_os = "macos") { home.join("Library/Caches/zebra") } else { home.join(".cache/zebra") })
}

/// A folder name for one model on one device: keys and values only fit the weights
/// and the arithmetic that made them.
pub fn model_key(model: &[u8], device: &str) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    eat(&(model.len() as u64).to_le_bytes());
    let edge = model.len().min(1 << 16);
    eat(&model[..edge]);
    eat(&model[model.len() - edge..]);
    format!("{h:016x}-{device}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved(n: usize, seed: u16) -> Saved {
        // 3 layers, 4 halves a position.
        let k: Vec<u16> = (0..3 * n * 4).map(|i| i as u16 ^ seed).collect();
        let v: Vec<u16> = (0..3 * n * 4).map(|i| (i as u16).wrapping_mul(3) ^ seed).collect();
        Saved::from_parts(n, 4, k, v).unwrap()
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("zebra-cache-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn keeps_finds_and_reads_a_part() {
        let dir = tmp("part");
        let toks: Vec<u32> = (0..300).collect();
        let whole = saved(300, 7);
        {
            let mut s = DiskStore::open(&dir, 1 << 30).unwrap();
            s.offer(&toks, &mut |n| {
                assert_eq!(n, 300);
                saved(300, 7)
            });
            assert_eq!(s.len(), 1);
            // Held already: not asked again.
            s.offer(&toks[..200], &mut |_| panic!("a start of a held prompt"));
        }
        // A later run: the same start, then something else.
        let mut s = DiskStore::open(&dir, 1 << 30).unwrap();
        let mut ids = toks[..250].to_vec();
        ids.extend([9000, 9001, 9002]);
        let (n, got) = s.find(&ids, 0).unwrap();
        assert_eq!(n, 250);
        let (gn, per, k, v) = got.parts();
        let (_, _, wk, wv) = whole.parts();
        assert_eq!((gn, per), (250, 4));
        for l in 0..3 {
            assert_eq!(&k[l * 250 * 4..(l + 1) * 250 * 4], &wk[l * 300 * 4..l * 300 * 4 + 250 * 4]);
            assert_eq!(&v[l * 250 * 4..(l + 1) * 250 * 4], &wv[l * 300 * 4..l * 300 * 4 + 250 * 4]);
        }
        // Not worth it when the cache has nearly as much; never the whole prompt.
        assert!(s.find(&ids, 200).is_none());
        assert_eq!(s.find(&toks, 0).unwrap().0, 299);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn longer_prompt_replaces_its_start_and_old_files_go() {
        let dir = tmp("evict");
        let one = HEADER + 100 * 4 + 2 * 3 * 100 * 4 * 2;
        let mut s = DiskStore::open(&dir, one * 2 + 1000).unwrap();
        let a: Vec<u32> = (0..100).collect();
        let mut a2 = a.clone();
        a2.extend(100..150);
        s.offer(&a, &mut |n| saved(n, 1));
        s.offer(&a2, &mut |_| panic!("only a short end more than a held file"));
        assert_eq!(s.len(), 1);
        assert_eq!(s.find(&a2, 0).unwrap().0, 100);
        let b: Vec<u32> = (1000..1100).collect();
        let c: Vec<u32> = (2000..2100).collect();
        s.offer(&b, &mut |n| saved(n, 2));
        s.offer(&c, &mut |n| saved(n, 3));
        assert!(s.bytes() <= one * 2 + 1000);
        assert!(s.find(&c, 0).is_some(), "the newest stays");
        assert!(s.find(&a2, 0).is_none(), "the oldest went");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_long_continuation_replaces_its_start() {
        let dir = tmp("longer");
        let mut s = DiskStore::open(&dir, 1 << 30).unwrap();
        let a: Vec<u32> = (0..100).collect();
        let mut a2 = a.clone();
        a2.extend(1000..1000 + MIN_REWRITE as u32);
        s.offer(&a, &mut |n| saved(n, 1));
        s.offer(&a2, &mut |n| saved(n, 1));
        assert_eq!(s.len(), 1, "the longer prompt holds its start");
        assert_eq!(s.find(&a2, 0).unwrap().0, a2.len() - 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_cut_file_is_dropped() {
        let dir = tmp("cut");
        {
            let mut s = DiskStore::open(&dir, 1 << 30).unwrap();
            s.offer(&(0..100).collect::<Vec<u32>>(), &mut |n| saved(n, 1));
        }
        let p = fs::read_dir(&dir).unwrap().flatten().next().unwrap().path();
        let len = fs::metadata(&p).unwrap().len();
        File::options().write(true).open(&p).unwrap().set_len(len - 10).unwrap();
        let s = DiskStore::open(&dir, 1 << 30).unwrap();
        assert_eq!(s.len(), 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
