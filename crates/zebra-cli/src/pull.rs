// SPDX-License-Identifier: GPL-3.0-only
//! `zebra pull http://HOST[:PORT]/PATH FILE`: fetches a model over plain HTTP/1.1 into
//! FILE, streaming, with progress. For a LAN or a host serving files (for example
//! `python3 -m http.server` on the machine that holds the GGUF). HTTPS and redirects
//! belong to the app layer (Vegavis), which downloads from Hugging Face.
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Instant;

pub fn pull(url: &str, out: &str) -> Result<u64, String> {
    let rest = url.strip_prefix("http://").ok_or("only http:// URLs (HTTPS downloads are Vegavis's job)")?;
    let (hostport, path) = match rest.find('/') { Some(i) => (&rest[..i], &rest[i..]), None => (rest, "/") };
    let addr = if hostport.contains(':') { hostport.to_string() } else { format!("{hostport}:80") };
    let host = hostport.split(':').next().unwrap_or(hostport);
    let mut s = TcpStream::connect(&addr).map_err(|e| format!("connect {addr}: {e}"))?;
    write!(s, "GET {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: zebra\r\nConnection: close\r\n\r\n").map_err(|e| e.to_string())?;
    let mut r = BufReader::with_capacity(1 << 20, s);
    let mut line = String::new();
    r.read_line(&mut line).map_err(|e| e.to_string())?;
    let status: u16 = line.split_whitespace().nth(1).and_then(|c| c.parse().ok()).ok_or_else(|| format!("bad reply: {}", line.trim()))?;
    let mut len: Option<u64> = None;
    let mut chunked = false;
    loop {
        line.clear();
        if r.read_line(&mut line).map_err(|e| e.to_string())? == 0 { return Err("connection closed in the headers".into()); }
        let l = line.trim_end();
        if l.is_empty() { break; }
        if let Some((k, v)) = l.split_once(':') {
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
            if k == "content-length" { len = v.parse().ok(); }
            if k == "transfer-encoding" && v.eq_ignore_ascii_case("chunked") { chunked = true; }
            if k == "location" && (300..400).contains(&status) { return Err(format!("HTTP {status}: redirected to {v}; pull that URL instead")); }
        }
    }
    if status != 200 { return Err(format!("HTTP {status}")); }
    if chunked { return Err("chunked replies are not supported; serve the file with a length".into()); }
    // Delete first: a fresh file, never a partial overwrite of an older one.
    match std::fs::remove_file(out) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{out}: cannot remove the older file: {e}")),
    }
    let mut f = std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?;
    let t = Instant::now();
    let (mut got, mut next) = (0u64, 0u64);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let want = match len { Some(l) => ((l - got) as usize).min(buf.len()), None => buf.len() };
        if want == 0 { break; }
        let n = r.read(&mut buf[..want]).map_err(|e| e.to_string())?;
        if n == 0 { break; }
        f.write_all(&buf[..n]).map_err(|e| format!("{out}: {e}"))?;
        got += n as u64;
        if got >= next {
            let secs = t.elapsed().as_secs_f64().max(1e-3);
            match len {
                Some(l) => eprintln!("[zebra.pull] {} / {} MiB ({:.1} MiB/s)", got >> 20, l >> 20, got as f64 / secs / 1048576.0),
                None => eprintln!("[zebra.pull] {} MiB ({:.1} MiB/s)", got >> 20, got as f64 / secs / 1048576.0),
            }
            next = got + (64 << 20);
        }
    }
    f.flush().map_err(|e| e.to_string())?;
    if let Some(l) = len { if got != l { return Err(format!("got {got} of {l} bytes")); } }
    Ok(got)
}
