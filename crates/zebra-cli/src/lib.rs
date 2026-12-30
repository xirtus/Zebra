// SPDX-License-Identifier: GPL-3.0-only
//! `zebra`: the runner, as a library so other programs can embed it (the SexOS
//! program `apps/zebra` is `zebra_cli::main()` plus SexOS's std).
//!
//!   zebra info  MODEL.gguf
//!   zebra run   MODEL.gguf [-p PROMPT] [-n TOKENS] [-t THREADS] [--temp T] [--seed S] [-c CTX]
//!   zebra serve MODEL.gguf [--host H] [--port P] [-c CTX] [-t THREADS]   OpenAI-compatible API
//!   zebra bench [-t THREADS]        synthetic 4096x4096 matvec in each main format
//!   zebra pull  http://HOST/PATH FILE   fetch a model over plain HTTP into FILE
//!
//! The model file is read into memory once (on SexOS the same core runs over a sexfs
//! mapping instead).

pub mod import;
mod pull;
pub mod blob;
mod cache;
mod serve;
pub mod organs;

use std::io::Write;
use std::time::Instant;
use zebra::gguf::Gguf;
use zebra::host::Threads;
use zebra::model::Model;
use zebra::ops::{self, Mat, Pool};
use zebra::quant::{Act, GgmlType};
use zebra::session::{Params, Session};
use zebra::tokenizer::Tokenizer;

fn usage() -> ! {
    eprintln!("usage: zebra info MODEL.gguf | zebra run MODEL.gguf [-p PROMPT] [-n N] [-t THREADS] [--temp T] [--seed S] [-c CTX] [--draft N] [--draft-tree] [--exact] [--f32-acts] [--timing] [--no-pack] [--cpu] [--cache DIR] [--craft ID=DIR]... [--schema SCHEMA.json] | zebra serve MODEL.gguf [--host H] [--port P] [-c CTX] [-t THREADS] [--timeout SECS] [--keep N] [--parallel N] [--exact] [--cpu] [--cache DIR] [--cache-size GIB] [--no-cache] [--no-think] [--craft ID=DIR]... [--crafts DIR] [--mount ID[=SCALE]]... [--organ ID=ORGAN.gguf|ORGAN.egm.safetensors] | zebra organ ORGAN.gguf|ORGAN.egm.safetensors [REQUEST.json] | zebra bench [-t THREADS] | zebra moe-bench MODEL.gguf [--tokens N,N..] [-t THREADS] [--reps R] [--cpu] [--min-speedup X] | zebra pull http://HOST/PATH FILE | zebra import MLX_FOLDER OUT.gguf");
    std::process::exit(2)
}

struct Opts {
    prompt: String,
    n: usize,
    threads: usize,
    temp: f32,
    seed: u64,
    ctx: usize,
    scalar: bool,
    host: String,
    port: u16,
    /// Tokens guessed ahead per check pass. Not given: 8, except on a Mac's CPU,
    /// where the check pass measured slower than it saves (M5: 16.7 against 25.5 tok/s).
    draft: Option<usize>,
    /// Use multi-branch `SuffixTreeDrafter` + `Accel::verify_tree` when greedy on GPU.
    draft_tree: bool,
    pack: bool,
    timeout: u64,
    keep: usize,
    /// Where prompt starts are kept on disk (`None`: the default folder for serve,
    /// nowhere for run), unless `no_cache`.
    cache: Option<String>,
    cache_gib: f64,
    no_cache: bool,
    /// Use the GPU when this machine and model can (`--cpu` or ZEBRA_GPU=0 turn it off).
    gpu: bool,
    /// Exact arithmetic for draft checks and shared steps on the GPU (--exact, or
    /// --draft-exact): drafted and side-by-side replies always equal plain solo ones.
    draft_exact: bool,
    /// zebra serve: requests that may run at the same time (one session each).
    parallel: usize,
    /// zebra serve --no-think: Qwen3-style models answer without a thinking block unless
    /// a request sets `chat_template_kwargs.enable_thinking` to true.
    no_think: bool,
    /// zebra serve --mount ID[=SCALE]: crafts mounted for requests that send no `crafts`.
    mount: Vec<(String, f32)>,
    /// LoRA adapters to load, as (id, folder): `--craft ID=DIR`, and every folder
    /// in a `--crafts DIR` under its own name.
    crafts: Vec<(String, std::path::PathBuf)>,
    /// zebra serve: every `--crafts DIR`. A running server loads more crafts only from inside these.
    craft_roots: Vec<std::path::PathBuf>,
    /// zebra serve: EGM organs to load (`--organ ID=FILE`).
    organs: Vec<(String, String)>,
    /// zebra run --schema FILE: the reply must be JSON of this JSON Schema.
    schema: Option<String>,
    /// zebra run --timing: print per-step decode timing breakdown.
    timing: bool,
}

/// Worker threads when `-t` is not given. Every matrix product waits for its slowest
/// thread, so on hybrid chips (Apple M-series) not every core is used: the
/// performance cores plus two.
fn default_threads() -> usize {
    let all = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    #[cfg(target_os = "macos")]
    if let Ok(out) = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.perflevel0.physicalcpu"]).output() {
        if let Some(p) = std::str::from_utf8(&out.stdout).ok().and_then(|s| s.trim().parse::<usize>().ok()) {
            if p > 0 {
                // Measured on an M5 (4 performance + 6 efficiency cores): 5 to 6
                // threads are fastest, 4 is slower and all 10 no better.
                return (p + 2).min(all);
            }
        }
    }
    all
}

fn opts(args: &[String]) -> Opts {
    let mut o = Opts { prompt: "Once upon a time".into(), n: 64, threads: default_threads(), temp: 0.0, seed: 42, ctx: 16384, scalar: false, host: "127.0.0.1".into(), port: 8080, draft: None, draft_tree: false, pack: true, timeout: 600, keep: 64, gpu: std::env::var("ZEBRA_GPU").map_or(true, |v| v != "0"), draft_exact: false, parallel: 1, cache: None, cache_gib: 4.0, no_cache: false, crafts: Vec::new(), craft_roots: Vec::new(), organs: Vec::new(), no_think: false, mount: Vec::new(), schema: None, timing: false };
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "-p" => o.prompt = v,
            "-n" => o.n = v.parse().unwrap_or_else(|_| usage()),
            "-t" => o.threads = v.parse().unwrap_or_else(|_| usage()),
            "--temp" => o.temp = v.parse().unwrap_or_else(|_| usage()),
            "--seed" => o.seed = v.parse().unwrap_or_else(|_| usage()),
            "-c" => o.ctx = v.parse().unwrap_or_else(|_| usage()),
            "--host" => o.host = v,
            "--schema" => o.schema = Some(v),
            "--port" => o.port = v.parse().unwrap_or_else(|_| usage()),
            "--draft" => o.draft = Some(v.parse().unwrap_or_else(|_| usage())),
            "--draft-tree" | "--tree" => {
                o.draft_tree = true;
                i += 1;
                continue;
            }
            "--timeout" => o.timeout = v.parse().unwrap_or_else(|_| usage()),
            "--keep" => o.keep = v.parse().unwrap_or_else(|_| usage()),
            "--parallel" => o.parallel = v.parse::<usize>().unwrap_or_else(|_| usage()).clamp(1, 4),
            "--craft" => match v.split_once('=') {
                Some((id, dir)) if !id.is_empty() && !dir.is_empty() => o.crafts.push((id.into(), dir.into())),
                _ => usage(),
            },
            "--mount" => o.mount.push(match v.split_once('=') {
                Some((id, sc)) => (id.into(), sc.parse().unwrap_or_else(|_| usage())),
                None if !v.is_empty() => (v.clone(), 1.0),
                None => usage(),
            }),
            "--crafts" => {
                o.crafts.extend(craft_dirs(std::path::Path::new(&v)));
                o.craft_roots.push(std::path::PathBuf::from(&v));
            }
            "--cache" => o.cache = Some(v),
            "--organ" => match v.split_once('=') {
                Some((id, file)) if !id.is_empty() => o.organs.push((id.into(), file.into())),
                _ => o.organs.push(("struct_layout".into(), v)),
            },
            "--cache-size" => o.cache_gib = v.parse().unwrap_or_else(|_| usage()),
            "--no-cache" => {
                o.no_cache = true;
                i += 1;
                continue;
            }
            "--no-pack" => {
                o.pack = false;
                i += 1;
                continue;
            }
            "--draft-exact" | "--exact" => {
                o.draft_exact = true;
                i += 1;
                continue;
            }
            "--no-think" => {
                o.no_think = true;
                i += 1;
                continue;
            }
            "--cpu" => {
                o.gpu = false;
                i += 1;
                continue;
            }
            "--scalar" => {
                o.scalar = true;
                i += 1;
                continue;
            }
            // The CPU's float reference: every dot product against the f32 activation
            // (no Q8 rounding), what a GPU back end computes; for checking one.
            "--f32-acts" => {
                zebra::cpu::set_exact(true);
                i += 1;
                continue;
            }
            "--timing" => {
                o.timing = true;
                i += 1;
                continue;
            }
            _ => usage(),
        }
        i += 2;
    }
    o
}

/// The model file. `gpu`: a GPU may take the weights, so where the host lets it read them
/// from the file itself they stay there.
fn load(path: &str, gpu: bool) -> blob::Blob {
    let t = Instant::now();
    if let (true, Some(reserve)) = (gpu && GPU_FACTORY.get().is_some(), RESERVE.get()) {
        match blob::Blob::open_sparse(path, *reserve) {
            Ok(Some(b)) => {
                let left = b.absent();
                eprintln!("[zebra] read {path}: {} MiB in {:.2} s, {} MiB left on the drive for the GPU", (b.len() - left) >> 20, t.elapsed().as_secs_f64(), left >> 20);
                return b;
            }
            Ok(None) => {}
            // `open` meets the same trouble if it lasts, and says so.
            Err(e) => eprintln!("[zebra] {path}: {e}; reading all of it"),
        }
    }
    let bytes = blob::Blob::open(path).unwrap_or_else(|e| {
        eprintln!("zebra: {path}: {e}");
        std::process::exit(1)
    });
    let how = if bytes.mapped() { "mapped" } else { "read" };
    eprintln!("[zebra] {how} {path}: {} MiB in {:.1} s", bytes.len() >> 20, t.elapsed().as_secs_f64());
    bytes
}

fn info(path: &str) {
    let bytes = load(path, false);
    let g = Gguf::parse(&bytes).unwrap_or_else(|e| fail(e));
    println!("GGUF v{} · {} tensors · {} metadata keys", g.version, g.tensors.len(), g.kv.len());
    for (k, v) in &g.kv {
        match v.as_array() {
            Some(a) => println!("  {k} = [{} items]", a.len),
            None => println!("  {k} = {v:?}"),
        }
    }
    let mut by_type = std::collections::BTreeMap::<String, (usize, usize)>::new();
    for t in &g.tensors {
        let e = by_type.entry(format!("{:?}", t.ty)).or_default();
        e.0 += 1;
        e.1 += t.len;
    }
    for (ty, (n, b)) in by_type {
        println!("  {ty:>5}: {n} tensors, {:.1} MiB", b as f64 / 1048576.0);
    }
    match Model::load(&g) {
        Ok(m) => println!("model: {:?}\nweights viewed: {:.1} MiB", m.cfg, m.weight_bytes() as f64 / 1048576.0),
        Err(e) => println!("model: cannot run yet: {e}"),
    };
}

/// Packs the weights for fast prompt reading unless `--no-pack`.
fn pack(m: &mut Model<'_>, pool: &Threads, on: bool, file: &blob::Blob) {
    if !on {
        return;
    }
    let t = Instant::now();
    let bytes = m.pack(pool);
    if bytes > 0 {
        let freed = file.release(&m.packed_file_views());
        eprintln!("[zebra] packed {} MiB in {:.2}s; {} MiB of the file layout handed back", bytes >> 20, t.elapsed().as_secs_f32(), freed >> 20);
    }
}

/// A GPU back end that a host program plugs in (Satin on SexOS): it copies the
/// weights onto its device, then makes one device sequence per session.
pub trait GpuBackend: Send + Sync {
    /// What the logs call the device.
    fn device(&self) -> String;
    /// Bytes of weights it holds.
    fn weight_bytes(&self) -> usize;
    /// A sequence of up to `ctx` positions that runs the model's passes.
    fn seq(&self, ctx: usize) -> Result<Box<dyn zebra::model::Accel>, String>;
    /// The longest context its key/value cache holds; `run` and `serve` stay under it
    /// so a session lands on the GPU instead of falling back to the CPU.
    fn max_ctx(&self) -> usize {
        usize::MAX
    }
}

/// `ctx` cut to what the GPU's cache holds, saying so when it cuts.
#[allow(unused_variables)]
fn gpu_ctx(ctx: usize, gpu: &Gpu) -> usize {
    #[cfg(not(target_os = "macos"))]
    if let Some(g) = gpu {
        let max = g.max_ctx();
        if ctx > max {
            eprintln!("[zebra] context {ctx} cut to {max}, what the GPU's key/value cache holds (--cpu for more)");
            return max;
        }
    }
    ctx
}

/// Puts a model on a plugged-in GPU, or says why not.
pub type GpuFactory = fn(&Model<'_>, &ModelFile<'_>) -> Result<std::sync::Arc<dyn GpuBackend>, String>;

/// The file behind a model, for a back end that reads the weights from it: a matrix's
/// place in the file is its place in `bytes`. With `set_reserve`, matrices that are not in
/// memory read as zeroes until `Model::present`.
#[derive(Clone, Copy)]
pub struct ModelFile<'a> {
    pub path: &'a str,
    pub bytes: &'a [u8],
}

impl ModelFile<'_> {
    /// Where `data`, a slice of the file, lies in it.
    pub fn offset(&self, data: &[u8]) -> Option<usize> {
        let at = (data.as_ptr() as usize).checked_sub(self.bytes.as_ptr() as usize)?;
        (at.checked_add(data.len())? <= self.bytes.len()).then_some(at)
    }
}

static GPU_FACTORY: std::sync::OnceLock<GpuFactory> = std::sync::OnceLock::new();

/// Plugs in this host's GPU back end (call before [`main`]); `--cpu` and
/// ZEBRA_GPU=0 still turn it off. Only the first call counts.
pub fn set_gpu_factory(f: GpuFactory) {
    let _ = GPU_FACTORY.set(f);
}

static RESERVE: std::sync::OnceLock<blob::Reserve> = std::sync::OnceLock::new();

/// Says that the plugged-in GPU reads weights from the model file itself, so `run` and
/// `serve` leave the big matrices there (see [`blob::Reserve`] for the memory it needs).
/// Call before [`main`]. Anything that needs them on the CPU after all brings them in.
pub fn set_reserve(f: blob::Reserve) {
    let _ = RESERVE.set(f);
}

/// The model on this machine's GPU, when there is one that can run it.
#[cfg(target_os = "macos")]
type Gpu = Option<std::sync::Arc<zebra_metal::MetalModel>>;
#[cfg(not(target_os = "macos"))]
type Gpu = Option<std::sync::Arc<dyn GpuBackend>>;

/// Puts the weights on the GPU (Metal on a Mac) unless told not to; the file's copy
/// of them is then handed back, so they are in memory once. `None`: stay on the CPU.
#[allow(unused_variables)]
fn gpu(m: &Model<'_>, on: bool, path: &str, file: &blob::Blob) -> Gpu {
    #[cfg(target_os = "macos")]
    if on {
        let t = Instant::now();
        match zebra_metal::MetalModel::new(m) {
            Ok(g) => {
                // A throwaway pass now, so the first prompt does not pay the GPU's
                // first use of the weights.
                if let Err(e) = g.warm() {
                    eprintln!("[zebra] GPU warm-up: {e}");
                }
                let freed = file.release(&m.file_views(true));
                eprintln!("[zebra] GPU: {} · {} MiB of weights uploaded and warmed in {:.2}s; {} MiB of the file handed back", g.device(), g.weight_bytes() >> 20, t.elapsed().as_secs_f32(), freed >> 20);
                return Some(g);
            }
            Err(e) => eprintln!("[zebra] GPU not used: {e}"),
        }
    }
    #[cfg(not(target_os = "macos"))]
    if let (true, Some(f)) = (on, GPU_FACTORY.get()) {
        let t = Instant::now();
        match f(m, &ModelFile { path, bytes: file }) {
            Ok(g) => {
                let freed = file.release(&m.file_views(true));
                eprintln!("[zebra] GPU: {} · {} MiB of weights uploaded in {:.2}s; {} MiB of the file handed back", g.device(), g.weight_bytes() >> 20, t.elapsed().as_secs_f32(), freed >> 20);
                return Some(g);
            }
            Err(e) => eprintln!("[zebra] GPU not used: {e}"),
        }
    }
    None
}

/// A session on the GPU when there is one, else on the CPU.
#[allow(unused_variables)]
fn session<'m, 'a>(m: &'m Model<'a>, tok: &'m Tokenizer<'a>, ctx: usize, gpu: &Gpu) -> Session<'m, 'a> {
    #[cfg(target_os = "macos")]
    if let Some(g) = gpu {
        match g.seq(ctx) {
            Ok(seq) => return Session::with_state(m, tok, zebra::model::State::with_accel(m, ctx, Box::new(seq))),
            Err(e) => eprintln!("[zebra] GPU not used for this session: {e}"),
        }
    }
    #[cfg(not(target_os = "macos"))]
    if let Some(g) = gpu {
        match g.seq(ctx) {
            Ok(seq) => return Session::with_state(m, tok, zebra::model::State::with_accel(m, ctx, seq)),
            Err(e) => eprintln!("[zebra] GPU not used for this session: {e}"),
        }
    }
    Session::new(m, tok, ctx)
}

/// The disk store of prompt starts for this model and device, if one is wanted:
/// `--cache DIR`, or with `by_default` the user's cache folder.
fn prompt_cache(o: &Opts, model: &[u8], on_gpu: bool, by_default: bool) -> Option<std::sync::Arc<std::sync::Mutex<cache::DiskStore>>> {
    if o.no_cache || o.cache_gib <= 0.0 {
        return None;
    }
    let root = match &o.cache {
        Some(d) => std::path::PathBuf::from(d),
        None if by_default => cache::default_dir()?,
        None => return None,
    };
    let dir = root.join(cache::model_key(model, if on_gpu { "gpu" } else { "cpu" }));
    match cache::DiskStore::open(&dir, (o.cache_gib * (1u64 << 30) as f64) as u64) {
        Ok(s) => {
            eprintln!("[zebra] prompt cache: {} · {} prompt start(s), {} MiB of at most {} MiB", dir.display(), s.len(), s.bytes() >> 20, (o.cache_gib * 1024.0) as u64);
            Some(std::sync::Arc::new(std::sync::Mutex::new(s)))
        }
        Err(e) => {
            eprintln!("[zebra] prompt cache not used ({}): {e}", dir.display());
            None
        }
    }
}

fn fail(e: zebra::Error) -> ! {
    eprintln!("zebra: {e}");
    std::process::exit(1)
}

fn run(path: &str, o: Opts) {
    zebra::cpu::force_scalar(o.scalar);
    let t0 = Instant::now();
    let on = o.gpu && !o.scalar;
    let bytes = load(path, on);
    let g = Gguf::parse(&bytes).unwrap_or_else(|e| fail(e));
    let mut m = Model::load(&g).unwrap_or_else(|e| fail(e));
    m.absent = Some(Box::new(|| bytes.fill()));
    let tok = Tokenizer::from_gguf(&g).unwrap_or_else(|e| fail(e));
    let pool = Threads::new(o.threads);
    let gpu = gpu(&m, on, path, &bytes);
    #[cfg(target_os = "macos")]
    if let (Some(g), true) = (&gpu, o.draft_exact) {
        g.set_exact_drafting(true);
    }
    if gpu.is_none() {
        pack(&mut m, &pool, o.pack, &bytes);
    }
    let ctx = gpu_ctx(o.ctx.min(m.cfg.ctx_train.max(16)), &gpu);
    eprintln!("[zebra] {} · {} layers · dim {} · {} threads · cpu {:?} · loaded in {:.2}s", m.cfg.arch, m.cfg.layers, m.cfg.dim, pool.threads(), zebra::cpu::features(), t0.elapsed().as_secs_f32());
    let ids = tok.encode(&o.prompt, true);
    let mut session = session(&m, &tok, ctx, &gpu);
    session.set_timing(o.timing);
    let mounts = load_crafts(&m, &o.crafts).into_iter().map(|adapter| zebra::lora::Mount { adapter, scale: 1.0 }).collect();
    if let Err(e) = session.mount(mounts) {
        eprintln!("zebra: {e}");
        std::process::exit(1);
    }
    if let Some(store) = prompt_cache(&o, &bytes, gpu.is_some(), false) {
        session.store = Some(Box::new(cache::Shared::new(store)));
        session.store_min = 32;
    }
    let mut p = Params { max_tokens: o.n, temperature: o.temp, seed: o.seed, draft: o.draft.unwrap_or(if o.draft_tree { 16 } else if gpu.is_some() || !cfg!(target_os = "macos") { 8 } else { 0 }), draft_tree: o.draft_tree, ..Params::default() };
    if let Some(file) = &o.schema {
        let text = std::fs::read_to_string(file).unwrap_or_else(|e| {
            eprintln!("zebra: {file}: {e}");
            std::process::exit(1)
        });
        let schema = zebra::json::Json::parse(&text).map_err(String::from).and_then(|j| zebra::grammar::Schema::compile(&j)).unwrap_or_else(|e| {
            eprintln!("zebra: {file}: {e}");
            std::process::exit(1)
        });
        let t = Instant::now();
        let vocab = std::sync::Arc::new(zebra::grammar::Vocab::new(&tok));
        eprintln!("[zebra] schema {file}: vocabulary indexed in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        p.constraint = Some(zebra::grammar::Constraint { schema: std::sync::Arc::new(schema), vocab, start: zebra::grammar::Start::Now, then: zebra::grammar::Then::Stop });
    }
    let mut out = std::io::stdout().lock();
    // Echo the prompt as the model sees it as text (control tokens are not printed).
    let _ = out.write_all(tok.decode(&ids).as_bytes());
    let t1 = Instant::now();
    let mut first: Option<Instant> = None;
    let o2 = session.complete(&pool, &o.prompt, &p, |piece| {
        first.get_or_insert_with(Instant::now);
        let _ = out.write_all(piece.as_bytes());
        let _ = out.flush();
        true
    });
    let end = Instant::now();
    let first = first.unwrap_or(end);
    // The first piece arrives right after the prompt is read and one token chosen.
    let prompt_s = (first - t1).as_secs_f32();
    let gen_s = (end - first).as_secs_f32();
    let made = o2.completion_tokens.saturating_sub(1);
    let _ = writeln!(out);
    let st = session.spec_stats();
    eprintln!(
        "[zebra] prompt {} tokens in {:.2}s ({:.1} tok/s) · generated {} in {:.2}s ({:.1} tok/s) · guesses {}/{} accepted in {} checks, {} near-ties redone",
        ids.len(),
        prompt_s,
        ids.len() as f32 / prompt_s.max(1e-6),
        made,
        gen_s,
        made as f32 / gen_s.max(1e-6),
        st.accepted,
        st.drafted,
        st.checks,
        st.rechecks
    );
    if p.constraint.is_some() {
        eprintln!("[zebra] schema: {} of {} tokens needed the full mask", st.masks, o2.completion_tokens);
    }
    if o2.cached_tokens > 0 {
        eprintln!("[zebra] {} of the prompt's {} tokens came from the prompt cache", o2.cached_tokens, o2.prompt_tokens);
    }
    if o.timing {
        let bt = session.step_timing();
        let ms = |ns: u64| ns as f64 / 1e6;
        let gen_ms = gen_s as f64 * 1e3;
        let per_tok = if made > 0 { gen_ms / made as f64 } else { 0.0 };
        eprintln!(
            "[zebra] timing: prompt {:.2} ms ({} tok) · decode {:.2} ms ({} tok, {:.2} ms/tok)",
            prompt_s as f64 * 1e3,
            ids.len(),
            gen_ms,
            made,
            per_tok
        );
        if bt.tokens > 0 {
            let denom = bt.tokens as f64;
            eprintln!(
                "[zebra] timing device ({} tokens in {} batches): submit {:.2} ms ({:.3} ms/tok) · kernel {:.2} ms ({:.3} ms/tok) · wait {:.2} ms ({:.3} ms/tok) · sample {:.2} ms ({:.3} ms/tok) · total {:.2} ms ({:.3} ms/tok)",
                bt.tokens,
                bt.batches,
                ms(bt.submit_ns),
                ms(bt.submit_ns) / denom,
                ms(bt.kernel_ns),
                ms(bt.kernel_ns) / denom,
                ms(bt.wait_ns),
                ms(bt.wait_ns) / denom,
                ms(bt.sample_ns),
                ms(bt.sample_ns) / denom,
                ms(bt.total_ns()),
                ms(bt.total_ns()) / denom
            );
        } else {
            eprintln!("[zebra] timing device: backend reported no per-step breakdown");
        }
    }
}

/// Prompt speed of a mixture-of-experts model with its routed experts grouped by
/// expert (each expert's weights read once per pass for all the tokens that picked
/// it) against the old token-by-token path, at each prompt length. With
/// `--min-speedup X` it fails unless grouped is at least X times as fast at every
/// length (the CI gate on the tiny MoE fixture).
fn moe_bench(path: &str, args: &[String]) {
    let (mut tokens, mut threads, mut reps, mut use_gpu, mut min) = (vec![512usize, 4096], default_threads(), 3usize, true, 0f64);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut v = || it.next().cloned().unwrap_or_else(|| usage());
        match a.as_str() {
            "--tokens" => tokens = v().split(',').map(|n| n.trim().parse().unwrap_or_else(|_| usage())).collect(),
            "-t" => threads = v().parse().unwrap_or_else(|_| usage()),
            "--reps" => reps = v().parse::<usize>().unwrap_or_else(|_| usage()).max(1),
            "--min-speedup" => min = v().parse().unwrap_or_else(|_| usage()),
            "--cpu" => use_gpu = false,
            _ => usage(),
        }
    }
    let bytes = load(path, false);
    let g = Gguf::parse(&bytes).unwrap_or_else(|e| fail(e));
    let mut m = Model::load(&g).unwrap_or_else(|e| fail(e));
    if m.cfg.experts == 0 {
        eprintln!("zebra: {path} has no mixture-of-experts layers");
        std::process::exit(1)
    }
    let pool = Threads::new(threads);
    let gpu = gpu(&m, use_gpu && std::env::var("ZEBRA_GPU").as_deref() != Ok("0"), path, &bytes);
    if gpu.is_none() {
        pack(&mut m, &pool, true, &bytes);
    }
    let vocab = m.cfg.vocab as u32;
    let device = if gpu.is_some() { "gpu" } else { "cpu" };
    println!("moe-bench {} · {} experts, {} a token · {device} · {} threads", m.cfg.arch, m.cfg.experts, m.cfg.experts_used, pool.threads());
    println!("{:>7} {:>16} {:>16} {:>8} {:>12}", "tokens", "per-token tok/s", "grouped tok/s", "speedup", "max |dlogit|");
    let mut worst = f64::INFINITY;
    for &n in &tokens {
        let mut r = 0x2545_f491u32;
        let prompt: Vec<u32> = (0..n)
            .map(|_| {
                r ^= r << 13;
                r ^= r >> 17;
                r ^= r << 5;
                r % vocab
            })
            .collect();
        let mut rate = [0f64; 2];
        let mut logits: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for (i, per_token) in [true, false].into_iter().enumerate() {
            zebra::cpu::set_moe_per_token(per_token);
            let mut best = f64::INFINITY;
            // One untimed pass first: page-in, GPU pipelines, allocator.
            for rep in 0..=reps {
                let mut st = moe_bench_state(&m, n + 1, &gpu);
                let t = Instant::now();
                let l = m.prefill(&pool, &mut st, &prompt).to_vec();
                let dt = t.elapsed().as_secs_f64();
                if rep > 0 {
                    best = best.min(dt);
                }
                logits[i] = l;
            }
            rate[i] = n as f64 / best;
        }
        zebra::cpu::set_moe_per_token(false);
        let dl = logits[0].iter().zip(&logits[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let speedup = rate[1] / rate[0];
        worst = worst.min(speedup);
        println!("{n:>7} {:>16.1} {:>16.1} {:>7.2}x {dl:>12.2e}", rate[0], rate[1], speedup);
    }
    if min > 0.0 && worst < min {
        eprintln!("zebra: grouped experts are only {worst:.2}x as fast as token by token (want at least {min}x)");
        std::process::exit(1)
    }
}

#[allow(unused_variables)]
fn moe_bench_state(m: &Model<'_>, ctx: usize, gpu: &Gpu) -> zebra::model::State {
    #[cfg(target_os = "macos")]
    if let Some(g) = gpu {
        return zebra::model::State::with_accel(m, ctx, Box::new(g.seq(ctx).unwrap_or_else(|e| {
            eprintln!("zebra: GPU sequence: {e}");
            std::process::exit(1)
        })));
    }
    #[cfg(not(target_os = "macos"))]
    if let Some(g) = gpu {
        return zebra::model::State::with_accel(m, ctx, g.seq(ctx).unwrap_or_else(|e| {
            eprintln!("zebra: GPU sequence: {e}");
            std::process::exit(1)
        }));
    }
    zebra::model::State::new(m, ctx)
}

fn bench(o: Opts) {
    let cols = 4096usize;
    let rows = std::env::var("ZEBRA_BENCH_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096usize);
    let pool = Threads::new(o.threads);
    let x: Vec<f32> = (0..cols).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
    println!("matvec {rows}x{cols}, {} threads, cpu {:?}", pool.threads(), zebra::cpu::features());
    for ty in [GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::TQ2_0, GgmlType::F16, GgmlType::F32] {
        // Deterministic bytes; scale fields set small and finite.
        let rb = ty.row_bytes(cols);
        let mut data = vec![0u8; rb * rows];
        let mut r = 0x1234_5678u32;
        for b in data.iter_mut() {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            *b = r as u8;
        }
        let half = 0x1400u16.to_le_bytes(); // ~0.001
        for blk in data.chunks_exact_mut(ty.block_bytes()) {
            match ty {
                GgmlType::Q4_0 | GgmlType::Q8_0 => blk[..2].copy_from_slice(&half),
                GgmlType::Q4_K | GgmlType::Q5_K => {
                    blk[..2].copy_from_slice(&half);
                    blk[2..4].copy_from_slice(&half);
                }
                GgmlType::Q6_K => blk[208..210].copy_from_slice(&half),
                GgmlType::TQ2_0 => blk[64..66].copy_from_slice(&half),
                GgmlType::F16 => blk.copy_from_slice(&half),
                GgmlType::F32 => blk.copy_from_slice(&0.001f32.to_le_bytes()),
                _ => {}
            }
        }
        let w = Mat { ty, cols, rows, data: &data, pack: None };
        let mut a = Act::new(cols);
        let mut out = vec![0f32; rows];
        let vnni = zebra::cpu::features().avx512_vnni;
        for (name, scalar, no512) in [("avx512", false, false), ("avx2", false, true), ("scalar", true, false)] {
            if name == "avx512" && !vnni {
                continue;
            }
            zebra::cpu::force_scalar(scalar);
            zebra::cpu::no_avx512(no512);
            a.set(&x);
            ops::matvec(&pool, &w, &mut a, &mut out);
            let reps = if scalar { 3 } else { 20 };
            let t = Instant::now();
            for _ in 0..reps {
                a.set(&x);
                ops::matvec(&pool, &w, &mut a, &mut out);
            }
            let dt = t.elapsed().as_secs_f64() / reps as f64;
            println!(
                "  {:>5} {:>6}: {:7.3} ms  {:6.1} GB/s of weights",
                format!("{ty:?}"),
                if name == "avx2" && !vnni { "fast" } else { name },
                dt * 1e3,
                data.len() as f64 / dt / 1e9
            );
        }
        zebra::cpu::force_scalar(false);
        zebra::cpu::no_avx512(false);
        if let Some(pk) = zebra::pack::pack(ty, &data, rows, cols) {
            let m = Mat { pack: Some(std::sync::Arc::new(pk)), ..w.clone() };
            a.set(&x);
            ops::matvec(&pool, &m, &mut a, &mut out);
            let reps = 20;
            let t = Instant::now();
            for _ in 0..reps {
                a.set(&x);
                ops::matvec(&pool, &m, &mut a, &mut out);
            }
            let dt = t.elapsed().as_secs_f64() / reps as f64;
            println!("  {:>5} packed: {:7.3} ms  {:6.1} GB/s of weights", format!("{ty:?}"), dt * 1e3, data.len() as f64 / dt / 1e9);
        }
        // Batched (prompt reading): 64 tokens, file layout and packed.
        if matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K) {
            let n = 64;
            let mut acts: Vec<Act> = (0..n).map(|_| Act::new(cols)).collect();
            let mut outs = vec![0f32; n * rows];
            let packed = Mat { pack: zebra::pack::pack(ty, &data, rows, cols).map(std::sync::Arc::new), ..w.clone() };
            for (name, m) in [("file", &w), ("packed", &packed)] {
                if name == "packed" && m.pack.is_none() {
                    continue;
                }
                let mut run = || {
                    for a in acts.iter_mut() {
                        a.set(&x);
                    }
                    ops::matmat(&pool, m, &mut acts, &mut outs, rows);
                };
                run();
                let reps = 5;
                let t = Instant::now();
                for _ in 0..reps {
                    run();
                }
                let dt = t.elapsed().as_secs_f64() / reps as f64;
                println!("  {:>5} {name:>6} x{n}: {:7.3} ms  {:6.1} GMAC/s", format!("{ty:?}"), dt * 1e3, (rows * cols * n) as f64 / dt / 1e9);
            }
        }
    }
}

/// Where a craft folder keeps mlx-lm's adapter: in `adapters/` (a Soma craft) or
/// at the top (a plain mlx-lm adapter folder).
fn adapter_file(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    [dir.join("adapters").join("adapters.safetensors"), dir.join("adapters.safetensors")].into_iter().find(|p| p.is_file())
}

/// Every folder under `dir` that holds an adapter, named by the folder (without a
/// `.craft` ending), in name order.
fn craft_dirs(dir: &std::path::Path) -> Vec<(String, std::path::PathBuf)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        eprintln!("zebra: {}: cannot read the folder", dir.display());
        std::process::exit(1);
    };
    let mut out: Vec<(String, std::path::PathBuf)> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| adapter_file(p).is_some())
        .filter_map(|p| Some((p.file_name()?.to_str()?.trim_end_matches(".craft").to_string(), p)))
        .collect();
    out.sort();
    out
}

/// Reads one craft folder's adapter for `m`.
pub(crate) fn read_craft(m: &Model<'_>, id: &str, dir: &std::path::Path) -> Result<zebra::lora::Adapter, String> {
    let file = adapter_file(dir).ok_or("no adapters.safetensors")?;
    let weights = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let config = std::fs::read_to_string(file.with_file_name("adapter_config.json")).ok();
    let a = zebra::lora::Adapter::from_mlx(id, &weights, config.as_deref(), m)?;
    eprintln!("[zebra] craft {id}: {} matrices, scale {}, {} KiB", a.deltas(), a.scale, a.bytes() >> 10);
    Ok(a)
}

/// Reads the adapters for `m`; any that does not fit the model stops the program.
fn load_crafts(m: &Model<'_>, crafts: &[(String, std::path::PathBuf)]) -> Vec<std::sync::Arc<zebra::lora::Adapter>> {
    let mut out: Vec<std::sync::Arc<zebra::lora::Adapter>> = Vec::new();
    for (id, dir) in crafts {
        let die = |why: String| -> ! {
            eprintln!("zebra: craft {id} ({}): {why}", dir.display());
            std::process::exit(1);
        };
        if out.iter().any(|a| &a.id == id) {
            die("the id is given twice".into());
        }
        out.push(std::sync::Arc::new(read_craft(m, id, dir).unwrap_or_else(|e| die(e))));
    }
    out
}

fn serve_cmd(path: &str, o: Opts) {
    // The server lives for the whole process, so the model is leaked to 'static.
    let file: &'static blob::Blob = Box::leak(Box::new(load(path, o.gpu)));
    let bytes: &'static [u8] = file;
    let g: &'static Gguf<'static> = Box::leak(Box::new(Gguf::parse(bytes).unwrap_or_else(|e| fail(e))));
    let mut model = Model::load(g).unwrap_or_else(|e| fail(e));
    model.absent = Some(Box::new(|| file.fill()));
    let pool = Threads::new(o.threads);
    let gpu = gpu(&model, o.gpu, path, file);
    #[cfg(target_os = "macos")]
    if let (Some(g), true) = (&gpu, o.draft_exact) {
        g.set_exact_drafting(true);
    }
    if gpu.is_none() {
        pack(&mut model, &pool, o.pack, file);
    }
    let m: &'static Model<'static> = Box::leak(Box::new(model));
    let tok: &'static Tokenizer<'static> = Box::leak(Box::new(Tokenizer::from_gguf(g).unwrap_or_else(|e| fail(e))));
    let template = g.get("tokenizer.chat_template").and_then(|v| v.as_str());
    let family = zebra::chat::Family::detect(template, &m.cfg.arch);
    let model_id = model_id(path, g.get("general.name").and_then(|v| v.as_str()));
    let ctx = gpu_ctx(o.ctx.min(m.cfg.ctx_train.max(16)), &gpu);
    // Several requests at once share each token's pass over the weights on the GPU;
    // on the CPU they would only take turns, so there it stays one.
    let parallel = if gpu.is_some() { o.parallel } else { 1 };
    let crafts = load_crafts(m, &o.crafts);
    let mount_default: Vec<zebra::lora::Mount> = o
        .mount
        .iter()
        .map(|(id, scale)| match crafts.iter().find(|a| &a.id == id) {
            Some(a) => zebra::lora::Mount { adapter: a.clone(), scale: *scale },
            None => {
                eprintln!("[zebra] --mount {id}: no --craft with that id");
                std::process::exit(2)
            }
        })
        .collect();
    if !mount_default.is_empty() {
        eprintln!("[zebra] mounted for every request that names no crafts: {}", o.mount.iter().map(|(i, s)| format!("{i} x{s}")).collect::<Vec<_>>().join(", "));
    }
    #[cfg(target_os = "macos")]
    if let Some(g) = &gpu {
        g.set_parallel(parallel);
        if let Ok(s) = g.seq(ctx) {
            let (now, kv) = s.bytes();
            eprintln!("[zebra] {parallel} request slot(s); each holds {} MiB on the GPU now, its key/value cache growing to {} MiB at {ctx} tokens", now >> 20, kv >> 20);
        }
    }
    let store = prompt_cache(&o, bytes, gpu.is_some(), true);
    let organs: Vec<organs::Organ> = o
        .organs
        .iter()
        .map(|(id, file)| {
            let x = organs::load(id, file).unwrap_or_else(|e| {
                eprintln!("zebra: organ: {e}");
                std::process::exit(1)
            });
            eprintln!("[zebra] organ {id}: {file} ({} field types, {} reprs)", x.organ.n_types(), x.organ.repr_names.len());
            x
        })
        .collect();
    let server: &'static serve::Server = Box::leak(Box::new(serve::Server {
        sessions: (0..parallel)
            .map(|_| {
                let mut s = session(m, tok, ctx, &gpu);
                s.keep_min = o.keep;
                if let Some(store) = &store {
                    s.store = Some(Box::new(cache::Shared::new(store.clone())));
                }
                std::sync::Mutex::new(s)
            })
            .collect(),
        pool,
        family,
        model_id,
        ctx,
        timeout: std::time::Duration::from_secs(o.timeout),
        served: std::sync::atomic::AtomicUsize::new(0),
        think: !o.no_think,
        model: m,
        tok,
        embed: std::sync::Mutex::new(None),
        vocab: std::sync::OnceLock::new(),
        crafts: std::sync::RwLock::new(crafts),
        craft_roots: o.craft_roots.iter().filter_map(|d| d.canonicalize().ok()).collect(),
        mount_default,
        organs,
    }));
    serve::serve(server, &o.host, o.port);
}

/// The model's name for clients: the file's name, unless it is only a hash (Ollama
/// keeps models as `sha256-<hex>` blobs); then the GGUF's own `general.name`.
fn model_id(path: &str, general_name: Option<&str>) -> String {
    let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("zebra");
    let hex = stem.strip_prefix("sha256-").unwrap_or(stem);
    let hashed = hex.len() >= 32 && hex.chars().all(|c| c.is_ascii_hexdigit());
    match general_name.map(str::trim).filter(|n| !n.is_empty()) {
        Some(n) if hashed => n.to_string(),
        _ if hashed => "zebra".into(),
        _ => stem.to_string(),
    }
}

/// The whole command line tool: reads `std::env::args()` and runs one command.
pub fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("info") if args.len() == 2 => info(&args[1]),
        Some("run") if args.len() >= 2 => run(&args[1], opts(&args[2..])),
        Some("bench") => bench(opts(&args[1..])),
        Some("moe-bench") if args.len() >= 2 => moe_bench(&args[1], &args[2..]),
        Some("pull") if args.len() == 3 => match pull::pull(&args[1], &args[2]) {
            Ok(n) => println!("[zebra.pulled] {} bytes={n}", args[2]),
            Err(e) => { eprintln!("zebra: pull: {e}"); std::process::exit(1) }
        },
        Some("organ") if args.len() == 2 || args.len() == 3 => organs::cli(&args[1], args.get(2).map(String::as_str)),
        Some("serve") if args.len() >= 2 => serve_cmd(&args[1], opts(&args[2..])),
        Some("import") if args.len() == 3 => {
            if let Err(e) = import::import(&args[1], &args[2]) {
                eprintln!("zebra: import: {e}");
                std::process::exit(1)
            }
        }
        _ => usage(),
    }
}
