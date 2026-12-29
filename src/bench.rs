//! Headless benchmark harness (`--bench`).
//!
//! This module is diagnostics only: the app, `--profile`, and every public
//! render wrapper stay on the default path. It renders the fixture matrix
//! with explicit cold/warm setup and global/worker/sequential pools, records
//! deterministic frame hashes and optional pixel diffs, and writes a JSON
//! report under `bench/`.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::orbit::ReferenceOrbitN;
use crate::shade::{self, DiagCounters, RenderMeta, RenderTimings};
use crate::view::{View, BASE_SCALE};

const W: u32 = 1280;
const H: u32 = 720;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Cold,
    Warm,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Mode::Cold => "cold",
            Mode::Warm => "warm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolMode {
    Global,
    Worker,
    Sequential,
}

impl PoolMode {
    fn as_str(self) -> &'static str {
        match self {
            PoolMode::Global => "global",
            PoolMode::Worker => "worker",
            PoolMode::Sequential => "sequential",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IsaMode {
    Auto,
    Scalar,
    Avx2,
}

impl IsaMode {
    fn as_str(self) -> &'static str {
        match self {
            IsaMode::Auto => "auto",
            IsaMode::Scalar => "scalar",
            IsaMode::Avx2 => "avx2",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaseKind {
    Frame,
    Blit,
    Cycle,
    Upscale,
    Screenshot,
    PaletteSwap,
}

impl CaseKind {
    fn as_str(self) -> &'static str {
        match self {
            CaseKind::Frame => "frame",
            CaseKind::Blit => "blit",
            CaseKind::Cycle => "cycle",
            CaseKind::Upscale => "upscale",
            CaseKind::Screenshot => "screenshot",
            CaseKind::PaletteSwap => "palette-swap",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SizeSpec {
    name: &'static str,
    width: u32,
    height: u32,
    divisor: u32,
    screenshot: bool,
}

impl SizeSpec {
    const FULL: SizeSpec = SizeSpec {
        name: "1280x720",
        width: 1280,
        height: 720,
        divisor: 1,
        screenshot: false,
    };
    const D2: SizeSpec = SizeSpec {
        name: "640x360",
        width: 640,
        height: 360,
        divisor: 2,
        screenshot: false,
    };
    const D4: SizeSpec = SizeSpec {
        name: "320x180",
        width: 320,
        height: 180,
        divisor: 4,
        screenshot: false,
    };
    const ODD: SizeSpec = SizeSpec {
        name: "1279x721",
        width: 1279,
        height: 721,
        divisor: 1,
        screenshot: false,
    };
    const SHOT: SizeSpec = SizeSpec {
        name: "3200x2000",
        width: 3200,
        height: 2000,
        divisor: 0,
        screenshot: true,
    };
}

#[derive(Clone, Debug)]
enum PixelSelection {
    None,
    All,
    Tokens(Vec<String>),
}

impl PixelSelection {
    fn matches(&self, key: &str) -> bool {
        match self {
            PixelSelection::None => false,
            PixelSelection::All => true,
            PixelSelection::Tokens(tokens) => tokens.iter().any(|t| key == t || key.contains(t)),
        }
    }
}

#[derive(Clone, Debug)]
struct BenchConfig {
    mode: Mode,
    pool: PoolMode,
    threads: usize,
    threads_explicit: bool,
    isa: IsaMode,
    fixture_tokens: Vec<String>,
    sizes: Vec<SizeSpec>,
    warmup: usize,
    reps: usize,
    out: Option<PathBuf>,
    baseline: Option<PathBuf>,
    save_baseline: Option<PathBuf>,
    baseline_pixels: PixelSelection,
    cases: Vec<CaseKind>,
    list: bool,
    help: bool,
}

impl Default for BenchConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 32);
        Self {
            mode: Mode::Cold,
            pool: PoolMode::Global,
            threads,
            threads_explicit: false,
            isa: IsaMode::Auto,
            fixture_tokens: vec!["all".to_string()],
            sizes: vec![SizeSpec::FULL, SizeSpec::D2, SizeSpec::D4, SizeSpec::ODD],
            warmup: 2,
            reps: 21,
            out: None,
            baseline: None,
            save_baseline: None,
            baseline_pixels: PixelSelection::None,
            cases: vec![CaseKind::Frame],
            list: false,
            help: false,
        }
    }
}

#[derive(Clone)]
struct Fixture {
    name: &'static str,
    group: &'static str,
    view: View,
}

fn all_fixtures() -> Vec<Fixture> {
    let mut after20 = View::default();
    for _ in 0..20 {
        after20.zoom_at(1.0 / crate::ZOOM_STEP, 353.0, 360.0, W, H);
    }
    vec![
        Fixture { name: "initial", group: "standard", view: View::default() },
        Fixture { name: "after-20", group: "standard", view: after20 },
        Fixture {
            name: "cardioid-boundary",
            group: "standard",
            view: View::new(0.3221, 0.0493, BASE_SCALE),
        },
        Fixture {
            name: "spiral-1e-12",
            group: "standard",
            view: View::new(-1.749_438_805_518_34, 6e-16, 1e-12),
        },
        Fixture {
            name: "spiral-1e-18",
            group: "standard",
            view: View::new(-1.749_438_805_518_34, 6e-16, 1e-18),
        },
        Fixture {
            name: "spiral-1e-24",
            group: "standard",
            view: View::new(-1.749_438_805_518_34, 6e-16, 1e-24),
        },
        Fixture {
            name: "period2-bulb-1e-15",
            group: "standard",
            view: View::new(-1.0, 0.0, 1e-15),
        },
        Fixture {
            name: "deep-interior-1e-15",
            group: "standard",
            view: View::new(-0.95, 0.0, 1e-15),
        },
        Fixture {
            name: "misiurewicz",
            group: "standard",
            view: View::new(
                -0.708_490_620_241_772_8,
                0.308_536_586_932_414_65,
                1.613_335_761_796_826e-14,
            ),
        },
        Fixture {
            name: "report-view",
            group: "standard",
            view: View::new(
                -0.417_352_316_525_560_6,
                0.584_649_171_689_903_8,
                4.097_489_301_903_033_7e-16,
            ),
        },
        Fixture {
            name: "escaping-reference",
            group: "standard",
            view: View::new(-0.9, 0.3, BASE_SCALE),
        },
        Fixture {
            name: "smoke-1e-80",
            group: "smoke",
            view: View::new(-1.749_438_805_518_34, 6e-16, 1e-80),
        },
        Fixture {
            name: "smoke-1e-300",
            group: "smoke",
            view: View::new(-1.749_438_805_518_34, 6e-16, 1e-300),
        },
    ]
}

fn expand_fixtures(tokens: &[String]) -> Result<Vec<Fixture>, String> {
    let all = all_fixtures();
    let mut out: Vec<Fixture> = Vec::new();
    for token in tokens {
        let token = token.trim();
        if token == "all" {
            for f in &all {
                if f.group == "standard" && !out.iter().any(|x| x.name == f.name) {
                    out.push(f.clone());
                }
            }
        } else if token == "smoke" {
            for f in &all {
                if f.group == "smoke" && !out.iter().any(|x| x.name == f.name) {
                    out.push(f.clone());
                }
            }
        } else if let Some(f) = all.iter().find(|f| f.name == token) {
            if !out.iter().any(|x| x.name == f.name) {
                out.push(f.clone());
            }
        } else {
            return Err(format!("unknown fixture '{token}' (use --list)"));
        }
    }
    if out.is_empty() {
        return Err("no fixtures selected".to_string());
    }
    Ok(out)
}

fn parse_size_token(token: &str) -> Result<SizeSpec, String> {
    match token.trim() {
        "full" => Ok(SizeSpec::FULL),
        "d2" => Ok(SizeSpec::D2),
        "d4" => Ok(SizeSpec::D4),
        "odd" => Ok(SizeSpec::ODD),
        "screenshot" => Ok(SizeSpec::SHOT),
        other => {
            let (w, h) = other
                .split_once('x')
                .or_else(|| other.split_once('X'))
                .ok_or_else(|| format!("invalid size '{other}' (expected full,d2,d4,odd,screenshot or WxH)"))?;
            let width: u32 = w.parse().map_err(|_| format!("invalid width in size '{other}'"))?;
            let height: u32 = h.parse().map_err(|_| format!("invalid height in size '{other}'"))?;
            if width == 0 || height == 0 {
                return Err(format!("size '{other}' must be non-zero"));
            }
            if other == "1280x720" {
                return Ok(SizeSpec::FULL);
            }
            if other == "640x360" {
                return Ok(SizeSpec::D2);
            }
            if other == "320x180" {
                return Ok(SizeSpec::D4);
            }
            if other == "1279x721" {
                return Ok(SizeSpec::ODD);
            }
            if other == "3200x2000" {
                return Ok(SizeSpec::SHOT);
            }
            Ok(SizeSpec { name: "custom", width, height, divisor: 1, screenshot: false })
        }
    }
}

fn parse_size_list(value: &str) -> Result<Vec<SizeSpec>, String> {
    let mut out = Vec::new();
    for token in value.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        if token == "all" {
            for s in [SizeSpec::FULL, SizeSpec::D2, SizeSpec::D4, SizeSpec::ODD] {
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        } else {
            let s = parse_size_token(token)?;
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }
    if out.is_empty() {
        return Err("empty --size list".to_string());
    }
    Ok(out)
}

fn parse_case_list(value: &str) -> Result<Vec<CaseKind>, String> {
    let mut out = Vec::new();
    for token in value.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        if token == "all" {
            for c in [
                CaseKind::Frame,
                CaseKind::Blit,
                CaseKind::Cycle,
                CaseKind::Upscale,
                CaseKind::Screenshot,
                CaseKind::PaletteSwap,
            ] {
                if !out.contains(&c) {
                    out.push(c);
                }
            }
        } else {
            let c = match token {
                "frame" => CaseKind::Frame,
                "blit" => CaseKind::Blit,
                "cycle" => CaseKind::Cycle,
                "upscale" => CaseKind::Upscale,
                "screenshot" => CaseKind::Screenshot,
                "palette-swap" => CaseKind::PaletteSwap,
                other => return Err(format!("unknown case '{other}'")),
            };
            if !out.contains(&c) {
                out.push(c);
            }
        }
    }
    if out.is_empty() {
        return Err("empty --cases list".to_string());
    }
    // palette-swap changes process-global palette state; always last.
    out.sort_by_key(|c| match c {
        CaseKind::Frame => 0,
        CaseKind::Cycle => 1,
        CaseKind::Blit => 2,
        CaseKind::Upscale => 3,
        CaseKind::Screenshot => 4,
        CaseKind::PaletteSwap => 5,
    });
    Ok(out)
}

fn take_value(args: &[String], i: &mut usize, arg: &str, flag: &str) -> Result<String, String> {
    if let Some(v) = arg.strip_prefix(&format!("{flag}=")) {
        *i += 1;
        return Ok(v.to_string());
    }
    if arg == flag {
        *i += 1;
        if *i >= args.len() {
            return Err(format!("{flag} needs a value"));
        }
        let v = args[*i].clone();
        *i += 1;
        return Ok(v);
    }
    unreachable!()
}

fn parse_args(args: &[String]) -> Result<BenchConfig, String> {
    let mut cfg = BenchConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--list" {
            cfg.list = true;
            i += 1;
        } else if arg == "--help" || arg == "-h" {
            cfg.help = true;
            i += 1;
        } else if arg == "--mode" || arg.starts_with("--mode=") {
            let v = take_value(args, &mut i, arg, "--mode")?;
            cfg.mode = match v.as_str() {
                "cold" => Mode::Cold,
                "warm" => Mode::Warm,
                other => return Err(format!("unknown --mode '{other}' (cold|warm)")),
            };
        } else if arg == "--pool" || arg.starts_with("--pool=") {
            let v = take_value(args, &mut i, arg, "--pool")?;
            cfg.pool = match v.as_str() {
                "global" => PoolMode::Global,
                "worker" => PoolMode::Worker,
                "sequential" => PoolMode::Sequential,
                other => return Err(format!("unknown --pool '{other}' (global|worker|sequential)")),
            };
        } else if arg == "--threads" || arg.starts_with("--threads=") {
            let v = take_value(args, &mut i, arg, "--threads")?;
            cfg.threads = v.parse::<usize>().map_err(|_| format!("invalid --threads '{v}'"))?;
            if cfg.threads == 0 {
                return Err("--threads must be >= 1".to_string());
            }
            cfg.threads_explicit = true;
        } else if arg == "--isa" || arg.starts_with("--isa=") {
            let v = take_value(args, &mut i, arg, "--isa")?;
            cfg.isa = match v.as_str() {
                "auto" => IsaMode::Auto,
                "scalar" => IsaMode::Scalar,
                "avx2" => IsaMode::Avx2,
                other => return Err(format!("unknown --isa '{other}' (auto|scalar|avx2)")),
            };
        } else if arg == "--fixture" || arg.starts_with("--fixture=") {
            let v = take_value(args, &mut i, arg, "--fixture")?;
            cfg.fixture_tokens = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            if cfg.fixture_tokens.is_empty() {
                return Err("empty --fixture list".to_string());
            }
        } else if arg == "--size" || arg.starts_with("--size=") {
            let v = take_value(args, &mut i, arg, "--size")?;
            cfg.sizes = parse_size_list(&v)?;
        } else if arg == "--warmup" || arg.starts_with("--warmup=") {
            let v = take_value(args, &mut i, arg, "--warmup")?;
            cfg.warmup = v.parse::<usize>().map_err(|_| format!("invalid --warmup '{v}'"))?;
        } else if arg == "--reps" || arg.starts_with("--reps=") {
            let v = take_value(args, &mut i, arg, "--reps")?;
            cfg.reps = v.parse::<usize>().map_err(|_| format!("invalid --reps '{v}'"))?;
            if cfg.reps == 0 {
                return Err("--reps must be >= 1".to_string());
            }
        } else if arg == "--out" || arg.starts_with("--out=") {
            let v = take_value(args, &mut i, arg, "--out")?;
            cfg.out = Some(PathBuf::from(v));
        } else if arg == "--baseline" || arg.starts_with("--baseline=") {
            let v = take_value(args, &mut i, arg, "--baseline")?;
            cfg.baseline = Some(PathBuf::from(v));
        } else if arg == "--save-baseline" || arg.starts_with("--save-baseline=") {
            let v = take_value(args, &mut i, arg, "--save-baseline")?;
            cfg.save_baseline = Some(PathBuf::from(v));
        } else if arg == "--baseline-pixels" || arg.starts_with("--baseline-pixels=") {
            let v = take_value(args, &mut i, arg, "--baseline-pixels")?;
            cfg.baseline_pixels = match v.as_str() {
                "none" => PixelSelection::None,
                "all" => PixelSelection::All,
                _ => PixelSelection::Tokens(
                    v.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect(),
                ),
            };
        } else if arg == "--cases" || arg.starts_with("--cases=") {
            let v = take_value(args, &mut i, arg, "--cases")?;
            cfg.cases = parse_case_list(&v)?;
        } else {
            return Err(format!("unknown --bench argument '{arg}' (try --list or --help)"));
        }
    }
    if cfg.pool == PoolMode::Sequential {
        if cfg.threads_explicit && cfg.threads != 1 {
            return Err("--pool sequential uses exactly 1 thread".to_string());
        }
        cfg.threads = 1;
    }
    Ok(cfg)
}

fn usage() -> &'static str {
    "zooman --bench [options]
  --mode cold|warm             cold= fresh orbit/cache per frame; warm= reused orbit/cache
  --pool global|worker|sequential
  --threads N                  worker pool size (sequential is always 1)
  --isa auto|scalar|avx2       auto uses build default; avx2 requires x86_64 AVX2+FMA
  --fixture all|smoke|name,...  fixture selection (see --list)
  --size all|full|d2|d4|odd|screenshot|WxH[,...]
  --warmup N                   untimed warmup renders (default 2)
  --reps N                     timed renders (default 21)
  --out PATH                   JSON output (default bench/results/bench-<UTC>.json)
  --baseline DIR               compare matching baseline PNGs under DIR
  --save-baseline DIR          write manifest.json (+ selected PNGs) under DIR
  --baseline-pixels none|all|token,...  which baseline PNGs to save (default none)
  --cases frame,blit,cycle,upscale,screenshot,palette-swap (default frame)
  --list                       list fixtures, sizes, cases and exit"
}

fn print_list() {
    println!("{}", usage());
    println!("\nfixtures:");
    for f in all_fixtures() {
        println!(
            "  {:<24} group={:<8} center=({}, {}) scale={:e} depth={:.2} max_iter={}",
            f.name,
            f.group,
            f.view.center_re.to_f64(),
            f.view.center_im.to_f64(),
            f.view.scale,
            f.view.depth(),
            f.view.max_iter()
        );
    }
    println!("\nsizes: full=1280x720 d2=640x360 d4=320x180 odd=1279x721 screenshot=3200x2000");
    println!("cases: frame, blit, cycle, upscale, screenshot, palette-swap");
}

#[derive(Clone, Copy, Debug, Default)]
struct Stat {
    n: usize,
    min: f64,
    p50: f64,
    p95: f64,
    max: f64,
    mean: f64,
}

fn nearest_rank(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = (p * sorted.len() as f64).ceil() as usize;
    sorted[rank.max(1).min(sorted.len()) - 1]
}

fn stats(values: &[f64]) -> Stat {
    if values.is_empty() {
        return Stat::default();
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    Stat {
        n: sorted.len(),
        min: sorted[0],
        p50: nearest_rank(&sorted, 0.50),
        p95: nearest_rank(&sorted, 0.95),
        max: *sorted.last().unwrap(),
        mean: sorted.iter().sum::<f64>() / sorted.len() as f64,
    }
}

#[derive(Default)]
struct PhaseSamples {
    total: Vec<f64>,
    palette: Vec<f64>,
    orbit_build: Vec<f64>,
    prepass: Vec<f64>,
    sa_probe: Vec<f64>,
    seed_setup: Vec<f64>,
    group_consts: Vec<f64>,
    pan_shift: Vec<f64>,
    rows: Vec<f64>,
}

impl PhaseSamples {
    fn push(&mut self, wall_ms: f64, t: &RenderTimings) {
        self.total.push(wall_ms);
        self.palette.push(t.palette_ms);
        self.orbit_build.push(t.orbit_ms);
        self.prepass.push(t.prepass_ms);
        self.sa_probe.push(t.sa_probe_ms);
        self.seed_setup.push(t.seed_setup_ms);
        self.group_consts.push(t.group_consts_ms);
        self.pan_shift.push(t.pan_shift_ms);
        self.rows.push(t.rows_ms);
    }

    fn finish(&self) -> TimingStats {
        TimingStats {
            total: stats(&self.total),
            palette: stats(&self.palette),
            orbit_build: stats(&self.orbit_build),
            prepass: stats(&self.prepass),
            sa_probe: stats(&self.sa_probe),
            seed_setup: stats(&self.seed_setup),
            group_consts: stats(&self.group_consts),
            pan_shift: stats(&self.pan_shift),
            rows: stats(&self.rows),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct TimingStats {
    total: Stat,
    palette: Stat,
    orbit_build: Stat,
    prepass: Stat,
    sa_probe: Stat,
    seed_setup: Stat,
    group_consts: Stat,
    pan_shift: Stat,
    rows: Stat,
}

#[derive(Clone, Copy, Debug, Default)]
struct CacheInfo {
    orbit_rebuilds: usize,
    orbit_hits: usize,
    prepass_runs: usize,
    prepass_hits: usize,
    seed_rebuilds: usize,
    seed_hits: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct Counters {
    escaped: u64,
    interior: u64,
    fallback: u64,
    marginal: u64,
    unseeded_retry: u64,
    unseeded_resolved: u64,
    rederived: u64,
    lane_iters: u64,
    group_trips: u64,
    survivors: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct MetaInfo {
    norm_lo_bits: u64,
    norm_inv_bits: u64,
    seed_skip: u32,
    palette_gen: u64,
}

impl From<RenderMeta> for MetaInfo {
    fn from(m: RenderMeta) -> Self {
        Self {
            norm_lo_bits: m.norm_lo_bits,
            norm_inv_bits: m.norm_inv_bits,
            seed_skip: m.seed_skip,
            palette_gen: m.palette_gen,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ViewInfo {
    center_re: f64,
    center_im: f64,
    scale: f64,
    depth: f64,
    max_iter: u32,
}

impl ViewInfo {
    fn from_view(v: &View) -> Self {
        Self {
            center_re: v.center_re.to_f64(),
            center_im: v.center_im.to_f64(),
            scale: v.scale,
            depth: v.depth(),
            max_iter: v.max_iter(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct DiffStats {
    baseline_hash: u64,
    hash_equal: bool,
    differing: usize,
    max_channel_diff: u32,
    near_fraction: f64,
    far_pixels: usize,
}

#[derive(Clone, Copy, Debug)]
struct BlitInfo {
    dx: i64,
    dy: i64,
    applied: bool,
    exact_equal: bool,
    fresh_hash: u64,
    differing: usize,
    max_channel_diff: u32,
    near_fraction: f64,
}

#[derive(Clone, Copy, Debug)]
struct UpscaleInfo {
    source_width: u32,
    source_height: u32,
    dest_width: u32,
    dest_height: u32,
    upscale: Stat,
    hash_stable: bool,
}

#[derive(Clone)]
struct CaseResult {
    id: String,
    kind: String,
    fixture: String,
    size: String,
    view: ViewInfo,
    width: u32,
    height: u32,
    step: f64,
    divisor: u32,
    mode: String,
    pool: String,
    threads: usize,
    isa: String,
    warmup: usize,
    reps: usize,
    cycle_phase: Option<f64>,
    meta: MetaInfo,
    frame_hash: u64,
    hash_stable: bool,
    counters: Counters,
    cache: CacheInfo,
    timings: TimingStats,
    diff: Option<DiffStats>,
    baseline_key: Option<String>,
    blit: Option<BlitInfo>,
    upscale: Option<UpscaleInfo>,
    palette_gen: Option<u64>,
    nondeterministic: bool,
}

struct MeasuredFrame {
    buf: Vec<u32>,
    meta: RenderMeta,
    hash: u64,
    hash_stable: bool,
    counters: Counters,
    cache: CacheInfo,
    timings: TimingStats,
    last_timings: RenderTimings,
}

fn max_channel_diff(a: u32, b: u32) -> u32 {
    ((a >> 16) & 0xFF)
        .abs_diff((b >> 16) & 0xFF)
        .max(((a >> 8) & 0xFF).abs_diff((b >> 8) & 0xFF))
        .max((a & 0xFF).abs_diff(b & 0xFF))
}

fn diff_pixels(actual: &[u32], baseline: &[u32]) -> (usize, u32, f64, usize) {
    let n = actual.len().min(baseline.len());
    let mut differing = 0usize;
    let mut max_diff = 0u32;
    let mut near = 0usize;
    for i in 0..n {
        let d = max_channel_diff(actual[i], baseline[i]);
        if d != 0 {
            differing += 1;
            max_diff = max_diff.max(d);
        }
        if d <= 2 {
            near += 1;
        }
    }
    let near_fraction = if n == 0 { 1.0 } else { near as f64 / n as f64 };
    (differing + actual.len().abs_diff(baseline.len()), max_diff, near_fraction, n - near)
}

fn frame_hash(pixels: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &p in pixels {
        for b in p.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn hex_u64(v: u64) -> String {
    format!("0x{v:016x}")
}

fn baseline_key(
    fixture: &str,
    size: &str,
    width: u32,
    height: u32,
    step: f64,
    isa: &str,
    cycle_phase: Option<f64>,
) -> String {
    let phase = cycle_phase.unwrap_or(0.0);
    format!(
        "{fixture}/{size}/{width}x{height}/step-{:016x}/{isa}/phase-{:016x}",
        step.to_bits(),
        phase.to_bits()
    )
}

fn baseline_file_name(key: &str) -> String {
    let safe: String = key
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' })
        .collect();
    format!("{safe}.png")
}

fn write_png_file(path: &Path, pixels: &[u32], width: u32, height: u32) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let file = fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    let mut rgb = Vec::with_capacity(pixels.len() * 3);
    for &p in pixels {
        rgb.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
    }
    writer.write_image_data(&rgb).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(())
}

fn read_png_file(path: &Path) -> Result<(Vec<u32>, u32, u32), String> {
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| format!("{}: {e}", path.display()))?;
    let buffer_size = reader
        .output_buffer_size()
        .ok_or_else(|| format!("{}: PNG buffer size overflow", path.display()))?;
    let mut buf = vec![0u8; buffer_size];
    let info = reader.next_frame(&mut buf).map_err(|e| format!("{}: {e}", path.display()))?;
    let (w, h) = (info.width, info.height);
    let bytes = &buf[..info.buffer_size()];
    let mut pixels = Vec::with_capacity((w * h) as usize);
    match info.color_type {
        png::ColorType::Rgb => {
            for chunk in bytes.chunks_exact(3) {
                pixels.push(((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | chunk[2] as u32);
            }
        }
        png::ColorType::Rgba => {
            for chunk in bytes.chunks_exact(4) {
                pixels.push(((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | chunk[2] as u32);
            }
        }
        png::ColorType::Grayscale => {
            for &v in bytes {
                pixels.push(((v as u32) << 16) | ((v as u32) << 8) | v as u32);
            }
        }
        other => return Err(format!("{}: unsupported PNG color type {other:?}", path.display())),
    }
    if pixels.len() != (w * h) as usize {
        return Err(format!("{}: decoded {} pixels, expected {}", path.display(), pixels.len(), w * h));
    }
    Ok((pixels, w, h))
}

fn cmd_output(cmd: &str, args: &[&str]) -> Option<String> {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn read_text(path: &str) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

struct EnvInfo {
    generated_utc: String,
    command: Vec<String>,
    git_rev: String,
    git_dirty: bool,
    rustc: String,
    cargo: String,
    target: String,
    os: String,
    kernel: String,
    arch: String,
    cpu_model: String,
    logical_cpus: usize,
    physical_cpus: Option<usize>,
    cpu_flags: Vec<String>,
    governor: String,
    rayon_threads: usize,
}

fn utc_iso(unix_secs: u64) -> String {
    let (days, secs_of_day) = (unix_secs / 86400, unix_secs % 86400);
    let (year, month, day) = civil_from_days(days as i64);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs_of_day / 3600,
        (secs_of_day % 3600) / 60,
        secs_of_day % 60
    )
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let day_of_era = z - era * 146097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36524 - day_of_era / 146096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (if month <= 2 { year + 1 } else { year }, month as u32, day as u32)
}

fn capture_env() -> EnvInfo {
    let unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let generated_utc = utc_iso(unix_secs);
    let command = std::env::args().collect::<Vec<_>>();
    let git_rev = cmd_output("git", &["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".to_string());
    let git_dirty = cmd_output("git", &["status", "--porcelain"])
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    let rustc = cmd_output("rustc", &["-V"]).unwrap_or_else(|| "unknown".to_string());
    let rustc_vv = cmd_output("rustc", &["-vV"]).unwrap_or_default();
    let cargo = cmd_output("cargo", &["-V"]).unwrap_or_else(|| "unknown".to_string());
    let target = rustc_vv
        .lines()
        .find_map(|l| l.strip_prefix("host: ").map(str::to_string))
        .unwrap_or_else(|| format!("{}-unknown-{}", std::env::consts::ARCH, std::env::consts::OS));
    let os = read_text("/etc/os-release")
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("PRETTY_NAME="))
                .map(|l| l.trim_start_matches("PRETTY_NAME=").trim_matches('"').to_string())
        })
        .unwrap_or_else(|| std::env::consts::OS.to_string());
    let kernel = read_text("/proc/sys/kernel/osrelease").unwrap_or_else(|| "unknown".to_string());
    let arch = std::env::consts::ARCH.to_string();
    let (cpu_model, cpu_flags, physical_cpus) = {
        let text = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let model = text
            .lines()
            .find(|l| l.starts_with("model name"))
            .and_then(|l| l.split_once(':'))
            .map(|(_, v)| v.trim().to_string())
            .unwrap_or_else(|| "unknown".to_string());
        let mut flags = Vec::new();
        for line in text.lines() {
            if line.starts_with("flags") {
                if let Some((_, v)) = line.split_once(':') {
                    flags = v.split_whitespace().map(str::to_string).collect();
                }
                break;
            }
        }
        let mut ids = BTreeSet::new();
        let mut phys = String::new();
        let mut core = String::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                if !phys.is_empty() || !core.is_empty() {
                    ids.insert((phys.clone(), core.clone()));
                    phys.clear();
                    core.clear();
                }
                continue;
            }
            if let Some((k, v)) = line.split_once(':') {
                match k.trim() {
                    "physical id" => phys = v.trim().to_string(),
                    "core id" => core = v.trim().to_string(),
                    _ => {}
                }
            }
        }
        if !phys.is_empty() || !core.is_empty() {
            ids.insert((phys, core));
        }
        (model, flags, if ids.is_empty() { None } else { Some(ids.len()) })
    };
    let governor = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        .unwrap_or_else(|| "unknown".to_string());
    let logical_cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let rayon_threads = rayon::current_num_threads();
    EnvInfo {
        generated_utc,
        command,
        git_rev,
        git_dirty,
        rustc,
        cargo,
        target,
        os,
        kernel,
        arch,
        cpu_model,
        logical_cpus,
        physical_cpus,
        cpu_flags,
        governor,
        rayon_threads,
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn jstr(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}

fn jnum(v: f64) -> String {
    if v.is_finite() {
        format!("{v:?}")
    } else {
        "null".to_string()
    }
}

fn jms(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".to_string()
    }
}

fn jbool(v: bool) -> &'static str {
    if v { "true" } else { "false" }
}

fn write_stat(out: &mut String, name: &str, s: Stat) {
    let _ = write!(
        out,
        "\"{name}\": {{\"n\": {}, \"min_ms\": {}, \"p50_ms\": {}, \"p95_ms\": {}, \"max_ms\": {}, \"mean_ms\": {}}}",
        s.n, jms(s.min), jms(s.p50), jms(s.p95), jms(s.max), jms(s.mean)
    );
}

fn write_meta(out: &mut String, m: MetaInfo) {
    let _ = write!(
        out,
        "\"meta\": {{\"norm_lo_bits\": {}, \"norm_inv_bits\": {}, \"seed_skip\": {}, \"palette_gen\": {}}}",
        jstr(&hex_u64(m.norm_lo_bits)),
        jstr(&hex_u64(m.norm_inv_bits)),
        m.seed_skip,
        m.palette_gen
    );
}

enum PoolHandle {
    Global,
    Dedicated(rayon::ThreadPool),
}

struct PoolRuntime {
    handle: PoolHandle,
    builds: usize,
    build_ms: f64,
    requested_threads: usize,
    actual_threads: usize,
}

impl PoolRuntime {
    fn as_ref(&self) -> Option<&rayon::ThreadPool> {
        match &self.handle {
            PoolHandle::Global => None,
            PoolHandle::Dedicated(p) => Some(p),
        }
    }

    fn label(&self, cfg: &BenchConfig) -> &'static str {
        cfg.pool.as_str()
    }
}

fn build_pool_runtime(cfg: &BenchConfig) -> PoolRuntime {
    match cfg.pool {
        PoolMode::Global => PoolRuntime {
            handle: PoolHandle::Global,
            builds: 0,
            build_ms: 0.0,
            requested_threads: cfg.threads,
            actual_threads: rayon::current_num_threads(),
        },
        PoolMode::Worker | PoolMode::Sequential => {
            let threads = if cfg.pool == PoolMode::Sequential { 1 } else { cfg.threads };
            let t0 = Instant::now();
            let pool = crate::build_pool(threads);
            let build_ms = t0.elapsed().as_secs_f64() * 1e3;
            PoolRuntime {
                handle: PoolHandle::Dedicated(pool),
                builds: 1,
                build_ms,
                requested_threads: cfg.threads,
                actual_threads: threads,
            }
        }
    }
}

struct SimdGuard {
    prev: bool,
}

impl Drop for SimdGuard {
    fn drop(&mut self) {
        shade::set_simd_groups(self.prev);
    }
}

struct CycleGuard {
    prev: f64,
}

impl CycleGuard {
    fn set(phase: f64) -> Self {
        let prev = crate::palette::cycle_phase();
        crate::palette::set_cycle_phase(phase);
        Self { prev }
    }
}

impl Drop for CycleGuard {
    fn drop(&mut self) {
        crate::palette::set_cycle_phase(self.prev);
    }
}

fn validate_isa(isa: IsaMode) -> Result<(), String> {
    if isa != IsaMode::Avx2 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            Ok(())
        } else {
            Err("--isa avx2 requires AVX2+FMA on x86_64".to_string())
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Err("--isa avx2 is only available on x86_64".to_string())
    }
}

fn effective_isa(isa: IsaMode) -> &'static str {
    match isa {
        IsaMode::Scalar => "scalar",
        IsaMode::Avx2 => "avx2",
        IsaMode::Auto => {
            if shade::simd_groups_enabled() && crate::simd::groups_available() {
                if cfg!(target_arch = "x86_64") {
                    "avx2"
                } else if cfg!(target_arch = "aarch64") {
                    "neon"
                } else {
                    "scalar"
                }
            } else {
                "scalar"
            }
        }
    }
}

fn step_for_size(view: &View, size: &SizeSpec) -> f64 {
    if size.screenshot {
        crate::screenshot_step(view.scale, W, H, size.width, size.height)
    } else {
        view.scale * size.divisor.max(1) as f64
    }
}

fn render_frame_once(
    mode: Mode,
    pool: Option<&rayon::ThreadPool>,
    warm_orbit: &mut ReferenceOrbitN,
    view: &View,
    step: f64,
    width: u32,
    height: u32,
    out: &mut [u32],
    diag: &DiagCounters,
) -> (RenderMeta, RenderTimings) {
    if mode == Mode::Warm {
        shade::render_extents_diag(pool, warm_orbit, view, step, width, height, out, diag)
    } else {
        let mut orbit = ReferenceOrbitN::new();
        shade::render_extents_diag(pool, &mut orbit, view, step, width, height, out, diag)
    }
}

fn measure_frame<F>(cfg: &BenchConfig, width: u32, height: u32, mut one: F) -> MeasuredFrame
where
    F: FnMut(&mut [u32], &DiagCounters) -> (RenderMeta, RenderTimings),
{
    let mut buf = vec![0u32; (width * height) as usize];
    let mut samples = PhaseSamples::default();
    let mut cache = CacheInfo::default();
    let mut last_meta = RenderMeta::default();
    let mut last_hash = 0u64;
    let mut last_timings = RenderTimings::default();
    let mut first_hash: Option<u64> = None;
    let mut hash_stable = true;
    let mut counters = Counters::default();

    for rep in 0..(cfg.warmup + cfg.reps) {
        let _ = shade::perturbation_stats();
        let diag = DiagCounters::new();
        let t0 = Instant::now();
        let (meta, timings) = one(&mut buf, &diag);
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (escaped, interior, fallback) = shade::perturbation_stats();
        let dc = diag.snapshot();
        let hash = frame_hash(&buf);
        if rep >= cfg.warmup {
            match first_hash {
                None => first_hash = Some(hash),
                Some(h) if h != hash => hash_stable = false,
                _ => {}
            }
            samples.push(wall_ms, &timings);
            if timings.orbit_rebuilt {
                cache.orbit_rebuilds += 1;
            } else {
                cache.orbit_hits += 1;
            }
            if timings.prepass_computed {
                cache.prepass_runs += 1;
            }
            if timings.prepass_reused {
                cache.prepass_hits += 1;
            }
            if timings.seed_rebuilt {
                cache.seed_rebuilds += 1;
            }
            if timings.seed_reused {
                cache.seed_hits += 1;
            }
            last_meta = meta;
            last_hash = hash;
            last_timings = timings;
            counters = Counters {
                escaped: escaped as u64,
                interior: interior as u64,
                fallback: fallback as u64,
                marginal: dc.marginal,
                unseeded_retry: dc.unseeded_retry,
                unseeded_resolved: dc.unseeded_resolved,
                rederived: dc.rederived,
                lane_iters: dc.lane_iters,
                group_trips: dc.group_trips,
                survivors: dc.survivors,
            };
        }
    }
    MeasuredFrame {
        buf,
        meta: last_meta,
        hash: last_hash,
        hash_stable,
        counters,
        cache,
        timings: samples.finish(),
        last_timings,
    }
}

fn baseline_diff(
    dir: Option<&Path>,
    key: &str,
    actual: &[u32],
    width: u32,
    height: u32,
) -> Result<Option<DiffStats>, String> {
    let Some(dir) = dir else { return Ok(None) };
    let path = dir.join(baseline_file_name(key));
    if !path.is_file() {
        return Ok(None);
    }
    let (base, bw, bh) = read_png_file(&path)?;
    if bw != width || bh != height {
        return Err(format!(
            "baseline {} is {}x{}, expected {}x{}",
            path.display(),
            bw,
            bh,
            width,
            height
        ));
    }
    let baseline_hash = frame_hash(&base);
    let (differing, max_channel_diff, near_fraction, far_pixels) = diff_pixels(actual, &base);
    Ok(Some(DiffStats {
        baseline_hash,
        hash_equal: baseline_hash == frame_hash(actual),
        differing,
        max_channel_diff,
        near_fraction,
        far_pixels,
    }))
}

struct BaselineEntry {
    key: String,
    fixture: String,
    size: String,
    width: u32,
    height: u32,
    step: f64,
    divisor: u32,
    isa: String,
    cycle_phase: Option<f64>,
    meta: MetaInfo,
    frame_hash: u64,
    pixels: Option<String>,
}

struct BaselineSink {
    dir: PathBuf,
    selection: PixelSelection,
    entries: BTreeMap<String, BaselineEntry>,
}

impl BaselineSink {
    fn new(dir: PathBuf, selection: PixelSelection) -> Result<Self, String> {
        fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(Self { dir, selection, entries: BTreeMap::new() })
    }

    #[allow(clippy::too_many_arguments)]
    fn save(
        &mut self,
        key: &str,
        fixture: &str,
        size: &str,
        width: u32,
        height: u32,
        step: f64,
        divisor: u32,
        isa: &str,
        cycle_phase: Option<f64>,
        meta: MetaInfo,
        hash: u64,
        pixels: &[u32],
    ) -> Result<(), String> {
        let mut pixels_file = None;
        if self.selection.matches(key) {
            let name = baseline_file_name(key);
            write_png_file(&self.dir.join(&name), pixels, width, height)?;
            pixels_file = Some(name);
        }
        if let Some(prev) = self.entries.get(key) {
            if prev.frame_hash != hash {
                return Err(format!(
                    "baseline key {key} produced two hashes: {} vs {}",
                    hex_u64(prev.frame_hash),
                    hex_u64(hash)
                ));
            }
            return Ok(());
        }
        self.entries.insert(
            key.to_string(),
            BaselineEntry {
                key: key.to_string(),
                fixture: fixture.to_string(),
                size: size.to_string(),
                width,
                height,
                step,
                divisor,
                isa: isa.to_string(),
                cycle_phase,
                meta,
                frame_hash: hash,
                pixels: pixels_file,
            },
        );
        Ok(())
    }
}

fn size_label(size: &SizeSpec) -> String {
    if size.name == "custom" {
        format!("{}x{}", size.width, size.height)
    } else {
        size.name.to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn run_frame_case(
    cfg: &BenchConfig,
    fixture: &Fixture,
    size: &SizeSpec,
    step: f64,
    kind: &str,
    isa: &str,
    pool: &PoolRuntime,
    warm_orbit: &mut ReferenceOrbitN,
    cycle_phase: Option<f64>,
    mut baseline_sink: Option<&mut BaselineSink>,
) -> Result<CaseResult, String> {
    let width = size.width;
    let height = size.height;
    let label = size_label(size);
    let key = baseline_key(
        fixture.name,
        &label,
        width,
        height,
        step,
        isa,
        cycle_phase,
    );
    let _cycle_guard = cycle_phase.map(CycleGuard::set);
    let measured = measure_frame(cfg, width, height, |out, diag| {
        render_frame_once(
            cfg.mode,
            pool.as_ref(),
            warm_orbit,
            &fixture.view,
            step,
            width,
            height,
            out,
            diag,
        )
    });
    let diff = baseline_diff(cfg.baseline.as_deref(), &key, &measured.buf, width, height)?;
    let meta = MetaInfo::from(measured.meta);
    if let Some(sink) = baseline_sink.as_mut() {
        sink.save(
            &key,
            fixture.name,
            &label,
            width,
            height,
            step,
            size.divisor,
            isa,
            cycle_phase,
            meta,
            measured.hash,
            &measured.buf,
        )?;
    }
    let id = match cycle_phase {
        Some(p) => format!("{kind}/{}/{}/phase-{p}", fixture.name, label),
        None => format!("{kind}/{}/{}", fixture.name, label),
    };
    Ok(CaseResult {
        id,
        kind: kind.to_string(),
        fixture: fixture.name.to_string(),
        size: label,
        view: ViewInfo::from_view(&fixture.view),
        width,
        height,
        step,
        divisor: size.divisor,
        mode: cfg.mode.as_str().to_string(),
        pool: pool.label(cfg).to_string(),
        threads: pool.actual_threads,
        isa: isa.to_string(),
        warmup: cfg.warmup,
        reps: cfg.reps,
        cycle_phase,
        meta,
        frame_hash: measured.hash,
        hash_stable: measured.hash_stable,
        counters: measured.counters,
        cache: measured.cache,
        timings: measured.timings,
        diff,
        baseline_key: Some(key),
        blit: None,
        upscale: None,
        palette_gen: None,
        nondeterministic: false,
    })
}

fn run_blit_cases(
    cfg: &BenchConfig,
    fixture: &Fixture,
    size: &SizeSpec,
    step: f64,
    isa: &str,
    pool: &PoolRuntime,
    warm_orbit: &mut ReferenceOrbitN,
) -> Result<Vec<CaseResult>, String> {
    let width = size.width;
    let height = size.height;
    let label = size_label(size);
    let mut base_buf = vec![0u32; (width * height) as usize];
    let base_diag = DiagCounters::new();
    let (base_meta, _) = render_frame_once(
        cfg.mode,
        pool.as_ref(),
        warm_orbit,
        &fixture.view,
        step,
        width,
        height,
        &mut base_buf,
        &base_diag,
    );
    let offsets = [(1i64, 0i64), (0, 1), (1, 1)];
    let mut out = Vec::new();
    for (dx, dy) in offsets {
        let mut panned = fixture.view.clone();
        let factor = step / fixture.view.scale;
        panned.pan(dx as f64 * factor, -(dy as f64) * factor);
        let mut fresh_buf = vec![0u32; (width * height) as usize];
        let fresh_diag = DiagCounters::new();
        let mut fresh_orbit = ReferenceOrbitN::new();
        let (_, _) = shade::render_extents_diag(
            pool.as_ref(),
            &mut fresh_orbit,
            &panned,
            step,
            width,
            height,
            &mut fresh_buf,
            &fresh_diag,
        );
        let measured = measure_frame(cfg, width, height, |dst, diag| {
            if cfg.mode == Mode::Warm {
                shade::render_blit_diag(
                    pool.as_ref(),
                    warm_orbit,
                    &panned,
                    step,
                    width,
                    height,
                    &base_buf,
                    base_meta,
                    dx,
                    dy,
                    dst,
                    diag,
                )
            } else {
                let mut orbit = ReferenceOrbitN::new();
                shade::render_blit_diag(
                    pool.as_ref(),
                    &mut orbit,
                    &panned,
                    step,
                    width,
                    height,
                    &base_buf,
                    base_meta,
                    dx,
                    dy,
                    dst,
                    diag,
                )
            }
        });
        let (differing, max_diff, near_fraction, _) = diff_pixels(&measured.buf, &fresh_buf);
        let fresh_hash = frame_hash(&fresh_buf);
        let id = format!("blit/{}/{}/dx{dx}_dy{dy}", fixture.name, label);
        out.push(CaseResult {
            id,
            kind: "blit".to_string(),
            fixture: fixture.name.to_string(),
            size: label.clone(),
            view: ViewInfo::from_view(&panned),
            width,
            height,
            step,
            divisor: size.divisor,
            mode: cfg.mode.as_str().to_string(),
            pool: pool.label(cfg).to_string(),
            threads: pool.actual_threads,
            isa: isa.to_string(),
            warmup: cfg.warmup,
            reps: cfg.reps,
            cycle_phase: None,
            meta: MetaInfo::from(measured.meta),
            frame_hash: measured.hash,
            hash_stable: measured.hash_stable,
            counters: measured.counters,
            cache: measured.cache,
            timings: measured.timings,
            diff: None,
            baseline_key: None,
            blit: Some(BlitInfo {
                dx,
                dy,
                applied: measured.last_timings.blit_applied,
                exact_equal: differing == 0,
                fresh_hash,
                differing,
                max_channel_diff: max_diff,
                near_fraction,
            }),
            upscale: None,
            palette_gen: None,
            nondeterministic: false,
        });
    }
    Ok(out)
}

fn run_upscale_cases(
    cfg: &BenchConfig,
    fixture: &Fixture,
    isa: &str,
    pool: &PoolRuntime,
    warm_orbit: &mut ReferenceOrbitN,
) -> Result<Vec<CaseResult>, String> {
    let mut out = Vec::new();
    // d=2/d=4 integer upscales exercise the fast presentation path; the
    // odd destination exercises the general path (which allocates its
    // column map inside blit_nearest and is included in the timing).
    let cases = [
        (SizeSpec::D2, W, H),
        (SizeSpec::D4, W, H),
        (SizeSpec::D2, 1279, 721),
    ];
    for (src, dest_w, dest_h) in cases {
        let step = step_for_size(&fixture.view, &src);
        let mut src_buf = vec![0u32; (src.width * src.height) as usize];
        let diag = DiagCounters::new();
        let (meta, _) = render_frame_once(
            cfg.mode,
            pool.as_ref(),
            warm_orbit,
            &fixture.view,
            step,
            src.width,
            src.height,
            &mut src_buf,
            &diag,
        );
        let measured = measure_frame(cfg, dest_w, dest_h, |dst, _diag| {
            crate::blit_nearest(&src_buf, dst, src.width, src.height, dest_w, dest_h);
            (meta, RenderTimings::default())
        });
        let stats = measured.timings.total;
        let timings = TimingStats { total: stats, ..Default::default() };
        let id = format!("upscale/{}/{}->{}x{}", fixture.name, src.name, dest_w, dest_h);
        out.push(CaseResult {
            id,
            kind: "upscale".to_string(),
            fixture: fixture.name.to_string(),
            size: format!("{}->{}x{}", src.name, dest_w, dest_h),
            view: ViewInfo::from_view(&fixture.view),
            width: dest_w,
            height: dest_h,
            step: fixture.view.scale,
            divisor: 1,
            mode: cfg.mode.as_str().to_string(),
            pool: pool.label(cfg).to_string(),
            threads: pool.actual_threads,
            isa: isa.to_string(),
            warmup: cfg.warmup,
            reps: cfg.reps,
            cycle_phase: None,
            meta: MetaInfo::from(measured.meta),
            frame_hash: measured.hash,
            hash_stable: measured.hash_stable,
            counters: Counters::default(),
            cache: CacheInfo::default(),
            timings,
            diff: None,
            baseline_key: None,
            blit: None,
            upscale: Some(UpscaleInfo {
                source_width: src.width,
                source_height: src.height,
                dest_width: dest_w,
                dest_height: dest_h,
                upscale: stats,
                hash_stable: measured.hash_stable,
            }),
            palette_gen: None,
            nondeterministic: false,
        });
    }
    Ok(out)
}

fn run_palette_swap_case(
    cfg: &BenchConfig,
    fixture: &Fixture,
    size: &SizeSpec,
    isa: &str,
    pool: &PoolRuntime,
    warm_orbit: &mut ReferenceOrbitN,
) -> Result<CaseResult, String> {
    let step = step_for_size(&fixture.view, size);
    let width = size.width;
    let height = size.height;
    let gen = crate::palette::randomize();
    let measured = measure_frame(cfg, width, height, |out, diag| {
        render_frame_once(
            cfg.mode,
            pool.as_ref(),
            warm_orbit,
            &fixture.view,
            step,
            width,
            height,
            out,
            diag,
        )
    });
    let meta = MetaInfo::from(measured.meta);
    let id = format!("palette-swap/{}/{}", fixture.name, size_label(size));
    Ok(CaseResult {
        id,
        kind: "palette-swap".to_string(),
        fixture: fixture.name.to_string(),
        size: size_label(size),
        view: ViewInfo::from_view(&fixture.view),
        width,
        height,
        step,
        divisor: size.divisor,
        mode: cfg.mode.as_str().to_string(),
        pool: pool.label(cfg).to_string(),
        threads: pool.actual_threads,
        isa: isa.to_string(),
        warmup: cfg.warmup,
        reps: cfg.reps,
        cycle_phase: None,
        meta,
        frame_hash: measured.hash,
        hash_stable: measured.hash_stable,
        counters: measured.counters,
        cache: measured.cache,
        timings: measured.timings,
        diff: None,
        baseline_key: None,
        blit: None,
        upscale: None,
        palette_gen: Some(gen),
        nondeterministic: true,
    })
}

fn write_env_fields(out: &mut String, env: &EnvInfo) {
    let flags = env
        .cpu_flags
        .iter()
        .map(|f| jstr(f))
        .collect::<Vec<_>>()
        .join(", ");
    let command = env.command.iter().map(|a| jstr(a)).collect::<Vec<_>>().join(", ");
    let _ = write!(
        out,
        "\"generated_utc\": {}, \"command\": [{}], \"git\": {{\"rev\": {}, \"dirty\": {}}}, \"rustc\": {}, \"cargo\": {}, \"target\": {}, \"os\": {}, \"kernel\": {}, \"arch\": {}, \"cpu\": {{\"model\": {}, \"logical_cpus\": {}, \"physical_cpus\": {}, \"flags\": [{}]}}, \"governor\": {}, \"rayon_global_threads\": {}",
        jstr(&env.generated_utc),
        command,
        jstr(&env.git_rev),
        jbool(env.git_dirty),
        jstr(&env.rustc),
        jstr(&env.cargo),
        jstr(&env.target),
        jstr(&env.os),
        jstr(&env.kernel),
        jstr(&env.arch),
        jstr(&env.cpu_model),
        env.logical_cpus,
        env.physical_cpus.map_or("null".to_string(), |n| n.to_string()),
        flags,
        jstr(&env.governor),
        env.rayon_threads
    );
}

fn write_case_json(out: &mut String, c: &CaseResult) {
    out.push_str("    {");
    let _ = write!(
        out,
        "\"id\": {}, \"kind\": {}, \"fixture\": {}, \"size\": {}, \"view\": {{\"center_re\": {}, \"center_im\": {}, \"scale\": {}, \"depth\": {}, \"max_iter\": {}}}, \"width\": {}, \"height\": {}, \"step\": {}, \"divisor\": {}, \"mode\": {}, \"pool\": {}, \"threads\": {}, \"isa\": {}, \"warmup\": {}, \"reps\": {}",
        jstr(&c.id),
        jstr(&c.kind),
        jstr(&c.fixture),
        jstr(&c.size),
        jnum(c.view.center_re),
        jnum(c.view.center_im),
        jnum(c.view.scale),
        jnum(c.view.depth),
        c.view.max_iter,
        c.width,
        c.height,
        jnum(c.step),
        c.divisor,
        jstr(&c.mode),
        jstr(&c.pool),
        c.threads,
        jstr(&c.isa),
        c.warmup,
        c.reps
    );
    out.push_str(", ");
    write_meta(out, c.meta);
    let _ = write!(
        out,
        ", \"frame_hash\": {}, \"hash_stable\": {}, \"cycle_phase\": {}, \"nondeterministic\": {}, \"palette_gen\": {}, \"baseline_key\": {}",
        jstr(&hex_u64(c.frame_hash)),
        jbool(c.hash_stable),
        c.cycle_phase.map(jnum).unwrap_or_else(|| "null".to_string()),
        jbool(c.nondeterministic),
        c.palette_gen.map_or("null".to_string(), |g| g.to_string()),
        c.baseline_key.as_ref().map_or("null".to_string(), |k| jstr(k))
    );
    let _ = write!(
        out,
        ", \"counters\": {{\"escaped\": {}, \"interior\": {}, \"fallback\": {}, \"marginal\": {}, \"unseeded_retry\": {}, \"unseeded_resolved\": {}, \"rederived\": {}, \"lane_iters\": {}, \"group_trips\": {}, \"survivors\": {}}}",
        c.counters.escaped,
        c.counters.interior,
        c.counters.fallback,
        c.counters.marginal,
        c.counters.unseeded_retry,
        c.counters.unseeded_resolved,
        c.counters.rederived,
        c.counters.lane_iters,
        c.counters.group_trips,
        c.counters.survivors
    );
    let _ = write!(
        out,
        ", \"cache\": {{\"orbit_rebuilds\": {}, \"orbit_hits\": {}, \"prepass_runs\": {}, \"prepass_hits\": {}, \"seed_rebuilds\": {}, \"seed_hits\": {}}}",
        c.cache.orbit_rebuilds,
        c.cache.orbit_hits,
        c.cache.prepass_runs,
        c.cache.prepass_hits,
        c.cache.seed_rebuilds,
        c.cache.seed_hits
    );
    out.push_str(", \"timings\": {");
    write_stat(out, "total", c.timings.total);
    out.push_str(", ");
    write_stat(out, "palette", c.timings.palette);
    out.push_str(", ");
    write_stat(out, "orbit_build", c.timings.orbit_build);
    out.push_str(", ");
    write_stat(out, "prepass", c.timings.prepass);
    out.push_str(", ");
    write_stat(out, "sa_probe", c.timings.sa_probe);
    out.push_str(", ");
    write_stat(out, "seed_setup", c.timings.seed_setup);
    out.push_str(", ");
    write_stat(out, "group_consts", c.timings.group_consts);
    out.push_str(", ");
    write_stat(out, "pan_shift", c.timings.pan_shift);
    out.push_str(", ");
    write_stat(out, "rows", c.timings.rows);
    out.push('}');
    out.push_str(", \"diff\": ");
    match c.diff {
        Some(d) => {
            let _ = write!(
                out,
                "{{\"baseline_hash\": {}, \"hash_equal\": {}, \"differing\": {}, \"max_channel_diff\": {}, \"near_fraction\": {}, \"far_pixels\": {}}}",
                jstr(&hex_u64(d.baseline_hash)),
                jbool(d.hash_equal),
                d.differing,
                d.max_channel_diff,
                jnum(d.near_fraction),
                d.far_pixels
            );
        }
        None => out.push_str("null"),
    }
    out.push_str(", \"blit\": ");
    match c.blit {
        Some(b) => {
            let _ = write!(
                out,
                "{{\"dx\": {}, \"dy\": {}, \"applied\": {}, \"exact_equal\": {}, \"fresh_hash\": {}, \"differing\": {}, \"max_channel_diff\": {}, \"near_fraction\": {}}}",
                b.dx,
                b.dy,
                jbool(b.applied),
                jbool(b.exact_equal),
                jstr(&hex_u64(b.fresh_hash)),
                b.differing,
                b.max_channel_diff,
                jnum(b.near_fraction)
            );
        }
        None => out.push_str("null"),
    }
    out.push_str(", \"upscale\": ");
    match c.upscale {
        Some(u) => {
            out.push_str("{");
            let _ = write!(
                out,
                "\"source_width\": {}, \"source_height\": {}, \"dest_width\": {}, \"dest_height\": {}, \"hash_stable\": {}, ",
                u.source_width,
                u.source_height,
                u.dest_width,
                u.dest_height,
                jbool(u.hash_stable)
            );
            write_stat(out, "upscale", u.upscale);
            out.push('}');
        }
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

fn write_report_json(
    path: &Path,
    cfg: &BenchConfig,
    env: &EnvInfo,
    isa_requested: &str,
    isa_effective: &str,
    pool: &PoolRuntime,
    fixtures: &[Fixture],
    cases: &[CaseResult],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    let mut out = String::new();
    out.push_str("{\n  \"schema\": 1, ");
    // write_env_fields emits the environment fields at object depth, no
    // nesting key; keep it explicit and readable.
    write_env_fields(&mut out, env);
    let fixture_names = fixtures.iter().map(|f| jstr(f.name)).collect::<Vec<_>>().join(", ");
    let sizes = cfg.sizes.iter().map(|s| jstr(&size_label(s))).collect::<Vec<_>>().join(", ");
    let case_names = cfg.cases.iter().map(|c| jstr(c.as_str())).collect::<Vec<_>>().join(", ");
    let _ = write!(
        out,
        ",\n  \"config\": {{\"mode\": {}, \"pool\": {}, \"requested_threads\": {}, \"actual_threads\": {}, \"isa_requested\": {}, \"isa_effective\": {}, \"warmup\": {}, \"reps\": {}, \"fixtures\": [{}], \"sizes\": [{}], \"cases\": [{}]}}",
        jstr(cfg.mode.as_str()),
        jstr(cfg.pool.as_str()),
        pool.requested_threads,
        pool.actual_threads,
        jstr(isa_requested),
        jstr(isa_effective),
        cfg.warmup,
        cfg.reps,
        fixture_names,
        sizes,
        case_names
    );
    let _ = write!(
        out,
        ",\n  \"pool\": {{\"builds\": {}, \"build_ms\": {}, \"requested_threads\": {}, \"actual_threads\": {}}},\n  \"cases\": [\n",
        pool.builds,
        jms(pool.build_ms),
        pool.requested_threads,
        pool.actual_threads
    );
    for (idx, case) in cases.iter().enumerate() {
        write_case_json(&mut out, case);
        if idx + 1 != cases.len() {
            // write_case_json ends with a newline; add a comma before it is
            // awkward, so patch the last newline instead.
            out.pop();
            out.push_str(",\n");
        }
    }
    out.push_str("  ]\n}\n");
    fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_manifest_json(dir: &Path, env: &EnvInfo, sink: &BaselineSink) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut out = String::new();
    out.push_str("{\n  \"schema\": 1, ");
    write_env_fields(&mut out, env);
    out.push_str(",\n  \"entries\": [\n");
    let entries = sink.entries.values().collect::<Vec<_>>();
    for (idx, e) in entries.iter().enumerate() {
        let _ = write!(
            out,
            "    {{\"key\": {}, \"fixture\": {}, \"size\": {}, \"width\": {}, \"height\": {}, \"step\": {}, \"divisor\": {}, \"isa\": {}, \"cycle_phase\": {}, \"meta\": {{\"norm_lo_bits\": {}, \"norm_inv_bits\": {}, \"seed_skip\": {}, \"palette_gen\": {}}}, \"frame_hash\": {}, \"pixels\": {}}}",
            jstr(&e.key),
            jstr(&e.fixture),
            jstr(&e.size),
            e.width,
            e.height,
            jnum(e.step),
            e.divisor,
            jstr(&e.isa),
            e.cycle_phase.map(jnum).unwrap_or_else(|| "null".to_string()),
            jstr(&hex_u64(e.meta.norm_lo_bits)),
            jstr(&hex_u64(e.meta.norm_inv_bits)),
            e.meta.seed_skip,
            e.meta.palette_gen,
            jstr(&hex_u64(e.frame_hash)),
            e.pixels.as_ref().map_or("null".to_string(), |p| jstr(p))
        );
        if idx + 1 != entries.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");
    fs::write(dir.join("manifest.json"), out)
        .map_err(|e| format!("{}: {e}", dir.join("manifest.json").display()))
}

fn print_case_row(c: &CaseResult) {
    let hash = hex_u64(c.frame_hash);
    let diff = match c.diff {
        Some(d) => {
            if d.hash_equal {
                " exact".to_string()
            } else {
                format!(" diff={}px max={} near={:.4}", d.differing, d.max_channel_diff, d.near_fraction)
            }
        }
        None => match c.blit {
            Some(b) => format!(
                " blit_applied={} exact={} diff={}px",
                b.applied, b.exact_equal, b.differing
            ),
            None => String::new(),
        },
    };
    println!(
        "{:<9} {:<42} hash={} stable={} total min={:.3} p50={:.3} p95={:.3} ms{}",
        c.kind,
        c.id,
        hash,
        c.hash_stable,
        c.timings.total.min,
        c.timings.total.p50,
        c.timings.total.p95,
        diff
    );
}

fn run_bench(cfg: &BenchConfig) -> Result<(), String> {
    validate_isa(cfg.isa)?;
    let fixtures = expand_fixtures(&cfg.fixture_tokens)?;
    if let Some(dir) = &cfg.baseline {
        if !dir.is_dir() {
            return Err(format!("baseline directory {} does not exist", dir.display()));
        }
    }
    let prev_simd = shade::simd_groups_enabled();
    let _simd_guard = SimdGuard { prev: prev_simd };
    match cfg.isa {
        IsaMode::Scalar => shade::set_simd_groups(false),
        IsaMode::Auto | IsaMode::Avx2 => shade::set_simd_groups(true),
    }
    let isa_effective = effective_isa(cfg.isa);
    let env = capture_env();
    let pool = build_pool_runtime(cfg);
    let mut warm_orbit = ReferenceOrbitN::new();
    let mut baseline_sink = match &cfg.save_baseline {
        Some(dir) => Some(BaselineSink::new(dir.clone(), cfg.baseline_pixels.clone())?),
        None => None,
    };
    let mut results: Vec<CaseResult> = Vec::new();

    for kind in &cfg.cases {
        match kind {
            CaseKind::Frame => {
                for fixture in &fixtures {
                    for size in &cfg.sizes {
                        let step = step_for_size(&fixture.view, size);
                        let case = run_frame_case(
                            cfg,
                            fixture,
                            size,
                            step,
                            "frame",
                            isa_effective,
                            &pool,
                            &mut warm_orbit,
                            None,
                            baseline_sink.as_mut(),
                        )?;
                        results.push(case);
                    }
                }
            }
            CaseKind::Cycle => {
                let size = cfg
                    .sizes
                    .iter()
                    .find(|s| !s.screenshot)
                    .copied()
                    .unwrap_or(SizeSpec::FULL);
                for fixture in &fixtures {
                    let step = step_for_size(&fixture.view, &size);
                    let case = run_frame_case(
                        cfg,
                        fixture,
                        &size,
                        step,
                        "cycle",
                        isa_effective,
                        &pool,
                        &mut warm_orbit,
                        Some(137.0),
                        baseline_sink.as_mut(),
                    )?;
                    results.push(case);
                }
            }
            CaseKind::Blit => {
                let size = cfg
                    .sizes
                    .iter()
                    .find(|s| !s.screenshot)
                    .copied()
                    .unwrap_or(SizeSpec::FULL);
                for fixture in &fixtures {
                    if fixture.view.depth() >= 10.0 {
                        continue;
                    }
                    let step = step_for_size(&fixture.view, &size);
                    results.extend(run_blit_cases(
                        cfg,
                        fixture,
                        &size,
                        step,
                        isa_effective,
                        &pool,
                        &mut warm_orbit,
                    )?);
                }
            }
            CaseKind::Upscale => {
                if let Some(fixture) = fixtures.first() {
                    results.extend(run_upscale_cases(
                        cfg,
                        fixture,
                        isa_effective,
                        &pool,
                        &mut warm_orbit,
                    )?);
                }
            }
            CaseKind::Screenshot => {
                if let Some(fixture) = fixtures.first() {
                    let size = SizeSpec::SHOT;
                    let step = step_for_size(&fixture.view, &size);
                    let case = run_frame_case(
                        cfg,
                        fixture,
                        &size,
                        step,
                        "screenshot",
                        isa_effective,
                        &pool,
                        &mut warm_orbit,
                        None,
                        baseline_sink.as_mut(),
                    )?;
                    results.push(case);
                }
            }
            CaseKind::PaletteSwap => {
                if let Some(fixture) = fixtures.first() {
                    let size = cfg
                        .sizes
                        .iter()
                        .find(|s| !s.screenshot)
                        .copied()
                        .unwrap_or(SizeSpec::FULL);
                    results.push(run_palette_swap_case(
                        cfg,
                        fixture,
                        &size,
                        isa_effective,
                        &pool,
                        &mut warm_orbit,
                    )?);
                }
            }
        }
    }

    let out_path = cfg.out.clone().unwrap_or_else(|| {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        PathBuf::from("bench/results").join(format!("bench-{}.json", utc_iso(stamp).replace([':', '-'], "")))
    });
    write_report_json(
        &out_path,
        cfg,
        &env,
        cfg.isa.as_str(),
        isa_effective,
        &pool,
        &fixtures,
        &results,
    )?;
    if let Some(sink) = &baseline_sink {
        if let Some(dir) = &cfg.save_baseline {
            write_manifest_json(dir, &env, sink)?;
        }
    }
    for case in &results {
        print_case_row(case);
    }
    println!("wrote {}", out_path.display());
    if let Some(dir) = &cfg.save_baseline {
        println!("baseline manifest and pixels in {}", dir.display());
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let cfg = parse_args(args).map_err(|e| format!("--bench: {e}"))?;
    if cfg.help {
        println!("{}", usage());
        return Ok(());
    }
    if cfg.list {
        print_list();
        return Ok(());
    }
    run_bench(&cfg).map_err(|e| e.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shade::FLAG_LOCK;

    fn sargs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("zooman-bench-{}-{}", tag, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn cli_defaults_and_flags() {
        let cfg = parse_args(&sargs(&[])).unwrap();
        assert_eq!(cfg.mode, Mode::Cold);
        assert_eq!(cfg.pool, PoolMode::Global);
        assert_eq!(cfg.isa, IsaMode::Auto);
        assert_eq!(cfg.warmup, 2);
        assert_eq!(cfg.reps, 21);
        assert_eq!(cfg.sizes, vec![SizeSpec::FULL, SizeSpec::D2, SizeSpec::D4, SizeSpec::ODD]);
        assert_eq!(cfg.cases, vec![CaseKind::Frame]);

        let cfg = parse_args(&sargs(&[
            "--mode=warm",
            "--pool",
            "worker",
            "--threads",
            "3",
            "--isa",
            "scalar",
            "--fixture",
            "initial,cardioid-boundary",
            "--size",
            "d2,1279x721",
            "--warmup",
            "1",
            "--reps",
            "5",
            "--cases",
            "palette-swap,frame",
            "--out",
            "/tmp/x.json",
        ]))
        .unwrap();
        assert_eq!(cfg.mode, Mode::Warm);
        assert_eq!(cfg.pool, PoolMode::Worker);
        assert_eq!(cfg.threads, 3);
        assert_eq!(cfg.isa, IsaMode::Scalar);
        assert_eq!(cfg.fixture_tokens, vec!["initial", "cardioid-boundary"]);
        assert_eq!(cfg.sizes, vec![SizeSpec::D2, SizeSpec::ODD]);
        assert_eq!(cfg.warmup, 1);
        assert_eq!(cfg.reps, 5);
        assert_eq!(cfg.cases, vec![CaseKind::Frame, CaseKind::PaletteSwap]);
        assert_eq!(cfg.out, Some(PathBuf::from("/tmp/x.json")));

        let seq = parse_args(&sargs(&["--pool", "sequential", "--threads", "1"])).unwrap();
        assert_eq!(seq.threads, 1);
        assert!(parse_args(&sargs(&["--pool", "sequential", "--threads", "2"])).is_err());
        assert!(parse_args(&sargs(&["--reps", "0"])).is_err());
        assert!(parse_args(&sargs(&["--mode", "hot"])).is_err());
        assert!(parse_args(&sargs(&["--fixture", "nope"])).is_ok()); // validated at run time
        assert!(parse_args(&sargs(&["--wat"])).is_err());
        assert!(parse_args(&sargs(&["--list"])).unwrap().list);
    }

    #[test]
    fn fixture_matrix_matches_plan() {
        let fixtures = all_fixtures();
        let standard: Vec<_> = fixtures.iter().filter(|f| f.group == "standard").collect();
        assert_eq!(standard.len(), 11);
        assert_eq!(
            standard.iter().map(|f| f.name).collect::<Vec<_>>(),
            vec![
                "initial",
                "after-20",
                "cardioid-boundary",
                "spiral-1e-12",
                "spiral-1e-18",
                "spiral-1e-24",
                "period2-bulb-1e-15",
                "deep-interior-1e-15",
                "misiurewicz",
                "report-view",
                "escaping-reference",
            ]
        );
        let mut after = View::default();
        for _ in 0..20 {
            after.zoom_at(1.0 / crate::ZOOM_STEP, 353.0, 360.0, W, H);
        }
        let listed = fixtures.iter().find(|f| f.name == "after-20").unwrap();
        assert_eq!(listed.view.center_re, after.center_re);
        assert_eq!(listed.view.center_im, after.center_im);
        assert_eq!(listed.view.scale.to_bits(), after.scale.to_bits());
        let selected = expand_fixtures(&sargs(&["all"])).unwrap();
        assert_eq!(selected.len(), 11);
        let smoke = expand_fixtures(&sargs(&["smoke"])).unwrap();
        assert_eq!(smoke.len(), 2);
        assert!(expand_fixtures(&sargs(&["initial", "smoke-1e-80"])).unwrap().len() == 2);
        assert!(expand_fixtures(&sargs(&["bogus"])).is_err());
    }

    #[test]
    fn sizes_and_steps_cover_the_matrix() {
        let view = View::default();
        assert_eq!(SizeSpec::FULL.divisor, 1);
        assert_eq!(SizeSpec::D2.width, 640);
        assert_eq!(SizeSpec::D2.height, 360);
        assert_eq!(step_for_size(&view, &SizeSpec::D2), view.scale * 2.0);
        assert_eq!(step_for_size(&view, &SizeSpec::D4), view.scale * 4.0);
        assert_eq!(step_for_size(&view, &SizeSpec::ODD), view.scale);
        assert_eq!(SizeSpec::ODD.width, 1279);
        assert_eq!(SizeSpec::ODD.height, 721);
        let shot = step_for_size(&view, &SizeSpec::SHOT);
        assert_eq!(shot, crate::screenshot_step(view.scale, W, H, 3200, 2000));
        assert_eq!(parse_size_token("1280x720").unwrap(), SizeSpec::FULL);
        assert_eq!(parse_size_token("640x360").unwrap(), SizeSpec::D2);
        let custom = parse_size_token("100x50").unwrap();
        assert_eq!((custom.width, custom.height, custom.divisor), (100, 50, 1));
        assert!(parse_size_token("0x10").is_err());
        assert!(parse_size_token("banana").is_err());
    }

    #[test]
    fn percentile_stats_are_nearest_rank() {
        let s = stats(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(s.n, 5);
        assert_eq!(s.min, 1.0);
        assert_eq!(s.p50, 3.0);
        assert_eq!(s.p95, 5.0);
        assert_eq!(s.max, 5.0);
        assert_eq!(s.mean, 3.0);
        let even = stats(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(even.p50, 2.0);
        assert_eq!(even.p95, 4.0);
        let one = stats(&[7.5]);
        assert_eq!((one.p50, one.p95, one.max), (7.5, 7.5, 7.5));
        let none = stats(&[]);
        assert_eq!(none.n, 0);
        assert_eq!(nearest_rank(&[1.0, 2.0, 3.0, 4.0, 5.0], 0.95), 5.0);
    }

    #[test]
    fn frame_hash_is_stable_and_sensitive() {
        assert_eq!(frame_hash(&[]), 0xcbf2_9ce4_8422_2325);
        let a = [0x0011_2233u32, 0x0044_5566];
        let b = [0x0011_2233u32, 0x0044_5567];
        assert_eq!(frame_hash(&a), frame_hash(&a));
        assert_ne!(frame_hash(&a), frame_hash(&b));
        // Little-endian byte order is pinned: 0x11223344 hashes as 44 33 22 11.
        let mut expected = 0xcbf2_9ce4_8422_2325u64;
        for byte in [0x44u8, 0x33, 0x22, 0x11] {
            expected ^= byte as u64;
            expected = expected.wrapping_mul(0x0000_0100_0000_01b3);
        }
        assert_eq!(frame_hash(&[0x1122_3344]), expected);
    }

    #[test]
    fn pixel_diff_reports_exact_near_and_max() {
        let baseline = [0x0000_0000u32, 0x0000_0000, 0x0000_0000, 0x0000_0000];
        let actual = [0x0000_0000u32, 0x0000_0001, 0x0000_000a, 0x00ff_0000];
        let (differing, max, near, far) = diff_pixels(&actual, &baseline);
        assert_eq!(differing, 3);
        assert_eq!(max, 255);
        assert_eq!(near, 0.5); // zero and +1/channel are within the <=2 tolerance
        assert_eq!(far, 2);
        let (d2, m2, n2, f2) = diff_pixels(&baseline, &baseline);
        assert_eq!((d2, m2, n2, f2), (0, 0, 1.0, 0));
    }

    #[test]
    fn png_baseline_roundtrip_and_missing_is_graceful() {
        let dir = temp_dir("png");
        let pixels = vec![0u32, 0x0011_2233, 0x00ff_ff00, 0x0000_00ff];
        let path = dir.join("x.png");
        write_png_file(&path, &pixels, 2, 2).unwrap();
        let (back, w, h) = read_png_file(&path).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(back, pixels);
        let key = "initial/2x2/2x2/step-0000000000000000/avx2/phase-0000000000000000";
        let expected_path = dir.join(baseline_file_name(key));
        fs::copy(&path, &expected_path).unwrap();
        let diff = baseline_diff(Some(&dir), key, &pixels, 2, 2).unwrap().unwrap();
        assert!(diff.hash_equal);
        assert_eq!(diff.differing, 0);
        assert_eq!(diff.max_channel_diff, 0);
        assert_eq!(diff.near_fraction, 1.0);
        let changed = vec![0u32, 0x0011_2233, 0x00ff_ff0a, 0x0000_00ff];
        let diff = baseline_diff(Some(&dir), key, &changed, 2, 2).unwrap().unwrap();
        assert!(!diff.hash_equal);
        assert_eq!(diff.differing, 1);
        assert_eq!(diff.max_channel_diff, 10);
        assert!(baseline_diff(Some(&dir), "missing/key", &pixels, 2, 2).unwrap().is_none());
        assert!(baseline_diff(None, key, &pixels, 2, 2).unwrap().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn baseline_key_is_render_identity_only() {
        let k1 = baseline_key("initial", "1280x720", 1280, 720, 0.004, "avx2", None);
        let k2 = baseline_key("initial", "1280x720", 1280, 720, 0.004, "avx2", Some(0.0));
        assert_eq!(k1, k2, "absent phase and zero phase are the same render");
        assert_ne!(k1, baseline_key("initial", "1280x720", 1280, 720, 0.004, "scalar", None));
        assert_ne!(k1, baseline_key("initial", "640x360", 640, 360, 0.008, "avx2", None));
        assert_ne!(k1, baseline_key("initial", "1280x720", 1280, 720, 0.004, "avx2", Some(137.0)));
        let selection = PixelSelection::Tokens(vec!["initial/1280x720".to_string()]);
        assert!(selection.matches(&k1));
        assert!(!selection.matches("after-20/1280x720"));
        assert!(PixelSelection::All.matches(&k1));
        assert!(!PixelSelection::None.matches(&k1));
    }

    #[test]
    fn json_escaping_and_small_report_smoke() {
        assert_eq!(json_escape("a\"b\\c\n"), "a\\\"b\\\\c\\n");
        assert_eq!(jnum(f64::NAN), "null");
        assert_eq!(jnum(1.5), "1.5");
        assert_eq!(jstr("x"), "\"x\"");
        let dir = temp_dir("report");
        let out = dir.join("nested/report.json");
        let cfg = parse_args(&sargs(&[
            "--fixture",
            "initial",
            "--size",
            "32x18",
            "--warmup",
            "0",
            "--reps",
            "1",
            "--out",
            out.to_str().unwrap(),
        ]))
        .unwrap();
        run_bench(&cfg).unwrap();
        let text = fs::read_to_string(&out).unwrap();
        assert!(text.contains("\"schema\": 1"));
        assert!(text.contains("\"cases\": ["));
        assert!(text.contains("frame/initial/32x18"));
        assert!(text.contains("\"timings\""));
        assert!(text.contains("\"frame_hash\": \"0x"));
        assert!(text.trim_end().ends_with('}'));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn diagnostics_do_not_change_pixels_or_meta() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(0.3221, 0.0493, BASE_SCALE);
        let (w, h) = (64u32, 32u32);
        let mut plain = vec![0u32; (w * h) as usize];
        let mut diag_buf = vec![0u32; (w * h) as usize];
        // Force the default path to a known state and restore on drop.
        let prev = shade::simd_groups_enabled();
        let _guard = SimdGuard { prev };
        shade::set_simd_groups(true);
        let mut orbit = ReferenceOrbitN::new();
        let plain_meta = shade::render_extents_in(
            &crate::build_pool(1),
            &mut orbit,
            &view,
            view.scale,
            w,
            h,
            &mut plain,
        );
        let diag = DiagCounters::new();
        let (diag_meta, timings) = shade::render_extents_diag(
            Some(&crate::build_pool(1)),
            &mut orbit,
            &view,
            view.scale,
            w,
            h,
            &mut diag_buf,
            &diag,
        );
        assert_eq!(plain, diag_buf);
        assert_eq!(plain_meta, diag_meta);
        assert!(timings.total_ms >= 0.0);
        assert!(timings.rows_ms >= 0.0);
        let counts = diag.snapshot();
        assert!(counts.lane_iters > 0 || counts.group_trips > 0 || !crate::simd::groups_available());
    }

    #[test]
    fn modes_and_pools_leave_pixels_equal() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fixture = Fixture {
            name: "initial",
            group: "test",
            view: View::default(),
        };
        let size = SizeSpec { name: "64x36", width: 64, height: 36, divisor: 1, screenshot: false };
        let prev = shade::simd_groups_enabled();
        let _guard = SimdGuard { prev };
        shade::set_simd_groups(true);
        let mut hashes = Vec::new();
        for (mode, pool_mode) in [
            (Mode::Cold, PoolMode::Global),
            (Mode::Warm, PoolMode::Global),
            (Mode::Cold, PoolMode::Worker),
            (Mode::Warm, PoolMode::Worker),
            (Mode::Cold, PoolMode::Sequential),
            (Mode::Warm, PoolMode::Sequential),
        ] {
            let mut cfg = BenchConfig::default();
            cfg.mode = mode;
            cfg.pool = pool_mode;
            cfg.threads = 2;
            cfg.warmup = 1;
            cfg.reps = 1;
            cfg.fixture_tokens = vec!["initial".to_string()];
            cfg.sizes = vec![size];
            let pool = build_pool_runtime(&cfg);
            let mut warm_orbit = ReferenceOrbitN::new();
            let case = run_frame_case(
                &cfg,
                &fixture,
                &size,
                fixture.view.scale,
                "frame",
                effective_isa(IsaMode::Auto),
                &pool,
                &mut warm_orbit,
                None,
                None,
            )
            .unwrap();
            assert!(case.hash_stable);
            hashes.push(case.frame_hash);
        }
        assert!(hashes.windows(2).all(|w| w[0] == w[1]), "pixels changed across mode/pool: {hashes:?}");
    }

    #[test]
    fn cycle_guard_restores_phase_when_dropped() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = crate::palette::cycle_phase();
        {
            let _g = CycleGuard::set(123.0);
            assert_eq!(crate::palette::cycle_phase(), 123.0);
        }
        assert_eq!(crate::palette::cycle_phase(), prev);
    }

    #[test]
    fn blit_case_is_exact_on_a_structured_shallow_view() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fixture = Fixture {
            name: "cardioid-boundary",
            group: "test",
            view: View::new(0.3221, 0.0493, BASE_SCALE),
        };
        let size = SizeSpec { name: "64x36", width: 64, height: 36, divisor: 1, screenshot: false };
        let mut cfg = BenchConfig::default();
        cfg.fixture_tokens = vec!["cardioid-boundary".to_string()];
        cfg.sizes = vec![size];
        cfg.warmup = 0;
        cfg.reps = 1;
        let pool = build_pool_runtime(&cfg);
        let mut orbit = ReferenceOrbitN::new();
        let cases = run_blit_cases(
            &cfg,
            &fixture,
            &size,
            fixture.view.scale,
            effective_isa(IsaMode::Auto),
            &pool,
            &mut orbit,
        )
        .unwrap();
        assert_eq!(cases.len(), 3);
        for c in cases {
            let b = c.blit.unwrap();
            assert!(b.applied, "blit path did not apply for {}", c.id);
            assert!(b.exact_equal, "blit mismatch for {}: {}", c.id, b.differing);
            assert_eq!(b.differing, 0);
        }
    }
}
