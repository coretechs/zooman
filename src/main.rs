//! zooman — an infinitely zoomable Mandelbrot fractal viewer.
//!
//! Controls:
//!   * Mouse wheel ..... zoom in / out toward the pointer
//!   * Mouse drag ...... pan (grab the image and move it)
//!   * Arrow keys ...... pan
//!   * - / = ........... zoom out / in about the window centre
//!   * R ............... reset the view
//!   * C ............... swap to a random color palette
//!   * A ............... toggle the slow color cycle
//!   * S ............... prompt for a screenshot resolution (1080p to 4K,
//!     Enter for the 3200x2000 default) and save it to the user's home
//!     directory
//!   * Esc / Q ......... quit
//!
//! Rendering is done on the CPU with unbounded-precision fixed-point
//! arithmetic (see [`crate::fxn`]) so the view stays resolvable at any zoom
//! depth the f64 `scale` allows (~10^324×), and the color gradient shifts as
//! the zoom level changes.
//!
//! Frames are rendered on a background thread. Input updates a *target*
//! view; the main thread eases the displayed view toward it and keeps at
//! most one job in flight. Requests that arrive while the worker is busy
//! coalesce into one pending flag and dispatch the latest view when the
//! frame returns, so the display always shows the newest frame the CPU can
//! produce without queueing or dropping jobs. Moving frames render at
//! reduced resolution — a divisor that adapts to the measured frame time, so
//! fast views move at full resolution. Reduced frames still cover the view's
//! full extent (coarser pixels, same framing).

// Step 1 of REWRITE.md: zero-allocation fixed-point — the core's number
// type (step 9 retired the v1 modules it had lived alongside).
#[allow(dead_code)]
mod fxn;
// Step 2 of REWRITE.md: reference orbit on FxN with cycle truncation and
// buffer reuse.
#[allow(dead_code)]
mod orbit;
// Step 3 of REWRITE.md: scalar perturbed + direct shading on FxN +
// ReferenceOrbitN, plus the rayon-pool render path the app's worker uses.
#[allow(dead_code)]
mod shade;
// Step 5 of REWRITE.md: AVX2 group loop with escape compaction, driven by
// `shade`'s render path. Step 8's `simd_neon` is dispatched from here.
mod simd;
// Step 8 of REWRITE.md: NEON group loop for aarch64, dispatched from
// `simd` alongside the AVX2 one; compiles out on other targets.
#[cfg(target_arch = "aarch64")]
mod simd_neon;
// Step 9: the view model and the colour palettes — the v1 `fractal`, `fx`
// and `reference` modules are retired here.
mod view;
mod palette;
mod bench;

use std::io::BufWriter;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use winit::{
    application::ApplicationHandler,
    dpi::{PhysicalPosition, PhysicalSize},
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy},
    keyboard::{KeyCode, Key, NamedKey, PhysicalKey},
    window::{Window, WindowAttributes, WindowId},
};

use crate::view::{View, BASE_SCALE};
use crate::orbit::ReferenceOrbitN;

/// Zoom factor applied per wheel notch (line-mode scrolling).
pub(crate) const ZOOM_STEP: f64 = 1.3;
/// Pan distance per arrow-key press, in screen pixels.
const PAN_PX: f64 = 60.0;

/// One size `S` can render a screenshot at: the pixel dimensions and the
/// short label shown in the prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScreenshotResolution {
    width: u32,
    height: u32,
    label: &'static str,
}

/// The screenshot sizes offered by the `S` prompt, from 1080p to 4K. The
/// entry at [`DEFAULT_SCREENSHOT_INDEX`] (the historical 3200×2000) is what
/// Enter picks.
const SCREENSHOT_RESOLUTIONS: &[ScreenshotResolution] = &[
    ScreenshotResolution { width: 1920, height: 1080, label: "1080p" },
    ScreenshotResolution { width: 2560, height: 1440, label: "1440p" },
    ScreenshotResolution { width: 3200, height: 2000, label: "current" },
    ScreenshotResolution { width: 3840, height: 2160, label: "4K UHD" },
];
const DEFAULT_SCREENSHOT_INDEX: usize = 2;

/// The prompt's menu text: `1: 1920x1080 (1080p)  2: 2560x1440 (1440p) …`.
fn screenshot_menu_text() -> String {
    SCREENSHOT_RESOLUTIONS
        .iter()
        .enumerate()
        .map(|(i, r)| format!("{}: {}x{} ({})", i + 1, r.width, r.height, r.label))
        .collect::<Vec<_>>()
        .join("  ")
}

/// The resolution index a prompt key picks: `"1"` is the first entry, and
/// anything outside the offered range (or not a number) picks none.
fn screenshot_index_for_digit(text: &str) -> Option<usize> {
    let n: usize = text.parse().ok()?;
    if (1..=SCREENSHOT_RESOLUTIONS.len()).contains(&n) {
        Some(n - 1)
    } else {
        None
    }
}

/// The resolution index a numpad key picks, for prompts made with NumLock
/// off (when the digit keys report no character).
fn screenshot_index_for_physical(key: &PhysicalKey) -> Option<usize> {
    match key {
        PhysicalKey::Code(KeyCode::Numpad1) => Some(0),
        PhysicalKey::Code(KeyCode::Numpad2) => Some(1),
        PhysicalKey::Code(KeyCode::Numpad3) => Some(2),
        PhysicalKey::Code(KeyCode::Numpad4) => Some(3),
        _ => None,
    }
}

/// The user's home directory: `$HOME` on Unix/macOS, `%USERPROFILE%` on
/// Windows (falling back to `%HOMEDRIVE%%HOMEPATH%`). `None` when no
/// variable names one — see [`user_dir`] for the fallback.
#[cfg(windows)]
fn home_dir() -> Option<PathBuf> {
    let non_empty = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(profile) = non_empty("USERPROFILE") {
        return Some(PathBuf::from(profile));
    }
    match (non_empty("HOMEDRIVE"), non_empty("HOMEPATH")) {
        (Some(drive), Some(path)) => Some(PathBuf::from(drive).join(path)),
        _ => None,
    }
}
#[cfg(not(windows))]
fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Where user files live: the home directory, or the system temp directory
/// when the home directory can't be determined (so screenshots and the
/// `--last` hand-off still work rather than failing outright).
fn user_dir() -> PathBuf {
    home_dir().unwrap_or_else(std::env::temp_dir)
}

/// Where the last view is handed off on quit, and what `--last` reads back.
fn last_view_file() -> PathBuf {
    user_dir().join("zooman-last-view.txt")
}

/// How fast the displayed view eases toward the target (exponential, per
/// second); a single zoom settles in roughly a third of a second.
const ANIM_RATE: f64 = 15.0;
/// The shortest time between two animation steps (120 per second). winit
/// doesn't tie `request_redraw` to the display's refresh on every platform —
/// on macOS a redraw requested from `RedrawRequested` comes straight back —
/// so the app paces its own steps (see [`App::next_step`]).
const STEP_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 120);
/// Moving frames render at 1/MOVE_DIV resolution until the worker's timing
/// has told us better (see `moving_div`); the result is upscaled, then
/// snapped sharp once it settles.
const MOVE_DIV: u32 = 2;
/// A moving frame may take up to this long before the next animation step
/// is due; the divisor is the smallest of {1, 2, 4} whose estimated full-
/// res frame time fits the budget.
const MOVE_BUDGET_MS: f64 = 10.0;
/// The settling full-res frame has no next-step deadline, so it gets a
/// slightly looser budget — it only has to feel snappy, not hit the
/// animation cadence.
const SETTLE_BUDGET_MS: f64 = 16.0;
/// Seconds for one full trip of the palette ramp while the color cycle
/// runs (A) — its period. Slow enough to read as a shimmer of the whole
/// image rather than a race through the spectrum.
const CYCLE_PERIOD_S: f64 = 16.0;
/// The time between the color cycle's frames (15 per second). The phase
/// advances by wall-clock dt (4096 slots per CYCLE_PERIOD_S = 256 slots/s),
/// so this is ~17 LUT slots per frame: still a smooth shimmer, at a fraction
/// of the display rate's CPU.
const CYCLE_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 15);

/// Depths at or above which the drag blit is disabled. Below it a pan is a
/// pure translation of the previous frame and the blit matches a full render
/// (the parity test covers BASE_SCALE and 1e-12). The worker's metadata gate
/// (`shade::RenderMeta`: same colour mapping, same palette, unseeded) is
/// what makes a blit exact; this depth gate is a conservative policy on top
/// of it — at depth a pixel's verified colour can sit anywhere inside the
/// verification tolerance relative to the new frame's reference, and the
/// measured blit-vs-full mismatch there (`blit_deep_probe`: 42% / 55%
/// near) read as a tear while panning. Deep pans render full frames instead.
const BLIT_MAX_DEPTH: f64 = 10.0;
/// `--dump` gives up after this long rather than spinning forever when the
/// window never presents or can't be read back, and after this many
/// consecutive failed attempts once a frame is due.
const DUMP_TIMEOUT: Duration = Duration::from_secs(10);
const DUMP_MAX_ATTEMPTS: u32 = 10;

/// The hand-off text for a view. Two lines: a human-readable one (the f64
/// readout — exact to ~1e-16 absolute, a sub-pixel position only down to
/// ~1e-15 scale) and an exact one carrying the centres' full fixed-point
/// digits, so a deep location restores to the pixel at any depth.
fn handoff_text(view: &View) -> String {
    let (cre, cim) = (view.center_re.to_f64(), view.center_im.to_f64());
    format!(
        "zooman view: center=({}, {}) scale={:e} zoom={:.3e} depth={:.1}\n\
         zooman-exact center_re={}:{} center_im={}:{} scale={:x}\n",
        cre,
        cim,
        view.scale,
        BASE_SCALE / view.scale,
        view.depth(),
        view.center_re.frac,
        view.center_re.to_hex(),
        view.center_im.frac,
        view.center_im.to_hex(),
        view.scale.to_bits(),
    )
}

/// A field's value from a hand-off line: the text after `name=` up to the
/// next space or the end of the line.
fn handoff_field<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let start = line.find(name)? + name.len();
    let rest = &line[start..];
    let end = rest.find(' ').unwrap_or(rest.len());
    Some(&rest[..end])
}

/// The view a hand-off text describes: from its exact line when there is
/// one, else from the f64 readout (good to about a pixel at scales down to
/// ~1e-15). `None` when the text is not a hand-off this build understands.
fn parse_handoff(text: &str) -> Option<View> {
    let mut view = if let Some(exact) = text.lines().find(|l| l.starts_with("zooman-exact ")) {
        let scale = f64::from_bits(u64::from_str_radix(handoff_field(exact, "scale=")?, 16).ok()?);
        let decode = |name: &str| -> Option<crate::fxn::FxN> {
            let raw = handoff_field(exact, name)?;
            let (frac, digits) = raw.split_once(':')?;
            crate::fxn::FxN::from_hex(digits, frac.parse().ok()?)
        };
        View::from_exact(decode("center_re=")?, decode("center_im=")?, scale)
    } else {
        let line = text.lines().find(|l| l.starts_with("zooman view: center=("))?;
        let inner = line.strip_prefix("zooman view: center=(")?;
        let (pair, _) = inner.split_once(')')?;
        let (re, im) = pair.split_once(',')?;
        let scale = handoff_field(line, "scale=")?.parse::<f64>().ok()?;
        if !usable_scale(scale) {
            return None;
        }
        View::new(re.trim().parse().ok()?, im.trim().parse().ok()?, scale.min(crate::view::MAX_SCALE))
    };
    if !usable_scale(view.scale) {
        return None;
    }
    // A hand-off written when zooming out further was allowed: restore it at
    // the widest view there is now, the baseline.
    view.scale = view.scale.min(crate::view::MAX_SCALE);
    Some(view)
}

/// A scale a view can be built on (checked before anything sizes a grid
/// from it: a corrupt hand-off must not reach the arithmetic): finite and
/// positive, down to the smallest zoom level there is.
fn usable_scale(scale: f64) -> bool {
    scale.is_finite() && scale >= crate::view::MIN_SCALE
}

/// Move `view` one animation step of `dt` seconds toward `target`, and return
/// true once it is close enough to snap there. Scale interpolates
/// geometrically; the centre follows the anchor-preserving trajectory by
/// easing with the fraction of the *scale* gap this step covers, which keeps
/// the complex point under the cursor pinned on screen.
fn ease_step(view: &mut View, target: &View, dt: f64) -> bool {
    let k = 1.0 - (-ANIM_RATE * dt).exp();
    let ratio = target.scale / view.scale;
    let s0 = view.scale;
    view.scale = s0 * ratio.powf(k);
    if view.scale == s0 {
        // Near the smallest f64 a step can round back to where it started.
        view.scale = target.scale;
    }
    // Centre fraction for this step: how far along the total scale gap
    // (view → target) the geometric ease landed. Zooming with the centre
    // pinned to the cursor moves it linearly in scale, so easing the
    // centre by the same fraction keeps that pin exact. Pan-only moves
    // leave the scales exactly equal — fall back to the ease fraction.
    let denom = target.scale - s0;
    let f = if denom.abs() > 1e-12 * s0 { (view.scale - s0) / denom } else { k };
    view.center_re = view.center_re.add(&target.center_re.sub(&view.center_re).mul_f64(f));
    view.center_im = view.center_im.add(&target.center_im.sub(&view.center_im).mul_f64(f));
    // The remaining distance is compared in fixed point: squared as f64s, both
    // sides underflow to zero below a scale of ~1e-161 and never settle.
    let close = |gap: crate::fxn::FxN| {
        gap.mul_f64(4.0).abs_lt(&crate::fxn::FxN::from_f64(view.scale, gap.frac))
    };
    ratio.ln().abs() < 2e-3
        && close(target.center_re.sub(&view.center_re))
        && close(target.center_im.sub(&view.center_im))
}

/// How close the centre displacement of a candidate drag-blit job must be
/// to a whole number of pixels (in pixels). The pan moves the fixed-point
/// centre by exact pixel multiples, so the residual is rounding dust many
/// orders of magnitude below this; the gate exists to reject sub-pixel
/// nudges, not to measure.
const PAN_EPS_PX: f64 = 1e-6;

/// User event the render worker sends when a frame is ready to present.
#[derive(Clone, Copy)]
struct FrameReady;

/// One unit of work for the render worker.
struct Job {
    view: View,
    /// Complex-plane units per pixel. Equals `view.scale` at full
    /// resolution; scaled up while animating so the reduced frame still
    /// covers the view's full extent in both axes (see [`moving_step`]).
    step: f64,
    width: u32,
    height: u32,
    /// Milliseconds the worker may spend on this frame before it is "late"
    /// — the target the worker's pool size is fitted to. Moving frames get
    /// the tight animation budget; the settling full-res frame is a one-off
    /// and may take a little longer.
    budget_ms: f64,
    buf: Vec<u32>,
    /// Drag blit: the pixel offset `(dx, dy)` of this job's view against the
    /// previously presented frame — `new(x, y) = old(x + dx, y − dy)` — when
    /// the job is a pure integer-pixel pan of it (same size, same step, and
    /// hence same depth, with the centre shifted by a whole number of
    /// pixels). The worker then translates the previous frame's pixels and
    /// renders only the newly exposed edge strips; `prev` carries those
    /// pixels. `None`: a full render.
    blit: Option<(i64, i64)>,
    /// Metadata of the presented frame the blit source came from.
    prev_meta: Option<shade::RenderMeta>,
    /// The previously presented frame's pixels, when `blit` is set. They
    /// ride the job out and the finished frame back, and the main thread
    /// recycles them into the buffer pool once presented.
    prev: Option<Vec<u32>>,
}

/// A rendered frame on its way back to the main thread.
struct Frame {
    buf: Vec<u32>,
    width: u32,
    height: u32,
    /// The frame's CPU work: wall-clock render time × the number of pool
    /// threads it ran on. Unlike the wall time this is (roughly) independent
    /// of the pool size, which is what the moving-divisor logic needs to
    /// compare frames rendered at different resolutions *and* different
    /// parallelism.
    work_ms: f64,
    /// The job's view and step: kept with the frame so the main thread can
    /// recognise a later job that is a pure pan of it (the drag blit).
    view: View,
    step: f64,
    /// The palette generation the frame's pixels were rendered under.
    palette_gen: u64,
    /// Colour-mapping metadata (adaptive norm, seed skip, palette gen).
    meta: shade::RenderMeta,
    /// A drag-blit source this frame consumed, riding back for recycling.
    prev: Option<Vec<u32>>,
}

/// The most recently presented frame, kept for the drag blit: a job that is
/// a pure integer-pixel pan of it translates these pixels instead of
/// re-rendering the whole frame.
struct Presented {
    view: View,
    step: f64,
    width: u32,
    height: u32,
    /// The palette generation the pixels carry — a later frame whose
    /// generation differs was recolored, and its pixels must not blit.
    palette_gen: u64,
    meta: shade::RenderMeta,
    buf: Vec<u32>,
}

/// Render `job` into its own buffer through the worker's persistent orbit
/// and pool: the drag-blit branch when a source was handed over, otherwise a
/// full render. Shared by the worker thread and the headless lifecycle tests
/// so both exercise the exact same decision path.
fn render_job(job: &mut Job, pool: &rayon::ThreadPool, orbit: &mut ReferenceOrbitN) -> shade::RenderMeta {
    match (job.blit, job.prev.as_deref(), job.prev_meta) {
        (Some((dx, dy)), Some(src), Some(pm)) => shade::render_blit_in(
            pool,
            orbit,
            &job.view,
            job.step,
            job.width,
            job.height,
            src,
            pm,
            dx,
            dy,
            &mut job.buf,
        ),
        _ => shade::render_extents_in(
            pool,
            orbit,
            &job.view,
            job.step,
            job.width,
            job.height,
            &mut job.buf,
        ),
    }
}

#[derive(Default)]
struct App {
    /// The view currently on screen; eases toward `target` while animating.
    view: View,
    /// Where the input is heading — updated immediately by wheel/keys.
    target: View,
    animating: bool,
    last_tick: Option<Instant>,
    /// When the last redraw ran, which paces the next animation step (see
    /// [`App::next_step`]).
    last_step: Option<Instant>,
    // The window is leaked (lives for the whole process) so that the
    // softbuffer `Context`/`Surface` — which are generic over the window
    // handle type — can be stored without lifetime acrobatics.
    window: Option<&'static Window>,
    gfx: Option<(
        softbuffer::Context<&'static Window>,
        softbuffer::Surface<&'static Window, &'static Window>,
    )>,
    cursor: PhysicalPosition<f64>,
    /// Last cursor position while the left button is held (drag-panning);
    /// `None` when no drag is in progress.
    drag_last: Option<PhysicalPosition<f64>>,
    /// The color cycle runs (A toggles): the ramp phase advances by
    /// wall-clock dt.
    cycling: bool,
    /// The cycle phase (LUT slots) advanced so far, published to the render
    /// worker through [`palette::set_cycle_phase`] each step. It persists
    /// across toggles — switching the cycle off freezes the ramp where it
    /// stands, the next press continues from there.
    cycle_phase: f64,
    /// When the last cycle step advanced the phase (dt between steps).
    cycle_last: Option<Instant>,
    /// When the cycle last dispatched a job (the dispatch throttle; the
    /// phase timer is `cycle_last`).
    cycle_dispatched_at: Option<Instant>,
    size: PhysicalSize<u32>,
    tx: Option<mpsc::Sender<Job>>,
    rx: Option<mpsc::Receiver<Frame>>,
    /// Recycled pixel buffers, so frames mostly don't allocate.
    pool: Vec<Vec<u32>>,
    /// The most recently presented frame — the drag blit's source. Its
    /// buffer stays out of the pool while the frame is on screen (a later
    /// pan job may claim it); it rides the next frame back when it does.
    presented: Option<Presented>,
    /// Dimensions of the most recently dispatched job; frames of any other
    /// size are stale (the window moved while they were in flight).
    last_dispatch: Option<(u32, u32)>,
    /// A render job is on the worker. At most one job is ever in flight: a
    /// request that arrives meanwhile only sets `dispatch_pending`, so the
    /// job channel never holds a second job and no job (or its blit source)
    /// is ever dropped by worker-side coalescing.
    job_in_flight: bool,
    /// A newer frame was requested while a job was in flight. The latest
    /// view/size/palette/phase is dispatched when the in-flight frame returns
    /// (or on the next redraw/about-to-wait); at most one such request is
    /// remembered, because only the newest state matters.
    dispatch_pending: bool,
    /// Test-only count of pixel-buffer heap allocations/reallocations made by
    /// `dispatch_job` (pool misses or capacity growth). Lets lifecycle tests
    /// assert that steady-state rendering does no buffer churn.
    #[cfg(test)]
    buffer_allocations: usize,
    /// Exponential moving average of the worker's frame cost, normalised to
    /// the wall time a full-resolution frame would take on a whole-machine
    /// pool — drives the divisor chosen while the view moves.
    render_ms_ema: Option<f64>,
    /// Logical cores the render worker's pool may use at most (same value
    /// the worker sizes its pools with); the EMA is normalised against it.
    nproc: usize,
    /// Chosen reduced-resolution divisor while the view moves (1, 2 or 4);
    /// 0 means "nothing measured yet" and reads as [`MOVE_DIV`]. Revised
    /// with hysteresis as frame timings arrive (see `update_moving_div`).
    moving_div: u32,
    /// When set, quit after the window has been up for a moment and write
    /// the on-screen pixels to this file as a PPM (debug/screenshot helper).
    dump: Option<std::path::PathBuf>,
    /// When the first frame was presented — the dump waits a moment past
    /// this so the window has settled before being read back.
    dump_start: Option<Instant>,
    /// When dump mode started working (first redraw); anchors the overall
    /// timeout so a window that never presents can't spin forever.
    dump_since: Option<Instant>,
    /// Consecutive failed read-back/write attempts since the dump became
    /// due; gives up at [`DUMP_MAX_ATTEMPTS`].
    dump_attempts: u32,
    frames: u32,
    /// A screenshot is rendering: further `S` presses (key repeat included)
    /// are ignored until it is written.
    screenshot_busy: Arc<AtomicBool>,
    /// The `S` resolution prompt is open (window title shows the menu):
    /// only a digit/Enter (pick) or Esc/`S` (cancel) is honoured.
    screenshot_prompt: bool,
}

impl App {
    fn spawn_render_worker(&mut self, proxy: EventLoopProxy<FrameReady>) {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (frame_tx, frame_rx) = mpsc::channel::<Frame>();
        self.tx = Some(job_tx.clone());
        self.rx = Some(frame_rx);
        let nproc = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 32);
        self.nproc = nproc;
        std::thread::Builder::new()
            .name("render".to_string())
            .spawn(move || {
                // A dedicated pool, sized to the frame budget rather than to
                // the machine: a moving frame that fits its budget on a few
                // threads shouldn't wake every core 60 times a second and
                // starve the main thread, the compositor, and the OS. The
                // size converges on what the work actually needs from the
                // measured frame times (see `adapt_pool`).
                let mut threads = nproc;
                let mut pool = build_pool(threads);
                // The worker's reference orbit, kept across jobs so its
                // storage buffers grow once and are reused (step 2's
                // `build_into`); each frame rebuilds its prefix in place.
                let mut orbit = ReferenceOrbitN::new();
                while let Ok(mut job) = job_rx.recv() {
                    // The main thread's in-flight gate guarantees at most one
                    // job is ever queued, so there is nothing to coalesce or
                    // drop here: every job's destination and blit-source
                    // buffers ride back on its Frame for recycling.
                    let t0 = Instant::now();
                    let meta = render_job(&mut job, &pool, &mut orbit);
                    let render_ms = t0.elapsed().as_secs_f64() * 1e3;
                    // The pool size this frame actually ran on.
                    let work_ms = render_ms * threads as f64;
                    let desired = adapt_pool(threads, nproc, render_ms, job.budget_ms);
                    if desired != threads {
                        threads = desired;
                        pool = build_pool(threads);
                    }
                    let frame = Frame {
                        buf: job.buf,
                        width: job.width,
                        height: job.height,
                        work_ms,
                        view: job.view,
                        step: job.step,
                        palette_gen: meta.palette_gen,
                        meta,
                        // The blit source rides back for recycling, whether
                        // or not the render ended up using it.
                        prev: job.prev,
                    };
                    if frame_tx.send(frame).is_err() || proxy.send_event(FrameReady).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn render thread");
    }

    fn resize_surface(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        if let Some((_, surface)) = self.gfx.as_mut() {
            let w = NonZeroU32::new(size.width);
            let h = NonZeroU32::new(size.height);
            if let (Some(w), Some(h)) = (w, h) {
                let _ = surface.resize(w, h);
            }
        }
    }

    fn redraw(&self) {
        if let Some(window) = self.window {
            window.request_redraw();
        }
    }

    fn update_title(&self) {
        if let Some(window) = self.window {
            // While the screenshot prompt is open the title *is* the prompt:
            // a zoom or pan must not overwrite the menu with the zoom readout.
            if self.screenshot_prompt {
                window.set_title(&format!(
                    "zooman — screenshot: {} · Enter = current, Esc/S = cancel",
                    screenshot_menu_text()
                ));
                return;
            }
            let zoom = BASE_SCALE / self.target.scale;
            // The centre is the f64 readout of the fixed-point value: shortest
            // round-tripping form, exact to ~2e-16 absolute — a sub-pixel
            // indicator down to ~1e-15 scale, coarser deeper (the fixed-point
            // centre carries more digits than an f64 title can show).
            let (cre, cim) = (self.target.center_re.to_f64(), self.target.center_im.to_f64());
            window.set_title(&format!(
                "zooman — zoom ×{:.3e} · depth {:.1} decades · center {},{}i · scroll to zoom, R resets",
                zoom,
                self.target.depth(),
                cre,
                cim
            ));
        }
    }

    /// On quit, hand the current location to the user: print it and write it to
    /// a file. The file is the durable copy (the system clipboard is
    /// owner-based — a selection set by a process dies with that process — so
    /// there is no clipboard hand-off here), and `--last` starts the next
    /// session there. See [`handoff_text`] for the two lines it holds.
    fn save_last_view(&self) {
        let text = handoff_text(&self.target);
        println!("{}", text.lines().next().unwrap_or(""));
        let path = last_view_file();
        if let Err(e) = std::fs::write(&path, text) {
            eprintln!("could not save last view to {}: {e}", path.display());
        }
    }

    /// Start (or extend) the glide toward `target`. `about_to_wait` runs the
    /// steps, so a burst of input can't step faster than [`STEP_INTERVAL`].
    fn begin_move(&mut self) {
        if !self.animating {
            self.animating = true;
            self.last_tick = None;
        }
    }

    /// When the next redraw is due: [`STEP_INTERVAL`] after the last one while
    /// the view moves, [`CYCLE_INTERVAL`] after the last cycle frame while the
    /// colors cycle, whichever comes first. `None` when nothing is moving.
    fn next_step(&self, now: Instant) -> Option<Instant> {
        let step = self.animating.then(|| self.last_step.map_or(now, |t| t + STEP_INTERVAL));
        let cycle =
            self.cycling.then(|| self.cycle_dispatched_at.map_or(now, |t| t + CYCLE_INTERVAL));
        [step, cycle].into_iter().flatten().min()
    }

    /// Zoom the target by `factor`, keeping the complex point under screen
    /// pixel (`mx`, `my`) fixed, and glide there. The wheel anchors at the
    /// pointer, the zoom keys at the window centre. At the scale limits the
    /// clamp leaves the target where it was — no glide is started then.
    fn zoom_target_at(&mut self, factor: f64, mx: f64, my: f64) {
        let size = self.size;
        let before = self.target.scale;
        self.target.zoom_at(factor, mx, my, size.width, size.height);
        if self.target.scale != before {
            self.begin_move();
            self.update_title();
        }
    }

    /// Zoom about the window centre — what the zoom keys do.
    fn zoom_target_centre(&mut self, factor: f64) {
        self.zoom_target_at(factor, self.size.width as f64 * 0.5, self.size.height as f64 * 0.5);
    }

    /// `S`: open the resolution prompt (the window title shows the menu,
    /// from 1080p to 4K). A pick renders immediately; Esc/`S` cancels.
    /// While a screenshot is already rendering, `S` does nothing.
    fn prompt_screenshot(&mut self) {
        if self.screenshot_busy.load(Ordering::Acquire) || self.screenshot_prompt {
            return;
        }
        self.screenshot_prompt = true;
        println!(
            "Screenshot resolution: {} (Enter = current, Esc/S = cancel)",
            screenshot_menu_text()
        );
        self.update_title();
    }

    /// Close the resolution prompt without rendering, restoring the title.
    fn cancel_screenshot_prompt(&mut self) {
        if self.screenshot_prompt {
            self.screenshot_prompt = false;
            self.update_title();
        }
    }

    /// Pick a resolution from the prompt and render at it.
    fn confirm_screenshot(&mut self, index: usize) {
        if !self.screenshot_prompt {
            return;
        }
        let Some(resolution) = SCREENSHOT_RESOLUTIONS.get(index) else {
            return;
        };
        self.screenshot_prompt = false;
        self.update_title();
        self.take_screenshot_at(*resolution);
    }

    /// Handle one key while the resolution prompt is open. Returns with the
    /// prompt either still open (unrelated key) or closed by a pick/cancel.
    fn handle_screenshot_prompt(&mut self, logical: &Key, physical: &PhysicalKey) {
        match logical {
            Key::Named(NamedKey::Escape) => self.cancel_screenshot_prompt(),
            Key::Named(NamedKey::Enter) => self.confirm_screenshot(DEFAULT_SCREENSHOT_INDEX),
            Key::Character(c) if c.eq_ignore_ascii_case("s") => {
                self.cancel_screenshot_prompt()
            }
            Key::Character(c) => {
                if let Some(index) = screenshot_index_for_digit(c) {
                    self.confirm_screenshot(index);
                }
            }
            _ => {
                if let Some(index) = screenshot_index_for_physical(physical) {
                    self.confirm_screenshot(index);
                }
            }
        }
    }

    /// Render the displayed view at `resolution` and write it to the home
    /// directory. The work runs on a thread of its own, so the display
    /// pipeline is never blocked and the screenshot is never coalesced away
    /// by a newer view; one screenshot renders at a time.
    fn take_screenshot_at(&self, resolution: ScreenshotResolution) {
        if self.screenshot_busy.swap(true, Ordering::Acquire) {
            return;
        }
        let view = self.view.clone();
        let step = screenshot_step(
            view.scale,
            self.size.width,
            self.size.height,
            resolution.width,
            resolution.height,
        );
        let busy = Arc::clone(&self.screenshot_busy);
        let spawned = std::thread::Builder::new()
            .name("screenshot".to_string())
            .spawn(move || {
                // Cleared when the thread ends, however it ends — a failed
                // render must not leave screenshots switched off.
                let _release = ScreenshotBusy(busy);
                let t0 = Instant::now();
                match screenshot_file(&view, step, resolution) {
                    Ok(report) => println!(
                        "screenshot: {} ({}, {:.2} s)",
                        report.path.display(),
                        report,
                        t0.elapsed().as_secs_f64()
                    ),
                    Err(e) => eprintln!("screenshot failed: {e}"),
                }
            });
        if spawned.is_err() {
            self.screenshot_busy.store(false, Ordering::Release);
        }
    }

    fn pan_target(&mut self, dpx: f64, dpy: f64) {
        self.target.pan(dpx, dpy);
        self.begin_move();
    }

    /// Drag-pan: carry the image with the cursor. Both the displayed view
    /// and the target shift by the same delta, so the picture sticks to the
    /// pointer 1:1 while any in-flight zoom ease — which works on the
    /// view→target difference — carries on undisturbed.
    fn drag_pan(&mut self, dx: f64, dy: f64) {
        // Screen y grows downward while the imaginary axis grows upward,
        // and moving the centre right/down slides the image the opposite
        // way — hence the negated deltas.
        let dpx = -dx;
        let dpy = -dy;
        self.target.pan(dpx, dpy);
        self.view.pan(dpx, dpy);
        self.begin_move();
    }

    /// Ease the displayed view toward the target (see [`ease_step`]); snap and
    /// stop when close. Returns true if the view settled this frame.
    fn step_animation(&mut self) -> bool {
        if !self.animating {
            return false;
        }
        let now = Instant::now();
        let dt = self
            .last_tick
            .map_or(1.0 / 60.0, |t| now.saturating_duration_since(t).as_secs_f64().min(0.1));
        self.last_tick = Some(now);
        self.advance_animation(dt)
    }

    /// Advance the displayed view one animation step of `dt` seconds toward
    /// the target, snapping and clearing `animating` when close. Split from
    /// [`App::step_animation`] so tests can step with a fixed dt.
    fn advance_animation(&mut self, dt: f64) -> bool {
        if !self.animating {
            return false;
        }
        let settled = ease_step(&mut self.view, &self.target, dt);
        if settled {
            self.view = self.target.clone();
            self.animating = false;
            self.last_tick = None;
            // The title carries the centre, which a pan changes, so refresh it
            // on every settle (the old zoom/depth-only title skipped this).
            self.update_title();
            return true;
        }
        false
    }

    /// The reduced-resolution divisor in effect for moving frames.
    fn moving_div(&self) -> u32 {
        if self.moving_div == 0 {
            MOVE_DIV // nothing measured yet: start at half res
        } else {
            self.moving_div
        }
    }

    /// Revise the moving-frame divisor from the latest frame timing. The
    /// decision has hysteresis — coarsen only when the current divisor
    /// clearly misses the budget (> 1.4×), refine only when the smaller one
    /// fits comfortably (≤ 0.7×) — so a borderline view parks on one
    /// divisor instead of alternating between sharp and soft frames
    /// mid-zoom. `render_ms_ema` is normalised to full resolution and a
    /// divisor shrinks both dimensions, so `ema / d²` estimates the frame
    /// time at divisor `d`.
    fn update_moving_div(&mut self) {
        let Some(e) = self.render_ms_ema else {
            return; // nothing measured yet: keep the current divisor
        };
        if self.moving_div == 0 {
            self.moving_div = MOVE_DIV;
        }
        let frame_ms = |d: u32| e / (d * d) as f64;
        while self.moving_div < 4 && frame_ms(self.moving_div) > MOVE_BUDGET_MS * 1.4 {
            self.moving_div *= 2;
        }
        while self.moving_div > 1 && frame_ms(self.moving_div / 2) <= MOVE_BUDGET_MS * 0.7 {
            self.moving_div /= 2;
        }
    }

    fn dispatch_job(&mut self) {
        let (w, h) = (self.size.width, self.size.height);
        if w == 0 || h == 0 || self.tx.is_none() {
            // Nothing can be sent (minimised window or no worker): don't
            // leave a pending request to spin or stick forever.
            if !self.job_in_flight {
                self.dispatch_pending = false;
            }
            return;
        }
        let Some(tx) = self.tx.as_ref() else {
            return;
        };
        // A drag counts as "moving" even though the view and target stay in
        // lockstep (and so would otherwise settle every frame at full res):
        // the reduced-resolution divisor adapts to the machine just like it
        // does for zooming, and the release snaps back to full resolution.
        let moving = self.animating || self.drag_last.is_some();
        let (rw, rh) = if moving {
            let d = self.moving_div();
            (w.div_ceil(d), h.div_ceil(d))
        } else {
            (w, h)
        };
        // The reduced buffer must cover the same complex-plane extent as the
        // window in BOTH axes, so each of its pixels stands for `d` window
        // pixels' worth of plane in the dominant axis. Taking the larger of
        // the two per-axis steps guarantees neither axis is cropped when
        // `rw`/`rh` don't divide `w`/`h` evenly (same coverage rule as
        // `screenshot_step`); exact ties keep the old width-derived bits so
        // full-res, exactly-divisible and width-dominant frames are
        // unchanged.
        let step = moving_step(self.view.scale, w, h, rw, rh);
        let budget_ms = if moving { MOVE_BUDGET_MS } else { SETTLE_BUDGET_MS };
        if self.job_in_flight {
            // One job at a time: don't pop a buffer or claim the presented
            // frame yet. Remember only that the latest state still needs a
            // render; update the expected size so an older-sized frame is
            // stale rather than replacing the latest requested view.
            self.last_dispatch = Some((rw, rh));
            self.dispatch_pending = true;
            return;
        }
        let mut buf = self.pool.pop().unwrap_or_default();
        let need = (rw * rh) as usize;
        // A fresh Vec has capacity 0 and a recycled one may be too small on a
        // divisor flip; either way this is the one place a pixel buffer can
        // allocate/grow, which the lifecycle tests count.
        if buf.capacity() < need {
            #[cfg(test)]
            {
                self.buffer_allocations += 1;
            }
        }
        buf.reserve(need.saturating_sub(buf.len()));
        // Safety: the render worker writes every element of the slice it is
        // handed before anything reads it, so the (possibly recycled,
        // possibly oversized) buffer never needs zero-filling — and keeping
        // the old length's capacity avoids a multi-megabyte realloc every
        // time the moving divisor flips.
        #[allow(clippy::uninit_vec)] // the render overwrites the whole slice
        unsafe { buf.set_len(need) };
        // Drag blit: if the frame on screen is a pure integer-pixel pan of
        // this job's view, hand the worker its pixels to translate; it
        // renders only the exposed edge strips. The presented frame's
        // buffer rides along in the job (and back in the finished frame)
        // instead of going to the pool. A cycling frame is never a blit:
        // the view hasn't moved — a zero-offset blit would just copy the
        // previous phase's colors over the whole frame — the phase change
        // is what the render is for.
        let blit = if self.cycling {
            None
        } else if (BASE_SCALE / step).log10() < BLIT_MAX_DEPTH {
            self.blit_offset(rw, rh, step)
        } else {
            None // deep: the blit body would mismatch a full render (see BLIT_MAX_DEPTH)
        };
        let claimed = if blit.is_some() { self.presented.take() } else { None };
        let (prev, prev_meta, restore_presented) = match claimed {
            Some(p) => {
                let restore = (p.view.clone(), p.step, p.width, p.height, p.palette_gen, p.meta);
                (Some(p.buf), Some(p.meta), Some(restore))
            }
            None => (None, None, None),
        };
        let job = Job {
            view: self.view.clone(),
            step,
            width: rw,
            height: rh,
            budget_ms,
            buf,
            blit,
            prev_meta,
            prev,
        };
        match tx.send(job) {
            Ok(()) => {
                self.last_dispatch = Some((rw, rh));
                self.job_in_flight = true;
                self.dispatch_pending = false;
            }
            Err(err) => {
                // The worker is gone: put everything back exactly as it was
                // (presented frame and its metadata, the job buffer) and
                // leave the gate open so the caller isn't stuck in flight.
                let job = err.0;
                self.pool.push(job.buf);
                match (job.prev, restore_presented) {
                    (Some(prev), Some((view, pstep, pw, ph, pgen, pmeta))) => {
                        self.presented = Some(Presented {
                            view,
                            step: pstep,
                            width: pw,
                            height: ph,
                            palette_gen: pgen,
                            meta: pmeta,
                            buf: prev,
                        });
                    }
                    (Some(prev), None) => self.pool.push(prev),
                    (None, _) => {}
                }
                self.job_in_flight = false;
                self.dispatch_pending = false;
            }
        }
    }

    /// Dispatch the latest coalesced request once no job is in flight, or
    /// clear it if the request cannot be sent. Called from FrameReady, redraw,
    /// and `about_to_wait` so a returned frame can never strand a pending
    /// view and animation/cycling never stalls.
    fn flush_pending_dispatch(&mut self) {
        if self.dispatch_pending && !self.job_in_flight {
            self.dispatch_job();
        }
    }

    /// The drag-blit offset of a job at (`rw`, `rh`, `step`) against the
    /// presented frame, if the job is a pure pan of it: same size and same
    /// step — which pins the depth, hence the palette — and the view centre
    /// displaced by a whole number of pixels, `new(x, y) = old(x + dx,
    /// y − dy)`. The centre lives in exact fixed-point and the pan moves it
    /// by whole pixel multiples, so any residual is rounding dust; anything
    /// else (a zoom, a resize, a divisor flip, a sub-pixel nudge) is a full
    /// render. So is a palette swap: the presented pixels carry the
    /// generation they were rendered under, and a blit of an older
    /// generation's frame would copy the previous gradient over the
    /// recolored one — even at a zero offset, the view having never moved.
    fn blit_offset(&self, rw: u32, rh: u32, step: f64) -> Option<(i64, i64)> {
        let p = self.presented.as_ref()?;
        if p.width != rw || p.height != rh || p.step != step {
            return None;
        }
        let cur_gen = palette::palette_gen();
        let cur_phase_bits = palette::cycle_phase().to_bits();
        if p.palette_gen != cur_gen || p.meta.cycle_phase_bits != cur_phase_bits {
            return None; // the pixels carry an older palette generation or phase
        }
        let dx_f = self.view.center_re.sub(&p.view.center_re).to_f64() / step;
        let dy_f = self.view.center_im.sub(&p.view.center_im).to_f64() / step;
        let (dx, dy) = (dx_f.round() as i64, dy_f.round() as i64);
        if (dx_f - dx as f64).abs() > PAN_EPS_PX || (dy_f - dy as f64).abs() > PAN_EPS_PX {
            return None; // not a whole number of pixels
        }
        // A shift of a whole frame or more leaves no blitted body at all —
        // the strips would cover the frame, so a full render is simpler.
        if dx.unsigned_abs() >= rw as u64 || dy.unsigned_abs() >= rh as u64 {
            return None;
        }
        Some((dx, dy))
    }

    /// Drain finished frames from the worker, returning the newest and
    /// recycling any older ones. A frame actually received releases the
    /// in-flight gate unconditionally, before any staleness/surface check can
    /// reject it, so the gate can never wedge.
    fn poll_ready_frame(&mut self) -> Option<Frame> {
        let rx = self.rx.as_mut()?;
        let mut latest: Option<Frame> = None;
        while let Ok(frame) = rx.try_recv() {
            if let Some(old) = latest.take() {
                self.pool.push(old.buf);
                if let Some(prev) = old.prev {
                    self.pool.push(prev);
                }
            }
            // Track the CPU's render speed, normalised to full resolution,
            // whatever the frame's staleness turns out to be. The divisor
            // thresholds were tuned against wall times on a full-machine
            // pool, so the frame's CPU *work* (wall × threads) is divided by
            // the core count: a frame rendered on a small pool measures the
            // same machine speed as the same work on a big one, and the
            // divisor can't be driven upward just because the pool shrank.
            let full_px = self.size.width as f64 * self.size.height as f64;
            let frame_px = frame.width as f64 * frame.height as f64;
            if full_px > 0.0 && frame_px > 0.0 {
                let eq = frame.work_ms * full_px / frame_px / self.nproc.max(1) as f64;
                self.render_ms_ema = Some(self.render_ms_ema.map_or(eq, |e| 0.75 * e + 0.25 * eq));
            }
            latest = Some(frame);
        }
        if latest.is_some() {
            self.job_in_flight = false;
        }
        // Re-pick the moving-frame divisor from the fresh timing (after the
        // receiver borrow ends).
        self.update_moving_div();
        latest
    }

    /// Only frames of the size we last asked for are current; anything else
    /// is stale (the window moved, or a newer job superseded it).
    fn frame_is_current(&self, frame: &Frame) -> bool {
        self.last_dispatch
            .is_some_and(|(w, h)| frame.width == w && frame.height == h)
    }

    /// Return a frame that will not be presented to the pool: both its
    /// destination buffer and any drag-blit source it carried.
    fn recycle_frame(&mut self, frame: Frame) {
        self.pool.push(frame.buf);
        if let Some(prev) = frame.prev {
            self.pool.push(prev);
        }
    }

    /// Make an accepted frame the drag blit's `presented` source, recycling
    /// the frame it replaces and the blit source this frame consumed.
    fn install_presented(&mut self, frame: Frame) {
        let old = self.presented.replace(Presented {
            view: frame.view,
            step: frame.step,
            width: frame.width,
            height: frame.height,
            palette_gen: frame.palette_gen,
            meta: frame.meta,
            buf: frame.buf,
        });
        if let Some(old) = old {
            self.pool.push(old.buf);
        }
        if let Some(prev) = frame.prev {
            self.pool.push(prev);
        }
        if self.dump.is_some() && self.dump_start.is_none() {
            self.dump_start = Some(Instant::now());
        }
    }

    /// Blit `frame` into the window surface and present it. Returns false
    /// when there is no usable surface/buffer (or the frame doesn't fit), in
    /// which case the caller recycles it — buffers are never dropped.
    fn present_to_surface(&mut self, frame: &Frame) -> bool {
        let Some((_, surface)) = self.gfx.as_mut() else {
            return false;
        };
        let Ok(mut buffer) = surface.buffer_mut() else {
            return false;
        };
        let (bw, bh) = (buffer.width().get(), buffer.height().get());
        if bw == 0 || bh == 0 || frame.width > bw || frame.height > bh {
            return false;
        }
        blit_nearest(&frame.buf, &mut buffer, frame.width, frame.height, bw, bh);
        let _ = buffer.present();
        true
    }

    /// The single accept/reject transition for a finished frame: a current
    /// frame whose surface presentation succeeded becomes the new presented
    /// blit source (recycling the old one and its blit source); every other
    /// case recycles both buffers.
    fn accept_frame(&mut self, frame: Frame, surface_accepts: bool) {
        if surface_accepts && self.frame_is_current(&frame) {
            self.frames += 1;
            self.install_presented(frame);
        } else {
            self.recycle_frame(frame);
        }
    }

    /// Present one received frame into the window (if it is current and the
    /// surface accepts it), installing it as the presented blit source or
    /// recycling it on every rejection path.
    fn present_frame(&mut self, frame: Frame) {
        let accepted = self.frame_is_current(&frame) && self.present_to_surface(&frame);
        self.accept_frame(frame, accepted);
    }

    /// Present the newest finished frame (if any) into the window surface,
    /// nearest-neighbour upscaled when it rendered at reduced resolution.
    fn present_ready(&mut self) {
        if let Some(frame) = self.poll_ready_frame() {
            self.present_frame(frame);
        }
    }

    /// Headless lifecycle seam: uses the same poll/accept/recycle/flush
    /// transitions as `present_ready`, with the surface step reported as
    /// accepted, so tests drive the full worker/main state machine
    /// deterministically without a window.
    #[cfg(test)]
    fn present_ready_headless(&mut self) {
        if let Some(frame) = self.poll_ready_frame() {
            self.accept_frame(frame, true);
        }
    }

    /// The FrameReady transition: present the newest finished frame, then
    /// dispatch the latest coalesced request (if any) now that the gate is
    /// open. Shared verbatim by the winit handler and headless tests.
    fn handle_frame_ready(&mut self) {
        self.present_ready();
        self.flush_pending_dispatch();
    }

    /// Test-only counterpart of `handle_frame_ready` using the headless
    /// presenter; every gate/install/recycle/flush transition is shared.
    #[cfg(test)]
    fn handle_frame_ready_headless(&mut self) {
        self.present_ready_headless();
        self.flush_pending_dispatch();
    }

    /// Read back the presented window contents (X11 only) and save as PPM.
    /// `Ok(())` on success; `Err` carries a human-readable reason for the
    /// caller to report (retried from `RedrawRequested` until then).
    fn dump_to_file(&mut self) -> Result<(), String> {
        let Some((_, surface)) = self.gfx.as_mut() else {
            return Err("no surface".to_string());
        };
        let Ok(pixels) = surface.fetch() else {
            return Err("window read-back failed (surface.fetch)".to_string());
        };
        let Some(path) = self.dump.as_ref() else {
            return Ok(());
        };
        let (w, h) = (self.size.width, self.size.height);
        use std::io::Write;
        let mut file = std::fs::File::create(path)
            .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        let _ = write!(file, "P6\n{w} {h}\n255\n");
        let mut bytes = Vec::with_capacity(pixels.len() * 3);
        for &p in &pixels {
            bytes.push((p >> 16) as u8);
            bytes.push((p >> 8) as u8);
            bytes.push(p as u8);
        }
        file.write_all(&bytes)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        println!("dumped {w}x{h} window to {}", path.display());
        self.dump = None;
        Ok(())
    }
}

impl ApplicationHandler<FrameReady> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attributes = WindowAttributes::default().with_title("zooman");
        let window: &'static Window = Box::leak(Box::new(
            event_loop.create_window(attributes).expect("create window"),
        ));
        let context = softbuffer::Context::new(window).expect("softbuffer context");
        let surface = softbuffer::Surface::new(&context, window).expect("softbuffer surface");

        let size = window.inner_size();

        self.window = Some(window);
        self.gfx = Some((context, surface));
        // Start with the cursor at the window center so that a wheel scroll
        // before the first mouse move zooms toward the middle, not the corner.
        self.cursor = PhysicalPosition::new(size.width as f64 / 2.0, size.height as f64 / 2.0);
        self.resize_surface(size);
        self.size = size;
        self.update_title();
        self.dispatch_job();
        self.redraw();
    }

    /// The render worker finished a frame.
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: FrameReady) {
        self.handle_frame_ready();
    }

    /// Schedule the next animation or color-cycle step, or sleep until the
    /// next event when nothing is moving.
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // An in-flight frame may have released the gate since the last event;
        // send the coalesced latest view now rather than sleeping on it.
        self.flush_pending_dispatch();
        let now = Instant::now();
        event_loop.set_control_flow(match self.next_step(now) {
            Some(due) if due > now => ControlFlow::WaitUntil(due),
            Some(_) => {
                self.redraw();
                ControlFlow::Wait
            }
            None => ControlFlow::Wait,
        });
    }

    /// Every normal way out ends here, including the macOS app menu's Quit
    /// (Cmd+Q), which never sends `CloseRequested`. A `--dump` run leaves the
    /// saved view alone.
    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if self.dump_since.is_none() {
            self.save_last_view();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),

            WindowEvent::Resized(size) => {
                self.resize_surface(size);
                self.size = size;
                self.dispatch_job();
                self.redraw();
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(window) = self.window {
                    let size = window.inner_size();
                    self.resize_surface(size);
                    self.size = size;
                }
                self.dispatch_job();
                self.redraw();
            }

            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = position;
                if let Some(last) = self.drag_last {
                    let dx = position.x - last.x;
                    let dy = position.y - last.y;
                    if dx != 0.0 || dy != 0.0 {
                        self.drag_pan(dx, dy);
                    }
                    self.drag_last = Some(position);
                }
            }

            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left {
                    match state {
                        ElementState::Pressed => self.drag_last = Some(self.cursor),
                        ElementState::Released => {
                            if self.drag_last.take().is_some() {
                                // Run one more animation step: with the drag
                                // over, the settle path dispatches a
                                // full-res frame of the final position.
                                self.animating = true;
                                self.redraw();
                            }
                        }
                    }
                }
            }

            // A drag that outlives focus loss would keep panning on the
            // next cursor move; drop it instead.
            WindowEvent::Focused(false) => {
                self.drag_last = None;
            }

            WindowEvent::MouseWheel { delta, .. } => {
                let Some(factor) = wheel_factor(delta) else {
                    return;
                };
                if self.window.is_some() {
                    // Zoom the *target*; the displayed view eases toward it,
                    // so successive notches compound while the glide runs.
                    self.zoom_target_at(factor, self.cursor.x, self.cursor.y);
                }
            }

            WindowEvent::KeyboardInput { event, .. } => {
                if event.state != ElementState::Pressed {
                    return;
                }
                // While the screenshot prompt is open, only its keys count:
                // Esc cancels instead of quitting, digits pick a size.
                if self.screenshot_prompt {
                    self.handle_screenshot_prompt(&event.logical_key, &event.physical_key);
                    return;
                }
                match &event.logical_key {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Named(NamedKey::ArrowLeft) => self.pan_target(-PAN_PX, 0.0),
                    Key::Named(NamedKey::ArrowRight) => self.pan_target(PAN_PX, 0.0),
                    Key::Named(NamedKey::ArrowUp) => self.pan_target(0.0, -PAN_PX),
                    Key::Named(NamedKey::ArrowDown) => self.pan_target(0.0, PAN_PX),
                    // Zoom keys: one wheel notch per press, about the window
                    // centre (the keyboard has no pointer to anchor to).
                    Key::Character(c) if key_zoom_factor(c.as_str()).is_some() => {
                        let factor = key_zoom_factor(c.as_str()).expect("guarded");
                        self.zoom_target_centre(factor);
                    }
                    // The numpad `+` / `-` keys report a character only with
                    // NumLock on; their physical keys are recognised too.
                    _ if is_numpad_zoom(&event.physical_key).is_some() => {
                        let factor = is_numpad_zoom(&event.physical_key).expect("guarded");
                        self.zoom_target_centre(factor);
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("r") => {
                        self.target = View::default();
                        self.begin_move();
                        self.update_title();
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("c") => {
                        // Random palette swap: new phase offsets, one new
                        // frame. No ease involved — the view doesn't move,
                        // so a plain dispatch renders it full-res unless a
                        // drag/zoom is already in flight (then it rides the
                        // moving divisor like any moving frame, and snaps
                        // sharp on settle). The drag blit can't copy the
                        // old colors over the swap: the presented frame's
                        // palette generation lags, which gates it off.
                        palette::randomize();
                        self.dispatch_job();
                        self.redraw();
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("a") => {
                        // Toggle the color cycle: the ramp phase advances by
                        // wall-clock dt, one full trip per CYCLE_PERIOD_S,
                        // freezing wherever the toggle stops it. The first dispatch goes out right
                        // away (`about_to_wait` paces the rest); a cycling
                        // job is never a drag blit (see `dispatch_job`).
                        self.cycling = !self.cycling;
                        self.cycle_last = Some(Instant::now());
                        self.cycle_dispatched_at = None;
                        self.dispatch_job();
                        self.redraw();
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("q") => event_loop.exit(),
                    Key::Character(c) if c.eq_ignore_ascii_case("s") => self.prompt_screenshot(),
                    _ => {}
                }
            }

            WindowEvent::RedrawRequested => {
                self.last_step = Some(Instant::now());
                let settled = self.step_animation();
                // The color cycle advances by wall-clock dt, so it runs at the
                // same speed whatever the frame cost is. It never sets
                // `animating` — the view doesn't move — so a running cycle
                // doesn't drag the moving-divisor machinery in. The phase
                // advances on every redraw so the ramp's speed never depends on
                // the throttle; the dispatch rides CYCLE_INTERVAL.
                let mut cycle_due = false;
                if self.cycling {
                    let now = Instant::now();
                    let dt = self
                        .cycle_last
                        .map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f64().min(0.1));
                    self.cycle_last = Some(now);
                    let period = palette::PALETTE_LUT as f64;
                    self.cycle_phase =
                        (self.cycle_phase + period / CYCLE_PERIOD_S * dt).rem_euclid(period);
                    palette::set_cycle_phase(self.cycle_phase);
                    cycle_due = self
                        .cycle_dispatched_at
                        .is_none_or(|t| now.saturating_duration_since(t) >= CYCLE_INTERVAL);
                    if cycle_due {
                        self.cycle_dispatched_at = Some(now);
                    }
                }
                // One job in flight at most: present anything ready first so
                // the gate opens, then dispatch this step's latest view (a
                // request while the worker is busy merely sets pending). The
                // settling frame dispatches too — at full resolution — so the
                // screen never keeps showing the last reduced-res moving
                // frame. A cycling frame dispatches on the throttle's due
                // frames only; an animating cycle still dispatches every step
                // through the animating term.
                self.present_ready();
                if self.animating || cycle_due || settled {
                    self.dispatch_job();
                }
                self.flush_pending_dispatch();
                if self.dump.is_some() {
                    self.dump_since.get_or_insert_with(Instant::now);
                    let due = self
                        .dump_start
                        .is_some_and(|s| s.elapsed() >= std::time::Duration::from_millis(800));
                    let timed_out = self
                        .dump_since
                        .is_some_and(|s| s.elapsed() >= DUMP_TIMEOUT);
                    let mut failure: Option<String> = None;
                    if due {
                        match self.dump_to_file() {
                            Ok(()) => event_loop.exit(),
                            Err(e) => {
                                self.dump_attempts += 1;
                                if self.dump_attempts >= DUMP_MAX_ATTEMPTS || timed_out {
                                    failure = Some(e);
                                }
                            }
                        }
                    } else if timed_out {
                        failure = Some(match self.dump_start {
                            Some(_) => "window did not settle before the dump timeout".into(),
                            None => "no frame was ever presented to the window".into(),
                        });
                    }
                    match failure {
                        // Unreadable window or bad output path: report and
                        // fail instead of spinning forever.
                        Some(e) => {
                            eprintln!("--dump failed: {e}");
                            std::process::exit(1);
                        }
                        // Not due yet (or the window isn't readable yet):
                        // keep pumping frames until the dump succeeds.
                        None => self.redraw(),
                    }
                }
            }

            _ => {}
        }
    }
}

/// A rayon pool of `threads` worker threads.
pub(crate) fn build_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("build rayon pool")
}

/// The pool size the next frame should run on, given how long the last one
/// took. `render_ms` was produced by `threads` pools, so `render_ms ·
/// threads` approximates the frame's total CPU work; spreading that over
/// the budget gives the thread count that would just fit it. The change is
/// gated by 2× hysteresis in both directions — a pool rebuild spawns or
/// joins threads, so the size should only move when the current one is
/// clearly too big (wasting cores) or clearly too small (missing budget).
fn adapt_pool(threads: usize, nproc: usize, render_ms: f64, budget_ms: f64) -> usize {
    let work_ms = render_ms * threads as f64;
    let desired = (work_ms / budget_ms.max(1.0)).ceil().clamp(2.0, nproc as f64) as usize;
    if desired >= threads * 2 || desired * 2 <= threads {
        desired
    } else {
        threads
    }
}

/// Copy `src` (sw×sh) into `dst` (dw×dh) with nearest-neighbour sampling;
/// a plain memcpy when the sizes already match.
pub(crate) fn blit_nearest(src: &[u32], dst: &mut [u32], sw: u32, sh: u32, dw: u32, dh: u32) {
    if sw == dw && sh == dh {
        dst.copy_from_slice(src);
        return;
    }
    // Exact integer upscale: each source pixel becomes a solid run of
    // `dx` identical destination pixels, so one source load feeds `dx`
    // stores instead of a gather (and a column-index load) per
    // destination pixel.
    if dw >= sw && dh >= sh && dw.is_multiple_of(sw) && dh.is_multiple_of(sh) {
        let dx = (dw / sw) as usize;
        let dyf = (dh / sh) as usize;
        for (dy, out) in dst.chunks_mut(dw as usize).enumerate() {
            let row = &src[(dy / dyf) * sw as usize..];
            for (run, &s) in out.chunks_exact_mut(dx).zip(row) {
                run.fill(s);
            }
        }
        return;
    }
    // General case (fractional or downscale): cache the destination-column
    // -> source-column map on the stack when it fits (no per-presentation
    // heap allocation), then gather one source row per destination row.
    // Wider destinations fall back to mapping on the fly with the same
    // exact floor(x*sw/dw) recurrence.
    const COL_MAP_CAP: usize = 4096;
    let sw_usize = sw as usize;
    let rows = dh as usize;
    let cols_n = dw as usize;
    if cols_n <= COL_MAP_CAP {
        let mut cols = [0u32; COL_MAP_CAP];
        let map = &mut cols[..cols_n];
        for (x, slot) in map.iter_mut().enumerate() {
            *slot = ((x as u64 * u64::from(sw)) / u64::from(dw)) as u32;
        }
        for dy in 0..rows {
            let sy = (dy * sh as usize) / rows;
            let row = &src[sy * sw_usize..sy * sw_usize + sw_usize];
            let out = &mut dst[dy * cols_n..dy * cols_n + cols_n];
            for (px, &sxi) in out.iter_mut().zip(map.iter()) {
                *px = row[sxi as usize];
            }
        }
    } else {
        let dw_u64 = u64::from(dw);
        let sw_u64 = u64::from(sw);
        for dy in 0..rows {
            let sy = (dy * sh as usize) / rows;
            let row = &src[sy * sw_usize..sy * sw_usize + sw_usize];
            let out = &mut dst[dy * cols_n..dy * cols_n + cols_n];
            let mut sx = 0usize;
            let mut rem = 0u64;
            for px in out.iter_mut() {
                *px = row[sx];
                rem += sw_u64;
                while rem >= dw_u64 {
                    rem -= dw_u64;
                    sx += 1;
                }
            }
        }
    }
}

/// The zoom factor of the numpad `+` / `-` physical keys (the same
/// notches as [`key_zoom_factor`]); `None` for any other key.
fn is_numpad_zoom(key: &PhysicalKey) -> Option<f64> {
    match key {
        PhysicalKey::Code(KeyCode::NumpadAdd) => Some(1.0 / ZOOM_STEP),
        PhysicalKey::Code(KeyCode::NumpadSubtract) => Some(ZOOM_STEP),
        _ => None,
    }
}

/// The zoom factor of a zoom key: `-` (or its shifted `_`) zooms out one
/// wheel notch, `=` (or `+`) zooms in — the same factor the wheel uses.
/// `None` for any other key.
fn key_zoom_factor(key: &str) -> Option<f64> {
    match key {
        "-" | "_" => Some(ZOOM_STEP),
        "=" | "+" => Some(1.0 / ZOOM_STEP),
        _ => None,
    }
}

/// Complex-plane units per moving-frame pixel: the reduced buffer must cover
/// the window's full extent in both axes (the same coverage rule as
/// [`screenshot_step`]), so use the larger of the width- and height-derived
/// steps. The width/height ratio comparison is overflow-safe exact integer
/// arithmetic. Width-dominant frames and exact ratio ties — full-res
/// (`rw=w, rh=h`) and exactly-divisible divisors — take the width branch
/// (`scale * w / rw`), preserving their pre-existing step bits bit-for-bit;
/// the height branch is only reached for previously-cropped height-dominant
/// non-divisible buffers and uses `scale * h / rh` (same op order as
/// `screenshot_step`'s height branch).
fn moving_step(scale: f64, win_w: u32, win_h: u32, rw: u32, rh: u32) -> f64 {
    let by_width = scale * win_w as f64 / rw as f64;
    let width_dominant =
        u64::from(win_w) * u64::from(rh) >= u64::from(win_h) * u64::from(rw);
    if width_dominant {
        by_width
    } else {
        scale * win_h as f64 / rh as f64
    }
}

/// Complex-plane units per screenshot pixel. The image covers at least the
/// window's extent in both directions, centred on the view: a window with a
/// wider aspect than the image's maps its width onto the image's width, a
/// taller one its height (so nothing on screen is cut off).
pub(crate) fn screenshot_step(scale: f64, win_w: u32, win_h: u32, img_w: u32, img_h: u32) -> f64 {
    let by_width = scale * win_w as f64 / img_w as f64;
    let by_height = scale * win_h as f64 / img_h as f64;
    by_width.max(by_height)
}

/// Clears the screenshot busy flag when dropped (the rendering thread's exit
/// guard, panic included).
struct ScreenshotBusy(Arc<AtomicBool>);

impl Drop for ScreenshotBusy {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// A screenshot and where it went.
struct Screenshot {
    path: PathBuf,
    width: u32,
    height: u32,
    bytes: u64,
}

impl std::fmt::Display for Screenshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}x{}, {:.1} MB", self.width, self.height, self.bytes as f64 / 1e6)
    }
}

/// Render `view` over a screenshot's extent and write the PNG: the frame
/// goes through the same renderer the window uses (so the colours are the
/// displayed mapping's), at the full size, into the home directory.
fn screenshot_file(view: &View, step: f64, resolution: ScreenshotResolution) -> Result<Screenshot, String> {
    let (width, height) = (resolution.width, resolution.height);
    let pixels = render_screenshot(view, step, width, height);
    let dir = user_dir();
    // The home directory normally exists; creating it is a cheap guard for
    // a stale/unusual $HOME or %USERPROFILE%.
    let _ = std::fs::create_dir_all(&dir);
    let path = screenshot_path(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        &dir,
    );
    write_png(&path, &pixels, width, height).map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    Ok(Screenshot { path, width, height, bytes })
}

/// The pixels of `view` over an image of `width × height` at `step` complex
/// units per pixel, centred on the view (`0x00RRGGBB`, row-major).
fn render_screenshot(view: &View, step: f64, width: u32, height: u32) -> Vec<u32> {
    let mut pixels = vec![0u32; (width * height) as usize];
    shade::render_extents(view, step, width, height, &mut pixels);
    pixels
}

/// The file a screenshot written now goes to: `zooman-<UTC stamp>.png`
/// under `dir`, `-2`, `-3`… appended while the name is taken.
fn screenshot_path(unix_secs: u64, dir: &Path) -> PathBuf {
    let stem = dir.join(format!("zooman-{}", utc_stamp(unix_secs)));
    (1..)
        .map(|n| {
            if n == 1 {
                stem.with_extension("png")
            } else {
                PathBuf::from(format!("{}-{n}.png", stem.display()))
            }
        })
        .find(|path| !path.exists())
        .expect("a free name")
}

/// A UTC timestamp `YYYYMMDD-HHMMSS` for a unix time (no calendar
/// dependency: the civil date from days since the epoch, Hinnant's method).
fn utc_stamp(unix_secs: u64) -> String {
    let (days, secs_of_day) = (unix_secs / 86400, unix_secs % 86400);
    let (year, month, day) = civil_from_days(days as i64);
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        secs_of_day / 3600,
        (secs_of_day % 3600) / 60,
        secs_of_day % 60
    )
}

/// The (year, month, day) of a day count since 1970-01-01.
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

/// Write `pixels` (`0x00RRGGBB`, row-major) as a PNG with full 8-bit RGB —
/// one byte per channel exactly as rendered, no palette quantisation, so the
/// image is lossless (PNG's deflate only removes redundancy). The encoder's
/// balanced setting costs a fraction of a second on its own thread for files
/// 13–50% smaller than the fast one (0.3–3.6 MB for a 6.4-megapixel frame).
fn write_png(path: &Path, pixels: &[u32], width: u32, height: u32) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Balanced);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    let mut rgb = Vec::with_capacity(pixels.len() * 3);
    for &p in pixels {
        rgb.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
    }
    writer.write_image_data(&rgb).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(())
}

/// Map a wheel delta to a zoom factor: < 1 zooms in, > 1 zooms out.
fn wheel_factor(delta: MouseScrollDelta) -> Option<f64> {
    match delta {
        MouseScrollDelta::LineDelta(_, y) => {
            if y > 0.0 {
                Some(1.0 / ZOOM_STEP)
            } else if y < 0.0 {
                Some(ZOOM_STEP)
            } else {
                None
            }
        }
        MouseScrollDelta::PixelDelta(pos) => {
            let y = pos.y;
            if y != 0.0 {
                Some((-y * 0.004).exp())
            } else {
                None
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--bench") {
        return bench::run(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("--profile") {
        return profile();
    }
    let mut app = App::default();
    if args.iter().any(|a| a == "--last") {
        let last_view_file = last_view_file();
        match std::fs::read_to_string(&last_view_file).ok().and_then(|t| parse_handoff(&t)) {
            Some(view) => {
                app.view = view.clone();
                app.target = view;
            }
            None => eprintln!(
                "--last: no readable view in {}; starting from the default view",
                last_view_file.display()
            ),
        }
    }
    if args.first().map(String::as_str) == Some("--dump") {
        if let Some(path) = args.get(1) {
            app.dump = Some(std::path::PathBuf::from(path));
        }
    }
    let event_loop = EventLoop::<FrameReady>::with_user_event().build()?;
    app.spawn_render_worker(event_loop.create_proxy());
    event_loop.run_app(&mut app)?;
    Ok(())
}

/// Headless smoke/performance check: render a few frames and report timings.
/// Run with `cargo run --release -- --profile`.
///
/// Each reported frame gets the probes' treatment, not the single render
/// this used to print: one warm render, then `RENDER_REPS` of them, taking
/// min and median. On this box's 24-thread P+E machine the P/E-migration
/// variance is 3–5× frame to frame (the same binary measured 1.7 ms and
/// 6 ms on the 1e-12 frame in one session — the sa_resweep finding), and
/// a single render hides that instead of showing it. The shape is
/// per-frame min-of-N + median like `sa_debug`'s, *not* cross-frame
/// interleaving — sa_resweep's interleave is for columns that are the
/// same render six ways; profile()'s rows are different views, and each
/// row's N renders run back-to-back on one view, which is the unit being
/// measured. The spread (min/med) is the point: the noise stays visible.
/// The direct-path column stays min-of-3 — it's the slow reference, and
/// its variance moves the ratio second-order.
fn profile() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashSet;
    use std::time::Instant;

    use crate::fxn::frac_for_scale;

    const W: u32 = 1280;
    const H: u32 = 720;
    const RENDER_REPS: usize = 21;
    let mut buf = vec![0u32; (W * H) as usize];

    /// Warm render, then `RENDER_REPS` timed renders; `(min ms, median ms)`.
    fn timed_renders(view: &View, buf: &mut [u32]) -> (f64, f64) {
        shade::render(view, W, H, buf); // warm: page cache, LUT bake, cores placed
        let mut times = Vec::with_capacity(RENDER_REPS);
        for _ in 0..RENDER_REPS {
            let t0 = Instant::now();
            shade::render(view, W, H, buf);
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        (times[0], times[RENDER_REPS / 2])
    }

    fn report(label: &str, view: &View, buf: &[u32], min_ms: f64, med_ms: f64) {
        let colors: HashSet<u32> = buf.iter().copied().collect();
        println!(
            "{label:<28} min {:>6.2} / med {:>6.2} ms   depth {:>4.1}   max_iter {:>4}   \
             {} colors",
            min_ms,
            med_ms,
            view.depth(),
            view.max_iter(),
            colors.len()
        );
    }

    /// Re-render the same view through the direct fixed-point path (min
    /// of 3 — the slow reference, variance matters less) and report the
    /// speedup against the perturbed render's min and how many pixels
    /// differ from it.
    fn report_direct(view: &View, perturbed: &[u32], pert_min_ms: f64) {
        let mut direct = vec![0u32; perturbed.len()];
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            shade::render_direct(view, W, H, &mut direct);
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let differing = perturbed.iter().zip(&direct).filter(|(a, b)| a != b).count();
        println!(
            "{:<28} {:>6.2} ms   {:.1}x faster · {} px differ",
            "  (vs direct, min-of-3)",
            best,
            best / pert_min_ms,
            differing
        );
        let mut orbit = ReferenceOrbitN::new();
        orbit.build_into(
            &view.center_re,
            &view.center_im,
            view.max_iter(),
            frac_for_scale(view.scale),
        );
        if !orbit.perturbed() {
            println!(
                "  note: center orbit escaped at step {}; pixels living past it fall back to direct iteration",
                orbit.wild_from
            );
        }
    }

    let mut view = View::default();
    let (pert_ms, pert_med) = timed_renders(&view, &mut buf);
    report("initial view", &view, &buf, pert_ms, pert_med);
    {
        let (esc, inter, fb) = shade::perturbation_stats();
        println!(
            "  outcomes: {} escaped · {} interior · {} fell back to direct",
            esc, inter, fb
        );
    }
    report_direct(&view, &buf, pert_ms);

    // 40 wheel notches toward the "triple spiral" boundary point. The
    // non-reported notches keep their plain render — the frame stays live
    // on its way down, as before; the reported ones take the timed block.
    for notch in 1..=40 {
        view.zoom_at(1.0 / ZOOM_STEP, 353.0, 360.0, W, H);
        if notch % 10 == 0 {
            let (min_ms, med_ms) = timed_renders(&view, &mut buf);
            report(&format!("after {notch} zoom notches"), &view, &buf, min_ms, med_ms);
        } else {
            shade::render(&view, W, H, &mut buf);
        }
    }

    // Deep-zoom stress frames at the "triple spiral" target.
    shade::perturbation_stats(); // discard counts accumulated above
    for exp in [12i32, 18, 24] {
        view = View::new(-1.749_438_805_518_34, 6e-16, 10f64.powi(-exp));
        let (pert_ms, pert_med) = timed_renders(&view, &mut buf);
        let (esc, inter, fb) = shade::perturbation_stats();
        report(&format!("triple spiral, scale 1e-{exp}"), &view, &buf, pert_ms, pert_med);
        println!(
            "  outcomes: {} escaped · {} interior · {} fell back to direct",
            esc, inter, fb
        );
        report_direct(&view, &buf, pert_ms);
    }

    // Deep interior frame: period-2 bulb, every pixel interior. The direct
    // path burns the full budget per pixel; period detection ends each orbit
    // within a few steps.
    view = View::new(-1.0, 0.0, 1e-15);
    shade::perturbation_stats();
    let (pert_ms, pert_med) = timed_renders(&view, &mut buf);
    let (esc, inter, fb) = shade::perturbation_stats();
    report("period-2 bulb, scale 1e-15", &view, &buf, pert_ms, pert_med);
    println!(
        "  outcomes: {} escaped · {} interior · {} fell back to direct",
        esc, inter, fb
    );
    report_direct(&view, &buf, pert_ms);

    Ok(())
}

#[cfg(test)]
mod sim_tests {
    use super::*;
    use crate::view::View;

    fn chan_diff(a: u32, b: u32) -> u32 {
        (a >> 16 & 0xFF)
            .abs_diff(b >> 16 & 0xFF)
            .max((a >> 8 & 0xFF).abs_diff(b >> 8 & 0xFF))
            .max((a & 0xFF).abs_diff(b & 0xFF))
    }

    /// `render` on a smaller buffer is a centre *crop* of the plane at the
    /// view's own step — not a downscale. That mapping is what made the old
    /// reduced-res moving frames look magnified once the blit stretched them
    /// back over the window; the fix routes reduced jobs through
    /// `render_extents` with a correspondingly larger step instead.
    #[test]
    fn reduced_render_is_a_centre_crop() {
        let (w, h) = (1280u32, 720u32);
        let mut view = View::default();
        for _ in 0..7 {
            view.zoom_at(1.0 / ZOOM_STEP, 900.0, 200.0, w, h);
        }
        // The two renders must see one palette: the flag lock also
        // serialises the tests that swap the global palette override.
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut full = vec![0u32; (w * h) as usize];
        let mut half = vec![0u32; ((w / 2) * (h / 2)) as usize];
        shade::render(&view, w, h, &mut full);
        shade::render(&view, w / 2, h / 2, &mut half);
        let mut crop = 0usize;
        let n = ((w / 2) * (h / 2)) as usize;
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                let p = half[(y * (w / 2) + x) as usize];
                if chan_diff(p, full[((y + h / 4) * w + x + w / 4) as usize]) < 16 {
                    crop += 1;
                }
            }
        }
        let frac = crop as f64 / n as f64;
        assert!(
            frac > 0.99,
            "centre-crop mapping matched only {:.2}% of pixels",
            frac * 100.0
        );
    }

    /// Crop-fix regression: a d=2 moving frame must cover the view's full
    /// extent, not a centre crop — each reduced pixel has to agree with the
    /// full-res pixel on its sample point (2x, 2y). Under the old bug the
    /// reduced frame showed the centre quarter magnified 2x, which would
    /// match here only at a single pixel. (The blit then nearest-neighbour
    /// upscales it; odd full-res pixels are legitimately absent from it.)
    #[test]
    fn moving_frame_covers_full_extent() {
        let (w, h) = (1280u32, 720u32);
        let mut view = View::default();
        for _ in 0..7 {
            view.zoom_at(1.0 / ZOOM_STEP, 900.0, 200.0, w, h);
        }
        let (rw, rh) = (w / 2, h / 2);
        let step = moving_step(view.scale, w, h, rw, rh);
        // The two renders must see one palette (see the centre-crop test).
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut full = vec![0u32; (w * h) as usize];
        let mut half = vec![0u32; (rw * rh) as usize];
        shade::render(&view, w, h, &mut full);
        shade::render_extents(&view, step, rw, rh, &mut half);
        let mut near = 0usize;
        let n = (rw * rh) as usize;
        for y in 0..rh as usize {
            for x in 0..rw as usize {
                let p = half[y * rw as usize + x];
                let q = full[(2 * y) * w as usize + 2 * x];
                if chan_diff(p, q) <= 2 {
                    near += 1;
                }
            }
        }
        let frac = near as f64 / n as f64;
        assert!(
            frac > 0.999,
            "reduced frame matched the full-res sample grid on only {:.3}%",
            frac * 100.0
        );
    }

    /// Settle-dispatch and anchor-preserving-ease regression: mimic the app
    /// loop (ease at 1/60 per frame, one job dispatched per frame while
    /// animating plus one on the settling frame at full res) and check
    /// (a) the complex point under the cursor stays pinned throughout the
    /// glide, and (b) the last dispatched job is the full-res target view —
    /// the screen ends on `render(target)`, not a stale reduced frame.
    #[test]
    fn settle_dispatches_full_res_target() {
        let (w, h) = (1280u32, 720u32);
        let (cx, cy) = (900.0f64, 200.0f64);
        let mut target = View::default();
        target.zoom_at(1.0 / ZOOM_STEP, cx, cy, w, h);
        let anchor = target.point_at(cx, cy, w, h);
        let mut view = View::default();
        let mut animating = true;
        let mut max_dev = 0.0f64;
        let mut last: Option<(View, f64, u32, u32)> = None;
        let mut frames = 0u32;
        while animating {
            frames += 1;
            let settled = ease_step(&mut view, &target, 1.0 / 60.0);
            if settled {
                view = target.clone();
                animating = false;
            }
            // --- Screen position of the anchor under the current view ---
            let sx = anchor.0.sub(&view.center_re).to_f64() / view.scale + w as f64 * 0.5;
            let sy = h as f64 * 0.5 - anchor.1.sub(&view.center_im).to_f64() / view.scale;
            max_dev = max_dev.max((sx - cx).hypot(sy - cy));
            // --- RedrawRequested: dispatch while animating, and on settle ---
            if animating || settled {
                let (rw, rh) = if animating {
                    (w.div_ceil(MOVE_DIV), h.div_ceil(MOVE_DIV))
                } else {
                    (w, h)
                };
                let step = moving_step(view.scale, w, h, rw, rh);
                last = Some((view.clone(), step, rw, rh));
            }
            assert!(frames < 500);
        }
        assert!(max_dev < 0.5, "anchor drifted {:.2}px from the cursor", max_dev);
        let (view, step, rw, rh) = last.expect("no job was ever dispatched");
        assert!((rw, rh) == (w, h), "settle frame dispatched at {}x{}", rw, rh);
        assert_eq!(step, target.scale);
        assert_eq!(view.scale, target.scale);
        // The settle job's frame is exactly `render(target)`. Under the
        // flag lock: this test renders without flipping any flag, but a
        // concurrently running flag-flipping test (simd/shade) must not
        // change the path *between* the two renders.
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut a = vec![0u32; (w * h) as usize];
        let mut b = vec![0u32; (w * h) as usize];
        shade::render_extents(&view, step, rw, rh, &mut a);
        shade::render(&target, w, h, &mut b);
        assert_eq!(a, b, "settle frame differs from render(target)");
    }
}

#[cfg(test)]
mod app_tests {
    use super::*;

    /// Restores process-global palette/cycle state when a test unwinds, so a
    /// failed assertion cannot leak a phase or override into its neighbours.
    struct AppTestGlobals;
    impl Drop for AppTestGlobals {
        fn drop(&mut self) {
            crate::palette::set_cycle_phase(0.0);
            crate::palette::reset_palette();
        }
    }

    /// Simulate the worker returning a dispatched job: render it through the
    /// same `render_job` path as the worker thread and wrap it as a `Frame`.
    /// `work_ms` is the actual measured test-render time (the EMA plumbing
    /// consumes it; tests never assert timing).
    fn frame_from_job(
        mut job: Job,
        pool: &rayon::ThreadPool,
        orbit: &mut ReferenceOrbitN,
    ) -> Frame {
        let t0 = Instant::now();
        let meta = render_job(&mut job, pool, orbit);
        let work_ms = t0.elapsed().as_secs_f64() * 1e3;
        Frame {
            buf: std::mem::take(&mut job.buf),
            width: job.width,
            height: job.height,
            work_ms,
            view: job.view,
            step: job.step,
            palette_gen: meta.palette_gen,
            meta,
            prev: job.prev.take(),
        }
    }

    /// Heap allocation identity of a pixel buffer: pointer + capacity (the
    /// length changes across reduced/full divisor flips, the allocation does
    /// not when it is merely recycled).
    fn buf_identity(buf: &Vec<u32>) -> (usize, usize) {
        (buf.as_ptr() as usize, buf.capacity())
    }

    fn same_view(a: &View, b: &View) -> bool {
        a.center_re == b.center_re
            && a.center_im == b.center_im
            && a.scale.to_bits() == b.scale.to_bits()
    }

    /// Dispatch-only tests don't render queued jobs; pretend the job returned.
    fn finish_in_flight(app: &mut App) {
        app.job_in_flight = false;
        app.dispatch_pending = false;
    }

    /// Reference mapping: dst[y][x] = src[floor(y*sh/dh)][floor(x*sw/dw)].
    /// Computed in u64 so large odd sizes cannot overflow the coordinate
    /// product; the nearest mapping is exact floor ratio for every size.
    fn blit_reference(src: &[u32], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u32> {
        (0..dh)
            .flat_map(|y| {
                (0..dw).map(move |x| {
                    let sx = (u64::from(x) * u64::from(sw) / u64::from(dw)) as usize;
                    let sy = (u64::from(y) * u64::from(sh) / u64::from(dh)) as usize;
                    src[sy * sw as usize + sx]
                })
            })
            .collect()
    }

    #[test]
    fn blit_nearest_matches_reference() {
        // Small sources against every branch and fractional/odd aspect:
        // integer upscales (fast path), mixed fractional, downscale, 1-pixel
        // dimensions, same-size memcpy, and odd destination widths/heights.
        let small_destinations = [
            (1u32, 1u32),
            (2, 2),
            (3, 1),
            (1, 5),
            (7, 5),
            (10, 6),
            (13, 4),
            (19, 11),
            (31, 17),
            (33, 21),
            (64, 36),
            (127, 73),
            (191, 107),
            (20, 3),
            (5, 6),
            (3, 3),
            (5, 3),
            // Wider than the stack map: exercises the on-the-fly fallback.
            (4097, 3),
        ];
        for (sw, sh) in [(1u32, 1u32), (2, 3), (5, 3), (17, 13), (64, 33)] {
            let src: Vec<u32> = (0..sw * sh).map(|i| i.wrapping_mul(2654435761)).collect();
            for (dw, dh) in small_destinations {
                let mut dst = vec![0u32; (dw * dh) as usize];
                blit_nearest(&src, &mut dst, sw, sh, dw, dh);
                assert_eq!(
                    dst,
                    blit_reference(&src, sw, sh, dw, dh),
                    "mismatch {sw}x{sh} -> {dw}x{dh}"
                );
            }
        }
        // Real framebuffer sizes and odd aspect ratios, including the odd
        // upscale (640x360 -> 1279x721) that takes the general path.
        let large_destinations = [
            (127u32, 73u32),
            (639, 361),
            (640, 360),
            (641, 359),
            (1279, 721),
            (1280, 720),
        ];
        for (sw, sh) in [(320u32, 180u32), (640, 360), (1279, 721)] {
            let src: Vec<u32> = (0..sw * sh).map(|i| i.wrapping_mul(2654435761)).collect();
            for (dw, dh) in large_destinations {
                let mut dst = vec![0u32; (dw * dh) as usize];
                blit_nearest(&src, &mut dst, sw, sh, dw, dh);
                assert_eq!(
                    dst,
                    blit_reference(&src, sw, sh, dw, dh),
                    "mismatch {sw}x{sh} -> {dw}x{dh}"
                );
            }
        }
    }

    /// The hysteresis band keeps the divisor stable around the budget: a
    /// timing that wobbles across it must not flip between full and half
    /// resolution frame to frame.
    #[test]
    fn moving_div_has_hysteresis() {
        let mut app = App::default();
        assert_eq!(app.moving_div(), MOVE_DIV, "uninitialised divisor reads as MOVE_DIV");

        // Fast machine: refine to full resolution.
        app.render_ms_ema = Some(5.0);
        app.update_moving_div();
        assert_eq!(app.moving_div(), 1);

        // Borderline wobble around the 10 ms budget: stays on one divisor.
        for e in [11.0, 9.5, 10.5, 9.8, 12.0] {
            app.render_ms_ema = Some(e);
            app.update_moving_div();
            assert_eq!(app.moving_div(), 1, "divisor flipped at ema = {}", e);
        }

        // Clearly missing the budget: coarsen, and all the way to 1/4 when
        // even 1/2 doesn't fit.
        app.render_ms_ema = Some(15.0);
        app.update_moving_div();
        assert_eq!(app.moving_div(), 2);
        // 1/2 resolution is a quarter of the pixels: 40 ms becomes ~10 ms.
        app.render_ms_ema = Some(40.0);
        app.update_moving_div();
        assert_eq!(app.moving_div(), 2);
        app.render_ms_ema = Some(100.0);
        app.update_moving_div();
        assert_eq!(app.moving_div(), 4);

        // Recovering: a small normalised time refines again (no stuck blur).
        app.render_ms_ema = Some(20.0);
        app.update_moving_div();
        assert_eq!(app.moving_div(), 2);
        app.render_ms_ema = Some(6.0);
        app.update_moving_div();
        assert_eq!(app.moving_div(), 1);
    }

    /// Zooms and pans settle at every scale the viewer allows, down to the
    /// smallest f64, and end exactly on the target.
    #[test]
    fn the_view_settles_at_any_depth() {
        for scale in [1e-5, 1e-100, 1e-161, 1e-162, 1e-200, 1e-300, 1e-310, 1e-318, 5e-323] {
            let start = View::new(-0.6, 0.0, scale);
            let zoomed = |factor: f64, x: f64| {
                let mut v = start.clone();
                v.zoom_at(factor, x, 200.0, 1280, 720);
                v
            };
            let mut panned = start.clone();
            panned.pan(PAN_PX, -PAN_PX);
            for (what, target) in [
                ("zoom in", zoomed(1.0 / ZOOM_STEP, 640.0)),
                ("zoom in at the pointer", zoomed(1.0 / ZOOM_STEP, 200.0)),
                ("zoom out at the pointer", zoomed(ZOOM_STEP, 200.0)),
                ("pan", panned),
            ] {
                let mut view = start.clone();
                let steps = (1..=100).find(|_| ease_step(&mut view, &target, 1.0 / 60.0));
                assert!(steps.is_some(), "{what} at scale {scale:e} never settled");
            }
        }
    }

    /// Steps are paced rather than run back to back: nothing is due while the
    /// app is idle, a moving view steps at [`STEP_INTERVAL`], and a color
    /// cycle on its own wakes only for its own frames.
    #[test]
    fn steps_are_paced() {
        let now = Instant::now();
        let mut app = App::default();
        assert_eq!(app.next_step(now), None, "idle");

        app.begin_move();
        assert_eq!(app.next_step(now), Some(now), "a move starts at once");
        app.last_step = Some(now);
        assert_eq!(app.next_step(now), Some(now + STEP_INTERVAL));
        app.begin_move();
        assert_eq!(app.next_step(now), Some(now + STEP_INTERVAL), "more input doesn't step sooner");

        app.cycling = true;
        app.cycle_dispatched_at = Some(now);
        assert_eq!(app.next_step(now), Some(now + STEP_INTERVAL));
        app.animating = false;
        assert_eq!(app.next_step(now), Some(now + CYCLE_INTERVAL));
    }

    /// The pool size the worker converges on: frames whose CPU work fits the
    /// budget on fewer threads shrink the pool (with the 2× gate), heavy
    /// frames grow it back toward the core count, and borderline sizes don't
    /// churn the pool at all.
    #[test]
    fn adapt_pool_fits_budget_with_hysteresis() {
        // 2 ms on 24 threads ≈ 48 ms of CPU work → 5 threads fit a 10 ms
        // budget, and the shrink gate accepts it.
        assert_eq!(adapt_pool(24, 24, 2.0, 10.0), 5);
        // Running there: ~9.6 ms per frame at 5 threads stays put.
        assert_eq!(adapt_pool(5, 24, 9.6, 10.0), 5);
        // Tiny frames floor at 2 threads, never 0.
        assert_eq!(adapt_pool(4, 24, 0.5, 10.0), 2);
        // A heavy frame (≈200 ms of work) grows the pool.
        assert_eq!(adapt_pool(5, 24, 40.0, 10.0), 20);
        assert_eq!(adapt_pool(4, 24, 100.0, 10.0), 24, "capped at the core count");
        // Within 2× of the current size: no churn.
        assert_eq!(adapt_pool(7, 24, 5.0, 10.0), 7);
        assert_eq!(adapt_pool(4, 24, 10.0, 10.0), 4);
    }

    /// The drag-blit gate: a pure whole-pixel pan of the presented frame
    /// qualifies (with the `new(x, y) = old(x + dx, y − dy)` offset); a
    /// zoom, a sub-pixel nudge, a size or step mismatch, or a shift of a
    /// whole frame or more all fall back to a full render.
    #[test]
    fn blit_offset_gates_the_pan() {
        // The presented frames are stamped with the palette generation;
        // the flag lock keeps a concurrently running palette swap from
        // orphaning them mid-test.
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut app = App::default();
        let (w, h) = (128u32, 72u32);
        let step = app.view.scale;
        let present = |app: &mut App| {
            app.presented = Some(Presented {
                view: app.view.clone(),
                step,
                width: w,
                height: h,
                palette_gen: palette::palette_gen(),
                meta: shade::RenderMeta::default(),
                buf: vec![0; (w * h) as usize],
            });
        };
        assert_eq!(app.blit_offset(w, h, step), None, "no presented frame");
        present(&mut app);
        assert_eq!(app.blit_offset(w, h, step), Some((0, 0)), "identity pan");
        // Pure pans: View::pan moves the centre by (dpx · scale, −dpy ·
        // scale), so dx = dpx and dy = −dpy.
        let mut panned = app.view.clone();
        panned.pan(5.0, -3.0);
        app.view = panned;
        assert_eq!(app.blit_offset(w, h, step), Some((5, 3)));
        // Sub-pixel nudge: not a whole number of pixels.
        let mut nudged = app.view.clone();
        nudged.pan(0.4, 0.0);
        app.view = nudged;
        assert_eq!(app.blit_offset(w, h, step), None);
        // A whole frame or more: the strips would cover the frame.
        let mut far = app.view.clone();
        far.pan(w as f64, 0.0);
        app.view = far;
        assert_eq!(app.blit_offset(w, h, step), None);
        // Step (or size) mismatch — a divisor flip or a resize.
        app.view = app.target.clone();
        assert_eq!(app.blit_offset(w, h, step * 2.0), None);
        assert_eq!(app.blit_offset(w / 2, h / 2, step), None);
        // A zoom changes the step with it — the job's own (new) step no
        // longer matches the presented frame's.
        app.view.zoom_at(0.5, 64.0, 36.0, w, h);
        assert_eq!(app.blit_offset(w, h, app.view.scale), None);
    }

    /// Dispatch hands the presented frame's pixels to the job when the view
    /// is a pure pan of it, and leaves them on screen otherwise; the job's
    /// blit offset follows the `new(x, y) = old(x + dx, y − dy)` mapping.
    #[test]
    fn dispatch_claims_the_presented_frame_for_a_pan() {
        // As `blit_offset_gates_the_pan`: the presented stamp and the
        // dispatched job's generation must come from one world state.
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut app = App::default();
        let (job_tx, job_rx) = mpsc::channel();
        app.tx = Some(job_tx);
        app.size = PhysicalSize::new(128, 72);
        let step = app.view.scale;
        app.presented = Some(Presented {
            view: app.view.clone(),
            step,
            width: 128,
            height: 72,
            palette_gen: palette::palette_gen(),
            meta: shade::RenderMeta::default(),
            buf: vec![7; (128 * 72) as usize],
        });
        let mut panned = app.view.clone();
        panned.pan(4.0, 2.0);
        app.view = panned;
        app.dispatch_job();
        let job = job_rx.recv().expect("a job");
        assert_eq!(job.blit, Some((4, -2)));
        assert_eq!(job.prev, Some(vec![7; (128 * 72) as usize]));
        assert!(app.presented.is_none(), "the presented buffer rode the job");
        assert!(app.job_in_flight);
        finish_in_flight(&mut app);

        // Not a pan: a fresh presented frame stays on screen when the job
        // zooms (its step no longer matches).
        app.presented = Some(Presented {
            view: app.view.clone(),
            step,
            width: 128,
            height: 72,
            palette_gen: palette::palette_gen(),
            meta: shade::RenderMeta::default(),
            buf: vec![7; (128 * 72) as usize],
        });
        let mut zoomed = app.view.clone();
        zoomed.zoom_at(0.5, 64.0, 36.0, 128, 72);
        app.view = zoomed;
        app.dispatch_job();
        let job = job_rx.recv().expect("a job");
        assert_eq!(job.blit, None);
        assert!(job.prev.is_none());
        assert!(app.presented.is_some(), "the presented frame stayed put");
    }

    /// The palette generation gates the drag blit: after [`palette::randomize`],
    /// the presented frame's pixels carry the previous gradient, so even an
    /// identity pan — the view never moved, which is exactly the shape a
    /// zero-offset blit loves — must re-render. Once the recolored job's
    /// frame is presented, blitting resumes. The override is
    /// process-global, so the flag lock serialises the swap against the
    /// render tests that build palettes, and the reset happens before the
    /// assertions so a panic doesn't leak it.
    #[test]
    fn a_recolored_palette_rejects_the_drag_blit() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut app = App::default();
        let (w, h) = (128u32, 72u32);
        let step = app.view.scale;
        let present = |app: &mut App, gen: u64| {
            app.presented = Some(Presented {
                view: app.view.clone(),
                step,
                width: w,
                height: h,
                palette_gen: gen,
                meta: shade::RenderMeta::default(),
                buf: vec![0; (w * h) as usize],
            });
        };
        present(&mut app, palette::palette_gen());
        let identity = app.blit_offset(w, h, step);
        let gen = palette::randomize();
        let stale = app.blit_offset(w, h, step);
        present(&mut app, gen);
        let fresh = app.blit_offset(w, h, step);
        palette::reset_palette();
        assert_eq!(identity, Some((0, 0)), "the presented frame blits before the swap");
        assert_eq!(stale, None, "the swap orphaned the presented colors");
        assert_eq!(fresh, Some((0, 0)), "the recolored frame blits again");
    }

    /// Regression (P2.8): a moving reduced job must cover the view's extent
    /// in BOTH axes. With `w = 5, h = 4, d = 2` the reduced buffer is
    /// `ceil(5/2) x ceil(4/2) = 3 x 2`; deriving `step` from the width alone
    /// (`scale * 5/3`) gives a vertical span of only `2 * 5/3 * scale =
    /// 10/3 * scale < 4 * scale`, cropping the bottom of the window. The
    /// step must be `scale * max(w/rw, h/rh)`, like `screenshot_step`.
    #[test]
    fn odd_reduced_moving_job_covers_full_extent() {
        let mut app = App::default();
        let (job_tx, job_rx) = mpsc::channel();
        app.tx = Some(job_tx);
        app.size = PhysicalSize::new(5, 4);
        app.moving_div = 2;
        app.animating = true;
        app.dispatch_job();
        let job = job_rx.recv().expect("a reduced moving job");
        assert_eq!((job.width, job.height), (3, 2), "ceil(5/2) x ceil(4/2)");

        let scale = app.view.scale;
        let want_step = scale * (5.0f64 / 3.0).max(4.0f64 / 2.0);
        let tol = want_step * 4.0 * f64::EPSILON;
        assert!(
            (job.step - want_step).abs() <= tol,
            "step {} differs from max-extent step {}",
            job.step,
            want_step
        );
        assert!(
            job.step * job.width as f64 >= scale * 5.0,
            "reduced frame covers {:.6e} horizontally, needs {:.6e}",
            job.step * job.width as f64,
            scale * 5.0
        );
        assert!(
            job.step * job.height as f64 >= scale * 4.0,
            "reduced frame covers {:.6e} vertically, needs {:.6e} (cropped)",
            job.step * job.height as f64,
            scale * 4.0
        );
        // No vertical crop: the reduced top sample reaches the window top,
        // and its nominal bottom edge reaches the window bottom.
        let top_reduced = job.height as f64 * 0.5 * job.step;
        let bottom_reduced = -top_reduced;
        let top_window = 4.0 * 0.5 * scale;
        assert!(
            top_reduced >= top_window - tol,
            "reduced top {top_reduced:.6e} below window top {top_window:.6e}"
        );
        assert!(
            bottom_reduced <= -top_window + tol,
            "reduced bottom {bottom_reduced:.6e} above window bottom {:.6e}",
            -top_window
        );
    }

    /// Active guard for the extent rule on exactly divisible (even) sizes,
    /// where width-only and max-extent steps coincide today. Ensures the P2.8
    /// fix keeps the common moving-frame geometry unchanged.
    #[test]
    fn reduced_job_geometry_covers_extent_for_divisible_sizes() {
        for &(w, h, d) in &[(128u32, 72u32, 2u32), (320, 180, 4)] {
            let mut app = App::default();
            let (job_tx, job_rx) = mpsc::channel();
            app.tx = Some(job_tx);
            app.size = PhysicalSize::new(w, h);
            app.moving_div = d;
            app.animating = true;
            app.dispatch_job();
            let job = job_rx.recv().expect("a reduced moving job");
            assert_eq!((job.width, job.height), (w / d, h / d));
            let scale = app.view.scale;
            let want = scale * (w as f64 / job.width as f64).max(h as f64 / job.height as f64);
            assert!((job.step - want).abs() <= want * 1e-12);
            assert!(job.step * job.width as f64 >= scale * w as f64);
            assert!(job.step * job.height as f64 >= scale * h as f64);
        }
    }

    /// P2.8 geometry matrix across odd/non-divisible, width- and
    /// height-dominant, tall, realistic-desktop, divisible and full-res sizes.
    /// Checks the max-extent rule and both-axis coverage for zoom animation
    /// and drag motion; width-dominant/tied cases (full-res, exact-divisible,
    /// 7x5, 1279x721) must keep the old width-derived step bits exactly, while
    /// height-dominant cases are exactly the ones the old width-only rule
    /// cropped vertically.
    #[test]
    fn moving_step_geometry_covers_both_axes_and_preserves_unchanged_cases() {
        let scale = View::default().scale;
        let dispatch = |w: u32, h: u32, d: u32, drag: bool| -> Job {
            let mut app = App::default();
            let (job_tx, job_rx) = mpsc::channel();
            app.tx = Some(job_tx);
            app.size = PhysicalSize::new(w, h);
            app.moving_div = d;
            if drag {
                app.drag_last = Some(PhysicalPosition::new(0.0, 0.0));
            } else {
                app.animating = true;
            }
            app.dispatch_job();
            job_rx.recv().expect("a moving job")
        };
        let cases = [
            (5u32, 4u32, 2u32),   // height-dominant, cropped by width-only rule
            (5, 4, 4),            // height-dominant, ceil -> 2x1
            (7, 5, 2),            // width-dominant, unchanged
            (63, 48, 2),          // height-dominant realistic odd width
            (1279, 720, 2),       // height-dominant, one row short before fix
            (1279, 721, 2),       // width-dominant odd width/height
            (721, 1279, 2),       // tall height-dominant
            (1280, 720, 2),       // exactly divisible
            (1279, 721, 1),       // full-res
        ];
        for &(w, h, d) in &cases {
            let rw = w.div_ceil(d);
            let rh = h.div_ceil(d);
            let anim = dispatch(w, h, d, false);
            let drag = dispatch(w, h, d, true);
            for job in [&anim, &drag] {
                assert_eq!((job.width, job.height), (rw, rh), "{w}x{h} d={d}");
                let want = scale * (w as f64 / rw as f64).max(h as f64 / rh as f64);
                let tol = want * 4.0 * f64::EPSILON;
                assert!(
                    (job.step - want).abs() <= tol,
                    "{w}x{h} d={d}: step {} != max-extent {}",
                    job.step,
                    want
                );
                assert!(job.step * rw as f64 >= scale * w as f64 - tol);
                assert!(job.step * rh as f64 >= scale * h as f64 - tol);
                let top_reduced = rh as f64 * 0.5 * job.step;
                let top_window = h as f64 * 0.5 * scale;
                assert!(top_reduced >= top_window - tol, "{w}x{h} d={d}: top cropped");
                assert!(-top_reduced <= -top_window + tol, "{w}x{h} d={d}: bottom cropped");

                let old_width_step = scale * w as f64 / rw as f64;
                let width_dominant =
                    u64::from(w) * u64::from(rh) >= u64::from(h) * u64::from(rw);
                if width_dominant {
                    assert_eq!(
                        job.step.to_bits(),
                        old_width_step.to_bits(),
                        "{w}x{h} d={d}: previously-covering frame changed step bits"
                    );
                } else {
                    assert_eq!(
                        job.step.to_bits(),
                        (scale * h as f64 / rh as f64).to_bits(),
                        "{w}x{h} d={d}: height branch mismatch"
                    );
                    assert!(
                        old_width_step * (rh as f64) < scale * h as f64 - tol,
                        "{w}x{h} d={d}: old width-only step unexpectedly covered height"
                    );
                }
            }
            assert_eq!(
                (anim.step.to_bits(), anim.width, anim.height),
                (drag.step.to_bits(), drag.width, drag.height),
                "{w}x{h} d={d}: drag and zoom moving geometry diverged"
            );
        }
    }

    /// P2.8 framing/correspondence check on odd reduced frames: the job's
    /// pixels equal `render_extents` at its declared geometry, the nearest-
    /// neighbour upscale follows the exact floor mapping, every displayed
    /// window sample maps to a reduced sample within one reduced step, the
    /// top/bottom window extent is bracketed (no vertical crop), and for
    /// height-dominant odd-width frames with integer ratio 2 the reduced
    /// sample grid matches a full-res frame panned half a pixel horizontally
    /// at (2x-1, 2y).
    #[test]
    fn odd_reduced_frame_framing_matches_full_res_and_upscale_blit() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        let pool = build_pool(2);
        let mut orbit = ReferenceOrbitN::new();
        let chan_diff = |a: u32, b: u32| {
            (a >> 16 & 0xFF)
                .abs_diff(b >> 16 & 0xFF)
                .max((a >> 8 & 0xFF).abs_diff(b >> 8 & 0xFF))
                .max((a & 0xFF).abs_diff(b & 0xFF))
        };
        for &(w, h, d) in &[(5u32, 4u32, 2u32), (7, 5, 2), (63, 48, 2)] {
            let mut app = App::default();
            let (job_tx, job_rx) = mpsc::channel();
            app.tx = Some(job_tx);
            app.size = PhysicalSize::new(w, h);
            app.moving_div = d;
            app.animating = true;
            app.dispatch_job();
            let job = job_rx.recv().expect("a reduced moving job");
            let (view, step, rw, rh) = (job.view.clone(), job.step, job.width, job.height);
            assert_eq!((rw, rh), (w.div_ceil(d), h.div_ceil(d)));
            let frame = frame_from_job(job, &pool, &mut orbit);

            let mut expected = vec![0u32; (rw * rh) as usize];
            shade::render_extents(&view, step, rw, rh, &mut expected);
            assert_eq!(frame.buf, expected, "{w}x{h} d={d}: job geometry/render mismatch");

            let mut shown = vec![0u32; (w * h) as usize];
            blit_nearest(&frame.buf, &mut shown, rw, rh, w, h);
            assert_eq!(
                shown,
                blit_reference(&frame.buf, rw, rh, w, h),
                "{w}x{h} d={d}: upscale blit mapping"
            );

            let scale = view.scale;
            let tol = step * 8.0 * f64::EPSILON;
            let top_reduced = rh as f64 * 0.5 * step;
            let top_window = h as f64 * 0.5 * scale;
            assert!(top_reduced >= top_window - tol, "{w}x{h} d={d}: top crop");
            assert!(-top_reduced <= -top_window + tol, "{w}x{h} d={d}: bottom crop");

            for wy in 0..h {
                let sy = ((u64::from(wy) * u64::from(rh)) / u64::from(h)) as u32;
                let y_window = (h as f64 * 0.5 - wy as f64) * scale;
                let y_reduced = (rh as f64 * 0.5 - sy as f64) * step;
                assert!(
                    (y_reduced - y_window).abs() <= step + tol,
                    "{w}x{h} d={d}: row {wy} maps {sy} outside one reduced step"
                );
                if wy == 0 {
                    assert_eq!(sy, 0, "{w}x{h} d={d}: top maps to first reduced row");
                }
                if wy == h - 1 {
                    assert_eq!(sy, rh - 1, "{w}x{h} d={d}: bottom maps to last row");
                }
                for wx in 0..w {
                    let sx = ((u64::from(wx) * u64::from(rw)) / u64::from(w)) as u32;
                    let x_window = (wx as f64 - w as f64 * 0.5) * scale;
                    let x_reduced = (sx as f64 - rw as f64 * 0.5) * step;
                    assert!(
                        (x_reduced - x_window).abs() <= step + tol,
                        "{w}x{h} d={d}: pixel ({wx},{wy}) maps {sx} outside one reduced step"
                    );
                }
            }

            // Height-dominant odd-width d=2 frames: ratio 2 (h even, w odd),
            // so panning the full-res view by +0.5 window pixels puts its
            // sample grid exactly on the reduced samples at (2x-1, 2y).
            if d == 2 && h % 2 == 0 && w % 2 == 1 {
                let mut full = vec![0u32; (w * h) as usize];
                let mut panned = vec![0u32; (w * h) as usize];
                let mut panned_view = view.clone();
                panned_view.pan(0.5, 0.0);
                shade::render_extents(&view, scale, w, h, &mut full);
                shade::render_extents(&panned_view, panned_view.scale, w, h, &mut panned);
                let mut near = 0usize;
                let mut total = 0usize;
                for y in 0..rh as usize {
                    for x in 1..rw as usize {
                        let p = frame.buf[y * rw as usize + x];
                        let q = panned[(2 * y) * w as usize + (2 * x - 1)];
                        total += 1;
                        if chan_diff(p, q) <= 2 {
                            near += 1;
                        }
                    }
                }
                let frac = near as f64 / total as f64;
                assert!(
                    frac > 0.999,
                    "{w}x{h} d={d}: reduced samples matched panned full-res on only {:.3}%",
                    frac * 100.0
                );
                // Full-res still spans the window (its odd rows are simply
                // absent from the reduced sample grid); sanity-check it drew.
                assert!(full.iter().any(|&p| p != 0));
            }
        }
    }

    /// Active geometry coverage for odd framebuffers and lucky whole-pixel
    /// pans: the drag-blit gate must accept horizontal, vertical and diagonal
    /// 1-pixel pans (and larger odd pans) on a presented odd-sized frame,
    /// with the `new(x, y) = old(x + dx, y - dy)` signs, while still rejecting
    /// whole-frame shifts, size/step mismatches and sub-pixel nudges.
    #[test]
    fn blit_offset_unit_diagonal_pans_on_odd_size() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        let mut app = App::default();
        let (w, h) = (33u32, 21u32);
        let step = app.view.scale;
        app.presented = Some(Presented {
            view: app.view.clone(),
            step,
            width: w,
            height: h,
            palette_gen: palette::palette_gen(),
            meta: shade::RenderMeta::default(),
            buf: vec![0; (w * h) as usize],
        });
        let base = app.view.clone();
        for &(dpx, dpy) in &[(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, -1.0), (-1.0, -1.0), (5.0, -3.0)] {
            let mut panned = base.clone();
            panned.pan(dpx, dpy);
            app.view = panned;
            assert_eq!(
                app.blit_offset(w, h, step),
                Some((dpx as i64, -dpy as i64)),
                "panel ({dpx}, {dpy}) on {w}x{h}"
            );
        }
        // Whole-frame shift still falls back to a full render.
        let mut far = base.clone();
        far.pan(w as f64, 0.0);
        app.view = far;
        assert_eq!(app.blit_offset(w, h, step), None);
        // Sub-pixel nudge, size mismatch and step mismatch still reject.
        app.view = base.clone();
        let mut nudged = base.clone();
        nudged.pan(0.25, 0.0);
        app.view = nudged;
        assert_eq!(app.blit_offset(w, h, step), None);
        app.view = base.clone();
        assert_eq!(app.blit_offset(w - 1, h, step), None);
        assert_eq!(app.blit_offset(w, h, step * 2.0), None);
    }

    /// Regression (P2.1): pressing A off freezes the color cycle and
    /// dispatches a frame at the current phase. `RenderMeta` stamps the
    /// cycle phase its palette snapshot was built at, so `blit_offset`
    /// rejects the presented frame's old-phase metadata as soon as the phase
    /// changes; the toggle-off job full-renders the frozen phase and must
    /// equal a fresh full render there.
    #[test]
    fn cycle_toggle_off_render_matches_fresh_frozen_phase() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        let mut app = App::default();
        let (w, h) = (32u32, 24u32);
        app.size = PhysicalSize::new(w, h);
        let (job_tx, job_rx) = mpsc::channel();
        app.tx = Some(job_tx);
        let pool = build_pool(2);
        let mut orbit = ReferenceOrbitN::new();
        let step = app.view.scale;

        // The last frame on screen while cycling: rendered at phase 0.
        crate::palette::set_cycle_phase(0.0);
        let mut old = vec![0u32; (w * h) as usize];
        let old_meta = shade::render_extents(&app.view, step, w, h, &mut old);
        assert_eq!(old_meta.seed_skip, 0, "the stale-blit gate needs an unseeded frame");
        app.presented = Some(Presented {
            view: app.view.clone(),
            step,
            width: w,
            height: h,
            palette_gen: old_meta.palette_gen,
            meta: old_meta,
            buf: old.clone(),
        });

        // The cycle advances, then A toggles the cycle off (freezing phase
        // 2048) and dispatches the settling frame.
        crate::palette::set_cycle_phase(2048.0);
        app.cycling = true;
        app.cycling = false;
        app.dispatch_job();
        let mut job = job_rx.recv().expect("the toggle-off job");
        let used_blit = job.blit.is_some();
        assert!(
            !used_blit,
            "stale-phase presented frame must not qualify for a drag blit"
        );

        // Execute the job exactly as `spawn_render_worker` does.
        let blit = job.blit;
        let prev = job.prev.take();
        let prev_meta = job.prev_meta;
        match (blit, prev.as_deref(), prev_meta) {
            (Some((dx, dy)), Some(src), Some(pm)) => {
                shade::render_blit_in(
                    &pool, &mut orbit, &job.view, job.step, job.width, job.height, src, pm, dx, dy,
                    &mut job.buf,
                );
            }
            _ => {
                shade::render_extents_in(
                    &pool, &mut orbit, &job.view, job.step, job.width, job.height, &mut job.buf,
                );
            }
        }

        // A fresh full render at the frozen phase.
        let mut fresh = vec![0u32; (w * h) as usize];
        let fresh_meta = shade::render_extents(&app.view, step, w, h, &mut fresh);
        crate::palette::set_cycle_phase(0.0);

        assert_ne!(old, fresh, "phase 0 and phase 2048 should produce different pixels");
        assert_eq!(old_meta.palette_gen, fresh_meta.palette_gen);
        assert_ne!(
            old_meta.cycle_phase_bits, fresh_meta.cycle_phase_bits,
            "RenderMeta must distinguish the two phases"
        );
        assert_ne!(
            old_meta, fresh_meta,
            "RenderMeta must differ when the cycle phase changes"
        );
        let differing = job.buf.iter().zip(&fresh).filter(|(a, b)| a != b).count();
        assert!(
            differing == 0,
            "toggle-off frame carried stale phase pixels (blit={used_blit}, {differing}/{} pixels differ)",
            fresh.len()
        );
    }

    /// A cycling frame is never a drag blit: the view hasn't moved, so the
    /// blit would be a zero-offset copy of the *previous phase's* colors —
    /// the phase change is what the render is for. And once the cycle is
    /// toggled off at a new frozen phase, the phase stamp in `RenderMeta`
    /// still rejects the old presented frame; the full render must match a
    /// fresh render at the frozen phase.
    #[test]
    fn a_cycling_frame_is_never_a_blit() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        crate::palette::set_cycle_phase(0.0);
        let mut app = App::default();
        let (job_tx, job_rx) = mpsc::channel();
        app.tx = Some(job_tx);
        app.size = PhysicalSize::new(128, 72);
        let step = app.view.scale;
        app.presented = Some(Presented {
            view: app.view.clone(),
            step,
            width: 128,
            height: 72,
            palette_gen: palette::palette_gen(),
            meta: shade::RenderMeta::default(),
            buf: vec![7; (128 * 72) as usize],
        });
        app.cycling = true;
        app.dispatch_job();
        let job = job_rx.recv().expect("a job");
        assert_eq!(job.blit, None, "cycling suppressed the identity blit");
        assert!(job.prev.is_none());
        assert!(app.presented.is_some(), "cycling leaves the presented frame alone");
        assert!(app.job_in_flight);
        finish_in_flight(&mut app);
        // Toggle off after a real phase change: the presented phase-0 frame
        // is stale, so the frozen-phase frame must full-render (no blit) and
        // match a fresh render at the frozen phase.
        crate::palette::set_cycle_phase(2048.0);
        app.cycling = false;
        app.dispatch_job();
        let job = job_rx.recv().expect("a job");
        assert_eq!(job.blit, None, "stale-phase presented frame must not blit");
        assert!(job.prev.is_none());
        let pool = build_pool(2);
        let mut orbit = ReferenceOrbitN::new();
        let frame = frame_from_job(job, &pool, &mut orbit);
        let mut fresh = vec![0u32; (128 * 72) as usize];
        shade::render_extents(&app.view, step, 128, 72, &mut fresh);
        assert_eq!(
            frame.meta.cycle_phase_bits,
            2048f64.to_bits(),
            "frozen-phase frame stamps the new phase"
        );
        assert_eq!(frame.buf, fresh, "toggle-off frame differs from fresh frozen-phase render");
    }

    /// WP-08 stress/regression: view changes arriving faster than the worker
    /// can finish a frame must coalesce behind the main-thread in-flight gate
    /// (never queueing a second job), reuse a fixed two-buffer pool with zero
    /// buffer allocations after warm-up, keep every pan's presented blit
    /// source on the chain, and end on pixels identical to a fresh render.
    /// All interleavings are deterministic: extra requests are issued before
    /// the in-flight job is completed (no sleeps or timing claims).
    #[test]
    fn worker_gate_stress_reuses_buffers_and_preserves_blit_chain() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        let mut app = App::default();
        let (w, h) = (64u32, 48u32);
        app.size = PhysicalSize::new(w, h);
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (frame_tx, frame_rx) = mpsc::channel::<Frame>();
        app.tx = Some(job_tx);
        app.rx = Some(frame_rx);
        let pool = build_pool(2);
        let mut orbit = ReferenceOrbitN::new();

        // Warm-up 1: initial full frame allocates buffer P0 and presents it.
        app.dispatch_job();
        assert!(app.job_in_flight);
        let job = job_rx.recv().expect("initial job");
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!((job.width, job.height), (w, h));
        let p0 = buf_identity(&job.buf);
        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert!(!app.job_in_flight && !app.dispatch_pending);
        assert_eq!(buf_identity(&app.presented.as_ref().unwrap().buf), p0);
        assert!(app.pool.is_empty());
        assert_eq!(app.buffer_allocations, 1);

        // Warm-up 2: first pan claims P0 as its blit source and allocates P1.
        // After this, the two buffers must ping-pong without churn.
        app.view.pan(1.0, 0.0);
        app.dispatch_job();
        assert!(app.job_in_flight && !app.dispatch_pending);
        let job = job_rx.recv().expect("first pan job");
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(job.blit, Some((1, 0)));
        assert_eq!(buf_identity(job.prev.as_ref().unwrap()), p0);
        assert!(app.presented.is_none(), "pan claimed the presented source");
        let p1 = buf_identity(&job.buf);
        assert_ne!(p1, p0, "second warm-up buffer is a distinct allocation");
        assert_eq!(app.buffer_allocations, 2);
        let allocs_after_warmup = app.buffer_allocations;
        let mut stable = vec![p0, p1];
        stable.sort();
        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert_eq!(buf_identity(&app.presented.as_ref().unwrap().buf), p1);
        assert_eq!(app.pool.len(), 1);
        assert_eq!(buf_identity(&app.pool[0]), p0);
        assert_eq!(app.buffer_allocations, allocs_after_warmup);

        // First stress pan in flight, then repeated rounds where 3 more input
        // requests arrive while a job is out: all coalesce to one pending
        // latest-view dispatch when the frame returns.
        app.view.pan(1.0, 0.0);
        let mut source_before = p1;
        app.dispatch_job();
        let mut job = job_rx.recv().expect("stress pan job");
        assert_eq!(job.blit, Some((1, 0)));
        assert_eq!(buf_identity(job.prev.as_ref().unwrap()), source_before);
        assert!(app.presented.is_none());

        for round in 0..6 {
            assert!(app.job_in_flight && !app.dispatch_pending);
            assert!(app.presented.is_none());
            let job_buf = buf_identity(&job.buf);
            assert!(stable.contains(&job_buf), "job buffer reallocated: {:?}", job_buf);
            assert_eq!(job.buf.len(), (w * h) as usize);
            assert_eq!(buf_identity(job.prev.as_ref().unwrap()), source_before);
            assert_eq!(
                job.blit,
                Some(if round == 0 { (1, 0) } else { (3, 0) }),
                "pending pan chains from the newly presented frame"
            );

            for _ in 0..3 {
                app.view.pan(1.0, 0.0);
                app.dispatch_job();
                assert!(app.job_in_flight && app.dispatch_pending);
                assert!(
                    matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)),
                    "queued a second job while one was in flight"
                );
                assert_eq!(app.buffer_allocations, allocs_after_warmup);
                assert!(app.presented.is_none(), "blocked dispatch took the source");
            }

            let frame = frame_from_job(job, &pool, &mut orbit);
            assert_eq!(buf_identity(&frame.buf), job_buf);
            assert_eq!(buf_identity(frame.prev.as_ref().unwrap()), source_before);
            frame_tx.send(frame).unwrap();
            app.handle_frame_ready_headless();
            // Pending flushed exactly one job for the latest view.
            assert!(app.job_in_flight && !app.dispatch_pending);
            let next_job = job_rx.recv().expect("flushed pending job");
            assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
            assert!(same_view(&next_job.view, &app.view));
            assert_eq!(next_job.blit, Some((3, 0)));
            assert_eq!(buf_identity(next_job.prev.as_ref().unwrap()), job_buf);
            assert_eq!(buf_identity(&next_job.buf), source_before);
            assert_eq!(next_job.buf.len(), (w * h) as usize);
            assert!(app.presented.is_none());
            assert!(app.pool.is_empty());
            assert_eq!(app.buffer_allocations, allocs_after_warmup);
            job = next_job;
            source_before = job_buf;
        }

        // Finish the last pan without issuing more requests: it becomes the
        // presented frame, no pending job is flushed, and no buffer was
        // allocated or lost along the way.
        assert!(same_view(&job.view, &app.view));
        let final_buf = buf_identity(&job.buf);
        let final_prev = buf_identity(job.prev.as_ref().unwrap());
        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert!(!app.job_in_flight && !app.dispatch_pending);
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(app.buffer_allocations, allocs_after_warmup);
        let presented = app.presented.as_ref().expect("final frame presented");
        assert_eq!(buf_identity(&presented.buf), final_buf);
        assert!(same_view(&presented.view, &app.view));
        assert_eq!((presented.width, presented.height), (w, h));
        assert_eq!(app.pool.len(), 1);
        assert_eq!(buf_identity(&app.pool[0]), final_prev);
        let mut fresh = vec![0u32; (w * h) as usize];
        shade::render(&app.view, w, h, &mut fresh);
        assert_eq!(presented.buf, fresh, "blit chain final pixels differ from fresh render");
        let mut live = vec![buf_identity(&presented.buf), buf_identity(&app.pool[0])];
        live.sort();
        assert_eq!(live, stable, "buffer allocation set changed after warm-up");
    }

    /// WP-08 resize/pan lifecycle: a pan job claims `presented`; a resize
    /// while it is in flight coalesces behind the gate (no new buffer, no
    /// second job). When the stale old-size frame returns, both its buffer
    /// and its blit source are recycled and one pending new-size full-res job
    /// is flushed; the final frame is current-size and pixel-exact.
    #[test]
    fn resize_while_pan_in_flight_recycles_and_renders_new_size() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        let mut app = App::default();
        let (w, h) = (64u32, 48u32);
        app.size = PhysicalSize::new(w, h);
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (frame_tx, frame_rx) = mpsc::channel::<Frame>();
        app.tx = Some(job_tx);
        app.rx = Some(frame_rx);
        let pool = build_pool(2);
        let mut orbit = ReferenceOrbitN::new();

        // Initial frame presented (P0).
        app.dispatch_job();
        let job = job_rx.recv().expect("initial job");
        let p0 = buf_identity(&job.buf);
        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert_eq!(app.buffer_allocations, 1);

        // Pan in flight claims P0 and allocates P1.
        app.view.pan(1.0, 0.0);
        app.dispatch_job();
        let job = job_rx.recv().expect("pan job");
        assert_eq!(job.blit, Some((1, 0)));
        let p1 = buf_identity(&job.buf);
        assert_ne!(p1, p0);
        assert!(app.presented.is_none());
        assert_eq!(app.buffer_allocations, 2);
        let allocs_after_warmup = app.buffer_allocations;

        // Resize while the pan job is still out.
        app.size = PhysicalSize::new(48, 32);
        app.dispatch_job();
        assert!(app.job_in_flight && app.dispatch_pending);
        assert_eq!(app.last_dispatch, Some((48, 32)));
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert!(app.presented.is_none());
        assert_eq!(app.buffer_allocations, allocs_after_warmup);

        // Stale old-size frame returns: recycle its buffer + blit source,
        // flush the pending new-size full render immediately.
        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert!(app.job_in_flight && !app.dispatch_pending);
        let job = job_rx.recv().expect("flushed resize job");
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!((job.width, job.height), (48, 32));
        assert_eq!(job.step, app.view.scale);
        assert!(same_view(&job.view, &app.view));
        assert_eq!(job.blit, None, "resized frame cannot blit the old source");
        assert!(job.prev.is_none());
        assert!(app.presented.is_none());
        assert_eq!(app.pool.len(), 1, "one stale buffer reused, the other recycled");
        assert_eq!(app.buffer_allocations, allocs_after_warmup, "smaller frame reuses capacity");
        let new_buf = buf_identity(&job.buf);
        assert!(new_buf == p0 || new_buf == p1);
        assert_eq!(job.buf.len(), (48 * 32) as usize);

        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert!(!app.job_in_flight && !app.dispatch_pending);
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(app.buffer_allocations, allocs_after_warmup);
        let presented = app.presented.as_ref().expect("new-size frame presented");
        assert_eq!((presented.width, presented.height), (48, 32));
        assert!(same_view(&presented.view, &app.view));
        assert_eq!(buf_identity(&presented.buf), new_buf);
        assert_eq!(app.pool.len(), 1);
        assert_eq!(
            buf_identity(&app.pool[0]),
            if new_buf == p0 { p1 } else { p0 }
        );
        let mut fresh = vec![0u32; (48 * 32) as usize];
        shade::render(&app.view, 48, 32, &mut fresh);
        assert_eq!(presented.buf, fresh, "post-resize frame differs from fresh render");
    }

    /// WP-08 settle lifecycle: a reduced moving frame in flight is superseded
    /// by the settling full-res target. The stale reduced frame is recycled
    /// (never presented, never stalls the gate), one pending full-res target
    /// job is flushed on return, and the final presented frame equals a fresh
    /// render of the target.
    #[test]
    fn settle_while_reduced_frame_in_flight_renders_full_res_target() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        let mut app = App::default();
        let (w, h) = (64u32, 48u32);
        app.size = PhysicalSize::new(w, h);
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (frame_tx, frame_rx) = mpsc::channel::<Frame>();
        app.tx = Some(job_tx);
        app.rx = Some(frame_rx);
        let pool = build_pool(2);
        let mut orbit = ReferenceOrbitN::new();

        let mut target = app.view.clone();
        target.zoom_at(1.0 / ZOOM_STEP, 32.0, 24.0, w, h);
        app.target = target.clone();
        app.moving_div = 2;
        app.animating = true;
        app.dispatch_job();
        let job = job_rx.recv().expect("reduced moving job");
        assert_eq!((job.width, job.height), (32, 24));
        assert_eq!(job.step, app.view.scale * 2.0);
        assert!(app.job_in_flight);
        let allocs = app.buffer_allocations;
        assert_eq!(allocs, 1);

        // Settle arrives while the reduced job is still in flight.
        app.view = app.target.clone();
        app.animating = false;
        app.dispatch_job();
        assert!(app.job_in_flight && app.dispatch_pending);
        assert_eq!(app.last_dispatch, Some((w, h)));
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(app.buffer_allocations, allocs);

        // Reduced frame returns: stale, its buffer is recycled and grown for
        // the pending full-res target dispatch.
        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert!(app.job_in_flight && !app.dispatch_pending);
        let job = job_rx.recv().expect("flushed settle job");
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!((job.width, job.height), (w, h));
        assert_eq!(job.step, app.target.scale);
        assert!(same_view(&job.view, &app.target));
        assert_eq!(job.blit, None);
        assert!(job.prev.is_none());
        assert!(app.presented.is_none());
        assert_eq!(app.buffer_allocations, allocs + 1, "grew recycled buffer to full res");

        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert!(!app.job_in_flight && !app.dispatch_pending);
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        let presented = app.presented.as_ref().expect("settle frame presented");
        assert_eq!((presented.width, presented.height), (w, h));
        assert_eq!(presented.step, app.target.scale);
        assert!(same_view(&presented.view, &app.target));
        let mut fresh = vec![0u32; (w * h) as usize];
        shade::render(&app.target, w, h, &mut fresh);
        assert_eq!(presented.buf, fresh, "settle frame differs from fresh target render");
    }

    /// WP-08 animation lifecycle: worker frames complete slower than redraw
    /// steps (every third step, deterministically, no sleeps), requests
    /// coalesce behind the gate without ever queueing a second job, the
    /// animation keeps its redraw schedule while moving, and the final
    /// settled frame is full resolution and equals a fresh target render.
    #[test]
    fn animation_gate_coalesces_and_settles_on_fresh_target() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        let mut app = App::default();
        let (w, h) = (64u32, 48u32);
        app.size = PhysicalSize::new(w, h);
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (frame_tx, frame_rx) = mpsc::channel::<Frame>();
        app.tx = Some(job_tx);
        app.rx = Some(frame_rx);
        let pool = build_pool(2);
        let mut orbit = ReferenceOrbitN::new();

        let mut target = app.view.clone();
        target.zoom_at(1.0 / ZOOM_STEP, 40.0, 18.0, w, h);
        app.target = target.clone();
        app.begin_move();
        let mut in_flight: Option<Job> = None;
        let mut steps = 0u32;

        while app.animating {
            steps += 1;
            assert!(steps < 1000, "animation did not settle");
            // Fixed 1/60 s step: no wall-clock dependence or sleeps;
            // landing snaps exactly to the target.
            app.last_step = Some(Instant::now());
            let settled = app.advance_animation(1.0 / 60.0);
            // Mirror RedrawRequested's present -> dispatch -> flush order.
            app.present_ready_headless();
            if app.animating || settled {
                app.dispatch_job();
            }
            app.flush_pending_dispatch();
            if in_flight.is_none() {
                in_flight = job_rx.try_recv().ok();
            }
            assert!(
                matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)),
                "more than one job in channel while animating"
            );
            if (steps % 3 == 0 || settled) && in_flight.is_some() {
                let job = in_flight.take().unwrap();
                let frame = frame_from_job(job, &pool, &mut orbit);
                frame_tx.send(frame).unwrap();
                app.handle_frame_ready_headless();
                if in_flight.is_none() {
                    in_flight = job_rx.try_recv().ok();
                }
                assert!(
                    matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)),
                    "FrameReady flushed more than one job"
                );
            }
            if app.animating {
                assert!(
                    app.next_step(Instant::now()).is_some(),
                    "animation lost its about_to_wait redraw schedule"
                );
            }
        }

        // Drain the settle job (and anything it coalesced) deterministically.
        loop {
            if in_flight.is_none() {
                in_flight = match job_rx.try_recv() {
                    Ok(job) => Some(job),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Disconnected) => panic!("job channel disconnected"),
                };
            }
            let Some(job) = in_flight.take() else { break; };
            let frame = frame_from_job(job, &pool, &mut orbit);
            frame_tx.send(frame).unwrap();
            app.handle_frame_ready_headless();
            match job_rx.try_recv() {
                Ok(next) => {
                    assert!(in_flight.is_none());
                    in_flight = Some(next);
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => panic!("job channel disconnected"),
            }
            assert!(
                matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)),
                "more than one job queued after settling"
            );
        }

        assert!(!app.job_in_flight && !app.dispatch_pending);
        assert!(!app.animating);
        let presented = app.presented.as_ref().expect("settle frame presented");
        assert_eq!((presented.width, presented.height), (w, h), "settle must be full res");
        assert_eq!(presented.step, target.scale);
        assert!(same_view(&presented.view, &target));
        let mut fresh = vec![0u32; (w * h) as usize];
        shade::render(&target, w, h, &mut fresh);
        assert_eq!(presented.buf, fresh, "settled frame differs from fresh target render");
    }

    /// WP-08 cycling lifecycle: cycling frames are never drag blits, requests
    /// while one is in flight coalesce behind the gate, the presented blit
    /// source is preserved across cycling dispatches, buffers recycle, and
    /// the final cycling frame equals a fresh render at the current phase.
    #[test]
    fn cycling_gate_keeps_presented_source_and_never_blits() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        crate::palette::set_cycle_phase(0.0);
        let mut app = App::default();
        let (w, h) = (32u32, 24u32);
        app.size = PhysicalSize::new(w, h);
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (frame_tx, frame_rx) = mpsc::channel::<Frame>();
        app.tx = Some(job_tx);
        app.rx = Some(frame_rx);
        let pool = build_pool(2);
        let mut orbit = ReferenceOrbitN::new();

        // Initial non-cycling frame presented as the blit source.
        app.dispatch_job();
        let job = job_rx.recv().expect("initial job");
        let p0 = buf_identity(&job.buf);
        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert_eq!(buf_identity(&app.presented.as_ref().unwrap().buf), p0);

        // Cycling on: job never blits and leaves presented intact.
        app.cycling = true;
        crate::palette::set_cycle_phase(100.0);
        app.dispatch_job();
        let job = job_rx.recv().expect("cycling job");
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(job.blit, None);
        assert!(job.prev.is_none());
        assert_eq!(buf_identity(&app.presented.as_ref().unwrap().buf), p0);
        let p1 = buf_identity(&job.buf);
        assert_ne!(p1, p0);
        let allocs = app.buffer_allocations;
        assert_eq!(allocs, 2);

        // Phase advances while the frame is in flight: one pending request,
        // no second job, presented source stays untouched.
        crate::palette::set_cycle_phase(200.0);
        app.dispatch_job();
        assert!(app.job_in_flight && app.dispatch_pending);
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(buf_identity(&app.presented.as_ref().unwrap().buf), p0);
        assert_eq!(app.buffer_allocations, allocs);

        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        let next = job_rx.recv().expect("flushed cycling job");
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(next.blit, None);
        assert!(next.prev.is_none());
        assert!(same_view(&next.view, &app.view));
        assert_eq!(buf_identity(&next.buf), p0, "old presented source recycled into buf");
        let presented_now = buf_identity(&app.presented.as_ref().unwrap().buf);
        assert_eq!(presented_now, p1, "cycling job left the presented frame in place");
        assert_eq!(app.buffer_allocations, allocs);

        let frame = frame_from_job(next, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert!(!app.job_in_flight && !app.dispatch_pending);
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(app.buffer_allocations, allocs);
        let presented = app.presented.as_ref().expect("cycling frame presented");
        assert_eq!(buf_identity(&presented.buf), p0);
        assert_eq!(app.pool.len(), 1);
        assert_eq!(buf_identity(&app.pool[0]), p1);
        crate::palette::set_cycle_phase(200.0);
        let mut fresh = vec![0u32; (w * h) as usize];
        shade::render(&app.view, w, h, &mut fresh);
        assert_eq!(presented.buf, fresh, "cycling frame differs from fresh render");
    }

    /// WP-08 palette-swap lifecycle: swapping palettes while a pan job is in
    /// flight coalesces behind the gate; the old-generation frame is
    /// presented (its source recycled), the pending job sees the stale
    /// generation and full-renders rather than blitting it, buffers recycle,
    /// and the final presented frame is a fresh new-generation render.
    #[test]
    fn palette_swap_while_pan_in_flight_ends_at_fresh_new_gen_render() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        crate::palette::reset_palette();
        let mut app = App::default();
        let (w, h) = (48u32, 32u32);
        app.size = PhysicalSize::new(w, h);
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (frame_tx, frame_rx) = mpsc::channel::<Frame>();
        app.tx = Some(job_tx);
        app.rx = Some(frame_rx);
        let pool = build_pool(2);
        let mut orbit = ReferenceOrbitN::new();

        let gen0 = palette::palette_gen();
        app.dispatch_job();
        let job = job_rx.recv().expect("initial job");
        let p0 = buf_identity(&job.buf);
        let frame = frame_from_job(job, &pool, &mut orbit);
        frame_tx.send(frame).unwrap();
        app.handle_frame_ready_headless();
        assert_eq!(app.presented.as_ref().unwrap().palette_gen, gen0);
        assert_eq!(app.buffer_allocations, 1);

        // Pan in flight; its render completes under gen0 but the FrameReady
        // is delivered only after the main-thread palette swap.
        app.view.pan(1.0, 0.0);
        app.dispatch_job();
        let job = job_rx.recv().expect("pan job");
        assert_eq!(job.blit, Some((1, 0)));
        assert!(app.presented.is_none());
        let p1 = buf_identity(&job.buf);
        assert_ne!(p1, p0);
        let old_frame = frame_from_job(job, &pool, &mut orbit);
        assert_eq!(old_frame.palette_gen, gen0);
        let allocs = app.buffer_allocations;
        assert_eq!(allocs, 2);

        let gen1 = palette::randomize();
        assert_ne!(gen1, gen0);
        app.dispatch_job();
        assert!(app.job_in_flight && app.dispatch_pending);
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(app.buffer_allocations, allocs);

        // Old-gen frame returns: presented and its pan source recycled; the
        // pending job must not blit old-generation pixels, and leaves the
        // newly presented source on screen while it renders.
        frame_tx.send(old_frame).unwrap();
        app.handle_frame_ready_headless();
        let new_job = job_rx.recv().expect("pending palette job");
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(new_job.blit, None, "old-generation presented frame must not blit");
        assert!(new_job.prev.is_none());
        assert_eq!(app.presented.as_ref().unwrap().palette_gen, gen0);
        assert_eq!(buf_identity(&app.presented.as_ref().unwrap().buf), p1);
        assert_eq!(buf_identity(&new_job.buf), p0, "pan source recycled into new render");
        assert_eq!(app.buffer_allocations, allocs);

        let new_frame = frame_from_job(new_job, &pool, &mut orbit);
        assert_eq!(new_frame.palette_gen, gen1);
        assert_eq!(new_frame.meta.palette_gen, gen1);
        frame_tx.send(new_frame).unwrap();
        app.handle_frame_ready_headless();
        assert!(!app.job_in_flight && !app.dispatch_pending);
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(app.buffer_allocations, allocs);
        let presented = app.presented.as_ref().expect("new-generation frame presented");
        assert_eq!(presented.palette_gen, gen1);
        assert_eq!(presented.meta.palette_gen, gen1);
        assert_eq!(buf_identity(&presented.buf), p0);
        assert_eq!(app.pool.len(), 1);
        assert_eq!(buf_identity(&app.pool[0]), p1);
        let mut fresh = vec![0u32; (w * h) as usize];
        shade::render(&app.view, w, h, &mut fresh);
        assert_eq!(presented.buf, fresh, "new-generation frame differs from fresh render");
        palette::reset_palette();
    }

    /// WP-08 failure paths: a disconnected worker makes `send` fail; the
    /// claimed presented frame (with metadata) and the job buffer must be
    /// restored/recycled and the gate left open.
    #[test]
    fn send_failure_restores_presented_and_recycles_buffer() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = AppTestGlobals;
        let mut app = App::default();
        let (w, h) = (32u32, 24u32);
        app.size = PhysicalSize::new(w, h);
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        drop(job_rx); // worker gone: send() fails
        app.tx = Some(job_tx);
        let base_view = app.view.clone();
        let step = base_view.scale;
        app.presented = Some(Presented {
            view: base_view.clone(),
            step,
            width: w,
            height: h,
            palette_gen: palette::palette_gen(),
            meta: shade::RenderMeta::default(),
            buf: vec![9u32; (w * h) as usize],
        });
        app.view.pan(1.0, 0.0);
        app.dispatch_job();
        assert!(!app.job_in_flight);
        assert!(!app.dispatch_pending);
        assert_eq!(app.last_dispatch, None);
        let presented = app.presented.as_ref().expect("presented restored after send failure");
        assert!(same_view(&presented.view, &base_view));
        assert_eq!(presented.step, step);
        assert_eq!((presented.width, presented.height), (w, h));
        assert_eq!(presented.palette_gen, palette::palette_gen());
        assert_eq!(presented.buf, vec![9u32; (w * h) as usize]);
        assert_eq!(app.pool.len(), 1, "failed job's destination buffer recycled");
        assert_eq!(app.pool[0].len(), (w * h) as usize);
    }

    /// WP-08 unsendable requests (zero-size window or no worker sender) clear
    /// a pending flag instead of wedging it or spinning.
    #[test]
    fn unsendable_dispatch_clears_pending_without_stalling() {
        let mut app = App::default();
        app.dispatch_pending = true;
        app.dispatch_job(); // no tx
        assert!(!app.dispatch_pending);
        assert!(!app.job_in_flight);

        let (job_tx, job_rx) = mpsc::channel::<Job>();
        app.tx = Some(job_tx);
        app.size = PhysicalSize::new(0, 0);
        app.dispatch_pending = true;
        app.dispatch_job();
        assert!(!app.dispatch_pending);
        assert!(!app.job_in_flight);
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    }

    /// The hand-off restores a view exactly at any depth: both centres come
    /// back digit for digit on their own grid, and the scale bit for bit.
    #[test]
    fn handoff_round_trips_exactly_at_any_depth() {
        let mut view = View::new(-0.7084906202417728, 0.30853658693241465, 1e-14);
        for _ in 0..200 {
            view.zoom_at(1.0 / 1.3, 900.0, 200.0, 1280, 720);
        }
        assert!(view.scale < 1e-30, "not deep enough to exercise the exact line");
        let text = handoff_text(&view);
        assert!(text.starts_with("zooman view: center=("));
        let back = parse_handoff(&text).expect("the exact line parses");
        assert_eq!(back.center_re, view.center_re);
        assert_eq!(back.center_im, view.center_im);
        assert_eq!(back.scale.to_bits(), view.scale.to_bits());
        // Negative centres keep their sign; zero its non-sign.
        let neg = View::new(-1.75, 0.0, 1e-9);
        let back = parse_handoff(&handoff_text(&neg)).unwrap();
        assert!(back.center_re.is_neg() && !back.center_im.is_neg());
        assert_eq!(back.center_re, neg.center_re);
    }

    /// A hand-off from an older build (the f64 readout alone, as in the
    /// file a previous session left) still restores — to about a pixel.
    #[test]
    fn handoff_reads_the_f64_only_form() {
        let text = "zooman view: center=(-0.7084906202417728, 0.30853658693241465) scale=1.613335761796826e-14 zoom=2.479e+11 depth=11.4\n";
        let view = parse_handoff(text).expect("the f64 line parses");
        assert_eq!(view.scale, 1.613335761796826e-14);
        assert!((view.center_re.to_f64() + 0.7084906202417728).abs() < 1e-17);
        assert!((view.center_im.to_f64() - 0.30853658693241465).abs() < 1e-17);
        // Not a hand-off, or a corrupt one: nothing restores.
        assert!(parse_handoff("hello\n").is_none());
        assert!(parse_handoff("zooman view: center=(a, b) scale=1\n").is_none());
        assert!(parse_handoff("zooman-exact center_re=x center_im=y scale=1\n").is_none());
        assert!(parse_handoff("zooman view: center=(0, 0) scale=0\n").is_none());
        assert!(parse_handoff("zooman view: center=(0, 0) scale=-1\n").is_none());
        assert!(parse_handoff("zooman view: center=(0, 0) scale=inf\n").is_none());
        // Written by a build that still allowed zooming out further: the
        // location survives, at the widest view there is now.
        let wide = parse_handoff("zooman view: center=(0.25, 0.5) scale=8.0 zoom=5.0e-4 depth=-2.3\n").unwrap();
        assert_eq!(wide.scale, crate::view::MAX_SCALE);
        assert_eq!((wide.center_re.to_f64(), wide.center_im.to_f64()), (0.25, 0.5));
    }

    /// Zoom keys are wheel notches: `-` (and its shifted `_`) zooms out,
    /// `=` (and `+`) zooms in, by the wheel's own factor; other keys are not
    /// zoom keys.
    #[test]
    fn zoom_keys_are_wheel_notches() {
        assert_eq!(key_zoom_factor("-"), Some(ZOOM_STEP));
        assert_eq!(key_zoom_factor("_"), Some(ZOOM_STEP));
        assert_eq!(key_zoom_factor("="), Some(1.0 / ZOOM_STEP));
        assert_eq!(key_zoom_factor("+"), Some(1.0 / ZOOM_STEP));
        for other in ["s", "S", "r", "a", "q", "0", "", "×"] {
            assert_eq!(key_zoom_factor(other), None, "{other:?}");
        }
        // The numpad keys are the same notches, by physical key.
        assert_eq!(is_numpad_zoom(&PhysicalKey::Code(KeyCode::NumpadAdd)), Some(1.0 / ZOOM_STEP));
        assert_eq!(is_numpad_zoom(&PhysicalKey::Code(KeyCode::NumpadSubtract)), Some(ZOOM_STEP));
        assert_eq!(is_numpad_zoom(&PhysicalKey::Code(KeyCode::KeyS)), None);
    }

    /// A zoom key keeps the window centre's point fixed (as the wheel keeps
    /// the pointer's), and at a scale limit it does nothing at all — no
    /// glide is started for a zoom the clamp refuses.
    #[test]
    fn key_zoom_is_anchored_at_the_window_centre() {
        let (w, h) = (1280u32, 720u32);
        let mut app = App { size: PhysicalSize::new(w, h), ..Default::default() };
        let centre = app.target.point_at(640.0, 360.0, w, h);
        for _ in 0..5 {
            app.zoom_target_at(1.0 / ZOOM_STEP, 640.0, 360.0);
        }
        let after = app.target.point_at(640.0, 360.0, w, h);
        let drift = centre.0.sub(&after.0).to_f64().hypot(centre.1.sub(&after.1).to_f64());
        assert!(drift < 1e-15, "the window centre drifted {drift:e}");
        assert!((app.target.scale - View::default().scale / ZOOM_STEP.powi(5)).abs() < 1e-18);
        assert!(app.animating, "a zoom starts the glide");

        // Pinned at the smallest scale: a further zoom-in changes nothing.
        app.target.scale = crate::view::MIN_SCALE;
        app.animating = false;
        app.zoom_target_at(1.0 / ZOOM_STEP, 640.0, 360.0);
        assert_eq!(app.target.scale, crate::view::MIN_SCALE);
        assert!(!app.animating, "a refused zoom must not start a glide");

        // At the baseline view (the app's starting scale, the widest there
        // is): a zoom-out changes nothing and starts no glide.
        app.target = View::default();
        app.animating = false;
        app.zoom_target_centre(ZOOM_STEP);
        assert_eq!(app.target.scale, View::default().scale);
        assert!(!app.animating, "zooming out past the baseline must not start a glide");
    }

    /// The screenshot covers at least the window's extent: a window wider
    /// than the image's 1.6 aspect maps its width onto the image, a taller
    /// one its height, and the window's own size is the exact fit.
    #[test]
    fn screenshot_step_covers_the_window() {
        let s = 1e-14;
        assert_eq!(screenshot_step(s, 3200, 2000, 3200, 2000), s);
        // 1280x720 (1.78): wider than 1.6 — the width maps.
        assert!((screenshot_step(s, 1280, 720, 3200, 2000) - s * 1280.0 / 3200.0).abs() < 1e-30);
        // 1000x1000: taller than 1.6 — the height maps.
        assert!((screenshot_step(s, 1000, 1000, 3200, 2000) - s * 1000.0 / 2000.0).abs() < 1e-30);
        // The same rule at 4K: a 16:9 window in a 16:9 image maps exactly.
        assert_eq!(screenshot_step(s, 3840, 2160, 3840, 2160), s);
        assert!((screenshot_step(s, 1280, 720, 3840, 2160) - s / 3.0).abs() < 1e-30);
    }

    /// The `S` prompt spans 1080p to 4K, in ascending order, and its
    /// default is the historical 3200×2000.
    #[test]
    fn screenshot_resolutions_span_1080p_to_4k() {
        let first = SCREENSHOT_RESOLUTIONS.first().expect("at least one size");
        let last = SCREENSHOT_RESOLUTIONS.last().expect("at least one size");
        assert_eq!((first.width, first.height), (1920, 1080));
        assert_eq!((last.width, last.height), (3840, 2160));
        assert!(SCREENSHOT_RESOLUTIONS
            .windows(2)
            .all(|pair| pair[0].width < pair[1].width && pair[0].height < pair[1].height));
        let default = SCREENSHOT_RESOLUTIONS[DEFAULT_SCREENSHOT_INDEX];
        assert_eq!((default.width, default.height), (3200, 2000));
    }

    /// Prompt digits pick by position; out-of-range and non-numeric keys
    /// pick nothing (they leave the prompt open).
    #[test]
    fn screenshot_prompt_digits_pick_by_position() {
        assert_eq!(screenshot_index_for_digit("1"), Some(0));
        assert_eq!(screenshot_index_for_digit("3"), Some(DEFAULT_SCREENSHOT_INDEX));
        assert_eq!(screenshot_index_for_digit("4"), Some(SCREENSHOT_RESOLUTIONS.len() - 1));
        for bad in ["0", "5", "10", "", "x", " 1"] {
            assert_eq!(screenshot_index_for_digit(bad), None, "{bad:?}");
        }
        assert_eq!(
            screenshot_index_for_physical(&PhysicalKey::Code(KeyCode::Numpad1)),
            Some(0)
        );
        assert_eq!(
            screenshot_index_for_physical(&PhysicalKey::Code(KeyCode::Numpad4)),
            Some(SCREENSHOT_RESOLUTIONS.len() - 1)
        );
        assert_eq!(
            screenshot_index_for_physical(&PhysicalKey::Code(KeyCode::Numpad5)),
            None
        );
    }

    /// Screenshot files land in the directory given, and a taken name gets
    /// a `-2`, `-3`… suffix instead of being overwritten.
    #[test]
    fn screenshot_path_lives_in_the_given_dir_and_avoids_taken_names() {
        let dir = std::env::temp_dir()
            .join(format!("zooman-screenshot-path-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let first = screenshot_path(1_709_164_800, &dir);
        assert_eq!(first.parent(), Some(dir.as_path()));
        assert_eq!(first.file_name().unwrap().to_str().unwrap(), "zooman-20240229-000000.png");
        std::fs::write(&first, []).unwrap();
        let second = screenshot_path(1_709_164_800, &dir);
        assert_eq!(
            second.file_name().unwrap().to_str().unwrap(),
            "zooman-20240229-000000-2.png"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The screenshot's file name carries a UTC timestamp: known instants.
    #[test]
    fn utc_stamp_matches_known_instants() {
        assert_eq!(utc_stamp(0), "19700101-000000");
        assert_eq!(utc_stamp(1_000_000_000), "20010909-014640");
        assert_eq!(utc_stamp(951_868_800), "20000301-000000"); // leap day 2000 just passed
        assert_eq!(utc_stamp(1_709_164_800), "20240229-000000"); // a leap day itself
        assert_eq!(utc_stamp(86_399), "19700101-235959");
        assert_eq!(utc_stamp(86_400 * 366 + 1), "19710102-000001");
    }

    /// The screenshot is lossless end to end: the file decodes back to the
    /// exact pixels the renderer produced, at the requested size, as 8-bit RGB.
    #[test]
    fn screenshot_png_is_lossless() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = "/tmp/opencode";
        std::fs::create_dir_all(dir).unwrap();
        let path = PathBuf::from(format!("{dir}/zooman-test-{}.png", std::process::id()));
        let view = View::new(-1.749_438_805_518_34, 6e-16, 1e-12);
        let (w, h) = (73u32, 41u32);
        let step = view.scale * 1280.0 / w as f64;
        let pixels = render_screenshot(&view, step, w, h);
        assert!(pixels.iter().any(|&p| p != pixels[0]), "a flat frame would not prove colour fidelity");
        write_png(&path, &pixels, w, h).expect("write the test PNG");

        let decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&path).unwrap()));
        let mut reader = decoder.read_info().unwrap();
        assert_eq!((reader.info().width, reader.info().height), (w, h));
        assert_eq!(reader.info().color_type, png::ColorType::Rgb);
        assert_eq!(reader.info().bit_depth, png::BitDepth::Eight);
        let mut rgb = vec![0u8; reader.output_buffer_size().expect("the output size of an 8-bit RGB frame")];
        let info = reader.next_frame(&mut rgb).unwrap();
        assert_eq!(info.buffer_size(), pixels.len() * 3);
        for (i, &p) in pixels.iter().enumerate() {
            assert_eq!(&rgb[3 * i..3 * i + 3], &[(p >> 16) as u8, (p >> 8) as u8, p as u8], "pixel {i}");
        }
        let bytes = std::fs::metadata(&path).unwrap().len() as usize;
        std::fs::remove_file(&path).unwrap();
        assert!(bytes < pixels.len() * 3, "the PNG did not compress ({bytes} bytes for {} raw)", pixels.len() * 3);
    }

    /// Drag-panning must carry the image 1:1 with the cursor: whatever
    /// point was under the pointer ends up exactly `d` pixels further along
    /// the drag, and the target follows in lockstep so the ease never
    /// fights the drag.
    #[test]
    fn drag_pan_carries_image_with_cursor() {
        let mut app = App::default();
        let (w, h) = (1280u32, 720u32);
        let anchor = app.view.point_at(640.0, 360.0, w, h);
        let (dx, dy) = (50.0f64, -30.0f64); // right and up
        app.drag_pan(dx, dy);
        let sx = anchor.0.sub(&app.view.center_re).to_f64() / app.view.scale + w as f64 * 0.5;
        let sy = h as f64 * 0.5 - anchor.1.sub(&app.view.center_im).to_f64() / app.view.scale;
        assert!((sx - (640.0 + dx)).abs() < 1e-9, "image moved to ({sx}, {sy})");
        assert!((sy - (360.0 + dy)).abs() < 1e-9, "image moved to ({sx}, {sy})");
        // The target moves in lockstep, so a mid-drag zoom ease (which works
        // on the view→target difference) is undisturbed, and the drag
        // settles the moment the pointer stops.
        assert_eq!(app.view.center_re, app.target.center_re);
        assert_eq!(app.view.center_im, app.target.center_im);
        assert!(app.animating, "drag should keep the render loop pumping");
    }
}

