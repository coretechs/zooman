# zooman

An infinitely zoomable Mandelbrot fractal viewer.

Zoom in without limit — scroll the mouse wheel to dive toward the pointer,
grab the image and drag it anywhere, and watch the colours shift as you
descend into the boundary. Because deep zooms are rendered with
arbitrary-precision arithmetic and perturbation theory (see
[How it works](#how-it-works)), the fractal stays sharp and accurate
hundreds of orders of magnitude past the limits of ordinary floating-point
graphics.

## Features

- **Unbounded zoom** — dive from the full set down to a scale of
  `5e-324` (about 10³²⁴× magnification) without losing detail.
- **Zoom anchored at the cursor** — the point under the mouse stays pinned
  as you scroll in or out.
- **Smooth, responsive rendering** — frames are rendered on a background
  worker while the view eases toward the target, so panning and zooming
  never stalls the window.
- **Living colours** — the gradient shifts as you change depth. Press `C`
  for a random palette, or `A` to set the colours cycling slowly along
  the ramp.
- **High-resolution screenshots** — `S` prompts for a resolution from
  1080p to 4K (Enter keeps the 3200×2000 default) and saves it as a
  lossless PNG in your home directory.
- **Resumable sessions** — quitting saves the current location, and
  `--last` restarts right where you left off.

## Requirements

- **Rust 1.80 or newer** (stable recommended)
- **A C toolchain** (`cc` — gcc or clang) for linking
- **A graphical session** — an X11 or Wayland desktop

Developed and tested on Linux. The windowing stack also nominally
supports Windows and macOS, but those paths are untested.

## Build and run

```sh
cargo run --release
```

A release build is recommended: rendering is CPU work, and the optimized
build is dramatically faster than a debug build.

To build the binary without running it:

```sh
cargo build --release
```

The binary lands at `target/release/zooman`.

## Controls

| Input | Action |
| ----- | ------ |
| Mouse wheel | Zoom in/out, anchored at the pointer (never wider than the starting view) |
| Mouse drag | Pan — grab the image and move it with the cursor |
| Arrow keys | Pan (60 px steps) |
| `-` / `=` | Zoom out / in about the window centre, one notch per press (`_` and `+` on the same keys count too); out to the starting view at most |
| `R` | Reset to the starting view — also the widest zoom there is |
| `C` | Swap to a random color palette |
| `A` | Toggle the color cycle — it flows slowly along the ramp |
| `S` | Prompt for a screenshot resolution (1080p–4K, Enter = 3200×2000), then save the current view to your home directory as a lossless PNG |
| `Esc` / `Q` | Quit |

The window title shows the current zoom multiplier and depth in decades.

## Resuming a view

Quitting (`Q`, `Esc`, closing the window or the macOS Quit menu) writes the
current location to `zooman-last-view.txt` in your home directory. Start the next session back at that spot
with:

```sh
cargo run --release -- --last
```

The file stores the centre's full fixed-point digits, so a location
restores to the pixel at any depth.

## Screenshots

Pressing `S` shows a resolution prompt in the window title — `1: 1920×1080
(1080p)`, `2: 2560×1440 (1440p)`, `3: 3200×2000 (current)`, `4: 3840×2160
(4K UHD)` — pick one with the digit keys (or Enter for the current size,
Esc/`S` to cancel). The chosen size renders on a thread of its own — so
the display never stalls — and writes to `zooman-<UTC timestamp>.png` in
your home directory as a full 8-bit RGB, losslessly compressed PNG. The
image covers at least the window's extent, and the path is printed to the
terminal.

## How it works

zooman is a Rust application built on `winit` and `softbuffer`, shading
frames in parallel with `rayon`.

- **Perturbation theory.** Each frame computes one reference orbit for
  the view centre in exact fixed-point arithmetic, then every pixel
  iterates only its small delta (`dz' = 2·R·dz + dz² + dc`) in `f64`
  against that orbit. When a pixel's delta grows too large for `f64`, it
  rebases onto the reference orbit again; anything that still cannot be
  decided reliably is re-derived exactly in fixed point.

- **Arbitrary-precision fixed point.** Coordinates use a stack-allocated
  fixed-point type (`src/fxn.rs`) with `u128` carry math and up to 1184
  fractional bits, so views can be centred hundreds of orders of
  magnitude below 1 and still be represented exactly.

- **Cycle-truncated reference orbit.** Interior centres settle onto
  short cycles within hundreds of steps, so the reference orbit is
  stored as a prefix plus one period (`src/orbit.rs`) instead of the
  full iteration budget.

- **Fast shading.** On x86-64, an AVX2 group loop shades 8 pixels per
  iteration with escape compaction. On 64-bit ARM (including Apple
  Silicon), a NEON loop keeps 8 pixels in flight and refills each lane as
  its pixel finishes. Other CPUs use a verified scalar path. All three
  make the same accuracy checks. The main cardioid
  and period-2 bulb are recognised with closed-form formulas before any
  iteration, and the iteration budget grows with zoom depth so boundary
  detail stays resolvable the closer you look.

- **Adaptive colouring.** Three cosine-gradient palettes are blended as
  the zoom passes each decade (`src/palette.rs`), with the band position
  following the smooth (fractional) escape iteration count. A fixed
  sample grid normalises the escape-count range per frame, so colours
  stay consistent as you pan and zoom.

- **Responsive display.** Input updates a target view and the main
  thread eases the displayed view toward it. Moving frames render at
  reduced resolution and snap sharp once settled; pure pans reuse the
  previous framebuffer and render only the newly exposed edge.

## Layout

```
src/fxn.rs         arbitrary-precision fixed-point arithmetic
src/orbit.rs       reference orbit with cycle truncation
src/shade.rs       scalar perturbed/direct shading
src/simd.rs        AVX2 group loop with escape compaction
src/simd_neon.rs   NEON pixel loop for aarch64
src/view.rs        view model, zoom anchoring, iteration budget
src/palette.rs     zoom-dependent cosine-gradient palettes
src/main.rs        winit app, softbuffer, controls, drag blit
```
