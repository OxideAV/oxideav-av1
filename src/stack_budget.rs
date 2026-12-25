//! Stack budget of the encode and decode paths.
//!
//! A caller may run this crate on a thread it did not size: the main
//! thread of a Windows process has 1 MiB, a `std::thread` 2 MiB by
//! default, and embedders routinely spawn workers with less. Every
//! test here runs one representative encode and the decode of its
//! output on a thread of [`SMALL_STACK`] bytes, whatever stack the
//! harness itself was given (`RUST_MIN_STACK` does not reach these
//! threads).
//!
//! Unoptimised builds are the binding case — every local and every
//! by-value temporary of a function has its own slot there — and they
//! are what a dependent crate's `cargo test` compiles this crate as.
//! This crate's own test profile is optimised (`.cargo/config.toml`),
//! so CI runs this module a second time with `opt-level = 0` (the
//! `stack-budget` job, on Linux and Windows):
//!
//! ```text
//! cargo test --lib stack_budget \
//!     --config profile.dev.opt-level=0 --config profile.test.opt-level=0
//! ```
//!
//! The paths covered: the still / KEY encoder at every
//! [`StillSpeed`] (lossless and lossy, 8- and 10-bit, every chroma
//! layout, pictures holding whole 64 × 64 superblocks and pictures off
//! the 8-sample grid), the exhaustive KEY + P search
//! ([`encode_gop_yuv_with_q`] — the recursive partition search down to
//! 4 × 4 leaves) on lossless, off-grid lossy and whole-superblock
//! content, the bounded search at every [`GopEffort`], the B-pyramid
//! and the spatially layered group; each stream is decoded on the same
//! thread and must reproduce the encoder's reconstruction.
//!
//! A stack overflow is not a test failure the harness can report: it
//! aborts the test process (`SIGABRT` / `STATUS_STACK_OVERFLOW`) with
//! the name of the case's thread.
//!
//! Each case also prints an FNV-1a digest of the coded bytes and of
//! the decoded planes, with the encode and decode times (`cargo test
//! --lib stack_budget -- --nocapture`): a change that only moves
//! storage must leave the digests untouched.

use std::time::Instant;

use crate::decoder::{decode_av1_spec, decode_av1_spec_at_operating_point};
use crate::encoder::still::{StillOptions, StillSpeed, encode_still_yuv};
use crate::encoder::{
    ChromaFormat, GopEffort, GopOptions, YuvFrame, encode_gop_yuv_with_options,
    encode_gop_yuv_with_q, encode_pyramid_gop_yuv_with_q, encode_spatial_layered_gop_yuv_with_q,
};

/// The stack every case runs on: 512 KiB — half the smallest default
/// among the supported hosts (the 1 MiB main thread of a Windows
/// process) and a quarter of a default `std::thread`.
///
/// Measured peak use in an unoptimised aarch64 build (the smallest
/// stack each case still passes on): 225 KiB for the exhaustive
/// KEY + P search, 210 KiB for the B-pyramid, 195 KiB for spatial
/// layers, 180 KiB for the bounded search, 130 to 165 KiB for stills.
/// The budget leaves a little over twice that for other targets and
/// toolchains, whose frames differ by tens of percent, not by
/// multiples. Before the buffers of the partition searches moved to
/// the heap the same cases needed 560 KiB (stills) to 2 MiB (every
/// KEY + P group).
const SMALL_STACK: usize = 512 * 1024;

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// Deterministic picture `t` of a moving scene: a gradient (`smooth`)
/// or a texture with block-scale structure.
fn picture(w: u32, h: u32, depth: u8, fmt: ChromaFormat, smooth: bool, t: usize) -> YuvFrame {
    let mut f = YuvFrame::filled(w, h, depth, fmt, 0);
    let shift = u32::from(depth - 8);
    let (wu, hu) = (w as usize, h as usize);
    for i in 0..hu {
        for j in 0..wu {
            let (si, sj) = (i + t, j + 2 * t);
            let v8 = if smooth {
                (40 + si + sj / 2) % 256
            } else {
                (si * 5 + sj * 3 + (si / 16) * (sj / 16) + ((si ^ sj) & 7) * 9) % 256
            };
            let extra = (si * 7 + sj * 13) & ((1usize << shift) - 1);
            f.y[i * wu + j] = ((v8 << shift) + extra) as u16;
        }
    }
    let (cw, ch) = (f.chroma_width() as usize, f.chroma_height() as usize);
    if fmt != ChromaFormat::Monochrome {
        for i in 0..ch {
            for j in 0..cw {
                let (si, sj) = (i + t, j + t);
                let (u8v, v8v) = if smooth {
                    ((128 + si / 2) % 256, (96 + sj / 2) % 256)
                } else {
                    ((128 + si * 2 + sj) % 256, (64 + si + sj * 2) % 256)
                };
                f.u[i * cw + j] = (u8v << shift) as u16;
                f.v[i * cw + j] = (v8v << shift) as u16;
            }
        }
    }
    f
}

fn plane_bytes(depth: u8, p: &[u16]) -> Vec<u8> {
    if depth == 8 {
        p.iter().map(|&s| s as u8).collect()
    } else {
        p.iter().flat_map(|&s| s.to_le_bytes()).collect()
    }
}

/// Run `encode` (returning the IVF bytes and the expected planes of
/// every shown frame, in order) and the decode of its output on a
/// [`SMALL_STACK`] thread; the decode must reproduce the planes.
fn on_small_stack<E>(name: &'static str, operating_point: Option<u8>, encode: E)
where
    E: FnOnce() -> (Vec<u8>, Vec<Vec<Vec<u8>>>) + Send + 'static,
{
    std::thread::Builder::new()
        .name(name.into())
        .stack_size(SMALL_STACK)
        .spawn(move || {
            let t0 = Instant::now();
            let (ivf, want) = encode();
            let enc = t0.elapsed();
            let t1 = Instant::now();
            let frames = match operating_point {
                Some(op) => decode_av1_spec_at_operating_point(&ivf, op),
                None => decode_av1_spec(&ivf),
            }
            .unwrap_or_else(|e| panic!("{name}: decode failed: {e:?}"));
            let dec = t1.elapsed();
            assert_eq!(frames.len(), want.len(), "{name}: frame count");
            let (mut hb, mut hp) = (0xcbf2_9ce4_8422_2325u64, 0xcbf2_9ce4_8422_2325u64);
            fnv(&mut hb, &ivf);
            for (i, (f, w)) in frames.iter().zip(&want).enumerate() {
                assert_eq!(f.planes.len(), w.len(), "{name}: frame {i} plane count");
                for (p, (got, want)) in f.planes.iter().zip(w).enumerate() {
                    assert!(got == want, "{name}: frame {i} plane {p} differs");
                    fnv(&mut hp, got);
                }
            }
            println!(
                "stack_budget {name}: {} bytes {hb:016x} planes {hp:016x} encode {:.1} ms decode {:.2} ms",
                ivf.len(),
                enc.as_secs_f64() * 1e3,
                dec.as_secs_f64() * 1e3
            );
        })
        .expect("spawn")
        .join()
        .unwrap_or_else(|_| panic!("{name}: failed on a {SMALL_STACK}-byte stack"));
}

fn planes_of(depth: u8, fmt: ChromaFormat, y: &[u16], u: &[u16], v: &[u16]) -> Vec<Vec<u8>> {
    let mut out = vec![plane_bytes(depth, y)];
    if fmt != ChromaFormat::Monochrome {
        out.push(plane_bytes(depth, u));
        out.push(plane_bytes(depth, v));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn still_case(
    name: &'static str,
    (w, h): (u32, u32),
    depth: u8,
    fmt: ChromaFormat,
    smooth: bool,
    base_q_idx: u8,
    speed: StillSpeed,
) {
    on_small_stack(name, None, move || {
        let src = picture(w, h, depth, fmt, smooth, 0);
        let opts = StillOptions::new(base_q_idx).with_speed(speed);
        let out = encode_still_yuv(&src, &opts).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        if base_q_idx == 0 {
            assert!(out.recon_y == src.y, "{name}: lossless luma");
        }
        let want = planes_of(depth, fmt, &out.recon_y, &out.recon_u, &out.recon_v);
        (out.ivf_bytes, vec![want])
    });
}

fn gop_frames(
    (w, h): (u32, u32),
    depth: u8,
    fmt: ChromaFormat,
    smooth: bool,
    n: usize,
) -> Vec<YuvFrame> {
    (0..n)
        .map(|t| picture(w, h, depth, fmt, smooth, t))
        .collect()
}

fn gop_planes(
    depth: u8,
    fmt: ChromaFormat,
    recon: &[crate::encoder::GopFrameReconYuv],
) -> Vec<Vec<Vec<u8>>> {
    recon
        .iter()
        .map(|r| planes_of(depth, fmt, &r.y, &r.u, &r.v))
        .collect()
}

/// The exhaustive KEY + P search at `base_q_idx`.
#[allow(clippy::too_many_arguments)]
fn exhaustive_gop_case(
    name: &'static str,
    dims: (u32, u32),
    depth: u8,
    fmt: ChromaFormat,
    smooth: bool,
    n: usize,
    base_q_idx: u8,
) {
    on_small_stack(name, None, move || {
        let frames = gop_frames(dims, depth, fmt, smooth, n);
        let out =
            encode_gop_yuv_with_q(&frames, base_q_idx).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        if base_q_idx == 0 {
            for (f, r) in frames.iter().zip(&out.recon) {
                assert!(f.y == r.y && f.u == r.u && f.v == r.v, "{name}: lossless");
            }
        }
        (out.ivf_bytes, gop_planes(depth, fmt, &out.recon))
    });
}

fn effort_gop_case(name: &'static str, effort: GopEffort, threads: usize) {
    on_small_stack(name, None, move || {
        let (depth, fmt) = (8, ChromaFormat::Yuv420);
        let frames = gop_frames((75, 45), depth, fmt, false, 3);
        let opts = GopOptions::new(90)
            .with_effort(effort)
            .with_threads(threads);
        let out =
            encode_gop_yuv_with_options(&frames, &opts).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        (out.ivf_bytes, gop_planes(depth, fmt, &out.recon))
    });
}

#[test]
fn still_lossless_420_off_grid() {
    still_case(
        "still_lossless_420_off_grid",
        (67, 35),
        8,
        ChromaFormat::Yuv420,
        false,
        0,
        StillSpeed::Fast,
    );
}

#[test]
fn still_lossless_444_thorough() {
    still_case(
        "still_lossless_444_thorough",
        (24, 16),
        8,
        ChromaFormat::Yuv444,
        false,
        0,
        StillSpeed::Thorough,
    );
}

#[test]
fn still_lossy_whole_superblocks_fast() {
    still_case(
        "still_lossy_whole_superblocks_fast",
        (136, 72),
        8,
        ChromaFormat::Yuv420,
        true,
        120,
        StillSpeed::Fast,
    );
}

#[test]
fn still_lossy_whole_superblocks_balanced() {
    still_case(
        "still_lossy_whole_superblocks_balanced",
        (128, 64),
        8,
        ChromaFormat::Yuv420,
        true,
        120,
        StillSpeed::Balanced,
    );
}

#[test]
fn still_lossy_422_10bit_balanced() {
    still_case(
        "still_lossy_422_10bit_balanced",
        (70, 36),
        10,
        ChromaFormat::Yuv422,
        false,
        90,
        StillSpeed::Balanced,
    );
}

#[test]
fn still_lossy_thorough() {
    still_case(
        "still_lossy_thorough",
        (64, 64),
        8,
        ChromaFormat::Yuv420,
        true,
        100,
        StillSpeed::Thorough,
    );
}

#[test]
fn still_lossy_monochrome_thorough() {
    still_case(
        "still_lossy_monochrome_thorough",
        (33, 17),
        10,
        ChromaFormat::Monochrome,
        false,
        60,
        StillSpeed::Thorough,
    );
}

/// The shape that overflowed a 2 MiB test thread: a small lossless
/// 4:4:4 group through the exhaustive search (a partial superblock —
/// forced splits above the searched nodes).
#[test]
fn exhaustive_gop_lossless_444() {
    exhaustive_gop_case(
        "exhaustive_gop_lossless_444",
        (16, 8),
        8,
        ChromaFormat::Yuv444,
        false,
        3,
        0,
    );
}

/// The off-grid lossy sequence (43 × 29, 4:2:0).
#[test]
fn exhaustive_gop_lossy_off_grid() {
    exhaustive_gop_case(
        "exhaustive_gop_lossy_off_grid",
        (43, 29),
        8,
        ChromaFormat::Yuv420,
        false,
        3,
        80,
    );
}

/// One whole 64 × 64 superblock: the search recurses through every
/// level from the superblock to the 4 × 4 leaves.
#[test]
fn exhaustive_gop_whole_superblock() {
    exhaustive_gop_case(
        "exhaustive_gop_whole_superblock",
        (64, 64),
        8,
        ChromaFormat::Yuv420,
        true,
        2,
        100,
    );
}

#[test]
fn exhaustive_gop_10bit_422() {
    exhaustive_gop_case(
        "exhaustive_gop_10bit_422",
        (24, 16),
        10,
        ChromaFormat::Yuv422,
        false,
        2,
        60,
    );
}

#[test]
fn effort_gop_fastest() {
    effort_gop_case("effort_gop_fastest", GopEffort::Fastest, 1);
}

#[test]
fn effort_gop_balanced() {
    effort_gop_case("effort_gop_balanced", GopEffort::Balanced, 1);
}

#[test]
fn effort_gop_thorough_two_threads() {
    effort_gop_case("effort_gop_thorough_two_threads", GopEffort::Thorough, 2);
}

#[test]
fn pyramid_gop_lossy() {
    on_small_stack("pyramid_gop_lossy", None, || {
        let (depth, fmt) = (8, ChromaFormat::Yuv420);
        let frames = gop_frames((32, 24), depth, fmt, false, 5);
        let out = encode_pyramid_gop_yuv_with_q(&frames, 80).expect("pyramid");
        // Reconstructions are listed in display order, as decoded.
        (out.ivf_bytes, gop_planes(depth, fmt, &out.recon))
    });
}

#[test]
fn spatial_layers_lossless() {
    on_small_stack("spatial_layers_lossless", Some(0), || {
        let (depth, fmt) = (8, ChromaFormat::Yuv420);
        let layers = vec![
            gop_frames((17, 9), depth, fmt, false, 2),
            gop_frames((35, 19), depth, fmt, false, 2),
        ];
        let out = encode_spatial_layered_gop_yuv_with_q(&layers, 0).expect("layers");
        // Operating point 0 shows every layer of each temporal unit,
        // lower layer first.
        let mut want = Vec::new();
        for t in 0..2 {
            for layer in &layers {
                let f = &layer[t];
                want.push(planes_of(depth, fmt, &f.y, &f.u, &f.v));
            }
        }
        (out.ivf_bytes, want)
    });
}
