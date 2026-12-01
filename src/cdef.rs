//! §7.15 CDEF (Constrained Directional Enhancement Filter) — the
//! de-ringing pass that sits **after** the §7.14 deblocking filter and
//! before §7.16 upscaling per av1-spec p.318-324.
//!
//! ## Coverage (round 196 — close-out push)
//!
//! This module covers the §7.15 CDEF process end-to-end at the
//! sample-filtering level:
//!
//! * §7.15.1 — [`cdef_frame`]: top-level per-8×8 walk; [`cdef_block`]:
//!   per-block driver that copies `CurrFrame[plane]` into
//!   `CdefFrame[plane]`, then (for non-`-1` `idx` blocks with at least
//!   one non-skip 4×4) invokes the §7.15.2 direction search and the
//!   §7.15.3 primary + secondary filter per plane.
//! * §7.15.2 — [`cdef_direction`]: 8-direction match against the
//!   `partial[8][15]` projection sums, scored via the `Div_Table[9]`
//!   constant; returns `(yDir, var)`.
//! * §7.15.3 — [`cdef_filter_block`]: per-plane filter that walks the
//!   `h × w` plane region, applies the primary tap pair along `dir`
//!   and the secondary tap pair along `(dir ± 2) & 7`, scaled by
//!   [`CDEF_PRI_TAPS`] / [`CDEF_SEC_TAPS`], with the [`constrain`]
//!   damping primitive and a final `Clip3(min, max, ...)` over the
//!   neighbour samples actually consulted.
//!
//! ## Standalone-friendly surface
//!
//! Like the §7.14 driver, the top-level driver takes a small
//! [`CdefFrameContext`] bundling the frame-level inputs plus closures
//! for the §5.11.x decode state the driver reads:
//!
//! * Per-block CDEF index (`cdef_idx[r][c]` per §5.11.56) — `-1` means
//!   "no CDEF for this anchor"; otherwise indexes into the §5.9.19
//!   [`crate::CdefParams::cdef_y_pri_strength`] etc. arrays.
//! * Per-block `Skips[r][c]` (per §5.11.x) — the §7.15.1 `skip`
//!   variable is the conjunction over the 4×4 cells in the 8×8 block.
//! * Per-plane subsampling, bit depth, MI dimensions, [`crate::CdefParams`]
//!   strength schedule.
//!
//! ## Bitstream-conformance gates not enforced here
//!
//! * The caller is responsible for the §5.9.19 `cdef_bits ≤ 3` cap
//!   (the `f(2)` reader guarantees this).
//! * The caller has already populated `CurrFrame[plane]` per §7.12.3
//!   and (optionally) §7.14 deblock pass.
//! * Plane buffers are sized at `(mi_rows * MI_SIZE) >> subY` ×
//!   `(mi_cols * MI_SIZE) >> subX` per av1-spec §5.11.34.
//!
//! ## Out-of-scope for this arc
//!
//! * §7.16 superres upscaling and §7.17 loop restoration — separate
//!   passes that run after CDEF.
//! * Cross-plane SIMD / cache-friendly batched filtering — the
//!   reference loop here mirrors the spec's per-sample formulation.

use crate::cdf::{MI_SIZE, MI_SIZE_LOG2};
use crate::loop_filter::{PlaneBuffer, Sample};
use crate::uncompressed_header_tail::CdefParams;

// =====================================================================
// §7.15 constant lookup tables — av1-spec p.320-324.
// =====================================================================

/// `Cdef_Pri_Taps[2][2]` per av1-spec p.324 lines 17900-17902. Indexed
/// as `[(priStr >> coeffShift) & 1][k]` where `k ∈ {0, 1}` selects the
/// primary tap radius.
pub const CDEF_PRI_TAPS: [[i32; 2]; 2] = [[4, 2], [3, 3]];

/// `Cdef_Sec_Taps[2][2]` per av1-spec p.324 lines 17904-17906. Indexed
/// as `[(priStr >> coeffShift) & 1][k]` where `k ∈ {0, 1}` selects the
/// secondary tap radius.
pub const CDEF_SEC_TAPS: [[i32; 2]; 2] = [[2, 1], [2, 1]];

/// `Cdef_Directions[8][2][2]` per av1-spec p.324 lines 17950-17959.
/// `[dir][k]` returns `(dy, dx)` of the `k`-th tap offset along
/// direction `dir`. `k = 0` is the radius-1 neighbour, `k = 1` is the
/// radius-2 neighbour.
pub const CDEF_DIRECTIONS: [[[i32; 2]; 2]; 8] = [
    [[-1, 1], [-2, 2]],
    [[0, 1], [-1, 2]],
    [[0, 1], [0, 2]],
    [[0, 1], [1, 2]],
    [[1, 1], [2, 2]],
    [[1, 0], [2, 1]],
    [[1, 0], [2, 0]],
    [[1, 0], [2, -1]],
];

/// `Div_Table[9]` per av1-spec p.322 lines 17817-17819. Drives the
/// per-line-length normalisation in the §7.15.2 direction-search cost
/// accumulator.
pub const DIV_TABLE: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];

/// `Cdef_Uv_Dir[2][2][8]` per av1-spec p.321 lines 17716-17721. Indexed
/// as `[subsampling_x][subsampling_y][yDir]`; supplies the chroma
/// `dir` translated from the luma `yDir`. For 4:4:4 (`subX = subY = 0`)
/// the chroma uses `yDir` unchanged; for 4:2:0 / 4:2:2 / 4:4:0 the
/// spec's lookup snaps adjacent directions onto a single chroma
/// direction.
pub const CDEF_UV_DIR: [[[u8; 8]; 2]; 2] = [
    [[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 2, 2, 3, 4, 6, 0]],
    [[7, 0, 2, 4, 5, 6, 6, 6], [0, 1, 2, 3, 4, 5, 6, 7]],
];

// =====================================================================
// §7.15 standalone-driver surface — av1-spec p.319.
// =====================================================================

/// Caller-supplied frame-level inputs the §7.15 driver consults.
///
/// All §5.5 / §5.9.5 / §5.9.19 fields come straight from the parsed
/// frame / sequence header. Per-block predicates are closures so the
/// driver can be exercised in isolation without wiring the full
/// §5.11 decode state.
pub struct CdefFrameContext<'a> {
    /// `MiRows` per §5.9.5.
    pub mi_rows: u32,
    /// `MiCols` per §5.9.5.
    pub mi_cols: u32,
    /// `NumPlanes` per §5.5.2 — `1` for monochrome, `3` otherwise.
    pub num_planes: u8,
    /// `BitDepth` per §5.5.2 (`8`, `10`, or `12`).
    pub bit_depth: u8,
    /// `subsampling_x` per §5.5.2 (`0` or `1`).
    pub subsampling_x: u8,
    /// `subsampling_y` per §5.5.2 (`0` or `1`).
    pub subsampling_y: u8,
    /// `CdefParams` per §5.9.19 — the `(cdef_damping, cdef_bits,
    /// cdef_y_pri_strength[], cdef_y_sec_strength[], cdef_uv_*[])`
    /// schedule. The §7.15.1 driver indexes the strength arrays with
    /// the per-anchor `idx` supplied by [`Self::cdef_idx`].
    pub cdef_params: &'a CdefParams,
    /// `cdef_idx[r][c]` per §5.11.56 — `-1` means "skip CDEF for this
    /// anchor" (the driver still copies `CurrFrame` ↦ `CdefFrame`);
    /// otherwise the value is a CDEF-params index in
    /// `0..(1 << cdef_bits)`.
    pub cdef_idx: &'a dyn Fn(u32, u32) -> i8,
    /// `Skips[r][c]` per §5.11.x — the §7.15.1 `skip` conjunction
    /// over the 8×8 block's four 4×4 cells gates whether the
    /// per-plane filter actually runs.
    pub skip: &'a dyn Fn(u32, u32) -> bool,
}

impl std::fmt::Debug for CdefFrameContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CdefFrameContext")
            .field("mi_rows", &self.mi_rows)
            .field("mi_cols", &self.mi_cols)
            .field("num_planes", &self.num_planes)
            .field("bit_depth", &self.bit_depth)
            .field("subsampling_x", &self.subsampling_x)
            .field("subsampling_y", &self.subsampling_y)
            .field("cdef_params", &self.cdef_params)
            .finish_non_exhaustive()
    }
}

/// r475 — a §7.15 source view: `samples` holds the plane rows `row0
/// .. row0 + samples.len() / cols` (a whole plane when `row0 == 0`,
/// or a band window of it), `plane_rows × plane_cols` is the plane's
/// full extent — the §5.11.52 `is_inside_filter_region` bound every
/// `CdefAvailable` test is taken against. A window must cover every
/// row inside that bound the block's taps reach (the block ± 2).
#[derive(Debug, Clone, Copy)]
pub(crate) struct CdefSrc<'a, S: Sample = i32> {
    pub samples: &'a [S],
    pub cols: usize,
    pub row0: usize,
    pub plane_rows: usize,
    pub plane_cols: usize,
}

impl<'a, S: Sample> CdefSrc<'a, S> {
    /// The whole-plane view of `p`.
    fn of(p: &'a PlaneBuffer<'_, S>) -> Self {
        Self {
            samples: p.samples,
            cols: p.cols as usize,
            row0: 0,
            plane_rows: p.rows as usize,
            plane_cols: p.cols as usize,
        }
    }

    /// `CurrFrame[ plane ][ y ][ x ]` for an in-plane, in-window
    /// position.
    #[inline(always)]
    fn at(&self, y: usize, x: usize) -> i32 {
        self.samples[(y - self.row0) * self.cols + x].widen()
    }
}

// =====================================================================
// §7.15.1 top-level driver. av1-spec p.319 lines 17601-17614.
// =====================================================================

#[cfg(feature = "decoder")]
/// `Num_4x4_Blocks_Wide[BLOCK_8X8] = 2` per §3 (av1-spec p.20). The
/// §7.15.1 walk steps the `(r, c)` cursor by this stride.
const STEP_4: u32 = 2;
#[cfg(feature = "decoder")]
/// `Num_4x4_Blocks_Wide[BLOCK_64X64] = 16` per §3. The §7.15.1
/// `baseR/baseC = r & cdefMask4` anchors are snapped to this stride.
const CDEF_SIZE_4: u32 = 16;
#[cfg(feature = "decoder")]
/// `~(cdefSize4 - 1)` per §7.15.1.
const CDEF_MASK_4: u32 = !(CDEF_SIZE_4 - 1);

#[cfg(feature = "decoder")]
/// §7.15 top-level driver — av1-spec p.319 lines 17601-17614.
///
/// Walks the frame in 8×8 luma blocks (2 × 2 of `MI_SIZE = 4` cells),
/// reads the per-superblock `cdef_idx[baseR][baseC]`, and dispatches to
/// [`cdef_block`].
///
/// `src_planes` is the post-deblock `CurrFrame[plane]` (read-only);
/// `dst_planes` is `CdefFrame[plane]` (written in place). Both have
/// the same `(rows, cols)` shape per the spec's `CdefFrame =
/// CurrFrame.clone(); ...` initialisation.
pub fn cdef_frame<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    src_planes: &[PlaneBuffer<'_, S>],
    dst_planes: &mut [PlaneBuffer<'_, S>],
) {
    let num_planes = ctx
        .num_planes
        .min(src_planes.len() as u8)
        .min(dst_planes.len() as u8);
    let mut r = 0u32;
    while r < ctx.mi_rows {
        let mut c = 0u32;
        while c < ctx.mi_cols {
            let base_r = r & CDEF_MASK_4;
            let base_c = c & CDEF_MASK_4;
            let idx = (ctx.cdef_idx)(base_r, base_c);
            cdef_block(ctx, src_planes, dst_planes, num_planes, r, c, idx);
            c += STEP_4;
        }
        r += STEP_4;
    }
}

#[cfg(feature = "decoder")]
/// r475 — [`cdef_frame`] in place: `planes` holds the §7.14 output
/// (`CurrFrame`) and receives `CdefFrame`, one 64-luma-row band at a
/// time, with a rolling window of the UNFILTERED source rows the
/// band's taps read. §7.15.3 reads `CurrFrame` through `cdef_get_at`
/// at the block ± 2 samples (`Cdef_Directions` offsets are at most 2)
/// bounded by §5.11.52 to the plane, and writes only the block, so a
/// band's blocks need the unfiltered rows `band - 2 .. band_end + 2`:
/// the window keeps the previous band's bottom four rows (already
/// overwritten in `planes`) and takes the rest from `planes` ahead of
/// the writes. Every sample is computed from the same inputs as
/// [`cdef_frame`] — byte-identical — without the frame-sized source
/// copy (73 MiB at 12 MP 4:2:0).
pub fn cdef_frame_in_place<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    planes: &mut [PlaneBuffer<'_, S>],
) {
    let mut stepper = CdefInPlace::new();
    let mut band_r = 0u32;
    while band_r < ctx.mi_rows {
        let band_r1 = (band_r + CdefInPlace::<S>::BAND_MI).min(ctx.mi_rows);
        stepper.band(ctx, planes, band_r, band_r1);
        band_r = band_r1;
    }
}

#[cfg(feature = "decoder")]
/// r481 — [`cdef_frame_in_place`] one 64-luma-row band at a time:
/// the rolling window of UNFILTERED rows the next band's taps read
/// lives here between calls. Bands must be filtered in order, each
/// exactly once; a band's source rows (the band ± 2) must be final
/// deblocked samples when it runs, and nothing else may write the
/// band's rows or the two rows below it before the next band runs.
#[derive(Debug, Default)]
pub(crate) struct CdefInPlace<S: Sample = i32> {
    windows: Vec<Vec<S>>,
    /// Per plane: the frame rows the window currently holds.
    win_rows: Vec<(usize, usize)>,
}

#[cfg(feature = "decoder")]
impl<S: Sample> CdefInPlace<S> {
    #[cfg(feature = "decoder")]
    /// Band height in mi rows (64 luma rows, the §7.15 filter-block
    /// row).
    pub(crate) const BAND_MI: u32 = 16;
    #[cfg(feature = "decoder")]
    const HALO: usize = 2;

    #[cfg(feature = "decoder")]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[cfg(feature = "decoder")]
    /// Filter the mi rows `[ band_r, band_r1 )` in place.
    pub(crate) fn band(
        &mut self,
        ctx: &CdefFrameContext<'_>,
        planes: &mut [PlaneBuffer<'_, S>],
        band_r: u32,
        band_r1: u32,
    ) {
        let num_planes = ctx.num_planes.min(planes.len() as u8) as usize;
        if num_planes == 0 {
            return;
        }
        if self.windows.len() < num_planes {
            self.windows.resize(num_planes, Vec::new());
            self.win_rows.resize(num_planes, (0, 0));
        }
        for (plane, (window, held)) in self
            .windows
            .iter_mut()
            .zip(self.win_rows.iter_mut())
            .take(num_planes)
            .enumerate()
        {
            let sub_y = if plane == 0 {
                0
            } else {
                ctx.subsampling_y as u32
            };
            let pb = &planes[plane];
            let (rows, cols) = (pb.rows as usize, pb.cols as usize);
            let by0 = (((band_r * MI_SIZE as u32) >> sub_y) as usize).min(rows);
            let by1 = (((band_r1 * MI_SIZE as u32) >> sub_y) as usize).min(rows);
            let new0 = by0.saturating_sub(Self::HALO);
            let new1 = (by1 + Self::HALO).min(rows);
            let (old0, old1) = *held;
            if window.is_empty() || old1 <= new0 || new0 < old0 {
                window.clear();
                window.extend_from_slice(&pb.samples[new0 * cols..new1 * cols]);
            } else {
                // Keep the unfiltered rows `new0 .. old1` the previous
                // window holds (they may already be filtered in
                // `planes`), append `old1 .. new1` from the frame.
                let keep = (new0 - old0) * cols;
                window.copy_within(keep.., 0);
                window.truncate((old1 - new0) * cols);
                window.extend_from_slice(&pb.samples[old1 * cols..new1 * cols]);
            }
            *held = (new0, new1);
        }
        let mut srcs = [None, None, None];
        for ((slot, (window, &(row0, _))), pb) in srcs
            .iter_mut()
            .zip(self.windows.iter().zip(self.win_rows.iter()))
            .zip(planes.iter())
            .take(num_planes)
        {
            *slot = Some(CdefSrc {
                samples: window,
                cols: pb.cols as usize,
                row0,
                plane_rows: pb.rows as usize,
                plane_cols: pb.cols as usize,
            });
        }
        cdef_band_in_place(ctx, &srcs, planes, [0; 3], band_r, band_r1);
    }
}

#[cfg(feature = "decoder")]
/// r475 — the §7.15.1 block loop over the mi rows `[ r0, r1 )` from
/// source windows (`srcs[ plane ]`, each covering the band ± 2 rows
/// of the UNFILTERED plane) into `dst_planes` (whole planes, or the
/// band's own row windows with `dst_row0[ plane ]` their first plane
/// row). The copy step is the identity in place; `idx < 0` and the
/// all-skip block leave the samples as they are.
pub(crate) fn cdef_band_in_place<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    srcs: &[Option<CdefSrc<'_, S>>; 3],
    dst_planes: &mut [PlaneBuffer<'_, S>],
    dst_row0: [usize; 3],
    r0: u32,
    r1: u32,
) {
    let num_planes = ctx.num_planes.min(dst_planes.len() as u8);
    let mut r = r0;
    while r < r1.min(ctx.mi_rows) {
        let mut c = 0u32;
        while c < ctx.mi_cols {
            let base_r = r & CDEF_MASK_4;
            let base_c = c & CDEF_MASK_4;
            let idx = (ctx.cdef_idx)(base_r, base_c);
            if idx >= 0 {
                let skip = (ctx.skip)(r, c)
                    && (r + 1 >= ctx.mi_rows || (ctx.skip)(r + 1, c))
                    && (c + 1 >= ctx.mi_cols || (ctx.skip)(r, c + 1))
                    && (r + 1 >= ctx.mi_rows || c + 1 >= ctx.mi_cols || (ctx.skip)(r + 1, c + 1));
                if !skip {
                    let dir = match srcs[0].as_ref() {
                        Some(src0) => cdef_direction_src(ctx, src0, r, c),
                        None => (0, 0),
                    };
                    cdef_block_dir_src(ctx, srcs, dst_planes, dst_row0, num_planes, r, c, idx, dir);
                }
            }
            c += STEP_4;
        }
        r += STEP_4;
    }
}

// =====================================================================
// §7.15.1 CDEF block process. av1-spec p.319-321 lines 17621-17704.
// =====================================================================

#[cfg(feature = "decoder")]
/// §7.15.1 per-8×8 CDEF block driver — av1-spec p.319-321.
///
/// First copies the 8×8 luma block (and its sub-sampled chroma 8×8
/// region) from `src_planes` into `dst_planes`. If `idx == -1` the
/// driver returns immediately after the copy. Otherwise it consults
/// the §5.11.x `skip` predicate over the four 4×4 cells; when **any**
/// of them is non-skip the §7.15.2 direction search runs and the
/// §7.15.3 primary + secondary filter is applied per plane with the
/// schedule selected by `idx`.
///
/// `(r, c)` is in 4×4-block luma coordinates; the block spans
/// `(r..r+2, c..c+2)` (4×4 cells) and `(r*MI_SIZE..r*MI_SIZE+8,
/// c*MI_SIZE..c*MI_SIZE+8)` (luma samples).
pub fn cdef_block<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    src_planes: &[PlaneBuffer<'_, S>],
    dst_planes: &mut [PlaneBuffer<'_, S>],
    num_planes: u8,
    r: u32,
    c: u32,
    idx: i8,
) {
    // av1-spec p.319 lines 17631-17651: copy CurrFrame ↦ CdefFrame
    // for the luma 8×8 block, then the chroma 8×8 sub-sampled block.
    cdef_copy_plane(src_planes, dst_planes, 0, r, c, 0, 0);
    if num_planes > 1 {
        cdef_copy_plane(
            src_planes,
            dst_planes,
            1,
            r,
            c,
            ctx.subsampling_x,
            ctx.subsampling_y,
        );
        cdef_copy_plane(
            src_planes,
            dst_planes,
            2,
            r,
            c,
            ctx.subsampling_x,
            ctx.subsampling_y,
        );
    }
    // av1-spec p.319 line 17664.
    if idx < 0 {
        return;
    }
    // av1-spec p.319 lines 17666-17668.
    let skip = (ctx.skip)(r, c)
        && (r + 1 >= ctx.mi_rows || (ctx.skip)(r + 1, c))
        && (c + 1 >= ctx.mi_cols || (ctx.skip)(r, c + 1))
        && (r + 1 >= ctx.mi_rows || c + 1 >= ctx.mi_cols || (ctx.skip)(r + 1, c + 1));
    if skip {
        return;
    }
    // av1-spec p.319 line 17670: §7.15.2 direction search.
    let dir = cdef_direction(ctx, src_planes, r, c);
    cdef_block_dir(ctx, src_planes, dst_planes, num_planes, r, c, idx, dir);
}

/// r464 — the §7.15.1 per-plane filter stage of [`cdef_block`] with
/// the §7.15.2 direction search already done (`dir = (yDir, var)`):
/// the encoder's strength election evaluates many candidate
/// schedules over the same pre-CDEF samples, whose directions never
/// change, so it searches them once per block and feeds them here.
/// Runs no copy and no skip test — the caller has already established
/// the block is filtered (`idx >= 0`, not all-skip).
#[allow(clippy::too_many_arguments)]
pub fn cdef_block_dir<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    src_planes: &[PlaneBuffer<'_, S>],
    dst_planes: &mut [PlaneBuffer<'_, S>],
    num_planes: u8,
    r: u32,
    c: u32,
    idx: i8,
    dir: (i32, i32),
) {
    let mut srcs = [None, None, None];
    for (slot, p) in srcs.iter_mut().zip(src_planes.iter()) {
        *slot = Some(CdefSrc::of(p));
    }
    cdef_block_dir_src(ctx, &srcs, dst_planes, [0; 3], num_planes, r, c, idx, dir);
}

/// [`cdef_block_dir`] over [`CdefSrc`] views (one per plane; a
/// missing view leaves that plane untouched) into plane buffers
/// that may be row windows (`dst_row0[ plane ]` = the plane row at
/// their row 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cdef_block_dir_src<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    srcs: &[Option<CdefSrc<'_, S>>; 3],
    dst_planes: &mut [PlaneBuffer<'_, S>],
    dst_row0: [usize; 3],
    num_planes: u8,
    r: u32,
    c: u32,
    idx: i8,
    dir: (i32, i32),
) {
    if idx < 0 {
        return;
    }
    let coeff_shift = ctx.bit_depth as i32 - 8;
    let (y_dir, var) = dir;
    // av1-spec p.319 lines 17675-17688: luma filter.
    let idx = idx as usize;
    let pri_str_y = (ctx.cdef_params.cdef_y_pri_strength[idx] as i32) << coeff_shift;
    let sec_str_y = (ctx.cdef_params.cdef_y_sec_strength[idx] as i32) << coeff_shift;
    let dir_y = if pri_str_y == 0 { 0 } else { y_dir };
    let var_str = if (var >> 6) > 0 {
        (floor_log2((var >> 6) as u32) as i32).min(12)
    } else {
        0
    };
    let pri_str_y_scaled = if var != 0 {
        (pri_str_y * (4 + var_str) + 8) >> 4
    } else {
        0
    };
    let damping_y = ctx.cdef_params.cdef_damping as i32 + coeff_shift;
    if let (Some(src), Some(dst)) = (srcs[0].as_ref(), dst_planes.first_mut()) {
        cdef_filter_block_src(
            ctx,
            src,
            dst,
            dst_row0[0],
            0,
            r,
            c,
            pri_str_y_scaled,
            sec_str_y,
            damping_y,
            dir_y,
        );
    }
    // av1-spec p.319 line 17690: terminate when monochrome.
    if num_planes == 1 {
        return;
    }
    // av1-spec p.319 lines 17692-17704: chroma U / V filter.
    let pri_str_uv = (ctx.cdef_params.cdef_uv_pri_strength[idx] as i32) << coeff_shift;
    let sec_str_uv = (ctx.cdef_params.cdef_uv_sec_strength[idx] as i32) << coeff_shift;
    let dir_uv = if pri_str_uv == 0 {
        0
    } else {
        CDEF_UV_DIR[ctx.subsampling_x.min(1) as usize][ctx.subsampling_y.min(1) as usize]
            [y_dir as usize] as i32
    };
    let damping_uv = ctx.cdef_params.cdef_damping as i32 + coeff_shift - 1;
    for (plane, src) in srcs.iter().enumerate().skip(1) {
        if let (Some(src), Some(dst)) = (src.as_ref(), dst_planes.get_mut(plane)) {
            cdef_filter_block_src(
                ctx,
                src,
                dst,
                dst_row0[plane],
                plane as u8,
                r,
                c,
                pri_str_uv,
                sec_str_uv,
                damping_uv,
                dir_uv,
            );
        }
    }
}

#[cfg(feature = "decoder")]
/// §7.15.1 copy-loop helper — av1-spec p.319 lines 17631-17651.
/// Copies the 8×8 (post-subsampling) block from `src_planes[plane]`
/// into `dst_planes[plane]`.
fn cdef_copy_plane<S: Sample>(
    src_planes: &[PlaneBuffer<'_, S>],
    dst_planes: &mut [PlaneBuffer<'_, S>],
    plane: u8,
    r: u32,
    c: u32,
    sub_x: u8,
    sub_y: u8,
) {
    let p = plane as usize;
    let Some(src) = src_planes.get(p) else { return };
    let Some(dst) = dst_planes.get_mut(p) else {
        return;
    };
    let start_y = ((r * MI_SIZE as u32) >> sub_y) as i32;
    let end_y = (((r + STEP_4) * MI_SIZE as u32) >> sub_y) as i32;
    let start_x = ((c * MI_SIZE as u32) >> sub_x) as i32;
    let end_x = (((c + STEP_4) * MI_SIZE as u32) >> sub_x) as i32;
    let cols = src.cols.min(dst.cols) as i32;
    let rows = src.rows.min(dst.rows) as i32;
    for y in start_y..end_y {
        if y < 0 || y >= rows {
            continue;
        }
        for x in start_x..end_x {
            if x < 0 || x >= cols {
                continue;
            }
            let v = src.samples[(y as usize) * (src.cols as usize) + (x as usize)];
            dst.samples[(y as usize) * (dst.cols as usize) + (x as usize)] = v;
        }
    }
}

// =====================================================================
// §7.15.2 CDEF direction process. av1-spec p.321-322 lines 17725-17819.
// =====================================================================

/// §7.15.2 — finds the dominant edge direction for an 8×8 luma block.
///
/// Returns `(yDir, var)`:
///
/// * `yDir ∈ 0..8` — the spec's direction ordinal (see
///   [`CDEF_DIRECTIONS`]).
/// * `var` — `(bestCost - cost[(yDir + 4) & 7]) >> 10`, a measure of
///   direction confidence consumed by §7.15.1 line 17683.
pub fn cdef_direction<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    src_planes: &[PlaneBuffer<'_, S>],
    r: u32,
    c: u32,
) -> (i32, i32) {
    let Some(plane0) = src_planes.first() else {
        return (0, 0);
    };
    cdef_direction_src(ctx, &CdefSrc::of(plane0), r, c)
}

/// [`cdef_direction`] over a [`CdefSrc`] luma view.
pub(crate) fn cdef_direction_src<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    plane0: &CdefSrc<'_, S>,
    r: u32,
    c: u32,
) -> (i32, i32) {
    // av1-spec p.321 lines 17747-17751: zero-init `partial[8][15]` and
    // `cost[8]`.
    let mut cost = [0i32; 8];
    let x0 = (c as i32) << MI_SIZE_LOG2;
    let y0 = (r as i32) << MI_SIZE_LOG2;
    let shift = ctx.bit_depth as i32 - 8;
    let inside = x0 >= 0
        && y0 >= 0
        && x0 + 8 <= plane0.plane_cols as i32
        && y0 + 8 <= plane0.plane_rows as i32;
    // r487 — the block is read once into `x = ( CurrFrame >> ( BitDepth
    // - 8 ) ) - 128` rows (8-bit-range values, so 16-bit lanes), and
    // each `partial[ d ][ .. ]` accumulation of §7.15.2 becomes the
    // addition of a fixed-width run at a row-dependent offset:
    //   partial[ 0 ][ i + j ]          — the row at offset `i`
    //   partial[ 4 ][ 7 + i - j ]      — the reversed row at offset `i`
    //   partial[ 1 ][ i + j / 2 ]      — the pair sums at offset `i`
    //   partial[ 3 ][ 3 + i - j / 2 ]  — the reversed pair sums at `i`
    //   partial[ 5 ][ 3 - i / 2 + j ]  — the row at offset `3 - i / 2`
    //   partial[ 7 ][ i / 2 + j ]      — the row at offset `i / 2`
    //   partial[ 2 ][ i ]              — the row total
    //   partial[ 6 ][ j ]              — the row, at offset 0
    // The sums are the spec's sums in a different order.
    let mut acc = [[0i16; 16]; 8];
    #[inline(always)]
    fn add_run<const N: usize>(dst: &mut [i16; 16], at: usize, run: &[i16; N]) {
        let d: &mut [i16; N] = (&mut dst[at..at + N]).try_into().expect("run fits");
        for j in 0..N {
            d[j] += run[j];
        }
    }
    for i in 0..8usize {
        let mut row = [0i16; 8];
        if inside {
            let base = (y0 as usize + i - plane0.row0) * plane0.cols + x0 as usize;
            let run: &[S; 8] = plane0.samples[base..base + 8]
                .try_into()
                .expect("8-wide run");
            for j in 0..8 {
                row[j] = ((run[j].widen() >> shift) - 128) as i16;
            }
        } else {
            for (j, slot) in row.iter_mut().enumerate() {
                let sx = (x0 + j as i32).clamp(0, plane0.plane_cols as i32 - 1) as usize;
                let sy = (y0 + i as i32).clamp(0, plane0.plane_rows as i32 - 1) as usize;
                *slot = ((plane0.at(sy, sx) >> shift) - 128) as i16;
            }
        }
        let mut reversed = row;
        reversed.reverse();
        let pairs: [i16; 4] = core::array::from_fn(|k| row[2 * k] + row[2 * k + 1]);
        let mut pairs_reversed = pairs;
        pairs_reversed.reverse();
        add_run(&mut acc[0], i, &row);
        add_run(&mut acc[4], i, &reversed);
        add_run(&mut acc[1], i, &pairs);
        add_run(&mut acc[3], i, &pairs_reversed);
        add_run(&mut acc[5], 3 - i / 2, &row);
        add_run(&mut acc[7], i / 2, &row);
        add_run(&mut acc[6], 0, &row);
        acc[2][i] = row.iter().sum();
    }
    let partial: [[i32; 15]; 8] =
        core::array::from_fn(|d| core::array::from_fn(|k| i32::from(acc[d][k])));
    for &v in &partial[2][..8] {
        cost[2] += v * v;
    }
    for &v in &partial[6][..8] {
        cost[6] += v * v;
    }
    cost[2] *= DIV_TABLE[8];
    cost[6] *= DIV_TABLE[8];
    // av1-spec p.322 lines 17775-17784: directions 0 and 4 — paired
    // partial sums normalised by Div_Table[i + 1].
    for i in 0..7usize {
        cost[0] += (partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i])
            * DIV_TABLE[i + 1];
        cost[4] += (partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i])
            * DIV_TABLE[i + 1];
    }
    cost[0] += partial[0][7] * partial[0][7] * DIV_TABLE[8];
    cost[4] += partial[4][7] * partial[4][7] * DIV_TABLE[8];
    // av1-spec p.322 lines 17785-17795: the four oblique directions
    // 1, 3, 5, 7 — middle slab (indices 3..=7) sums of squares scaled
    // by Div_Table[8], plus paired-tail term scaled by Div_Table[2*j +
    // 2].
    let mut i = 1usize;
    while i < 8 {
        for j in 0..5usize {
            cost[i] += partial[i][3 + j] * partial[i][3 + j];
        }
        cost[i] *= DIV_TABLE[8];
        for j in 0..3usize {
            cost[i] += (partial[i][j] * partial[i][j] + partial[i][10 - j] * partial[i][10 - j])
                * DIV_TABLE[2 * j + 2];
        }
        i += 2;
    }
    // av1-spec p.322 lines 17796-17811: pick `yDir = argmax_i cost[i]`
    // (strict > so ties go to the lowest index, matching the spec's
    // `if (cost[i] > bestCost)` ordering); compute the variance.
    let mut best_cost = 0i32;
    let mut y_dir = 0i32;
    for (k, &c_k) in cost.iter().enumerate() {
        if c_k > best_cost {
            best_cost = c_k;
            y_dir = k as i32;
        }
    }
    let var = (best_cost - cost[((y_dir + 4) & 7) as usize]) >> 10;
    (y_dir, var)
}

// =====================================================================
// §7.15.3 CDEF filter process. av1-spec p.323-324 lines 17823-17894.
// =====================================================================

/// §7.15.3 — per-plane CDEF filter.
///
/// Walks the `h × w` plane region of the 8×8 block (`h = 8 >> subY`,
/// `w = 8 >> subX`), and for each output sample computes
/// `Clip3(min, max, x + ((8 + sum - (sum < 0)) >> 4))` where `sum`
/// accumulates contributions from the [`CDEF_PRI_TAPS`] / [`CDEF_SEC_TAPS`]
/// taps along `dir` (primary) and `(dir ± 2) & 7` (secondary), and
/// `min` / `max` track the min/max of the neighbour samples actually
/// consulted.
#[allow(clippy::too_many_arguments)]
pub fn cdef_filter_block<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    src_planes: &[PlaneBuffer<'_, S>],
    dst_planes: &mut [PlaneBuffer<'_, S>],
    plane: u8,
    r: u32,
    c: u32,
    pri_str: i32,
    sec_str: i32,
    damping: i32,
    dir: i32,
) {
    let p = plane as usize;
    let Some(src) = src_planes.get(p) else { return };
    let Some(dst) = dst_planes.get_mut(p) else {
        return;
    };
    let src = CdefSrc::of(src);
    cdef_filter_block_src(
        ctx, &src, dst, 0, plane, r, c, pri_str, sec_str, damping, dir,
    );
}

/// [`cdef_filter_block`] from a [`CdefSrc`] view into one plane
/// buffer that may be a row window of the plane (`dst_row0` = the
/// plane row at `dst.samples[ 0 ]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cdef_filter_block_src<S: Sample>(
    ctx: &CdefFrameContext<'_>,
    src: &CdefSrc<'_, S>,
    dst: &mut PlaneBuffer<'_, S>,
    dst_row0: usize,
    plane: u8,
    r: u32,
    c: u32,
    pri_str: i32,
    sec_str: i32,
    damping: i32,
    dir: i32,
) {
    // av1-spec p.323 lines 17860-17866.
    let (sub_x, sub_y) = if plane == 0 {
        (0u8, 0u8)
    } else {
        (ctx.subsampling_x, ctx.subsampling_y)
    };
    let coeff_shift = ctx.bit_depth as i32 - 8;
    let x0 = ((c as i32) * MI_SIZE as i32) >> sub_x;
    let y0 = ((r as i32) * MI_SIZE as i32) >> sub_y;
    let w = 8i32 >> sub_x;
    let h = 8i32 >> sub_y;
    let plane_w = src.plane_cols as i32;
    let plane_h = src.plane_rows as i32;
    // r464 — both strengths zero: every `constrain` term is 0, so
    // `sum = 0`, `delta = 0` and `Clip3(min, max, x) = x` (the centre
    // sample is inside its own neighbour range). The block already
    // holds `x` from the §7.15.1 copy — nothing to write.
    if pri_str == 0 && sec_str == 0 {
        return;
    }
    // §7.15.3 line 17876: `(priStr >> coeffShift) & 1` selects the tap
    // row.
    let pri_row = ((pri_str >> coeff_shift) & 1) as usize;
    // The spec also uses `(priStr >> coeffShift) & 1` for the secondary
    // tap row (av1-spec p.323 line 17884), not `secStr`.
    let sec_row = pri_row;
    let pri_taps = CDEF_PRI_TAPS[pri_row];
    let sec_taps = CDEF_SEC_TAPS[sec_row];
    // `constrain`'s `dampingAdj = Max(0, damping - FloorLog2(threshold))`
    // depends only on the strength: hoisted out of the sample loop.
    let pri_adj = if pri_str == 0 {
        0
    } else {
        (damping - floor_log2(pri_str as u32) as i32).max(0)
    };
    let sec_adj = if sec_str == 0 {
        0
    } else {
        (damping - floor_log2(sec_str as u32) as i32).max(0)
    };
    // Tap offsets `(dy, dx)` for the primary direction and the two
    // secondary directions, per `k`.
    let dir_p = (dir & 7) as usize;
    let dir_s0 = ((dir - 2) & 7) as usize;
    let dir_s1 = ((dir + 2) & 7) as usize;
    let src_cols = src.cols;
    let dst_cols = dst.cols as usize;
    // r475 — interior fast path: when the block and its 2-sample tap
    // reach (`Cdef_Directions` offsets are at most 2) lie inside the
    // plane, every `CdefAvailable` test is true, so each tap of a
    // sample row is the contiguous source run at a fixed offset and
    // the §7.15.3 sums run branch-free across the row (same integer
    // sums, same min / max — the output is identical to the general
    // path below, which keeps the per-sample availability test for
    // the picture-edge blocks). 32 % of a 12 MP still decode was the
    // general path.
    if y0 >= 2 && x0 >= 2 && y0 + h + 2 <= plane_h && x0 + w + 2 <= plane_w {
        // A zero-strength tap adds nothing to the sum (`constrain` is
        // 0 at threshold 0), so only the taps of a nonzero strength are
        // listed: four primary and / or eight secondary.
        let mut taps = [CdefTap::default(); 12];
        let mut n = 0;
        let mut total_weight = 0;
        for k in 0..2usize {
            for sign in [-1i32, 1i32] {
                if pri_str != 0 {
                    let (dy, dx) = (CDEF_DIRECTIONS[dir_p][k][0], CDEF_DIRECTIONS[dir_p][k][1]);
                    taps[n] = CdefTap {
                        offset: (sign * dy) as isize * src_cols as isize + (sign * dx) as isize,
                        weight: pri_taps[k],
                        strength: pri_str,
                        adj: pri_adj.min(31),
                    };
                    total_weight += pri_taps[k];
                    n += 1;
                }
                if sec_str != 0 {
                    for d2 in [dir_s0, dir_s1] {
                        let (dy, dx) = (CDEF_DIRECTIONS[d2][k][0], CDEF_DIRECTIONS[d2][k][1]);
                        taps[n] = CdefTap {
                            offset: (sign * dy) as isize * src_cols as isize + (sign * dx) as isize,
                            weight: sec_taps[k],
                            strength: sec_str,
                            adj: sec_adj.min(31),
                        };
                        total_weight += sec_taps[k];
                        n += 1;
                    }
                }
            }
        }
        // The final `Clip3( min, max, x + delta )` over the twelve
        // neighbours can only bind when the listed weights total more
        // than 16. Each `constrain` term is bounded by its own
        // difference, so with `D` the largest positive difference of a
        // listed tap and total weight `T`: `sum <= T * D`, and `delta =
        // ( 8 + sum ) >> 4 <= D` whenever `( T - 16 ) * D < 8` — always
        // for `T <= 16` (`D = 0` gives `delta <= 0`); likewise `delta
        // >= -N` for the largest negative difference `N` (`( 7 - T * N
        // ) >> 4 >= -N` iff `7 + ( 16 - T ) * N >= 0`). `x + delta`
        // then lies between two listed neighbours (or is `x`), inside
        // the envelope of all twelve, and the clip is the identity:
        // one strength alone (weights total 12) needs no envelope.
        let envelope = total_weight > 16;
        let geom = (
            y0 as usize - src.row0,
            x0 as usize,
            h as usize,
            src_cols,
            dst_cols,
        );
        let drow0 = (y0 as usize - dst_row0) * dst_cols;
        let dst_rows = &mut dst.samples[drow0..];
        if w == 8 {
            cdef_filter_rows::<8, S>(src.samples, dst_rows, geom, &taps[..n], envelope);
        } else {
            cdef_filter_rows::<4, S>(src.samples, dst_rows, geom, &taps[..n], envelope);
        }
        return;
    }
    // §7.15.1 is_inside_filter_region (av1-spec p.103 §5.11.52) checks
    // the candidate position against `(0, 0)..(MiRows, MiCols)` in
    // 4×4 units. For the per-plane filter that's equivalent to
    // `(0, 0)..(plane_h, plane_w)` in samples after subsampling.
    for i in 0..h {
        let py = y0 + i;
        if py < 0 || py >= plane_h {
            continue;
        }
        for j in 0..w {
            let px = x0 + j;
            if px < 0 || px >= plane_w {
                continue;
            }
            let x = src.at(py as usize, px as usize);
            let mut sum = 0i32;
            let mut max_v = x;
            let mut min_v = x;
            // av1-spec p.323-324 lines 17872-17891: primary +
            // secondary tap accumulation over `k ∈ {0, 1}` × sign ∈
            // {-1, +1}.
            for k in 0..2usize {
                for sign in [-1i32, 1i32] {
                    // Primary tap along `dir`.
                    let (dy, dx) = (CDEF_DIRECTIONS[dir_p][k][0], CDEF_DIRECTIONS[dir_p][k][1]);
                    let (ty, tx) = (py + sign * dy, px + sign * dx);
                    if ty >= 0 && ty < plane_h && tx >= 0 && tx < plane_w {
                        let p_val = src.at(ty as usize, tx as usize);
                        sum += pri_taps[k] * constrain_adj(p_val - x, pri_str, pri_adj);
                        max_v = max_v.max(p_val);
                        min_v = min_v.min(p_val);
                    }
                    // Secondary taps along `(dir ± 2) & 7`.
                    for d2 in [dir_s0, dir_s1] {
                        let (dy, dx) = (CDEF_DIRECTIONS[d2][k][0], CDEF_DIRECTIONS[d2][k][1]);
                        let (ty, tx) = (py + sign * dy, px + sign * dx);
                        if ty >= 0 && ty < plane_h && tx >= 0 && tx < plane_w {
                            let s_val = src.at(ty as usize, tx as usize);
                            sum += sec_taps[k] * constrain_adj(s_val - x, sec_str, sec_adj);
                            max_v = max_v.max(s_val);
                            min_v = min_v.min(s_val);
                        }
                    }
                }
            }
            // av1-spec p.324 line 17892.
            let delta = (8 + sum - i32::from(sum < 0)) >> 4;
            let out = clip3(min_v, max_v, x + delta);
            dst.samples[(py as usize - dst_row0) * dst_cols + (px as usize)] = S::narrow(out);
        }
    }
}

/// [`constrain`] with the `dampingAdj` term precomputed by the caller.
/// r475 — one §7.15.3 tap of the interior fast path: the source
/// offset of the tap row relative to the centre row, the
/// `Cdef_Pri_Taps` / `Cdef_Sec_Taps` weight, the strength and the
/// hoisted `dampingAdj` (clamped to 31 so the shift is total).
#[derive(Clone, Copy, Default)]
struct CdefTap {
    offset: isize,
    weight: i32,
    strength: i32,
    adj: i32,
}

/// r475 — the §7.15.3 filter over an interior `W × h` block whose
/// every tap is inside the plane (`CdefAvailable == 1` throughout);
/// `y0` is the block's first row inside `src` (window-relative) and
/// `dst` starts at the block's first row:
/// per sample row, each tap is the contiguous source run at
/// `offset`, and the twelve `constrain` terms, the min / max
/// envelope and the final `Clip3` run branch-free across the row.
/// `constrain` with a zero threshold is `Min( Abs( diff ), Max( 0 -
/// shifted, 0 ) ) = 0`. Integer sums in any order are the spec's sums.
///
/// `taps` lists the taps of nonzero strength; `envelope` says whether
/// the final clip can bind (see the caller) — when it cannot, the
/// min / max over the neighbours is not computed.
#[inline(always)]
fn cdef_filter_rows<const W: usize, S: Sample>(
    src: &[S],
    dst: &mut [S],
    (y0, x0, h, src_cols, dst_cols): (usize, usize, usize, usize, usize),
    taps: &[CdefTap],
    envelope: bool,
) {
    // r487 — 16-bit lanes. Every quantity of the §7.15.3 sample
    // process fits: samples are below `1 << BitDepth` (at most 4095),
    // a difference is within ±4095, a `constrain` result is bounded
    // by its strength (at most `15 << 4` primary, `4 << 4`
    // secondary), and the twelve weighted terms sum to at most
    // `12 * 240 + 12 * 64 = 3648` in magnitude. The eight samples of
    // a row are one 128-bit vector instead of two.
    #[inline(always)]
    fn narrow<const W: usize, S: Sample>(run: &[S]) -> [i16; W] {
        let run: &[S; W] = run.try_into().expect("W-wide run");
        core::array::from_fn(|j| run[j].widen() as i16)
    }
    /// One tap's weighted `constrain` term per lane.
    #[inline(always)]
    fn term<const W: usize>(tap: &CdefTap, tap_row: &[i16; W], centre: &[i16; W]) -> [i16; W] {
        let (weight, strength) = (tap.weight as i16, tap.strength as i16);
        // A shift of 15 already clears every 12-bit magnitude.
        let adj = tap.adj.min(15);
        core::array::from_fn(|j| {
            let diff = tap_row[j].wrapping_sub(centre[j]);
            let abs_diff = diff.wrapping_abs();
            let v = abs_diff.min(strength.wrapping_sub(abs_diff >> adj).max(0));
            let sgn = diff >> 15;
            weight.wrapping_mul((v ^ sgn).wrapping_sub(sgn))
        })
    }
    for i in 0..h {
        let row0 = (y0 + i) * src_cols + x0;
        let centre: [i16; W] = narrow(&src[row0..row0 + W]);
        let drow = i * dst_cols + x0;
        let mut sum = [0i16; W];
        let out_row: &mut [S; W];
        if envelope {
            let mut max_v = centre;
            let mut min_v = centre;
            for tap in taps {
                let start = (row0 as isize + tap.offset) as usize;
                let tap_row: [i16; W] = narrow(&src[start..start + W]);
                let t = term(tap, &tap_row, &centre);
                for j in 0..W {
                    sum[j] = sum[j].wrapping_add(t[j]);
                    max_v[j] = max_v[j].max(tap_row[j]);
                    min_v[j] = min_v[j].min(tap_row[j]);
                }
            }
            out_row = (&mut dst[drow..drow + W]).try_into().expect("W-wide run");
            for j in 0..W {
                let s = sum[j];
                let delta = (8 + s + (s >> 15)) >> 4;
                out_row[j] = S::narrow(i32::from((centre[j] + delta).max(min_v[j]).min(max_v[j])));
            }
        } else {
            for tap in taps {
                let start = (row0 as isize + tap.offset) as usize;
                let tap_row: [i16; W] = narrow(&src[start..start + W]);
                let t = term(tap, &tap_row, &centre);
                for j in 0..W {
                    sum[j] = sum[j].wrapping_add(t[j]);
                }
            }
            out_row = (&mut dst[drow..drow + W]).try_into().expect("W-wide run");
            for j in 0..W {
                let s = sum[j];
                let delta = (8 + s + (s >> 15)) >> 4;
                out_row[j] = S::narrow(i32::from(centre[j] + delta));
            }
        }
    }
}

#[inline]
fn constrain_adj(diff: i32, threshold: i32, damping_adj: i32) -> i32 {
    if threshold == 0 {
        return 0;
    }
    let abs_diff = diff.unsigned_abs() as i32;
    let shifted = if damping_adj >= 31 {
        0
    } else {
        abs_diff >> damping_adj
    };
    let inner = (threshold - shifted).max(0);
    let v = abs_diff.min(inner);
    if diff < 0 { -v } else { v }
}

/// §7.15.3 `constrain` primitive — av1-spec p.324 lines 17919-17925.
///
/// `dampingAdj = Max(0, damping - FloorLog2(threshold))`. Returns
/// `sign(diff) * Clip3(0, |diff|, threshold - (|diff| >> dampingAdj))`.
/// Returns `0` when `threshold == 0`.
#[must_use]
pub fn constrain(diff: i32, threshold: i32, damping: i32) -> i32 {
    if threshold == 0 {
        return 0;
    }
    let damping_adj = (damping - floor_log2(threshold as u32) as i32).max(0);
    let sign = if diff < 0 { -1i32 } else { 1i32 };
    let abs_diff = diff.unsigned_abs() as i32;
    let shifted = if damping_adj >= 31 {
        0
    } else {
        abs_diff >> damping_adj
    };
    let inner = (threshold - shifted).max(0);
    sign * clip3(0, abs_diff, inner)
}

/// §3 `FloorLog2(x)` — floor of `log2(x)`. `floor_log2(0) = 0` per
/// the spec's `BitCount(x) - 1` definition collapsing to 0 for the
/// degenerate input (callers never invoke at 0 — `constrain` gates on
/// `threshold == 0` first; the direction-search `var >> 6` gate also
/// excludes 0).
#[inline]
fn floor_log2(x: u32) -> u32 {
    if x == 0 { 0 } else { 31 - x.leading_zeros() }
}

/// §3 `Clip3(a, b, x)` — clamp `x` to `[a, b]`.
#[inline]
fn clip3(a: i32, b: i32, x: i32) -> i32 {
    if x < a {
        a
    } else if x > b {
        b
    } else {
        x
    }
}

// =====================================================================
// Tests.
// =====================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uncompressed_header_tail::CDEF_MAX_STRENGTHS;

    fn make_params(damping: u8) -> CdefParams {
        CdefParams {
            cdef_damping: damping,
            cdef_bits: 0,
            cdef_y_pri_strength: [0; CDEF_MAX_STRENGTHS],
            cdef_y_sec_strength: [0; CDEF_MAX_STRENGTHS],
            cdef_uv_pri_strength: [0; CDEF_MAX_STRENGTHS],
            cdef_uv_sec_strength: [0; CDEF_MAX_STRENGTHS],
            short_circuited: false,
        }
    }

    /// Deterministic sample source for the kernel equivalence tests.
    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// r487 — the lane-wise interior filter rows against the §7.15.3
    /// sample process written out per sample with [`constrain`]: every
    /// direction, both tap parities, 8 / 10 / 12-bit strengths and
    /// dampings, luma (8×8) and 4:2:0 chroma (4×4) blocks, on noise
    /// spanning the whole sample range.
    #[test]
    fn interior_filter_rows_match_the_per_sample_process() {
        let mut state = 0x1234_5678_9ABC_DEF1u64;
        for bit_depth in [8u8, 10, 12] {
            let shift = i32::from(bit_depth) - 8;
            let max = (1i32 << bit_depth) - 1;
            for (plane, sub) in [(0u8, 0u8), (1, 1)] {
                let (rows, cols) = (32u32 >> sub, 32u32 >> sub);
                for trial in 0..160u32 {
                    let mut s: Vec<i32> = (0..rows * cols)
                        .map(|_| {
                            let v = xorshift(&mut state);
                            // Mix of full-range noise and gentle texture.
                            if trial % 2 == 0 {
                                (v % (max as u64 + 1)) as i32
                            } else {
                                (max / 2 + (v % 64) as i32 - 32).clamp(0, max)
                            }
                        })
                        .collect();
                    let mut d = s.clone();
                    let pri_str = ((xorshift(&mut state) % 16) as i32) << shift;
                    let sec_raw = (xorshift(&mut state) % 4) as i32;
                    let sec_str = (if sec_raw == 3 { 4 } else { sec_raw }) << shift;
                    let damping = 3 + (xorshift(&mut state) % 4) as i32 + shift;
                    let dir = (xorshift(&mut state) % 8) as i32;
                    let params = make_params(3);
                    let ctx = CdefFrameContext {
                        mi_rows: 8,
                        mi_cols: 8,
                        num_planes: 3,
                        bit_depth,
                        subsampling_x: sub,
                        subsampling_y: sub,
                        cdef_params: &params,
                        cdef_idx: &|_, _| 0,
                        skip: &|_, _| false,
                    };
                    // Block (r, c) = (2, 2): interior on every plane.
                    let (r, c) = (2u32, 2u32);
                    let src_buf = PlaneBuffer {
                        rows,
                        cols,
                        samples: &mut s,
                    };
                    let mut dst_buf = PlaneBuffer {
                        rows,
                        cols,
                        samples: &mut d,
                    };
                    let src = CdefSrc::of(&src_buf);
                    cdef_filter_block_src(
                        &ctx,
                        &src,
                        &mut dst_buf,
                        0,
                        plane,
                        r,
                        c,
                        pri_str,
                        sec_str,
                        damping,
                        dir,
                    );
                    if pri_str == 0 && sec_str == 0 {
                        continue;
                    }
                    let (x0, y0) = ((c * 4) >> sub, (r * 4) >> sub);
                    let n = 8u32 >> sub;
                    let coeff_shift = shift;
                    let pri_row = ((pri_str >> coeff_shift) & 1) as usize;
                    let at = |y: i32, x: i32| src.samples[(y as u32 * cols) as usize + x as usize];
                    for i in 0..n as i32 {
                        for j in 0..n as i32 {
                            let (py, px) = (y0 as i32 + i, x0 as i32 + j);
                            let x = at(py, px);
                            let (mut sum, mut lo, mut hi) = (0i32, x, x);
                            for k in 0..2usize {
                                for sign in [-1i32, 1] {
                                    let dp = CDEF_DIRECTIONS[(dir & 7) as usize][k];
                                    let p = at(py + sign * dp[0], px + sign * dp[1]);
                                    sum += CDEF_PRI_TAPS[pri_row][k]
                                        * constrain(p - x, pri_str, damping);
                                    lo = lo.min(p);
                                    hi = hi.max(p);
                                    for d2 in [(dir - 2) & 7, (dir + 2) & 7] {
                                        let ds = CDEF_DIRECTIONS[d2 as usize][k];
                                        let q = at(py + sign * ds[0], px + sign * ds[1]);
                                        sum += CDEF_SEC_TAPS[pri_row][k]
                                            * constrain(q - x, sec_str, damping);
                                        lo = lo.min(q);
                                        hi = hi.max(q);
                                    }
                                }
                            }
                            let want = clip3(lo, hi, x + ((8 + sum - i32::from(sum < 0)) >> 4));
                            assert_eq!(
                                dst_buf.samples[(py as u32 * cols) as usize + px as usize],
                                want,
                                "bd={bit_depth} plane={plane} trial={trial} ({i},{j}) \
                                 pri={pri_str} sec={sec_str} damping={damping} dir={dir}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// r487 — the run-wise direction search against the §7.15.2
    /// `partial[ ][ ]` accumulation written out per sample.
    #[test]
    fn direction_search_matches_the_per_sample_accumulation() {
        let mut state = 0x0F0F_1234_ABCD_9876u64;
        for bit_depth in [8u8, 10, 12] {
            let shift = i32::from(bit_depth) - 8;
            let max = (1u64 << bit_depth) - 1;
            for trial in 0..300u32 {
                let mut s: Vec<i32> = (0..24 * 24)
                    .map(|k| {
                        let v = xorshift(&mut state);
                        match trial % 3 {
                            0 => (v % (max + 1)) as i32,
                            // Oriented stripes plus noise.
                            1 => {
                                ((((k % 24) * (1 + trial as usize % 5) + (k / 24) * 3) as u64 * 37
                                    + v % 8)
                                    % (max + 1)) as i32
                            }
                            _ => ((max / 2) as i32 + (v % 16) as i32 - 8).max(0),
                        }
                    })
                    .collect();
                let params = make_params(3);
                let ctx = CdefFrameContext {
                    mi_rows: 6,
                    mi_cols: 6,
                    num_planes: 1,
                    bit_depth,
                    subsampling_x: 0,
                    subsampling_y: 0,
                    cdef_params: &params,
                    cdef_idx: &|_, _| 0,
                    skip: &|_, _| false,
                };
                let buf = PlaneBuffer {
                    rows: 24,
                    cols: 24,
                    samples: &mut s,
                };
                for (r, c) in [(0u32, 0u32), (2, 2), (4, 4), (0, 4)] {
                    let got = cdef_direction(&ctx, std::slice::from_ref(&buf), r, c);
                    let mut partial = [[0i32; 15]; 8];
                    for i in 0..8usize {
                        for j in 0..8usize {
                            let x = (buf.samples[(r as usize * 4 + i) * 24 + c as usize * 4 + j]
                                >> shift)
                                - 128;
                            partial[0][i + j] += x;
                            partial[1][i + j / 2] += x;
                            partial[2][i] += x;
                            partial[3][3 + i - j / 2] += x;
                            partial[4][7 + i - j] += x;
                            partial[5][3 - i / 2 + j] += x;
                            partial[6][j] += x;
                            partial[7][i / 2 + j] += x;
                        }
                    }
                    let mut cost = [0i32; 8];
                    cost[2] = partial[2][..8].iter().map(|v| v * v).sum();
                    cost[6] = partial[6][..8].iter().map(|v| v * v).sum();
                    cost[2] *= DIV_TABLE[8];
                    cost[6] *= DIV_TABLE[8];
                    for i in 0..7 {
                        cost[0] += (partial[0][i] * partial[0][i]
                            + partial[0][14 - i] * partial[0][14 - i])
                            * DIV_TABLE[i + 1];
                        cost[4] += (partial[4][i] * partial[4][i]
                            + partial[4][14 - i] * partial[4][14 - i])
                            * DIV_TABLE[i + 1];
                    }
                    cost[0] += partial[0][7] * partial[0][7] * DIV_TABLE[8];
                    cost[4] += partial[4][7] * partial[4][7] * DIV_TABLE[8];
                    for d in [1usize, 3, 5, 7] {
                        for j in 0..5 {
                            cost[d] += partial[d][3 + j] * partial[d][3 + j];
                        }
                        cost[d] *= DIV_TABLE[8];
                        for j in 0..3 {
                            cost[d] += (partial[d][j] * partial[d][j]
                                + partial[d][10 - j] * partial[d][10 - j])
                                * DIV_TABLE[2 * j + 2];
                        }
                    }
                    let (mut best, mut y_dir) = (0i32, 0i32);
                    for (d, &v) in cost.iter().enumerate() {
                        if v > best {
                            best = v;
                            y_dir = d as i32;
                        }
                    }
                    let var = (best - cost[((y_dir + 4) & 7) as usize]) >> 10;
                    assert_eq!(got, (y_dir, var), "bd={bit_depth} trial={trial} ({r},{c})");
                }
            }
        }
    }

    #[test]
    fn constrain_returns_zero_for_zero_threshold() {
        // av1-spec p.324 line 17920: `!threshold ⇒ 0`.
        assert_eq!(constrain(5, 0, 3), 0);
        assert_eq!(constrain(-7, 0, 3), 0);
    }

    #[test]
    fn constrain_signs_match_diff_sign() {
        // For modest |diff| ≤ threshold and dampingAdj that doesn't
        // shift |diff| past threshold, constrain returns +/- diff
        // verbatim.
        // diff=5, threshold=16, damping=8. floor_log2(16)=4 ⇒ dampingAdj=4.
        // |diff|>>4 = 0. clip3(0, 5, 16 - 0) = 5. → sign(+) * 5 = 5.
        assert_eq!(constrain(5, 16, 8), 5);
        assert_eq!(constrain(-5, 16, 8), -5);
    }

    #[test]
    fn constrain_large_diff_clamped_by_threshold_minus_shifted() {
        // diff=20, threshold=8, damping=4 ⇒ dampingAdj = max(0, 4 -
        // floor_log2(8)) = max(0, 4-3) = 1. |diff|>>1 = 10.
        // threshold - 10 = -2 ⇒ inner clamps to 0. → 0.
        assert_eq!(constrain(20, 8, 4), 0);
    }

    #[test]
    fn cdef_directions_table_matches_spec() {
        // av1-spec p.324 lines 17950-17959 — sanity-check three rows.
        assert_eq!(CDEF_DIRECTIONS[0], [[-1, 1], [-2, 2]]);
        assert_eq!(CDEF_DIRECTIONS[2], [[0, 1], [0, 2]]);
        assert_eq!(CDEF_DIRECTIONS[7], [[1, 0], [2, -1]]);
    }

    #[test]
    fn div_table_matches_spec() {
        // av1-spec p.322 lines 17817-17819.
        assert_eq!(DIV_TABLE, [0, 840, 420, 280, 210, 168, 140, 120, 105]);
    }

    #[test]
    fn cdef_uv_dir_lookup_identity_for_444() {
        // av1-spec p.321 — `subX = subY = 0` row passes yDir unchanged.
        for (idx, &mapped) in CDEF_UV_DIR[0][0].iter().enumerate() {
            assert_eq!(mapped, idx as u8);
        }
    }

    #[test]
    fn direction_search_uniform_block_returns_zero_var() {
        // A uniform 100-luma block has zero high-pass projection
        // energy along every direction ⇒ bestCost = 0, var = 0.
        let samples = vec![100i32; 16 * 16];
        let mut s = samples.clone();
        let plane = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut s,
        };
        let params = make_params(3);
        let ctx = CdefFrameContext {
            mi_rows: 4,
            mi_cols: 4,
            num_planes: 1,
            bit_depth: 8,
            subsampling_x: 0,
            subsampling_y: 0,
            cdef_params: &params,
            cdef_idx: &|_, _| -1,
            skip: &|_, _| true,
        };
        let (y_dir, var) = cdef_direction(&ctx, std::slice::from_ref(&plane), 0, 0);
        assert_eq!(y_dir, 0);
        assert_eq!(var, 0);
    }

    #[test]
    fn direction_search_horizontal_stripes_pick_direction_2() {
        // A block whose samples vary along y only (horizontal stripes
        // — rows of equal value, varying between rows) has its edge
        // direction *along* the stripes, i.e. horizontal. Direction 2
        // has tap offsets `(0, ±1) / (0, ±2)` (av1-spec p.324 row
        // [[0,1],[0,2]]) — taps move purely along x, i.e. along a
        // horizontal edge. `partial[2][i] = sum over j` collects each
        // row's running total, which is the largest-variance
        // projection for row-varying input, hence the largest cost
        // and the winning direction.
        let mut samples = vec![0i32; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                samples[y * 16 + x] = 128 + (y as i32) * 10;
            }
        }
        let mut s = samples.clone();
        let plane = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut s,
        };
        let params = make_params(3);
        let ctx = CdefFrameContext {
            mi_rows: 4,
            mi_cols: 4,
            num_planes: 1,
            bit_depth: 8,
            subsampling_x: 0,
            subsampling_y: 0,
            cdef_params: &params,
            cdef_idx: &|_, _| -1,
            skip: &|_, _| true,
        };
        let (y_dir, _) = cdef_direction(&ctx, std::slice::from_ref(&plane), 0, 0);
        assert_eq!(
            y_dir, 2,
            "horizontal stripes ⇒ edge runs horizontally ⇒ direction 2"
        );
    }

    #[test]
    fn direction_search_vertical_stripes_pick_direction_6() {
        // A block whose samples vary along x only (vertical stripes)
        // has its edge direction *along* the stripes, i.e. vertical.
        // Direction 6 has tap offsets `(1, 0) / (2, 0)` (av1-spec
        // p.324 row [[1,0],[2,0]]) — taps move purely along y.
        let mut samples = vec![0i32; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                samples[y * 16 + x] = 128 + (x as i32) * 10;
            }
        }
        let mut s = samples.clone();
        let plane = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut s,
        };
        let params = make_params(3);
        let ctx = CdefFrameContext {
            mi_rows: 4,
            mi_cols: 4,
            num_planes: 1,
            bit_depth: 8,
            subsampling_x: 0,
            subsampling_y: 0,
            cdef_params: &params,
            cdef_idx: &|_, _| -1,
            skip: &|_, _| true,
        };
        let (y_dir, _) = cdef_direction(&ctx, std::slice::from_ref(&plane), 0, 0);
        assert_eq!(
            y_dir, 6,
            "vertical stripes ⇒ edge runs vertically ⇒ direction 6"
        );
    }

    #[cfg(feature = "decoder")]
    #[test]
    fn cdef_block_with_idx_neg1_only_copies() {
        // `idx == -1` → driver copies CurrFrame ↦ CdefFrame and returns.
        // Verify the destination matches the source after the call.
        let src_samples: Vec<i32> = (0i32..(16 * 16)).map(|v| v % 200).collect();
        let mut s = src_samples.clone();
        let src = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut s,
        };
        let mut d = vec![0i32; 16 * 16];
        let mut dst = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut d,
        };
        let params = make_params(3);
        let ctx = CdefFrameContext {
            mi_rows: 4,
            mi_cols: 4,
            num_planes: 1,
            bit_depth: 8,
            subsampling_x: 0,
            subsampling_y: 0,
            cdef_params: &params,
            cdef_idx: &|_, _| -1,
            skip: &|_, _| false,
        };
        cdef_block(
            &ctx,
            std::slice::from_ref(&src),
            std::slice::from_mut(&mut dst),
            1,
            0,
            0,
            -1,
        );
        // 8×8 block at (0,0) — bytes copied; rest of destination is 0.
        for y in 0..8 {
            for x in 0..8 {
                let i = y * 16 + x;
                assert_eq!(dst.samples[i], src_samples[i], "copy mismatch at ({y},{x})");
            }
        }
        for y in 8..16 {
            for x in 0..16 {
                let i = y * 16 + x;
                assert_eq!(dst.samples[i], 0, "out-of-block region must be untouched");
            }
        }
    }

    #[cfg(feature = "decoder")]
    #[test]
    fn cdef_block_with_skip_only_copies() {
        // All four 4×4 cells skip ⇒ driver copies and returns (no
        // §7.15.2/§7.15.3 invocation).
        let src_samples: Vec<i32> = (0i32..(16 * 16)).map(|v| v * 3 % 200).collect();
        let mut s = src_samples.clone();
        let src = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut s,
        };
        let mut d = vec![0i32; 16 * 16];
        let mut dst = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut d,
        };
        let mut params = make_params(3);
        params.cdef_y_pri_strength[0] = 15;
        params.cdef_y_sec_strength[0] = 4;
        let ctx = CdefFrameContext {
            mi_rows: 4,
            mi_cols: 4,
            num_planes: 1,
            bit_depth: 8,
            subsampling_x: 0,
            subsampling_y: 0,
            cdef_params: &params,
            cdef_idx: &|_, _| 0,
            skip: &|_, _| true, // every 4×4 cell is skip
        };
        cdef_block(
            &ctx,
            std::slice::from_ref(&src),
            std::slice::from_mut(&mut dst),
            1,
            0,
            0,
            0,
        );
        for y in 0..8 {
            for x in 0..8 {
                let i = y * 16 + x;
                assert_eq!(
                    dst.samples[i], src_samples[i],
                    "skip path must leave samples == source"
                );
            }
        }
    }

    #[test]
    fn cdef_filter_uniform_block_is_idempotent() {
        // Uniform 100-luma 8×8 block: every neighbour `p == x` ⇒
        // `p - x = 0` ⇒ `constrain(0, ...) = 0` ⇒ sum = 0 ⇒ delta = 0.
        // Result equals input.
        let samples = vec![100i32; 16 * 16];
        let mut s = samples.clone();
        let src = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut s,
        };
        let mut d = samples.clone();
        let mut dst = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut d,
        };
        let mut params = make_params(3);
        params.cdef_y_pri_strength[0] = 8;
        params.cdef_y_sec_strength[0] = 2;
        let ctx = CdefFrameContext {
            mi_rows: 4,
            mi_cols: 4,
            num_planes: 1,
            bit_depth: 8,
            subsampling_x: 0,
            subsampling_y: 0,
            cdef_params: &params,
            cdef_idx: &|_, _| 0,
            skip: &|_, _| false,
        };
        cdef_filter_block(
            &ctx,
            std::slice::from_ref(&src),
            std::slice::from_mut(&mut dst),
            0,
            0,
            0,
            8, // priStr
            2, // secStr
            6, // damping
            2, // dir = vertical
        );
        for y in 0..8 {
            for x in 0..8 {
                let i = y * 16 + x;
                assert_eq!(dst.samples[i], 100, "uniform-input filter must be no-op");
            }
        }
    }

    #[cfg(feature = "decoder")]
    #[test]
    fn cdef_frame_driver_walks_every_8x8_anchor() {
        // 32×32 frame ⇒ 8×8 grid = 4×4 anchors. With `cdef_idx == -1`
        // everywhere, every visit copies the source into the dest.
        let src_samples: Vec<i32> = (0i32..(32 * 32)).map(|v| (v * 7) % 200).collect();
        let mut s = src_samples.clone();
        let src = PlaneBuffer {
            rows: 32,
            cols: 32,
            samples: &mut s,
        };
        let mut d = vec![0i32; 32 * 32];
        let mut dst = PlaneBuffer {
            rows: 32,
            cols: 32,
            samples: &mut d,
        };
        let params = make_params(3);
        let ctx = CdefFrameContext {
            mi_rows: 8,
            mi_cols: 8,
            num_planes: 1,
            bit_depth: 8,
            subsampling_x: 0,
            subsampling_y: 0,
            cdef_params: &params,
            cdef_idx: &|_, _| -1,
            skip: &|_, _| true,
        };
        cdef_frame(
            &ctx,
            std::slice::from_ref(&src),
            std::slice::from_mut(&mut dst),
        );
        assert_eq!(dst.samples, src_samples, "driver must copy every 8x8 cell");
    }

    #[cfg(feature = "decoder")]
    #[test]
    fn cdef_frame_chroma_copy_respects_subsampling() {
        // 16×16 luma ⇒ 8×8 chroma at 4:2:0. Driver must copy chroma
        // planes at the sub-sampled stride.
        let luma_samples = vec![50i32; 16 * 16];
        let chroma_u: Vec<i32> = (0i32..(8 * 8)).map(|v| v + 80).collect();
        let chroma_v: Vec<i32> = (0i32..(8 * 8)).map(|v| v + 130).collect();
        let mut y_s = luma_samples.clone();
        let mut u_s = chroma_u.clone();
        let mut v_s = chroma_v.clone();
        let src = vec![
            PlaneBuffer {
                rows: 16,
                cols: 16,
                samples: &mut y_s,
            },
            PlaneBuffer {
                rows: 8,
                cols: 8,
                samples: &mut u_s,
            },
            PlaneBuffer {
                rows: 8,
                cols: 8,
                samples: &mut v_s,
            },
        ];
        let mut yd = vec![0i32; 16 * 16];
        let mut ud = vec![0i32; 8 * 8];
        let mut vd = vec![0i32; 8 * 8];
        let mut dst = vec![
            PlaneBuffer {
                rows: 16,
                cols: 16,
                samples: &mut yd,
            },
            PlaneBuffer {
                rows: 8,
                cols: 8,
                samples: &mut ud,
            },
            PlaneBuffer {
                rows: 8,
                cols: 8,
                samples: &mut vd,
            },
        ];
        let params = make_params(3);
        let ctx = CdefFrameContext {
            mi_rows: 4,
            mi_cols: 4,
            num_planes: 3,
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            cdef_params: &params,
            cdef_idx: &|_, _| -1,
            skip: &|_, _| true,
        };
        cdef_frame(&ctx, &src, &mut dst);
        assert_eq!(dst[0].samples, luma_samples);
        assert_eq!(dst[1].samples, chroma_u);
        assert_eq!(dst[2].samples, chroma_v);
    }
}
