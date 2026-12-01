//! §7.14 Loop filter process — the deblocking filter applied to
//! reconstructed `CurrFrame[]` samples per av1-spec p.307-318.
//!
//! ## Coverage (round 195 — close-out push)
//!
//! This module covers the §7.14 deblocking layer end-to-end at the
//! sample-filtering level, plus the §7.14.1 top-level per-edge driver
//! and the §7.14.4 / §7.14.5 adaptive strength derivation:
//!
//! * §7.14.1 — [`loop_filter_frame`]: per-plane × per-pass (vertical
//!   then horizontal) × per-row × per-col walk that calls
//!   [`loop_filter_edge`] on every 4×4 boundary the spec visits.
//! * §7.14.2 — [`loop_filter_edge`]: per-edge driver that derives
//!   `onScreen` / `xP` / `yP` / `prevRow` / `prevCol` / `isBlockEdge` /
//!   `isTxEdge` / `applyFilter` per av1-spec p.308-309, then dispatches
//!   to §7.14.3 + §7.14.4 + §7.14.6 for the chosen edge.
//! * §7.14.3 — [`filter_size`]: `Min(16, baseSize)` for luma, `Min(8,
//!   baseSize)` for chroma, with `baseSize = Min(Tx_*[txSz],
//!   Tx_*[prevTxSz])` per av1-spec p.310.
//! * §7.14.4 — [`adaptive_filter_strength`]: derives `(lvl, limit,
//!   blimit, thresh)` per av1-spec p.311 (driving §7.14.5 for the
//!   `lvl` core).
//! * §7.14.5 — [`adaptive_filter_strength_selection`]: the §5.9.14
//!   per-segment `SEG_LVL_ALT_LF_*` adjustment + the §5.9.11
//!   `loop_filter_ref_deltas[]` / `loop_filter_mode_deltas[]`
//!   adjustment, both clipped to `[0, MAX_LOOP_FILTER]` per av1-spec
//!   p.312.
//! * §7.14.6.1 — [`sample_filtering`]: per-pixel dispatch over
//!   [`filter_mask`] → [`narrow_filter`] / [`wide_filter`] based on
//!   `filterSize` and the flat-region masks.
//! * §7.14.6.2 — [`filter_mask`]: returns `(hevMask, filterMask,
//!   flatMask, flatMask2)` per av1-spec p.314-315.
//! * §7.14.6.3 — [`narrow_filter`]: the 4-tap edge filter that
//!   modifies up to two samples per side using the §3 `filter4_clamp`
//!   bit-depth-aware clamp.
//! * §7.14.6.4 — [`wide_filter`]: the 6/8/14-tap low-pass filter for
//!   detected flat regions (`log2Size ∈ {3, 4}`).
//!
//! ## Standalone-friendly surface
//!
//! The top-level driver takes a small [`LoopFilterFrameContext`]
//! bundling everything needed to walk the frame:
//!
//! * `loop_filter_level[0..=3]`, `loop_filter_sharpness`,
//!   `loop_filter_delta_enabled`, `loop_filter_ref_deltas`,
//!   `loop_filter_mode_deltas` — straight from
//!   [`crate::LoopFilterParams`].
//! * `delta_lf_multi`, `mi_rows`, `mi_cols`, `num_planes`,
//!   `bit_depth`, `subsampling_x`, `subsampling_y`, `frame_width`,
//!   `frame_height` — frame geometry.
//! * Per-block predicates (`is_intra(row, col)`, `skip(row, col)`,
//!   `ref_frame(row, col)`, `mode(row, col)`, `segment_id(row, col)`,
//!   `delta_lf(row, col, idx)`, `lf_tx_size(plane, row, col)`) — fed
//!   as closures so the driver is testable in isolation without
//!   needing the §5.11.x decode walker wired up. The §7.11.x intra
//!   driver consumes these from
//!   [`crate::PartitionWalker::y_modes`] / [`segment_ids`] /
//!   [`is_inters`] / [`skips`].
//! * Per-plane `CurrFrame[plane]` mutable buffers as
//!   [`PlaneBuffer<'_>`] — `samples` row-major slice + `(rows, cols)`
//!   extent.
//!
//! ## Bitstream-conformance gates not enforced here
//!
//! The §7.14 driver assumes the caller has already enforced:
//!
//! * §5.9.11 `loop_filter_level[i] <= MAX_LOOP_FILTER = 63` (the
//!   `f(6)` reader guarantees this).
//! * §5.9.14 `SEG_LVL_ALT_LF_*` per-segment feature values are signed
//!   `[-63, 63]` (the `su(1 + 6)` reader guarantees this).
//! * Plane buffers are sized at `(mi_rows * MI_SIZE) >> subY` ×
//!   `(mi_cols * MI_SIZE) >> subX` per av1-spec §5.11.34.

use crate::{
    cdf::MI_SIZE,
    uncompressed_header_tail::{INTRA_FRAME, MAX_LOOP_FILTER, TOTAL_REFS_PER_FRAME},
};

// =====================================================================
// §3 mode-type ordinals consumed by §7.14.4 — av1-spec p.13-14.
// =====================================================================

/// `NEARESTMV` per §3 — the lowest §7.14.4-tracked inter mode ordinal.
/// `mode >= NEARESTMV && mode != GLOBALMV && mode != GLOBAL_GLOBALMV`
/// drives `modeType = 1` per av1-spec p.311 line 17188.
///
/// Mirrors [`crate::cdf::MODE_NEARESTMV`] for the §7.14.4 mode-type
/// comparison.
pub const NEARESTMV: u8 = crate::cdf::MODE_NEARESTMV;
/// `GLOBALMV` per §3 — single-ref global-MV mode ordinal.
/// Excluded from the `modeType = 1` set by §7.14.4 per av1-spec p.311
/// line 17188.
pub const GLOBALMV: u8 = crate::cdf::MODE_GLOBALMV;
/// `GLOBAL_GLOBALMV` per §3 — compound-ref global-global-MV mode
/// ordinal. Excluded from the `modeType = 1` set by §7.14.4 per
/// av1-spec p.311 line 17188.
pub const GLOBAL_GLOBALMV: u8 = crate::cdf::MODE_GLOBAL_GLOBALMV;

// =====================================================================
// §3 segmentation feature ordinals consumed by §7.14.5 — av1-spec p.14.
// =====================================================================

/// `SEG_LVL_ALT_LF_Y_V` per §3 — feature 1 (per-segment alt LF for
/// vertical-pass luma). The §7.14.5 `feature = SEG_LVL_ALT_LF_Y_V +
/// i` selector lands on this for `i == 0` (i.e. `plane == 0 && pass ==
/// 0`). av1-spec p.312 line 17257.
pub const SEG_LVL_ALT_LF_Y_V: usize = 1;

// =====================================================================
// §7.14.1 / §7.14.2 — public top-level surface.
// =====================================================================

/// Storage type of one plane sample. Every sample a plane holds is
/// post-`Clip1` (`0 ..= (1 << BitDepth) - 1`), so it fits 8 bits on
/// 8-bit streams and 16 bits on every stream; the kernels widen to
/// `i32` on load, compute exactly as the spec's process does, and
/// narrow the (again post-`Clip1`) result on store. `i32` storage is
/// the identity and keeps the widest callers unchanged.
pub trait Sample:
    Copy + Default + PartialEq + Eq + std::fmt::Debug + Send + Sync + 'static
{
    /// The sample as the `i32` the decoding process computes with.
    fn widen(self) -> i32;
    /// Store an in-range (post-`Clip1`) value.
    fn narrow(v: i32) -> Self;
}

impl Sample for i32 {
    #[inline(always)]
    fn widen(self) -> i32 {
        self
    }
    #[inline(always)]
    fn narrow(v: i32) -> Self {
        v
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn widen(self) -> i32 {
        i32::from(self)
    }
    #[inline(always)]
    fn narrow(v: i32) -> Self {
        debug_assert!((0..=i32::from(u16::MAX)).contains(&v));
        v as u16
    }
}

impl Sample for u8 {
    #[inline(always)]
    fn widen(self) -> i32 {
        i32::from(self)
    }
    #[inline(always)]
    fn narrow(v: i32) -> Self {
        debug_assert!((0..=i32::from(u8::MAX)).contains(&v));
        v as u8
    }
}

/// Mutable view of a single plane's `CurrFrame[plane]` sample buffer.
///
/// The `samples` slice is row-major `rows * cols` [`Sample`] post-`Clip1`
/// per av1-spec §7.12.3 step-3 — same shape produced by
/// [`crate::PartitionWalker`] for the lazy per-plane buffers.
#[derive(Debug)]
pub struct PlaneBuffer<'a, S: Sample = i32> {
    /// Per-plane row count: `(mi_rows * MI_SIZE) >> sub_y`.
    pub rows: u32,
    /// Per-plane column count: `(mi_cols * MI_SIZE) >> sub_x`.
    pub cols: u32,
    /// `rows * cols` row-major sample buffer.
    pub samples: &'a mut [S],
}

impl<S: Sample> PlaneBuffer<'_, S> {
    /// Bounds-checked load — returns `0` for out-of-bounds reads. The
    /// §7.14.6 filter mask process never indexes outside the on-screen
    /// region (the §7.14.2 `onScreen` gate prevents it), but a few
    /// `flatMask2`/wide-filter taps can reach the buffer's first /
    /// last column. The spec replicates edge samples; we mirror that
    /// by clipping the index to the buffer's `[0, rows-1]` /
    /// `[0, cols-1]` range.
    #[inline]
    fn get(&self, y: i32, x: i32) -> i32 {
        let yc = y.clamp(0, self.rows as i32 - 1) as usize;
        let xc = x.clamp(0, self.cols as i32 - 1) as usize;
        self.samples[yc * (self.cols as usize) + xc].widen()
    }

    /// Bounds-checked store — silently drops out-of-bounds writes.
    /// The on-screen gate ensures the central edge samples land
    /// inside the buffer; this is a safety net for the wide filter's
    /// outermost taps.
    /// r475 — the flat index of `(y, x)` when it lies inside the
    /// buffer, `None` otherwise (the callers' in-range fast paths).
    #[inline]
    fn index_or_none(&self, y: i32, x: i32) -> Option<usize> {
        if y < 0 || x < 0 || y >= self.rows as i32 || x >= self.cols as i32 {
            return None;
        }
        Some((y as usize) * (self.cols as usize) + (x as usize))
    }

    #[inline]
    fn set(&mut self, y: i32, x: i32, v: i32) {
        if y < 0 || x < 0 {
            return;
        }
        let (y, x) = (y as u32, x as u32);
        if y >= self.rows || x >= self.cols {
            return;
        }
        let idx = (y as usize) * (self.cols as usize) + (x as usize);
        self.samples[idx] = S::narrow(v);
    }
}

#[cfg(feature = "encoder")]
/// Caller-supplied frame-level inputs the §7.14 driver consults.
///
/// All §5.9.11 / §5.9.18 / §5.5 / §5.9.5 fields come straight from
/// the parsed frame header. Per-block predicates are closures so the
/// driver can be exercised in isolation without wiring the full
/// §5.11 decode state.
pub struct LoopFilterFrameContext<'a> {
    /// `loop_filter_level[0..=3]` per §5.9.11. Indices `0, 1` are
    /// luma vertical / horizontal; indices `2, 3` are U / V (set to
    /// `0` if monochrome).
    pub loop_filter_level: [u8; 4],
    /// `loop_filter_sharpness` per §5.9.11 — `f(3)`, range `0..=7`.
    pub loop_filter_sharpness: u8,
    /// `loop_filter_delta_enabled` per §5.9.11.
    pub loop_filter_delta_enabled: bool,
    /// `loop_filter_ref_deltas[0..=7]` per §5.9.11 after the update
    /// walk.
    pub loop_filter_ref_deltas: [i8; TOTAL_REFS_PER_FRAME],
    /// `loop_filter_mode_deltas[0..=1]` per §5.9.11 after the update
    /// walk.
    pub loop_filter_mode_deltas: [i8; 2],
    /// `delta_lf_multi` per §5.9.18. When `false`, per-block `DeltaLF`
    /// uses index `0`; when `true`, it uses `(plane == 0) ? pass :
    /// (plane + 1)`.
    pub delta_lf_multi: bool,
    /// `MiRows` per §5.9.5.
    pub mi_rows: u32,
    /// `MiCols` per §5.9.5.
    pub mi_cols: u32,
    /// `NumPlanes` per §5.5.2 — `1` for monochrome, `3` otherwise.
    pub num_planes: u8,
    /// `BitDepth` per §5.5.2 (`8`, `10`, or `12`).
    pub bit_depth: u8,
    /// `subsampling_x` per §5.5.2.
    pub subsampling_x: u8,
    /// `subsampling_y` per §5.5.2.
    pub subsampling_y: u8,
    /// `FrameWidth` per §5.9.5 (post-superres).
    pub frame_width: u32,
    /// `FrameHeight` per §5.9.5.
    pub frame_height: u32,
    /// `RefFrames[row][col][0] <= INTRA_FRAME` per §7.14.2 line 17073.
    pub is_intra: &'a dyn Fn(u32, u32) -> bool,
    /// `Skips[row][col]` per §7.14.2 line 17071.
    pub skip: &'a dyn Fn(u32, u32) -> bool,
    /// `RefFrames[row][col][0]` per §7.14.4 line 17181 — the
    /// reference-frame ordinal in `0..=TOTAL_REFS_PER_FRAME`.
    pub ref_frame: &'a dyn Fn(u32, u32) -> u8,
    /// `YModes[row][col]` per §7.14.4 line 17183 — the per-block
    /// mode ordinal used to classify §7.14.4's `modeType`.
    pub mode: &'a dyn Fn(u32, u32) -> u8,
    /// `SegmentIds[row][col]` per §7.14.4 line 17179 — `-1` (signalled
    /// as `u8::MAX`) for cells without a segment id.
    pub segment_id: &'a dyn Fn(u32, u32) -> u8,
    /// `DeltaLFs[row][col][idx]` per §7.14.4 line 17195-17198. `idx`
    /// is `0` for `delta_lf_multi == 0`; otherwise `(plane == 0) ?
    /// pass : (plane + 1)` (so `0..=3`).
    pub delta_lf: &'a dyn Fn(u32, u32, usize) -> i8,
    /// `seg_feature_active_idx(segment, feature)` per §7.14.5 line
    /// 17259. `feature ∈ {SEG_LVL_ALT_LF_Y_V, +Y_H, +U, +V}` (i.e.
    /// `1..=4`).
    pub seg_feature_active: &'a dyn Fn(u32, usize) -> bool,
    /// `FeatureData[segment][feature]` per §7.14.5 line 17266 — the
    /// signed alt-LF offset that gets added to `lvlSeg` when
    /// `seg_feature_active(segment, feature) == 1`.
    pub seg_feature_data: &'a dyn Fn(u32, usize) -> i16,
    /// `LoopfilterTxSizes[plane][row >> subY][col >> subX]` per
    /// §7.14.2 line 17067 — the per-plane transform-size index in
    /// `0..=TX_SIZES_ALL`.
    pub lf_tx_size: &'a dyn Fn(usize, u32, u32) -> usize,
    /// `MiSizes[row][col]` per §7.14.2 line 17065 — the per-mi block
    /// size ordinal. Combined with `plane` via
    /// [`crate::cdf::get_plane_residual_size`]-equivalent: for the
    /// driver, this is consumed by [`block_width`] / [`block_height`]
    /// for the §7.14.2 `Block_Width[planeSize]` /
    /// `Block_Height[planeSize]` compare.
    pub mi_size: &'a dyn Fn(u32, u32) -> usize,
}

#[cfg(feature = "encoder")]
impl std::fmt::Debug for LoopFilterFrameContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoopFilterFrameContext")
            .field("loop_filter_level", &self.loop_filter_level)
            .field("loop_filter_sharpness", &self.loop_filter_sharpness)
            .field("loop_filter_delta_enabled", &self.loop_filter_delta_enabled)
            .field("loop_filter_ref_deltas", &self.loop_filter_ref_deltas)
            .field("loop_filter_mode_deltas", &self.loop_filter_mode_deltas)
            .field("delta_lf_multi", &self.delta_lf_multi)
            .field("mi_rows", &self.mi_rows)
            .field("mi_cols", &self.mi_cols)
            .field("num_planes", &self.num_planes)
            .field("bit_depth", &self.bit_depth)
            .field("subsampling_x", &self.subsampling_x)
            .field("subsampling_y", &self.subsampling_y)
            .field("frame_width", &self.frame_width)
            .field("frame_height", &self.frame_height)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "encoder")]
/// §7.14.1 top-level loop-filter driver — av1-spec p.307 lines
/// 16959-16970.
///
/// Iterates over `plane × pass × row × col` with the spec's
/// `rowStep`/`colStep` chroma stride. Calls [`loop_filter_edge`] on
/// every edge the spec visits; the inner gates (`onScreen`,
/// `isBlockEdge`/`isTxEdge`, `lvl == 0`) decide whether any samples
/// actually move.
///
/// Modifies the per-plane buffers in place.
pub fn loop_filter_frame<S: Sample>(
    ctx: &LoopFilterFrameContext<'_>,
    planes: &mut [PlaneBuffer<'_, S>],
) {
    loop_filter_rows(ctx, planes, 0, ctx.mi_rows);
}

#[cfg(feature = "encoder")]
/// r464 — [`loop_filter_frame`] restricted to the edges whose `row`
/// lies in `mi_row_start..mi_row_end` (both passes, every plane). On
/// the whole range this IS the frame process; on a band it is the
/// encoder's level-election probe (the band's first horizontal edge
/// reads samples above the band as the band left them).
pub fn loop_filter_rows<S: Sample>(
    ctx: &LoopFilterFrameContext<'_>,
    planes: &mut [PlaneBuffer<'_, S>],
    mi_row_start: u32,
    mi_row_end: u32,
) {
    let num_planes = ctx.num_planes.min(planes.len() as u8);
    let mi_row_end = mi_row_end.min(ctx.mi_rows);
    for plane in 0..num_planes {
        // av1-spec p.307 line 16961: skip chroma planes whose
        // `loop_filter_level[1 + plane]` slot is zero.
        if plane > 0 && ctx.loop_filter_level[(1 + plane) as usize] == 0 {
            continue;
        }
        let (sub_x, sub_y) = subsampling_for_plane(plane, ctx.subsampling_x, ctx.subsampling_y);
        let row_step: u32 = if plane == 0 { 1 } else { 1 << sub_y };
        let col_step: u32 = if plane == 0 { 1 } else { 1 << sub_x };
        for pass in 0..2u8 {
            let mut row = mi_row_start;
            while row < mi_row_end {
                let mut col = 0u32;
                while col < ctx.mi_cols {
                    loop_filter_edge(ctx, planes, plane, pass, row, col);
                    col += col_step;
                }
                row += row_step;
            }
        }
    }
}

#[cfg(feature = "encoder")]
/// r475 — one plane, one pass of [`loop_filter_rows`] over the edge
/// rows `mi_row_start .. mi_row_end`, with the samples addressed
/// through a row window of the plane (`window_row0` = the plane row
/// at `window.samples[ 0 ]`). The band-parallel driver's unit of
/// work: within a pass no two edges of a plane interact — §7.14.3
/// takes the filter size as the smaller transform size across the
/// edge, so an edge at `e` of size `S` writes at most `w( S )` rows
/// each side (`w = 2 / 3 / 6` for `S = 4..6 / 8 / 16`, §7.14.6.3 /
/// §7.14.6.4) while the next edge lies `T >= S` rows away and reads
/// `r( S' )` rows back (`r = 2 / 4 / 7`, §7.14.6.2) with `S' <= T`,
/// and `T > w + r - 1` for every admissible pair — so any order of
/// the edges of one pass, hence any split into bands, yields the
/// spec's samples. A pass-1 band needs its 7-row skirts in the
/// window; a pass-0 band needs none.
#[allow(clippy::too_many_arguments)]
pub(crate) fn loop_filter_rows_window<S: Sample>(
    ctx: &LoopFilterFrameContext<'_>,
    plane: u8,
    pass: u8,
    window: &mut PlaneBuffer<'_, S>,
    window_row0: u32,
    mi_row_start: u32,
    mi_row_end: u32,
) {
    if plane > 0 && ctx.loop_filter_level[(1 + plane) as usize] == 0 {
        return;
    }
    let (sub_x, sub_y) = subsampling_for_plane(plane, ctx.subsampling_x, ctx.subsampling_y);
    let row_step: u32 = if plane == 0 { 1 } else { 1 << sub_y };
    let col_step: u32 = if plane == 0 { 1 } else { 1 << sub_x };
    let mi_row_end = mi_row_end.min(ctx.mi_rows);
    let mut row = mi_row_start;
    while row < mi_row_end {
        let mut col = 0u32;
        while col < ctx.mi_cols {
            loop_filter_edge_in(ctx, window, plane, pass, row, col, window_row0);
            col += col_step;
        }
        row += row_step;
    }
}

#[cfg(feature = "decoder")]
/// r475 — split a row-major plane into disjoint mutable row windows
/// `[ start, end )` (sorted, non-overlapping, in plane rows).
pub(crate) fn row_windows_mut<'a, T>(
    samples: &'a mut [T],
    cols: usize,
    ranges: &[(usize, usize)],
) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(ranges.len());
    let mut rest = samples;
    let mut consumed = 0usize;
    for &(start, end) in ranges {
        debug_assert!(start >= consumed && end >= start);
        let (_, tail) = std::mem::take(&mut rest).split_at_mut((start - consumed) * cols);
        let (win, tail) = tail.split_at_mut((end - start) * cols);
        out.push(win);
        rest = tail;
        consumed = end;
    }
    out
}

#[cfg(feature = "decoder")]
/// r475 — run `jobs` on up to `threads` scoped workers (a shared
/// queue; serial when `threads <= 1`). Each job owns its disjoint
/// slice of the picture, so the result is the serial result.
pub(crate) fn run_jobs<'a>(threads: usize, jobs: Vec<Box<dyn FnOnce() + Send + 'a>>) {
    let threads = crate::platform::clamp_threads(threads);
    if threads <= 1 || jobs.len() <= 1 {
        for job in jobs {
            job();
        }
        return;
    }
    let queue = std::sync::Mutex::new(jobs);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(queue.lock().map(|q| q.len()).unwrap_or(1)) {
            let queue = &queue;
            scope.spawn(move || {
                loop {
                    let job = match queue.lock() {
                        Ok(mut q) => q.pop(),
                        Err(_) => None,
                    };
                    match job {
                        Some(job) => job(),
                        None => break,
                    }
                }
            });
        }
    });
}

#[cfg(feature = "encoder")]
/// §7.14.2 per-edge driver — av1-spec p.307-310 lines 16994-17126.
///
/// `plane` is `0` (Y), `1` (U), `2` (V). `pass` is `0` for vertical
/// boundaries (filtering horizontally), `1` for horizontal boundaries
/// (filtering vertically). `row` and `col` are in 4×4-block luma
/// coordinates.
pub fn loop_filter_edge<S: Sample>(
    ctx: &LoopFilterFrameContext<'_>,
    planes: &mut [PlaneBuffer<'_, S>],
    plane: u8,
    pass: u8,
    row: u32,
    col: u32,
) {
    let Some(plane_buf) = planes.get_mut(plane as usize) else {
        return;
    };
    loop_filter_edge_in(ctx, plane_buf, plane, pass, row, col, 0);
}

#[cfg(feature = "encoder")]
/// [`loop_filter_edge`] over one plane buffer that may be a row
/// WINDOW of the plane: `window_row0` is the plane row its row 0
/// holds (`0` for the whole plane). The §7.14.2 gates run in frame
/// coordinates; only the sample addressing is shifted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn loop_filter_edge_in<S: Sample>(
    ctx: &LoopFilterFrameContext<'_>,
    plane_buf: &mut PlaneBuffer<'_, S>,
    plane: u8,
    pass: u8,
    row: u32,
    col: u32,
    window_row0: u32,
) {
    let (sub_x, sub_y) = subsampling_for_plane(plane, ctx.subsampling_x, ctx.subsampling_y);
    let (dx, dy) = if pass == 0 {
        (1i32, 0i32)
    } else {
        (0i32, 1i32)
    };
    let x = col * (MI_SIZE as u32);
    let y = row * (MI_SIZE as u32);
    // av1-spec p.308 line 17028-17030: row |= subY; col |= subX. This
    // snaps a chroma walk that landed on an odd 4×4 cell down to the
    // chroma-aligned cell.
    let row = row | (sub_y as u32);
    let col = col | (sub_x as u32);
    // av1-spec p.308 line 17040-17048: onScreen gate.
    if x >= ctx.frame_width {
        return;
    }
    if y >= ctx.frame_height {
        return;
    }
    if pass == 0 && x == 0 {
        return;
    }
    if pass == 1 && y == 0 {
        return;
    }
    // av1-spec p.308 line 17054-17056.
    let x_p = (x >> sub_x) as i32;
    let y_p = (y >> sub_y) as i32;
    // av1-spec p.308 line 17061-17063.
    let prev_row = (row as i32) - (dy << sub_y);
    let prev_col = (col as i32) - (dx << sub_x);
    if prev_row < 0 || prev_col < 0 {
        // The onScreen gate already drops `pass == 0 && x == 0` /
        // `pass == 1 && y == 0`, so a negative prev_row / prev_col
        // here would only come from a chroma-aligned cell whose
        // neighbour-via-`subX/Y` lands off-grid — defensively skip.
        return;
    }
    let prev_row = prev_row as u32;
    let prev_col = prev_col as u32;
    if row >= ctx.mi_rows || col >= ctx.mi_cols {
        return;
    }
    // av1-spec p.308 line 17065-17075.
    let mi_size = (ctx.mi_size)(row, col);
    let tx_sz = (ctx.lf_tx_size)(plane as usize, row >> sub_y, col >> sub_x);
    // §7.14.2 line 17069: `planeSize = get_plane_residual_size( MiSize,
    // plane )`. On chroma planes the subsampled block size drives the
    // `isBlockEdge` modulus — e.g. a BLOCK_32X8 luma leaf's 4:2:0
    // chroma prediction block is 16×4, so its chroma `isBlockEdge`
    // fires every 4 plane rows, NOT every 8 (r387 fix: `planeSize =
    // MiSize` missed every chroma block edge whose subsampled extent no
    // longer divided the luma extent — on a both-sides-skip inter edge,
    // `applyFilter` then never fired).
    let plane_size =
        crate::cdf::get_plane_residual_size(mi_size, plane, sub_x, sub_y).unwrap_or(mi_size);
    let skip = (ctx.skip)(row, col);
    let is_intra = (ctx.is_intra)(row, col);
    let prev_tx_sz = (ctx.lf_tx_size)(plane as usize, prev_row >> sub_y, prev_col >> sub_x);
    // av1-spec p.308 line 17079-17084: isBlockEdge.
    let is_block_edge = if pass == 0 {
        (x_p as u32).is_multiple_of(block_width(plane_size).max(1))
    } else {
        (y_p as u32).is_multiple_of(block_height(plane_size).max(1))
    };
    // av1-spec p.308 line 17088-17099: isTxEdge.
    let is_tx_edge = if pass == 0 {
        (x_p as u32).is_multiple_of(crate::cdf::TX_WIDTH[tx_sz].max(1) as u32)
    } else {
        (y_p as u32).is_multiple_of(crate::cdf::TX_HEIGHT[tx_sz].max(1) as u32)
    };
    // av1-spec p.309 line 17101-17107: applyFilter.
    let apply_filter = if !is_tx_edge {
        false
    } else {
        is_block_edge || !skip || is_intra
    };
    // §7.14.3 filter size derivation.
    let filter_size = filter_size(tx_sz, prev_tx_sz, pass, plane);
    // §7.14.4 adaptive filter strength on the current side.
    let mut strength = adaptive_filter_strength(ctx, row, col, plane, pass);
    if strength.lvl == 0 {
        // av1-spec p.309 line 17115-17116: fall back to prev side if
        // current-side lvl == 0.
        strength = adaptive_filter_strength(ctx, prev_row, prev_col, plane, pass);
    }
    if !apply_filter || strength.lvl == 0 {
        return;
    }
    let y_p = y_p - window_row0 as i32;
    // av1-spec p.309 line 17118-17122: walk i = 0..MI_SIZE-1 along
    // the edge (the boundary spans `MI_SIZE` samples for the 4×4
    // grid).
    for i in 0..(MI_SIZE as i32) {
        let sx = x_p + dy * i;
        let sy = y_p + dx * i;
        sample_filtering(
            plane_buf,
            sx,
            sy,
            plane,
            strength.limit,
            strength.blimit,
            strength.thresh,
            dx,
            dy,
            filter_size,
            ctx.bit_depth,
        );
    }
}

// =====================================================================
// §7.14.2 / §7.14.4 — the per-cell edge inputs, gathered once.
// =====================================================================

#[cfg(feature = "decoder")]
/// The block-independent §7.14.4 / §7.14.5 inputs: the frame's
/// loop-filter levels, deltas and segmentation alt-LF features.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct LfLevelParams {
    /// `loop_filter_level[ 0..=3 ]` (§5.9.11).
    pub loop_filter_level: [u8; 4],
    /// `loop_filter_sharpness` (§5.9.11).
    pub loop_filter_sharpness: u8,
    /// `loop_filter_delta_enabled` (§5.9.11).
    pub loop_filter_delta_enabled: bool,
    /// `loop_filter_ref_deltas[ ]` (§5.9.11).
    pub loop_filter_ref_deltas: [i8; TOTAL_REFS_PER_FRAME],
    /// `loop_filter_mode_deltas[ ]` (§5.9.11).
    pub loop_filter_mode_deltas: [i8; 2],
    /// `delta_lf_multi` (§5.9.18).
    pub delta_lf_multi: bool,
    /// `FeatureEnabled[ segment ][ SEG_LVL_ALT_LF_Y_V + i ]`, `i = 0..4`.
    pub seg_alt_lf_active: [[bool; 4]; 8],
    /// `FeatureData[ segment ][ SEG_LVL_ALT_LF_Y_V + i ]`.
    pub seg_alt_lf_data: [[i16; 4]; 8],
}

#[cfg(feature = "decoder")]
impl LfLevelParams {
    #[cfg(feature = "decoder")]
    /// §7.14.4 `modeType` + §7.14.5 `lvl` for one block and one
    /// `i = plane == 0 ? pass : plane + 1`. `segment` is the block's
    /// `SegmentIds[ ][ ]` (`u8::MAX` = none), `delta_lf` its
    /// `DeltaLFs[ ][ ][ i or 0 ]` already selected by `delta_lf_multi`.
    #[inline]
    #[must_use]
    pub fn level(&self, segment: u8, ref_frame: u8, mode: u8, delta_lf: i8, i: usize) -> u8 {
        self.level_of(segment, ref_frame, Self::mode_type(mode), delta_lf, i)
    }

    #[cfg(feature = "decoder")]
    /// §7.14.4 `modeType` of a block's `YMode`.
    #[inline]
    #[must_use]
    pub(crate) fn mode_type(mode: u8) -> usize {
        usize::from(mode >= NEARESTMV && mode != GLOBALMV && mode != GLOBAL_GLOBALMV)
    }

    #[cfg(feature = "decoder")]
    /// [`Self::level`] from the block's `modeType`.
    #[inline]
    fn level_of(&self, segment: u8, ref_frame: u8, mode_type: usize, delta_lf: i8, i: usize) -> u8 {
        let max = MAX_LOOP_FILTER as i32;
        let mut lvl_seg = clip3_i32(
            0,
            max,
            i32::from(delta_lf) + i32::from(self.loop_filter_level[i]),
        );
        if let Some(seg) = self.seg_alt_lf_active.get(segment as usize)
            && seg[i]
        {
            lvl_seg = clip3_i32(
                0,
                max,
                i32::from(self.seg_alt_lf_data[segment as usize][i]) + lvl_seg,
            );
        }
        if self.loop_filter_delta_enabled {
            let n_shift = lvl_seg >> 5;
            if ref_frame as usize == INTRA_FRAME {
                lvl_seg += i32::from(self.loop_filter_ref_deltas[INTRA_FRAME]) << n_shift;
            } else {
                let ref_idx = (ref_frame as usize).min(TOTAL_REFS_PER_FRAME - 1);
                lvl_seg += i32::from(self.loop_filter_ref_deltas[ref_idx]) << n_shift;
                lvl_seg += i32::from(self.loop_filter_mode_deltas[mode_type]) << n_shift;
            }
            lvl_seg = clip3_i32(0, max, lvl_seg);
        }
        lvl_seg as u8
    }

    #[cfg(feature = "decoder")]
    /// [`Self::level`] of every block class at `delta_lf = 0`, indexed
    /// `[ segment ][ ref_frame ][ modeType ][ i ]` (segment
    /// [`LF_LEVEL_NO_SEGMENT`] = none): without a per-block loop-filter
    /// delta the level of a block is one of these.
    #[must_use]
    pub(crate) fn level_classes(&self) -> Box<LfLevelClasses> {
        let mut classes = Box::new([[[[0u8; 4]; 2]; TOTAL_REFS_PER_FRAME]; LF_LEVEL_SEGMENTS + 1]);
        for (segment, by_ref) in classes.iter_mut().enumerate() {
            let segment = if segment == LF_LEVEL_NO_SEGMENT {
                u8::MAX
            } else {
                segment as u8
            };
            for (ref_frame, by_mode) in by_ref.iter_mut().enumerate() {
                for (mode_type, levels) in by_mode.iter_mut().enumerate() {
                    for (i, level) in levels.iter_mut().enumerate() {
                        *level = self.level_of(segment, ref_frame as u8, mode_type, 0, i);
                    }
                }
            }
        }
        classes
    }

    #[cfg(feature = "decoder")]
    /// The `DeltaLFs[ ][ ][ idx ]` slot §7.14.4 reads for `i`.
    #[inline]
    #[must_use]
    pub fn delta_lf_slot(&self, i: usize) -> usize {
        if self.delta_lf_multi { i } else { 0 }
    }
}

#[cfg(feature = "decoder")]
/// §7.14.4 `limit` / `blimit` / `thresh` for every `lvl` at one
/// sharpness.
fn strength_table(sharpness: u8) -> [[u8; 3]; MAX_LOOP_FILTER as usize + 1] {
    let shift = if sharpness > 4 {
        2
    } else if sharpness > 0 {
        1
    } else {
        0
    };
    core::array::from_fn(|lvl| {
        let lvl_i = lvl as i32;
        let limit = if sharpness > 0 {
            (lvl_i >> shift).clamp(1, 9 - sharpness as i32)
        } else {
            (lvl_i >> shift).max(1)
        };
        let blimit = 2 * (lvl_i + 2) + limit;
        [limit as u8, blimit as u8, (lvl >> 4) as u8]
    })
}

#[cfg(feature = "decoder")]
/// Every per-cell input the §7.14.2 edge loop consults, gathered once
/// per frame: `lvl` for each of the four `i` slots (§7.14.4 / §7.14.5
/// evaluated at the cell), `MiSizes`, the `Skips && is_inter` term of
/// `applyFilter`, and `LoopfilterTxSizes` per plane. The edge loop
/// over this table makes exactly the decisions the closure-driven
/// [`loop_filter_edge`] makes.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct LfEdgeTable {
    pub(crate) mi_rows: u32,
    pub(crate) mi_cols: u32,
    pub(crate) bit_depth: u8,
    pub(crate) subsampling_x: u8,
    pub(crate) subsampling_y: u8,
    pub(crate) frame_width: u32,
    pub(crate) frame_height: u32,
    pub(crate) loop_filter_level: [u8; 4],
    pub(crate) lvl: Vec<[u8; 4]>,
    pub(crate) mi_size: Vec<u8>,
    pub(crate) skip_inter: Vec<bool>,
    pub(crate) tx: [Vec<u8>; 3],
    pub(crate) tx_cols: [usize; 3],
    pub(crate) strength: [[u8; 3]; MAX_LOOP_FILTER as usize + 1],
    /// [`LfLevelParams::level_classes`] of the frame, built by the
    /// first fill.
    pub(crate) level_classes: Option<Box<LfLevelClasses>>,
}

/// See [`LfLevelParams::level_classes`].
#[cfg(feature = "decoder")]
pub(crate) type LfLevelClasses = [[[[u8; 4]; 2]; TOTAL_REFS_PER_FRAME]; LF_LEVEL_SEGMENTS + 1];

/// The segment index of [`LfLevelClasses`] for a block without a
/// segment id.
#[cfg(feature = "decoder")]
pub(crate) const LF_LEVEL_NO_SEGMENT: usize = LF_LEVEL_SEGMENTS;

/// `MAX_SEGMENTS` (the segment count of [`LfLevelParams`]).
#[cfg(feature = "decoder")]
const LF_LEVEL_SEGMENTS: usize = 8;

#[cfg(feature = "decoder")]
impl LfEdgeTable {
    #[cfg(feature = "decoder")]
    /// An empty table for an `mi_rows × mi_cols` frame; the caller
    /// fills the per-cell arrays (see [`Self::tx_dims`]).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn with_geometry(
        mi_rows: u32,
        mi_cols: u32,
        bit_depth: u8,
        subsampling_x: u8,
        subsampling_y: u8,
        frame_width: u32,
        frame_height: u32,
        loop_filter_level: [u8; 4],
        loop_filter_sharpness: u8,
    ) -> Self {
        let cells = (mi_rows as usize) * (mi_cols as usize);
        let mut t = Self {
            mi_rows,
            mi_cols,
            bit_depth,
            subsampling_x,
            subsampling_y,
            frame_width,
            frame_height,
            loop_filter_level,
            lvl: vec![[0; 4]; cells],
            mi_size: vec![0; cells],
            skip_inter: vec![false; cells],
            tx: Default::default(),
            tx_cols: [0; 3],
            strength: strength_table(loop_filter_sharpness),
            level_classes: None,
        };
        for plane in 0..3usize {
            let (rows, cols) = t.tx_dims(plane);
            t.tx[plane] = vec![0; rows * cols];
            t.tx_cols[plane] = cols;
        }
        t
    }

    #[cfg(feature = "decoder")]
    /// `(rows, cols)` of plane `plane`'s `LoopfilterTxSizes` grid: the
    /// `row >> subY` / `col >> subX` indices §7.14.2 forms for
    /// `row < MiRows`, `col < MiCols`.
    #[must_use]
    pub fn tx_dims(&self, plane: usize) -> (usize, usize) {
        let (sx, sy) = if plane == 0 {
            (0, 0)
        } else {
            (self.subsampling_x, self.subsampling_y)
        };
        let rows = if self.mi_rows == 0 {
            0
        } else {
            (((self.mi_rows - 1) >> sy) + 1) as usize
        };
        let cols = if self.mi_cols == 0 {
            0
        } else {
            (((self.mi_cols - 1) >> sx) + 1) as usize
        };
        (rows, cols)
    }

    #[cfg(feature = "encoder")]
    /// Build the table through a closure-driven context (the reference
    /// path; the decoder fills it straight from its grids).
    #[must_use]
    pub fn from_ctx(ctx: &LoopFilterFrameContext<'_>) -> Self {
        let mut t = Self::with_geometry(
            ctx.mi_rows,
            ctx.mi_cols,
            ctx.bit_depth,
            ctx.subsampling_x,
            ctx.subsampling_y,
            ctx.frame_width,
            ctx.frame_height,
            ctx.loop_filter_level,
            ctx.loop_filter_sharpness,
        );
        for row in 0..ctx.mi_rows {
            for col in 0..ctx.mi_cols {
                let idx = (row * ctx.mi_cols + col) as usize;
                t.mi_size[idx] = (ctx.mi_size)(row, col) as u8;
                t.skip_inter[idx] = (ctx.skip)(row, col) && !(ctx.is_intra)(row, col);
                for plane in 0..3u8 {
                    for pass in 0..2u8 {
                        let s = adaptive_filter_strength(ctx, row, col, plane, pass);
                        let i = if plane == 0 {
                            pass as usize
                        } else {
                            plane as usize + 1
                        };
                        t.lvl[idx][i] = s.lvl;
                    }
                }
            }
        }
        for plane in 0..3usize {
            let (rows, cols) = t.tx_dims(plane);
            for r in 0..rows {
                for c in 0..cols {
                    t.tx[plane][r * cols + c] = (ctx.lf_tx_size)(plane, r as u32, c as u32) as u8;
                }
            }
        }
        t
    }
}

#[cfg(feature = "decoder")]
/// [`loop_filter_rows_window`] over a precomputed [`LfEdgeTable`]:
/// the same §7.14.2 gates, §7.14.3 sizes and §7.14.4 strengths, read
/// from the table instead of re-derived per edge.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn loop_filter_rows_window_table<S: Sample>(
    t: &LfEdgeTable,
    plane: u8,
    pass: u8,
    window: &mut PlaneBuffer<'_, S>,
    window_row0: u32,
    mi_row_start: u32,
    mi_row_end: u32,
) {
    if plane > 0 && t.loop_filter_level[(1 + plane) as usize] == 0 {
        return;
    }
    let (sub_x, sub_y) = subsampling_for_plane(plane, t.subsampling_x, t.subsampling_y);
    let (sub_x, sub_y) = (u32::from(sub_x), u32::from(sub_y));
    let row_step: u32 = 1 << sub_y;
    let col_step: u32 = 1 << sub_x;
    let mi_row_end = mi_row_end.min(t.mi_rows);
    let (dx, dy) = if pass == 0 { (1i32, 0i32) } else { (0, 1) };
    let i = if plane == 0 {
        pass as usize
    } else {
        plane as usize + 1
    };
    let tx_grid = &t.tx[plane as usize];
    let tx_cols = t.tx_cols[plane as usize];
    let mi_cols = t.mi_cols as usize;
    let mut row = mi_row_start;
    while row < mi_row_end {
        let y = row * MI_SIZE as u32;
        // §7.14.2 onScreen: rows past the frame and the frame's top
        // edge (horizontal pass) never filter.
        if y >= t.frame_height || (pass == 1 && y == 0) {
            row += row_step;
            continue;
        }
        let srow = row | sub_y;
        if srow >= t.mi_rows {
            row += row_step;
            continue;
        }
        let prow = srow - ((dy as u32) << sub_y);
        let y_p = (y >> sub_y) as i32;
        let tx_row = &tx_grid[(srow >> sub_y) as usize * tx_cols..];
        let prev_tx_row = &tx_grid[(prow >> sub_y) as usize * tx_cols..];
        let cell_row = srow as usize * mi_cols;
        let prev_cell_row = prow as usize * mi_cols;
        let mut col = 0u32;
        while col < t.mi_cols {
            let x = col * MI_SIZE as u32;
            if x >= t.frame_width {
                break;
            }
            let scol = col | sub_x;
            col += col_step;
            if (pass == 0 && x == 0) || scol >= t.mi_cols {
                continue;
            }
            let pcol = scol - ((dx as u32) << sub_x);
            let x_p = (x >> sub_x) as i32;
            let tx_sz = tx_row[(scol >> sub_x) as usize] as usize;
            // §7.14.2 isTxEdge.
            // Transform sides are powers of two: the multiple test is
            // a mask (no division per 4×4 column).
            let is_tx_edge = if pass == 0 {
                (x_p as usize) & (crate::cdf::TX_WIDTH[tx_sz] - 1) == 0
            } else {
                (y_p as usize) & (crate::cdf::TX_HEIGHT[tx_sz] - 1) == 0
            };
            if !is_tx_edge {
                continue;
            }
            let cell = cell_row + scol as usize;
            // §7.14.2 applyFilter = isBlockEdge || skip == 0 || isIntra.
            if t.skip_inter[cell] {
                let mi_size = t.mi_size[cell] as usize;
                let plane_size =
                    crate::cdf::get_plane_residual_size(mi_size, plane, sub_x as u8, sub_y as u8)
                        .unwrap_or(mi_size);
                let is_block_edge = if pass == 0 {
                    (x_p as u32).is_multiple_of(block_width(plane_size).max(1))
                } else {
                    (y_p as u32).is_multiple_of(block_height(plane_size).max(1))
                };
                if !is_block_edge {
                    continue;
                }
            }
            // §7.14.2: the current side's level, else the previous side's.
            let prev_cell = if pass == 0 {
                cell_row + pcol as usize
            } else {
                prev_cell_row + scol as usize
            };
            let mut lvl = t.lvl[cell][i];
            if lvl == 0 {
                lvl = t.lvl[prev_cell][i];
            }
            if lvl == 0 {
                continue;
            }
            let prev_tx_sz = if pass == 0 {
                tx_row[(pcol >> sub_x) as usize]
            } else {
                prev_tx_row[(scol >> sub_x) as usize]
            } as usize;
            let filter_size = filter_size(tx_sz, prev_tx_sz, pass, plane);
            let [limit, blimit, thresh] = t.strength[lvl as usize];
            let y_w = y_p - window_row0 as i32;
            // The four lines of the edge with every tap inside the
            // window (always, away from a window's skirt): one fused
            // §7.14.6 pass per line on direct indices.
            let reach: i32 = match filter_size {
                16 => 7,
                8 => 4,
                _ => 2,
            };
            let (lo_y, lo_x, hi_y, hi_x) = if pass == 0 {
                (y_w, x_p - reach, y_w + 3, x_p + reach - 1)
            } else {
                (y_w - reach, x_p, y_w + reach - 1, x_p + 3)
            };
            if lo_y >= 0 && lo_x >= 0 && hi_y < window.rows as i32 && hi_x < window.cols as i32 {
                let cols = window.cols as usize;
                let (along, across) = if pass == 0 { (cols, 1) } else { (1, cols) };
                let q0 = y_w as usize * cols + x_p as usize;
                filter_edge4(
                    window.samples,
                    q0,
                    along,
                    across,
                    filter_size,
                    plane,
                    limit,
                    blimit,
                    thresh,
                    t.bit_depth,
                );
                continue;
            }
            for k in 0..(MI_SIZE as i32) {
                sample_filtering(
                    window,
                    x_p + dy * k,
                    y_w + dx * k,
                    plane,
                    limit,
                    blimit,
                    thresh,
                    dx,
                    dy,
                    filter_size,
                    t.bit_depth,
                );
            }
        }
        row += row_step;
    }
}

#[cfg(feature = "decoder")]
/// Lanes of [`filter_edge4`]: the `MI_SIZE` lines of one edge.
const LANES: usize = MI_SIZE;

/// One tap of an edge across its [`LANES`] lines.
#[cfg(feature = "decoder")]
type Lanes = [i32; LANES];

#[cfg(feature = "decoder")]
/// §7.14.6.1 sample filtering of the four lines of one edge at once
/// (`s[ q0 + k * along ]` the first sample past the edge on line `k`,
/// `across` the step across it; every tap inside `s`). The lines are
/// independent and share `filter_size` and the strength, so each tap
/// is a 4-lane vector: the §7.14.6.2 masks, the §7.14.6.3 narrow filter
/// and the §7.14.6.4 wide filters are evaluated lane-wise and the
/// lane's §7.14.6.1 choice selects its outputs. The same values as
/// [`sample_filtering`] line by line.
///
/// One kernel per tap count the edge reads — `p1 ..= q1` (size 4),
/// `p2 ..= q2` (chroma size 8, the 6-tap filter), `p3 ..= q3` (luma
/// size 8) and `p6 ..= q6` (luma size 16) — so every loop has a
/// constant trip count.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_edge4<S: Sample>(
    s: &mut [S],
    q0: usize,
    along: usize,
    across: usize,
    filter_size: u32,
    plane: u8,
    limit: u8,
    blimit: u8,
    thresh: u8,
    bit_depth: u8,
) {
    let strength = EdgeStrength::new(limit, blimit, thresh, bit_depth);
    match (filter_size, plane) {
        (4, _) => edge_kernel::<S, 4>(s, q0, along, across, &strength),
        (16, _) => edge_kernel::<S, 14>(s, q0, along, across, &strength),
        (_, 0) => edge_kernel::<S, 8>(s, q0, along, across, &strength),
        _ => edge_kernel::<S, 6>(s, q0, along, across, &strength),
    }
}

/// The §7.14.6.2 thresholds of one edge at the stream's bit depth.
#[cfg(feature = "decoder")]
struct EdgeStrength {
    /// `limit << ( BitDepth - 8 )`.
    limit: i32,
    /// `blimit << ( BitDepth - 8 )`.
    blimit: i32,
    /// `thresh << ( BitDepth - 8 )`.
    thresh: i32,
    /// `1 << ( BitDepth - 8 )` (the flatness threshold).
    one: i32,
    /// `0x80 << ( BitDepth - 8 )` (the §7.14.6.3 signed offset).
    half: i32,
    /// §7.14.6.3 `filter4_clamp` bounds.
    lo: i32,
    hi: i32,
}

#[cfg(feature = "decoder")]
impl EdgeStrength {
    #[inline(always)]
    fn new(limit: u8, blimit: u8, thresh: u8, bit_depth: u8) -> Self {
        let shift = bit_depth - 8;
        Self {
            limit: i32::from(limit) << shift,
            blimit: i32::from(blimit) << shift,
            thresh: i32::from(thresh) << shift,
            one: 1 << shift,
            half: 0x80 << shift,
            lo: -(1i32 << (bit_depth - 1)),
            hi: (1i32 << (bit_depth - 1)) - 1,
        }
    }
}

/// `| a - b | > bound`, per lane.
#[cfg(feature = "decoder")]
// Lane loops are written on indices: every array in them has the
// same constant length, which is what lets them run as vectors.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
fn exceeds(a: &Lanes, b: &Lanes, bound: i32) -> [bool; LANES] {
    let mut r = [false; LANES];
    for l in 0..LANES {
        r[l] = (a[l] - b[l]).abs() > bound;
    }
    r
}

#[cfg(feature = "decoder")]
// Lane loops are written on indices: every array in them has the
// same constant length, which is what lets them run as vectors.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
fn or(a: [bool; LANES], b: [bool; LANES]) -> [bool; LANES] {
    let mut r = [false; LANES];
    for l in 0..LANES {
        r[l] = a[l] | b[l];
    }
    r
}

/// §7.14.6.4 wide filter over the `T = 2 n + 2` taps `p[ -(n+1) ..= n ]`
/// (`taps[ T / 2 + i ] = p[ i ]`): `F[ i ] = Round2( Σ_{j=-n..n}
/// p[ Clip3( -(n+1), n, i + j ) ] + Σ_{j=-n2..n2} p[ i + j ], log2 )`
/// for `i = -n ..= n - 1` — the unit-weight window slides, the centre
/// taps (`tap( j ) = 2` for `|j| <= n2`) are added per output. Integer
/// sums, so exactly the spec's. The outer two taps are returned as
/// they came.
#[cfg(feature = "decoder")]
// Lane loops are written on indices: every array in them has the
// same constant length, which is what lets them run as vectors.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
fn wide_taps<const T: usize>(taps: &[Lanes; T], n2: usize, log2: u32) -> [Lanes; T] {
    let n = T / 2 - 1;
    let mut out = *taps;
    // Window of output `i = -n` (tap index 1): indices `1 - n ..= 1 + n`
    // clipped to `0 ..= T - 1`.
    let mut window = [0i32; LANES];
    for j in 0..=2 * n {
        let k = (1 + j).saturating_sub(n).min(T - 1);
        for l in 0..LANES {
            window[l] += taps[k][l];
        }
    }
    let round = 1i32 << (log2 - 1);
    for c in 1..T - 1 {
        if c > 1 {
            let enter = (c + n).min(T - 1);
            let leave = (c - 1).saturating_sub(n);
            for l in 0..LANES {
                window[l] += taps[enter][l] - taps[leave][l];
            }
        }
        let mut acc = window;
        for k in c - n2..=c + n2 {
            for l in 0..LANES {
                acc[l] += taps[k][l];
            }
        }
        for l in 0..LANES {
            out[c][l] = (acc[l] + round) >> log2;
        }
    }
    out
}

/// [`filter_edge4`] for an edge that reads `T` taps per line
/// (`taps[ T / 2 + i ] = p[ i ]`, `p[ -1 ] = p0`, `p[ 0 ] = q0`).
#[cfg(feature = "decoder")]
// Lane loops are written on indices: every array in them has the
// same constant length, which is what lets them run as vectors.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
fn edge_kernel<S: Sample, const T: usize>(
    s: &mut [S],
    q0: usize,
    along: usize,
    across: usize,
    st: &EdgeStrength,
) {
    let h = T / 2;
    // Gather: a vertical edge (`across == 1`) reads one contiguous run
    // per line, a horizontal one (`along == 1`) one per tap.
    let mut taps = [[0i32; LANES]; T];
    if across == 1 {
        for l in 0..LANES {
            let base = q0 + l * along - h;
            let run = &s[base..base + T];
            for k in 0..T {
                taps[k][l] = run[k].widen();
            }
        }
    } else if along == 1 {
        for (k, tap) in taps.iter_mut().enumerate() {
            let base = q0 + k * across - h * across;
            let run = &s[base..base + LANES];
            for l in 0..LANES {
                tap[l] = run[l].widen();
            }
        }
    } else {
        for (k, tap) in taps.iter_mut().enumerate() {
            for (l, v) in tap.iter_mut().enumerate() {
                *v = s[q0 + l * along + k * across - h * across].widen();
            }
        }
    }
    let (p1, p0, q0v, q1) = (&taps[h - 2], &taps[h - 1], &taps[h], &taps[h + 1]);

    // §7.14.6.2 masks per lane.
    let hev = or(exceeds(p1, p0, st.thresh), exceeds(q1, q0v, st.thresh));
    let mut blocked = or(exceeds(p1, p0, st.limit), exceeds(q1, q0v, st.limit));
    for l in 0..LANES {
        blocked[l] |= (p0[l] - q0v[l]).abs() * 2 + (p1[l] - q1[l]).abs() / 2 > st.blimit;
    }
    if T >= 6 {
        let (p2, q2) = (&taps[h - 3], &taps[h + 2]);
        blocked = or(blocked, exceeds(p2, p1, st.limit));
        blocked = or(blocked, exceeds(q2, q1, st.limit));
    }
    if T >= 8 {
        let (p2, p3, q2, q3) = (&taps[h - 3], &taps[h - 4], &taps[h + 2], &taps[h + 3]);
        blocked = or(blocked, exceeds(p3, p2, st.limit));
        blocked = or(blocked, exceeds(q3, q2, st.limit));
    }
    if blocked.iter().all(|&b| b) {
        return;
    }
    // `flat` / `flat2` hold where the lane is NOT flat.
    let mut rough = [true; LANES];
    if T >= 6 {
        let (p2, q2) = (&taps[h - 3], &taps[h + 2]);
        rough = or(exceeds(p1, p0, st.one), exceeds(q1, q0v, st.one));
        rough = or(rough, exceeds(p2, p0, st.one));
        rough = or(rough, exceeds(q2, q0v, st.one));
    }
    if T >= 8 {
        let (p3, q3) = (&taps[h - 4], &taps[h + 3]);
        rough = or(rough, exceeds(p3, p0, st.one));
        rough = or(rough, exceeds(q3, q0v, st.one));
    }
    let mut rough2 = [true; LANES];
    if T >= 14 {
        rough2 = or(
            exceeds(&taps[h - 7], p0, st.one),
            exceeds(&taps[h + 6], q0v, st.one),
        );
        rough2 = or(rough2, exceeds(&taps[h - 6], p0, st.one));
        rough2 = or(rough2, exceeds(&taps[h + 5], q0v, st.one));
        rough2 = or(rough2, exceeds(&taps[h - 5], p0, st.one));
        rough2 = or(rough2, exceeds(&taps[h + 4], q0v, st.one));
    }
    // The lane's §7.14.6.1 choice.
    let mut use_narrow = [false; LANES];
    let mut use_wide3 = [false; LANES];
    let mut use_wide4 = [false; LANES];
    for l in 0..LANES {
        let on = !blocked[l];
        use_narrow[l] = on && rough[l];
        use_wide3[l] = on && !rough[l] && rough2[l];
        use_wide4[l] = on && !rough[l] && !rough2[l];
    }

    let mut out = taps;
    // §7.14.6.3 narrow filter.
    if use_narrow.iter().any(|&u| u) {
        let c4 = |v: i32| v.clamp(st.lo, st.hi);
        for l in 0..LANES {
            let (ps1, ps0) = (p1[l] - st.half, p0[l] - st.half);
            let (qs0, qs1) = (q0v[l] - st.half, q1[l] - st.half);
            let mut filter = if hev[l] { c4(ps1 - qs1) } else { 0 };
            filter = c4(filter + 3 * (qs0 - ps0));
            let filter1 = c4(filter + 4) >> 3;
            let filter2 = c4(filter + 3) >> 3;
            let f = (filter1 + 1) >> 1;
            let outer = use_narrow[l] && !hev[l];
            if use_narrow[l] {
                out[h][l] = c4(qs0 - filter1) + st.half;
                out[h - 1][l] = c4(ps0 + filter2) + st.half;
            }
            if outer {
                out[h + 1][l] = c4(qs1 - f) + st.half;
                out[h - 2][l] = c4(ps1 + f) + st.half;
            }
        }
    }
    // §7.14.6.4 wide filters.
    if T >= 6 && use_wide3.iter().any(|&u| u) {
        if T == 6 {
            // Chroma: 5-tap window, three doubled centre taps.
            let w = wide_taps::<T>(&taps, 1, 3);
            for k in 1..T - 1 {
                for l in 0..LANES {
                    if use_wide3[l] {
                        out[k][l] = w[k][l];
                    }
                }
            }
        } else {
            // Luma: 7-tap window over `p3 ..= q3`, one doubled centre tap.
            let mut mid = [[0i32; LANES]; 8];
            mid.copy_from_slice(&taps[h - 4..h + 4]);
            let w = wide_taps::<8>(&mid, 0, 3);
            for k in 1..7 {
                for l in 0..LANES {
                    if use_wide3[l] {
                        out[h - 4 + k][l] = w[k][l];
                    }
                }
            }
        }
    }
    if T >= 14 && use_wide4.iter().any(|&u| u) {
        let w = wide_taps::<T>(&taps, 1, 4);
        for k in 1..T - 1 {
            for l in 0..LANES {
                if use_wide4[l] {
                    out[k][l] = w[k][l];
                }
            }
        }
    }

    // Write back the taps an arm can change (all but the outer two,
    // which no filter writes — at size 4 the narrow filter reaches
    // every tap read).
    let (first, last) = if T == 4 { (0, T) } else { (1, T - 1) };
    if across == 1 {
        for l in 0..LANES {
            let base = q0 + l * along - h;
            let run = &mut s[base + first..base + last];
            for (k, v) in run.iter_mut().enumerate() {
                *v = S::narrow(out[first + k][l]);
            }
        }
    } else if along == 1 {
        for (k, tap) in out.iter().enumerate().take(last).skip(first) {
            let base = q0 + k * across - h * across;
            let run = &mut s[base..base + LANES];
            for l in 0..LANES {
                run[l] = S::narrow(tap[l]);
            }
        }
    } else {
        for (k, tap) in out.iter().enumerate().take(last).skip(first) {
            for (l, &v) in tap.iter().enumerate() {
                s[q0 + l * along + k * across - h * across] = S::narrow(v);
            }
        }
    }
}

// =====================================================================
// §7.14.3 — Filter size derivation. av1-spec p.310.
// =====================================================================

/// §7.14.3 — `Min(plane==0 ? 16 : 8, Min(Tx_*[txSz], Tx_*[prevTxSz]))`.
///
/// `pass == 0` consults `Tx_Width[]`; `pass == 1` consults
/// `Tx_Height[]`. `plane == 0` caps at 16, else at 8.
#[must_use]
pub fn filter_size(tx_sz: usize, prev_tx_sz: usize, pass: u8, plane: u8) -> u32 {
    let base_size = if pass == 0 {
        (crate::cdf::TX_WIDTH[tx_sz].min(crate::cdf::TX_WIDTH[prev_tx_sz])) as u32
    } else {
        (crate::cdf::TX_HEIGHT[tx_sz].min(crate::cdf::TX_HEIGHT[prev_tx_sz])) as u32
    };
    let cap = if plane == 0 { 16 } else { 8 };
    base_size.min(cap)
}

// =====================================================================
// §7.14.4 — Adaptive filter strength process. av1-spec p.311.
// =====================================================================

#[cfg(feature = "encoder")]
/// §7.14.4 output bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterStrength {
    /// `lvl` per av1-spec p.311 line 17177 — the §7.14.5 selected
    /// filter level, in `[0, MAX_LOOP_FILTER]`.
    pub lvl: u8,
    /// `limit` per av1-spec p.311 line 17218-17222.
    pub limit: u8,
    /// `blimit` per av1-spec p.311 line 17224 — `2 * (lvl + 2) + limit`.
    pub blimit: u8,
    /// `thresh` per av1-spec p.311 line 17226 — `lvl >> 4`.
    pub thresh: u8,
}

#[cfg(feature = "encoder")]
/// §7.14.4 — Derive `(lvl, limit, blimit, thresh)` for the per-edge
/// cell at `(row, col, plane, pass)`.
#[must_use]
pub fn adaptive_filter_strength(
    ctx: &LoopFilterFrameContext<'_>,
    row: u32,
    col: u32,
    plane: u8,
    pass: u8,
) -> FilterStrength {
    // av1-spec p.311 line 17179-17198.
    let segment = (ctx.segment_id)(row, col);
    let r = (ctx.ref_frame)(row, col);
    let m = (ctx.mode)(row, col);
    let mode_type: u8 = if m >= NEARESTMV && m != GLOBALMV && m != GLOBAL_GLOBALMV {
        1
    } else {
        0
    };
    let delta_lf_idx = if ctx.delta_lf_multi {
        if plane == 0 {
            pass as usize
        } else {
            (plane + 1) as usize
        }
    } else {
        0
    };
    let delta_lf = (ctx.delta_lf)(row, col, delta_lf_idx);
    let lvl = adaptive_filter_strength_selection(
        ctx,
        segment as u32,
        r,
        mode_type,
        delta_lf,
        plane,
        pass,
    );
    // av1-spec p.311 line 17210-17226.
    let shift = if ctx.loop_filter_sharpness > 4 {
        2
    } else if ctx.loop_filter_sharpness > 0 {
        1
    } else {
        0
    };
    let lvl_i = lvl as i32;
    let limit_i = if ctx.loop_filter_sharpness > 0 {
        (lvl_i >> shift).clamp(1, 9 - ctx.loop_filter_sharpness as i32)
    } else {
        (lvl_i >> shift).max(1)
    };
    let limit = limit_i as u8;
    let blimit = (2 * (lvl as u32 + 2) + limit as u32) as u8;
    let thresh = lvl >> 4;
    FilterStrength {
        lvl,
        limit,
        blimit,
        thresh,
    }
}

#[cfg(feature = "encoder")]
/// §7.14.5 — Adaptive filter strength selection. av1-spec p.311-312.
#[must_use]
pub fn adaptive_filter_strength_selection(
    ctx: &LoopFilterFrameContext<'_>,
    segment: u32,
    ref_frame: u8,
    mode_type: u8,
    delta_lf: i8,
    plane: u8,
    pass: u8,
) -> u8 {
    // av1-spec p.312 line 17249.
    let i = if plane == 0 {
        pass as usize
    } else {
        (plane + 1) as usize
    };
    // av1-spec p.312 line 17251.
    let base_filter_level = clip3_i32(
        0,
        MAX_LOOP_FILTER as i32,
        (delta_lf as i32) + (ctx.loop_filter_level[i] as i32),
    );
    let mut lvl_seg = base_filter_level;
    // av1-spec p.312 line 17257-17268.
    let feature = SEG_LVL_ALT_LF_Y_V + i;
    if (ctx.seg_feature_active)(segment, feature) {
        lvl_seg = clip3_i32(
            0,
            MAX_LOOP_FILTER as i32,
            (ctx.seg_feature_data)(segment, feature) as i32 + lvl_seg,
        );
    }
    // av1-spec p.312 line 17270-17280.
    if ctx.loop_filter_delta_enabled {
        let n_shift = lvl_seg >> 5;
        if ref_frame as usize == INTRA_FRAME {
            lvl_seg += (ctx.loop_filter_ref_deltas[INTRA_FRAME] as i32) << n_shift;
        } else {
            let ref_idx = (ref_frame as usize).min(TOTAL_REFS_PER_FRAME - 1);
            let mode_idx = (mode_type as usize).min(ctx.loop_filter_mode_deltas.len() - 1);
            lvl_seg += (ctx.loop_filter_ref_deltas[ref_idx] as i32) << n_shift;
            lvl_seg += (ctx.loop_filter_mode_deltas[mode_idx] as i32) << n_shift;
        }
        lvl_seg = clip3_i32(0, MAX_LOOP_FILTER as i32, lvl_seg);
    }
    lvl_seg.clamp(0, 255) as u8
}

// =====================================================================
// §7.14.6.1 — Sample filtering dispatch. av1-spec p.313.
// =====================================================================

/// §7.14.6.1 — Run [`filter_mask`] at `(x, y)` then dispatch to
/// [`narrow_filter`] or [`wide_filter`] per the resulting masks and
/// `filter_size`.
#[allow(clippy::too_many_arguments)]
pub fn sample_filtering<S: Sample>(
    plane_buf: &mut PlaneBuffer<'_, S>,
    x: i32,
    y: i32,
    plane: u8,
    limit: u8,
    blimit: u8,
    thresh: u8,
    dx: i32,
    dy: i32,
    filter_size: u32,
    bit_depth: u8,
) {
    let masks = filter_mask(
        plane_buf,
        x,
        y,
        plane,
        limit,
        blimit,
        thresh,
        dx,
        dy,
        filter_size,
        bit_depth,
    );
    if !masks.filter_mask {
        return;
    }
    if filter_size == 4 || !masks.flat_mask {
        narrow_filter(plane_buf, x, y, dx, dy, masks.hev_mask, bit_depth);
    } else if filter_size == 8 || !masks.flat_mask2 {
        wide_filter(plane_buf, x, y, plane, dx, dy, 3, bit_depth);
    } else {
        wide_filter(plane_buf, x, y, plane, dx, dy, 4, bit_depth);
    }
}

// =====================================================================
// §7.14.6.2 — Filter mask process. av1-spec p.314-315.
// =====================================================================

/// §7.14.6.2 output: the four edge-classification masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterMaskOutput {
    /// `hevMask` — high-edge-variance indicator.
    pub hev_mask: bool,
    /// `filterMask` — `true` ⇔ filtering should occur.
    pub filter_mask: bool,
    /// `flatMask` — `true` ⇔ samples within 4 either side of the
    /// boundary are in a flat region (`filterSize >= 8`).
    pub flat_mask: bool,
    /// `flatMask2` — `true` ⇔ samples within 6 either side are in a
    /// flat region (`filterSize >= 16`).
    pub flat_mask2: bool,
}

/// §7.14.6.2 — Compute `(hevMask, filterMask, flatMask, flatMask2)`
/// from samples around `(x, y)` on `plane`. av1-spec p.314-315.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn filter_mask<S: Sample>(
    plane_buf: &PlaneBuffer<'_, S>,
    x: i32,
    y: i32,
    plane: u8,
    limit: u8,
    blimit: u8,
    thresh: u8,
    dx: i32,
    dy: i32,
    filter_size: u32,
    bit_depth: u8,
) -> FilterMaskOutput {
    // Sample reads — av1-spec p.314 lines 17352-17365. Up to 7 either
    // side; only the wide path reads `p3..p6` / `q3..q6`. r475 — the
    // reach is gathered once per `filter_size` (a 4-tap edge touches
    // `p1..q1` only), directly when the whole reach is inside the
    // plane and through the clamped `get` otherwise.
    let reach: i32 = if filter_size >= 16 {
        7
    } else if filter_size >= 8 {
        4
    } else {
        2
    };
    let mut taps = [0i32; 14];
    let base = plane_buf.index_or_none(y - reach * dy, x - reach * dx);
    let end = plane_buf.index_or_none(y + (reach - 1) * dy, x + (reach - 1) * dx);
    match (base, end) {
        (Some(base), Some(_)) => {
            let stride = (dx + dy * plane_buf.cols as i32) as usize;
            let first = 7 - reach as usize;
            for k in 0..(2 * reach) as usize {
                taps[first + k] = plane_buf.samples[base + k * stride].widen();
            }
        }
        _ => {
            for p in -reach..reach {
                taps[(p + 7) as usize] = plane_buf.get(y + p * dy, x + p * dx);
            }
        }
    }
    let [p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6] = taps;
    let bd_shift = bit_depth - 8;
    // hevMask — av1-spec p.314 lines 17381-17385.
    let thresh_bd = (thresh as i32) << bd_shift;
    let hev_mask = (p1 - p0).abs() > thresh_bd || (q1 - q0).abs() > thresh_bd;
    // filterLen — av1-spec p.315 lines 17389-17395.
    let filter_len: u32 = if filter_size == 4 {
        4
    } else if plane != 0 {
        6
    } else if filter_size == 8 {
        8
    } else {
        16
    };
    // filterMask — av1-spec p.315 lines 17402-17416.
    let limit_bd = (limit as i32) << bd_shift;
    let blimit_bd = (blimit as i32) << bd_shift;
    let mut mask = (p1 - p0).abs() > limit_bd;
    mask |= (q1 - q0).abs() > limit_bd;
    mask |= (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 > blimit_bd;
    if filter_len >= 6 {
        mask |= (p2 - p1).abs() > limit_bd;
        mask |= (q2 - q1).abs() > limit_bd;
    }
    if filter_len >= 8 {
        mask |= (p3 - p2).abs() > limit_bd;
        mask |= (q3 - q2).abs() > limit_bd;
    }
    let filter_mask = !mask;
    // flatMask — av1-spec p.315 lines 17431-17443.
    let threshold_bd = 1i32 << bd_shift;
    let flat_mask = if filter_size >= 8 {
        let mut m = (p1 - p0).abs() > threshold_bd;
        m |= (q1 - q0).abs() > threshold_bd;
        m |= (p2 - p0).abs() > threshold_bd;
        m |= (q2 - q0).abs() > threshold_bd;
        if filter_len >= 8 {
            m |= (p3 - p0).abs() > threshold_bd;
            m |= (q3 - q0).abs() > threshold_bd;
        }
        !m
    } else {
        false
    };
    // flatMask2 — av1-spec p.315 lines 17451-17461.
    let flat_mask2 = if filter_size >= 16 {
        let mut m = (p6 - p0).abs() > threshold_bd;
        m |= (q6 - q0).abs() > threshold_bd;
        m |= (p5 - p0).abs() > threshold_bd;
        m |= (q5 - q0).abs() > threshold_bd;
        m |= (p4 - p0).abs() > threshold_bd;
        m |= (q4 - q0).abs() > threshold_bd;
        !m
    } else {
        false
    };
    FilterMaskOutput {
        hev_mask,
        filter_mask,
        flat_mask,
        flat_mask2,
    }
}

// =====================================================================
// §7.14.6.3 — Narrow filter. av1-spec p.316.
// =====================================================================

/// §7.14.6.3 — Modify up to two samples each side of the boundary at
/// `(x, y)`. `hev_mask == false` widens the modify window from one
/// to two on each side.
pub fn narrow_filter<S: Sample>(
    plane_buf: &mut PlaneBuffer<'_, S>,
    x: i32,
    y: i32,
    dx: i32,
    dy: i32,
    hev_mask: bool,
    bit_depth: u8,
) {
    let half = 0x80i32 << (bit_depth - 8);
    let q0 = plane_buf.get(y, x);
    let q1 = plane_buf.get(y + dy, x + dx);
    let p0 = plane_buf.get(y - dy, x - dx);
    let p1 = plane_buf.get(y - 2 * dy, x - 2 * dx);
    let ps1 = p1 - half;
    let ps0 = p0 - half;
    let qs0 = q0 - half;
    let qs1 = q1 - half;
    let mut filter = if hev_mask {
        filter4_clamp(ps1 - qs1, bit_depth)
    } else {
        0
    };
    filter = filter4_clamp(filter + 3 * (qs0 - ps0), bit_depth);
    let filter1 = filter4_clamp(filter + 4, bit_depth) >> 3;
    let filter2 = filter4_clamp(filter + 3, bit_depth) >> 3;
    let oq0 = filter4_clamp(qs0 - filter1, bit_depth) + half;
    let op0 = filter4_clamp(ps0 + filter2, bit_depth) + half;
    plane_buf.set(y, x, oq0);
    plane_buf.set(y - dy, x - dx, op0);
    if !hev_mask {
        let f = round2_i32(filter1, 1);
        let oq1 = filter4_clamp(qs1 - f, bit_depth) + half;
        let op1 = filter4_clamp(ps1 + f, bit_depth) + half;
        plane_buf.set(y + dy, x + dx, oq1);
        plane_buf.set(y - 2 * dy, x - 2 * dx, op1);
    }
}

// =====================================================================
// §7.14.6.4 — Wide filter. av1-spec p.317.
// =====================================================================

/// §7.14.6.4 — Apply the 6/8/14-tap low-pass filter centred at the
/// boundary. `log2_size ∈ {3, 4}`.
#[allow(clippy::too_many_arguments)]
pub fn wide_filter<S: Sample>(
    plane_buf: &mut PlaneBuffer<'_, S>,
    x: i32,
    y: i32,
    plane: u8,
    dx: i32,
    dy: i32,
    log2_size: u32,
    _bit_depth: u8,
) {
    // av1-spec p.317 lines 17552-17565.
    let n: i32 = if log2_size == 4 {
        6
    } else if plane == 0 {
        3
    } else {
        2
    };
    let n2: i32 = if log2_size == 3 && plane == 0 { 0 } else { 1 };
    // r475 — gather the `p[-(n+1)..=n]` taps once (clamped reads at
    // the plane edge exactly as the per-tap `get` did), run the
    // §7.14.6.4 sums in `i32` (at most 14 taps of weight ≤ 2 on
    // 12-bit samples) and write the `2n` outputs back. The per-call
    // heap buffer and the 13-fold re-reads were 15 % of a 12 MP
    // still decode.
    let mut taps = [0i32; 14];
    let base = plane_buf.index_or_none(y - (n + 1) * dy, x - (n + 1) * dx);
    let end = plane_buf.index_or_none(y + n * dy, x + n * dx);
    let stride = (dx + dy * plane_buf.cols as i32) as usize;
    match (base, end) {
        (Some(base), Some(_)) => {
            for (k, slot) in taps.iter_mut().take((2 * n + 2) as usize).enumerate() {
                *slot = plane_buf.samples[base + k * stride].widen();
            }
        }
        _ => {
            for (k, slot) in taps.iter_mut().take((2 * n + 2) as usize).enumerate() {
                let p = k as i32 - (n + 1);
                *slot = plane_buf.get(y + p * dy, x + p * dx);
            }
        }
    }
    // av1-spec p.317 lines 17570-17578: `F[ i ] = Round2( Σ_{j=-n..n}
    // tap( j ) · p[ Clip3( -(n+1), n, i + j ) ], log2Size )` with
    // `tap( j ) = 2` for `|j| <= n2`, else `1`. r475 — the same
    // integer sum as a sliding window: the unit-weight window
    // `Σ_{j=-n..n} p[ Clip3( .., i + j ) ]` advances by one clamped
    // sample per output, and the `|j| <= n2` taps add their second
    // copy. Integer addition is associative, so the sums — and the
    // rounded outputs — are the spec's, at a fraction of the 13 × 12
    // multiplies.
    let tap_at = |k: i32| taps[(clip3_i32(-(n + 1), n, k) + n + 1) as usize];
    let mut window: i32 = 0;
    for j in -n..=n {
        window += tap_at(-n + j);
    }
    let mut f = [0i32; 12];
    for (idx, i) in (-n..n).enumerate() {
        if i > -n {
            window += tap_at(i + n) - tap_at(i - 1 - n);
        }
        let mut t = window;
        for j in -n2..=n2 {
            t += tap_at(i + j);
        }
        f[idx] = round2_i32(t, log2_size);
    }
    if let (Some(base), Some(_)) = (base, end) {
        let first = base + stride;
        for (idx, _) in (-n..n).enumerate() {
            plane_buf.samples[first + idx * stride] = S::narrow(f[idx]);
        }
    } else {
        for (idx, i) in (-n..n).enumerate() {
            plane_buf.set(y + i * dy, x + i * dx, f[idx]);
        }
    }
}

// =====================================================================
// Internal helpers.
// =====================================================================

/// §7.14.2 line 17008-17010: per-plane (`subX`, `subY`).
#[inline]
fn subsampling_for_plane(plane: u8, subsampling_x: u8, subsampling_y: u8) -> (u8, u8) {
    if plane == 0 {
        (0, 0)
    } else {
        (subsampling_x, subsampling_y)
    }
}

/// `Block_Width[planeSize]` per §3 — defers to the `cdf::BLOCK_SIZES`
/// table by way of [`crate::cdf::num_4x4_blocks_wide`].
#[inline]
fn block_width(plane_size: usize) -> u32 {
    if plane_size >= crate::cdf::BLOCK_SIZES {
        // Defensive: invalid block size — treat as 4 (smallest §3
        // block) to keep `isBlockEdge` from triggering on every
        // pixel.
        return 4;
    }
    (crate::cdf::num_4x4_blocks_wide(plane_size) * 4) as u32
}

/// `Block_Height[planeSize]` per §3 — mirror of [`block_width`].
#[inline]
fn block_height(plane_size: usize) -> u32 {
    if plane_size >= crate::cdf::BLOCK_SIZES {
        return 4;
    }
    (crate::cdf::num_4x4_blocks_high(plane_size) * 4) as u32
}

/// §3 `Clip3(a, b, x)` — clamp `x` to `[a, b]`.
#[inline]
fn clip3_i32(a: i32, b: i32, x: i32) -> i32 {
    if x < a {
        a
    } else if x > b {
        b
    } else {
        x
    }
}

/// §3 `Round2(x, n) = (x + (1 << (n - 1))) >> n` — unsigned/i32
/// rounding right-shift used by [`narrow_filter`] for the `n = 1`
/// case (and as a primitive for the wide filter's `Round2(t,
/// log2_size)` post-shift).
#[inline]
fn round2_i32(x: i32, n: u32) -> i32 {
    if n == 0 { x } else { (x + (1 << (n - 1))) >> n }
}

/// `filter4_clamp(v) = Clip3(-(1 << (BitDepth - 1)), (1 << (BitDepth -
/// 1)) - 1, v)` per av1-spec p.316 line 17498.
#[inline]
fn filter4_clamp(value: i32, bit_depth: u8) -> i32 {
    let lo = -(1i32 << (bit_depth - 1));
    let hi = (1i32 << (bit_depth - 1)) - 1;
    clip3_i32(lo, hi, value)
}

// =====================================================================
// Tests.
// =====================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "encoder")]
    #[allow(clippy::too_many_arguments)]
    fn make_ctx<'a>(
        mi_rows: u32,
        mi_cols: u32,
        loop_filter_level: [u8; 4],
        is_intra: &'a dyn Fn(u32, u32) -> bool,
        skip: &'a dyn Fn(u32, u32) -> bool,
        ref_frame: &'a dyn Fn(u32, u32) -> u8,
        mode: &'a dyn Fn(u32, u32) -> u8,
        segment_id: &'a dyn Fn(u32, u32) -> u8,
        delta_lf: &'a dyn Fn(u32, u32, usize) -> i8,
        seg_feature_active: &'a dyn Fn(u32, usize) -> bool,
        seg_feature_data: &'a dyn Fn(u32, usize) -> i16,
        lf_tx_size: &'a dyn Fn(usize, u32, u32) -> usize,
        mi_size: &'a dyn Fn(u32, u32) -> usize,
    ) -> LoopFilterFrameContext<'a> {
        LoopFilterFrameContext {
            loop_filter_level,
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: false,
            loop_filter_ref_deltas: [0; TOTAL_REFS_PER_FRAME],
            loop_filter_mode_deltas: [0; 2],
            delta_lf_multi: false,
            mi_rows,
            mi_cols,
            num_planes: 3,
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            frame_width: mi_cols * MI_SIZE as u32,
            frame_height: mi_rows * MI_SIZE as u32,
            is_intra,
            skip,
            ref_frame,
            mode,
            segment_id,
            delta_lf,
            seg_feature_active,
            seg_feature_data,
            lf_tx_size,
            mi_size,
        }
    }

    // --- §7.14.4 / §7.14.5 strength derivation --------------------

    #[cfg(feature = "encoder")]
    #[test]
    fn strength_returns_zero_when_loop_filter_level_zero() {
        let ctx = make_ctx(
            4,
            4,
            [0, 0, 0, 0],
            &|_, _| true,
            &|_, _| false,
            &|_, _| INTRA_FRAME as u8,
            &|_, _| 0u8,
            &|_, _| 0u8,
            &|_, _, _| 0i8,
            &|_, _| false,
            &|_, _| 0i16,
            &|_, _, _| crate::cdf::TX_4X4,
            &|_, _| crate::cdf::BLOCK_4X4,
        );
        let s = adaptive_filter_strength(&ctx, 0, 0, 0, 0);
        assert_eq!(s.lvl, 0);
    }

    #[cfg(feature = "encoder")]
    #[test]
    fn strength_basic_table_lvl_32_sharp_0() {
        let ctx = make_ctx(
            4,
            4,
            [32, 32, 32, 32],
            &|_, _| true,
            &|_, _| false,
            &|_, _| INTRA_FRAME as u8,
            &|_, _| 0u8,
            &|_, _| 0u8,
            &|_, _, _| 0i8,
            &|_, _| false,
            &|_, _| 0i16,
            &|_, _, _| crate::cdf::TX_4X4,
            &|_, _| crate::cdf::BLOCK_4X4,
        );
        let s = adaptive_filter_strength(&ctx, 0, 0, 0, 0);
        // sharpness 0 ⇒ shift 0 ⇒ limit = max(1, 32) = 32.
        // blimit = 2 * (32 + 2) + 32 = 100.
        // thresh = 32 >> 4 = 2.
        assert_eq!(s.lvl, 32);
        assert_eq!(s.limit, 32);
        assert_eq!(s.blimit, 100);
        assert_eq!(s.thresh, 2);
    }

    #[cfg(feature = "encoder")]
    #[test]
    fn strength_intra_ref_delta_lifts_lvl() {
        let mut ctx = make_ctx(
            4,
            4,
            [10, 10, 10, 10],
            &|_, _| true,
            &|_, _| false,
            &|_, _| INTRA_FRAME as u8,
            &|_, _| 0u8,
            &|_, _| 0u8,
            &|_, _, _| 0i8,
            &|_, _| false,
            &|_, _| 0i16,
            &|_, _, _| crate::cdf::TX_4X4,
            &|_, _| crate::cdf::BLOCK_4X4,
        );
        ctx.loop_filter_delta_enabled = true;
        ctx.loop_filter_ref_deltas[INTRA_FRAME] = 5;
        let s = adaptive_filter_strength(&ctx, 0, 0, 0, 0);
        // base = lvl[0] = 10. n_shift = 10 >> 5 = 0. lvl_seg += 5
        // ⇒ 15. Clip3(0, 63) = 15.
        assert_eq!(s.lvl, 15);
    }

    #[cfg(feature = "encoder")]
    #[test]
    fn strength_clipped_at_max_loop_filter() {
        let mut ctx = make_ctx(
            4,
            4,
            [60, 60, 60, 60],
            &|_, _| true,
            &|_, _| false,
            &|_, _| INTRA_FRAME as u8,
            &|_, _| 0u8,
            &|_, _| 0u8,
            &|_, _, _| 0i8,
            &|_, _| false,
            &|_, _| 0i16,
            &|_, _, _| crate::cdf::TX_4X4,
            &|_, _| crate::cdf::BLOCK_4X4,
        );
        ctx.loop_filter_delta_enabled = true;
        ctx.loop_filter_ref_deltas[INTRA_FRAME] = 10; // n_shift = 60>>5 = 1 ⇒ +20 ⇒ 80 ⇒ clip 63.
        let s = adaptive_filter_strength(&ctx, 0, 0, 0, 0);
        assert_eq!(s.lvl, MAX_LOOP_FILTER as u8);
    }

    // --- §7.14.3 filter size --------------------------------------

    #[test]
    fn filter_size_luma_caps_at_16_chroma_at_8() {
        // TX_64X64 width 64; cap at 16 for luma, 8 for chroma.
        assert_eq!(
            filter_size(crate::cdf::TX_64X64, crate::cdf::TX_64X64, 0, 0),
            16
        );
        assert_eq!(
            filter_size(crate::cdf::TX_64X64, crate::cdf::TX_64X64, 0, 1),
            8
        );
        // TX_4X4 width 4; min(4, cap) = 4.
        assert_eq!(filter_size(crate::cdf::TX_4X4, crate::cdf::TX_4X4, 0, 0), 4);
    }

    // --- §7.14.6.3 narrow filter ----------------------------------

    #[test]
    fn narrow_filter_idempotent_on_uniform_input() {
        // Uniform 128 input ⇒ p0 == q0 == p1 == q1; filter4_clamp(ps1 - qs1) = 0;
        // filter4_clamp(0 + 3*(qs0 - ps0)) = 0; oq0 = qs0 - (4>>3) = qs0;
        // op0 = ps0 + (3>>3) = ps0. Samples unchanged.
        let mut samples = vec![128i32; 8 * 8];
        let mut buf = PlaneBuffer {
            rows: 8,
            cols: 8,
            samples: &mut samples,
        };
        let before = buf.samples.to_vec();
        narrow_filter(&mut buf, 4, 4, 1, 0, false, 8);
        assert_eq!(buf.samples, &before[..]);
    }

    #[test]
    fn narrow_filter_softens_sharp_step_edge() {
        // Vertical edge between cols 3 and 4: left half 100, right 156.
        // p1 = (4,2) = 100; p0 = (4,3) = 100; q0 = (4,4) = 156; q1 = (4,5) = 156.
        // Expect q0 to come down and p0 to come up after the filter, by a small
        // delta governed by the narrow-filter's 4 + 3 rounding.
        let mut samples = vec![0i32; 8 * 8];
        for y in 0..8 {
            for x in 0..8 {
                samples[y * 8 + x] = if x < 4 { 100 } else { 156 };
            }
        }
        let mut buf = PlaneBuffer {
            rows: 8,
            cols: 8,
            samples: &mut samples,
        };
        narrow_filter(&mut buf, 4, 4, 1, 0, true, 8);
        let p0 = buf.samples[4 * 8 + 3];
        let q0 = buf.samples[4 * 8 + 4];
        assert!(p0 > 100, "p0={p0} should rise above 100");
        assert!(q0 < 156, "q0={q0} should fall below 156");
        // Symmetry: the step delta moves equally in both directions.
        assert_eq!(q0 - 128, 128 - p0);
    }

    // --- §7.14.6.4 wide filter ------------------------------------

    #[test]
    fn wide_filter_log2_3_luma_preserves_uniform_input() {
        let mut samples = vec![200i32; 16 * 16];
        let mut buf = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut samples,
        };
        let before = buf.samples.to_vec();
        wide_filter(&mut buf, 8, 8, 0, 1, 0, 3, 8);
        assert_eq!(buf.samples, &before[..]);
    }

    #[test]
    fn wide_filter_log2_4_luma_preserves_uniform_input() {
        let mut samples = vec![64i32; 32 * 32];
        let mut buf = PlaneBuffer {
            rows: 32,
            cols: 32,
            samples: &mut samples,
        };
        let before = buf.samples.to_vec();
        wide_filter(&mut buf, 16, 16, 0, 1, 0, 4, 8);
        assert_eq!(buf.samples, &before[..]);
    }

    // --- §7.14.6.2 mask -------------------------------------------

    #[test]
    fn filter_mask_flat_region_allows_filter() {
        let mut samples = vec![100i32; 16 * 16];
        let buf = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut samples,
        };
        let m = filter_mask(&buf, 8, 8, 0, 16, 32, 8, 1, 0, 8, 8);
        assert!(m.filter_mask, "flat region must permit filtering");
        assert!(m.flat_mask, "flat region must be flat");
        assert!(!m.hev_mask, "uniform region cannot be hev");
    }

    #[test]
    fn filter_mask_steep_edge_blocks_filter() {
        // Sharp step beyond `blimit` — filter must be vetoed.
        let mut samples = vec![0i32; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                samples[y * 16 + x] = if x < 8 { 50 } else { 200 };
            }
        }
        let buf = PlaneBuffer {
            rows: 16,
            cols: 16,
            samples: &mut samples,
        };
        // limit = 4, blimit = 12, thresh = 6 → all small ⇒ vetoes.
        let m = filter_mask(&buf, 8, 8, 0, 4, 12, 6, 1, 0, 8, 8);
        assert!(!m.filter_mask, "steep step must veto filter");
    }

    // --- §7.14.1 driver iteration ---------------------------------

    #[cfg(feature = "encoder")]
    #[test]
    fn driver_iterates_correct_edge_count_for_2x2_mi_grid() {
        use std::cell::Cell;
        let edges: Cell<u32> = Cell::new(0);
        let ctr = |_r: u32, _c: u32| {
            edges.set(edges.get() + 1);
            false
        };
        let ctx = LoopFilterFrameContext {
            loop_filter_level: [10, 10, 0, 0],
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: false,
            loop_filter_ref_deltas: [0; TOTAL_REFS_PER_FRAME],
            loop_filter_mode_deltas: [0; 2],
            delta_lf_multi: false,
            mi_rows: 2,
            mi_cols: 2,
            num_planes: 1,
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            frame_width: 8,
            frame_height: 8,
            is_intra: &ctr,
            skip: &|_, _| false,
            ref_frame: &|_, _| INTRA_FRAME as u8,
            mode: &|_, _| 0u8,
            segment_id: &|_, _| 0u8,
            delta_lf: &|_, _, _| 0i8,
            seg_feature_active: &|_, _| false,
            seg_feature_data: &|_, _| 0i16,
            lf_tx_size: &|_, _, _| crate::cdf::TX_4X4,
            mi_size: &|_, _| crate::cdf::BLOCK_8X8,
        };
        let mut samples = vec![100i32; 8 * 8];
        let mut planes = vec![PlaneBuffer {
            rows: 8,
            cols: 8,
            samples: &mut samples,
        }];
        loop_filter_frame(&ctx, &mut planes);
        // For 2x2 mi-grid, 1 luma plane, 2 passes: each pass walks
        // 2 rows × 2 cols = 4 cells. Of these, the on-screen gate
        // drops `pass==0 && x==0` (2 cells) and `pass==1 && y==0`
        // (2 cells), so the `is_intra` predicate fires on the
        // remaining 2 + 2 = 4 cells.
        assert_eq!(
            edges.get(),
            4,
            "expected 4 on-screen edges across both passes"
        );
    }

    // --- r481 table-driven edge loop ------------------------------

    #[cfg(feature = "decoder")]
    /// Deterministic LCG for the randomized equivalence checks.
    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 33) as u32
    }

    #[cfg(feature = "decoder")]
    #[cfg(feature = "encoder")]
    #[test]
    fn table_level_matches_strength_selection() {
        let mut st = 7u64;
        for _ in 0..4000 {
            let mut lp = LfLevelParams {
                loop_filter_level: core::array::from_fn(|_| (lcg(&mut st) % 64) as u8),
                loop_filter_sharpness: (lcg(&mut st) % 8) as u8,
                loop_filter_delta_enabled: lcg(&mut st).is_multiple_of(2),
                loop_filter_ref_deltas: core::array::from_fn(|_| (lcg(&mut st) % 127) as i8 - 63),
                loop_filter_mode_deltas: core::array::from_fn(|_| (lcg(&mut st) % 127) as i8 - 63),
                delta_lf_multi: lcg(&mut st).is_multiple_of(2),
                seg_alt_lf_active: [[false; 4]; 8],
                seg_alt_lf_data: [[0; 4]; 8],
            };
            for seg in 0..8 {
                for i in 0..4 {
                    lp.seg_alt_lf_active[seg][i] = lcg(&mut st).is_multiple_of(3);
                    lp.seg_alt_lf_data[seg][i] = (lcg(&mut st) % 127) as i16 - 63;
                }
            }
            let active = |seg: u32, f: usize| {
                seg < 8 && (1..=4).contains(&f) && lp.seg_alt_lf_active[seg as usize][f - 1]
            };
            let data = |seg: u32, f: usize| {
                if seg < 8 && (1..=4).contains(&f) {
                    lp.seg_alt_lf_data[seg as usize][f - 1]
                } else {
                    0
                }
            };
            let mut ctx = make_ctx(
                2,
                2,
                lp.loop_filter_level,
                &|_, _| false,
                &|_, _| false,
                &|_, _| 0,
                &|_, _| 0,
                &|_, _| 0,
                &|_, _, _| 0,
                &active,
                &data,
                &|_, _, _| 0,
                &|_, _| 0,
            );
            ctx.loop_filter_sharpness = lp.loop_filter_sharpness;
            ctx.loop_filter_delta_enabled = lp.loop_filter_delta_enabled;
            ctx.loop_filter_ref_deltas = lp.loop_filter_ref_deltas;
            ctx.loop_filter_mode_deltas = lp.loop_filter_mode_deltas;
            let segment = if lcg(&mut st).is_multiple_of(9) {
                u8::MAX
            } else {
                (lcg(&mut st) % 8) as u8
            };
            let r = (lcg(&mut st) % 8) as u8;
            let mode = (lcg(&mut st) % 26) as u8;
            let dl = (lcg(&mut st) % 127) as i8 - 63;
            for i in 0..4 {
                let (plane, pass) = if i < 2 {
                    (0u8, i as u8)
                } else {
                    (i as u8 - 1, 0)
                };
                let mode_type =
                    u8::from(mode >= NEARESTMV && mode != GLOBALMV && mode != GLOBAL_GLOBALMV);
                let want = adaptive_filter_strength_selection(
                    &ctx,
                    u32::from(segment),
                    r,
                    mode_type,
                    dl,
                    plane,
                    pass,
                );
                assert_eq!(lp.level(segment, r, mode, dl, i), want);
            }
        }
    }

    #[cfg(feature = "decoder")]
    #[cfg(feature = "encoder")]
    #[test]
    fn table_edge_loop_matches_closure_driver() {
        let mut st = 11u64;
        for case in 0..24u32 {
            let (mi_rows, mi_cols) = (6 + (case % 5) * 3, 7 + (case % 4) * 4);
            let cells = (mi_rows * mi_cols) as usize;
            let bit_depth = [8u8, 10, 12][(case % 3) as usize];
            let (sx, sy) = [(1u8, 1u8), (1, 0), (0, 0)][((case / 3) % 3) as usize];
            let mut grid =
                |n: usize, m: u32| -> Vec<u32> { (0..n).map(|_| lcg(&mut st) % m).collect() };
            let intra = grid(cells, 3);
            let skip = grid(cells, 2);
            let refs = grid(cells, 8);
            let modes = grid(cells, 26);
            let segs = grid(cells, 9);
            let dlfs = grid(cells * 4, 31);
            let sizes = grid(cells, crate::cdf::BLOCK_SIZES as u32);
            let txs = grid(cells * 3, crate::cdf::TX_SIZES_ALL as u32);
            let at = |r: u32, c: u32| (r * mi_cols + c) as usize;
            let ctx_owned = (
                move |r, c| intra[at(r, c)] == 0,
                move |r, c| skip[at(r, c)] == 1,
            );
            let ref_frame = |r, c| refs[at(r, c)] as u8;
            let mode = |r, c| modes[at(r, c)] as u8;
            let segment_id = |r, c| {
                let s = segs[at(r, c)];
                if s == 8 { u8::MAX } else { s as u8 }
            };
            let delta_lf = |r, c, i: usize| dlfs[at(r, c) * 4 + i] as i8 - 15;
            let active = |seg: u32, f: usize| seg < 8 && (seg as usize + f).is_multiple_of(3);
            let data = |seg: u32, f: usize| (seg as i16 * 7 + f as i16 * 5) % 40 - 20;
            let lf_tx = |p: usize, r: u32, c: u32| {
                txs[((r as usize) * mi_cols as usize + c as usize) * 3 + p] as usize
            };
            let mi_size = |r, c| sizes[at(r, c)] as usize;
            let mut ctx = make_ctx(
                mi_rows,
                mi_cols,
                [
                    (20 + case % 40) as u8,
                    (10 + case % 50) as u8,
                    (case % 3 * 20) as u8,
                    33,
                ],
                &ctx_owned.0,
                &ctx_owned.1,
                &ref_frame,
                &mode,
                &segment_id,
                &delta_lf,
                &active,
                &data,
                &lf_tx,
                &mi_size,
            );
            ctx.bit_depth = bit_depth;
            ctx.subsampling_x = sx;
            ctx.subsampling_y = sy;
            ctx.loop_filter_sharpness = (case % 8) as u8;
            ctx.loop_filter_delta_enabled = case.is_multiple_of(2);
            ctx.loop_filter_ref_deltas = [1, 0, -1, -1, 0, 2, -3, 1];
            ctx.loop_filter_mode_deltas = [0, 3];
            ctx.delta_lf_multi = case % 4 < 2;
            ctx.frame_width = mi_cols * 4 - (case % 4);
            ctx.frame_height = mi_rows * 4 - (case % 3);
            let dims: Vec<(u32, u32)> = (0..3)
                .map(|p| {
                    let (px, py) = if p == 0 { (0, 0) } else { (sx, sy) };
                    ((mi_rows * 4) >> py, (mi_cols * 4) >> px)
                })
                .collect();
            let max = (1i32 << bit_depth) - 1;
            let base: Vec<Vec<i32>> = dims
                .iter()
                .map(|&(r, c)| {
                    (0..r * c)
                        .map(|i| {
                            let smooth = ((i % c) * 3 + (i / c) * 2) as i32;
                            (smooth + (lcg(&mut st) % 9) as i32).min(max)
                        })
                        .collect()
                })
                .collect();
            let mut want = base.clone();
            {
                let mut planes: Vec<PlaneBuffer<'_>> = want
                    .iter_mut()
                    .zip(&dims)
                    .map(|(s, &(r, c))| PlaneBuffer {
                        rows: r,
                        cols: c,
                        samples: s,
                    })
                    .collect();
                loop_filter_frame(&ctx, &mut planes);
            }
            let table = LfEdgeTable::from_ctx(&ctx);
            let mut got = base.clone();
            for (plane, (s, &(r, c))) in got.iter_mut().zip(&dims).enumerate() {
                for pass in 0..2 {
                    let mut pb = PlaneBuffer {
                        rows: r,
                        cols: c,
                        samples: s,
                    };
                    loop_filter_rows_window_table(
                        &table,
                        plane as u8,
                        pass,
                        &mut pb,
                        0,
                        0,
                        mi_rows,
                    );
                }
            }
            assert_eq!(got, want, "case {case}");
            assert_ne!(want, base, "case {case} filtered nothing");
        }
    }

    /// The four-line edge kernels against §7.14.6.1 line by line
    /// ([`sample_filtering`]): every filter size on luma and chroma,
    /// both edge orientations, 8 / 10 / 12 bits on `u8` / `u16` /
    /// `i32` planes, over content from flat (the wide filters) through
    /// gentle texture and steps to noise (the narrow filter and the
    /// blocked edge), with a different line in every lane.
    #[cfg(feature = "decoder")]
    #[test]
    fn edge_kernels_match_sample_filtering_line_by_line() {
        fn run<S: Sample + PartialEq + std::fmt::Debug>(bit_depth: u8, state: &mut u64) -> usize {
            let (rows, cols) = (20u32, 20u32);
            let max = (1i32 << bit_depth) - 1;
            let scale = 1i32 << (bit_depth - 8);
            let mut filtered = 0usize;
            for trial in 0..600u32 {
                let amplitude = [0, 1, 2, 4, 12, 255][(trial % 6) as usize] * scale;
                let base = (lcg(state) as i32 % (max + 1)).clamp(0, max);
                let step = if trial % 5 == 0 {
                    (lcg(state) as i32 % 40) * scale
                } else {
                    0
                };
                let mut a: Vec<S> = (0..rows * cols)
                    .map(|k| {
                        let (y, x) = (k / cols, k % cols);
                        let noise = if amplitude == 0 {
                            0
                        } else {
                            lcg(state) as i32 % (2 * amplitude + 1) - amplitude
                        };
                        // A step across each orientation's edge at 10.
                        let side = i32::from(x >= 10) + i32::from(y >= 10);
                        S::narrow((base + noise + side * step).clamp(0, max))
                    })
                    .collect();
                let mut b = a.clone();
                let limit = 1 + (lcg(state) % 63) as u8;
                let blimit = 2 * (4 + (lcg(state) % 60) as u8) + limit;
                let thresh = (lcg(state) % 4) as u8;
                let (filter_size, plane) =
                    [(4u32, 0u8), (4, 1), (8, 0), (8, 1), (16, 0)][(trial % 5) as usize];
                let vertical_edge = (trial / 5) % 2 == 0;
                let (dx, dy) = if vertical_edge { (1, 0) } else { (0, 1) };
                // The edge at (10, 8 .. 12) or (8 .. 12, 10).
                let (along, across) = if vertical_edge {
                    (cols as usize, 1)
                } else {
                    (1, cols as usize)
                };
                let q0 = if vertical_edge {
                    8 * cols as usize + 10
                } else {
                    10 * cols as usize + 8
                };
                filter_edge4(
                    &mut a,
                    q0,
                    along,
                    across,
                    filter_size,
                    plane,
                    limit,
                    blimit,
                    thresh,
                    bit_depth,
                );
                let before = b.clone();
                let mut window = PlaneBuffer {
                    rows,
                    cols,
                    samples: &mut b,
                };
                for k in 0..4 {
                    let (x, y) = if vertical_edge {
                        (10, 8 + k)
                    } else {
                        (8 + k, 10)
                    };
                    sample_filtering(
                        &mut window,
                        x,
                        y,
                        plane,
                        limit,
                        blimit,
                        thresh,
                        dx,
                        dy,
                        filter_size,
                        bit_depth,
                    );
                }
                assert_eq!(
                    a, b,
                    "bd {bit_depth} trial {trial} size {filter_size} plane {plane} \
                     vertical {vertical_edge} limit {limit} blimit {blimit} thresh {thresh}"
                );
                filtered += usize::from(b != before);
            }
            filtered
        }
        let mut state = 0x5DEE_CE66_D1CE_F00Du64;
        // Most trials must actually filter (the comparison is not of
        // two untouched planes).
        assert!(run::<u8>(8, &mut state) > 300);
        for bit_depth in [8u8, 10, 12] {
            assert!(run::<u16>(bit_depth, &mut state) > 300);
            assert!(run::<i32>(bit_depth, &mut state) > 300);
        }
    }
}
