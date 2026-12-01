//! Progressive §7.20 reference planes (r481).
//!
//! Under a worker budget a frame's samples become final band by band
//! while its walk and in-loop filters are still running, and a later
//! frame's motion compensation only reads the rows its blocks' motion
//! vectors (plus the §7.11.3.4 filter taps) reach. [`RefPlanes`] holds
//! the stored planes of one frame with a published row count: rows
//! below it are final and readable by any thread, rows at or above it
//! belong to the single [`RefPlanesWriter`] of the decoding frame.
//!
//! Soundness: a reader only ever forms a slice over the published
//! prefix (loaded with `Acquire` after the writer's `Release` store),
//! the writer only ever forms a slice over unpublished rows (checked
//! against its own published count, which only it advances), and a
//! published row is never written again — so no sample is written
//! while a shared slice covers it.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::Error;
use crate::inter_pred::RefSamples;

#[cfg(feature = "decoder")]
/// `published` once every row of every plane is final.
const COMPLETE: u32 = u32::MAX;
#[cfg(feature = "decoder")]
/// `published` once the writer was dropped before completing (the
/// frame's decode failed): readers error instead of waiting forever.
const FAILED: u32 = u32::MAX - 1;

/// The stored planes of one frame, readable by published prefix.
pub(crate) struct RefPlanes {
    bufs: Vec<PlaneCells>,
    /// `(width, height)` per plane; the width is the row stride.
    dims: Vec<(u32, u32)>,
    /// Chroma vertical subsampling (`subsampling_y`).
    sub_y: u32,
    /// Luma rows published (rows of plane `p` published:
    /// `published >> subY(p)`), or [`COMPLETE`] / [`FAILED`].
    published: AtomicU32,
    lock: Mutex<()>,
    cond: Condvar,
}

// SAFETY: the `UnsafeCell` samples are shared under the published-prefix
// protocol stated in the module docs — shared slices cover only
// published rows, the unique writer's mutable slices only unpublished
// ones, and the hand-over is an `Acquire` / `Release` pair on
// `published`.
unsafe impl Sync for RefPlanes {}

impl std::fmt::Debug for RefPlanes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RefPlanes")
            .field("dims", &self.dims)
            .field("published", &self.published.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// One plane's samples: a byte each for an 8-bit picture, 16 bits
/// otherwise.
enum PlaneCells {
    U8(Box<[UnsafeCell<u8>]>),
    U16(Box<[UnsafeCell<u16>]>),
}

impl PlaneCells {
    fn zeroed(len: usize, eight_bit: bool) -> Self {
        if eight_bit {
            Self::U8((0..len).map(|_| UnsafeCell::new(0)).collect())
        } else {
            Self::U16((0..len).map(|_| UnsafeCell::new(0)).collect())
        }
    }

    /// The store copy of a final plane (`eight_bit`: every sample is
    /// below 256 and is kept in a byte).
    fn from_samples(samples: &[u16], eight_bit: bool) -> Self {
        if eight_bit {
            Self::U8(samples.iter().map(|&v| UnsafeCell::new(v as u8)).collect())
        } else {
            Self::U16(samples.iter().map(|&v| UnsafeCell::new(v)).collect())
        }
    }
}

/// Already-final planes handed over one at a time (the serial
/// decode's store): each is copied once, straight into its stored
/// width.
pub(crate) struct RefPlanesBuilder {
    bufs: Vec<PlaneCells>,
    eight_bit: bool,
}

impl RefPlanesBuilder {
    /// `eight_bit`: a byte per sample (see [`RefPlanes::complete`]).
    pub(crate) fn new(eight_bit: bool) -> Self {
        Self {
            bufs: Vec::new(),
            eight_bit,
        }
    }

    /// The next plane.
    pub(crate) fn push(&mut self, samples: &[u16]) {
        self.bufs
            .push(PlaneCells::from_samples(samples, self.eight_bit));
    }

    /// The complete planes (`dims[ p ]` the extents of the `p`-th
    /// pushed plane).
    pub(crate) fn finish(self, dims: Vec<(u32, u32)>, sub_y: u32) -> Arc<RefPlanes> {
        Arc::new(RefPlanes {
            bufs: self.bufs,
            dims,
            sub_y,
            published: AtomicU32::new(COMPLETE),
            lock: Mutex::new(()),
            cond: Condvar::new(),
        })
    }
}

impl RefPlanes {
    #[cfg(feature = "decoder")]
    /// Already-final planes (the serial decode's store).
    ///
    /// `eight_bit` stores a byte per sample (the picture's `BitDepth`
    /// is 8, so every sample fits).
    pub(crate) fn complete(
        planes: &[&[u16]],
        dims: Vec<(u32, u32)>,
        sub_y: u32,
        eight_bit: bool,
    ) -> Arc<Self> {
        let mut builder = RefPlanesBuilder::new(eight_bit);
        for plane in planes {
            builder.push(plane);
        }
        builder.finish(dims, sub_y)
    }

    #[cfg(feature = "decoder")]
    /// Empty planes of `dims` and their unique writer.
    /// (`eight_bit`: a byte per sample, see [`Self::complete`]).
    pub(crate) fn with_writer(
        dims: Vec<(u32, u32)>,
        sub_y: u32,
        eight_bit: bool,
    ) -> (Arc<Self>, RefPlanesWriter) {
        let bufs = dims
            .iter()
            .map(|&(w, h)| PlaneCells::zeroed((w as usize) * (h as usize), eight_bit))
            .collect();
        let planes = Arc::new(Self {
            bufs,
            dims,
            sub_y,
            published: AtomicU32::new(0),
            lock: Mutex::new(()),
            cond: Condvar::new(),
        });
        let writer = RefPlanesWriter {
            planes: Arc::clone(&planes),
            published: 0,
        };
        (planes, writer)
    }

    #[cfg(feature = "decoder")]
    /// `(width, height)` per plane.
    pub(crate) fn dims(&self) -> &[(u32, u32)] {
        &self.dims
    }

    #[cfg(feature = "decoder")]
    /// Luma height (rows of plane 0).
    pub(crate) fn luma_height(&self) -> u32 {
        self.dims.first().map_or(0, |d| d.1)
    }

    #[cfg(feature = "decoder")]
    fn plane_rows(&self, plane: usize, published: u32) -> usize {
        let h = self.dims[plane].1 as usize;
        match published {
            COMPLETE => h,
            FAILED => 0,
            p => {
                let sy = if plane == 0 { 0 } else { self.sub_y };
                ((p >> sy) as usize).min(h)
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// `true` once every row is final.
    pub(crate) fn is_complete(&self) -> bool {
        self.published.load(Ordering::Acquire) == COMPLETE
    }

    #[cfg(feature = "decoder")]
    /// `true` once every row is final or the producing decode failed.
    pub(crate) fn is_settled(&self) -> bool {
        matches!(self.published.load(Ordering::Acquire), COMPLETE | FAILED)
    }

    #[cfg(feature = "decoder")]
    /// The readable prefix of `plane` (the rows published so far).
    pub(crate) fn readable(&self, plane: usize) -> RefSamples<'_> {
        let p = self.published.load(Ordering::Acquire);
        let len = self.plane_rows(plane, p) * self.dims[plane].0 as usize;
        // SAFETY: the first `len` samples are published rows, which the
        // writer never touches again (module docs); `UnsafeCell<T>`
        // has the layout of `T`.
        match &self.bufs[plane] {
            PlaneCells::U8(buf) => RefSamples::U8(unsafe {
                std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), len)
            }),
            PlaneCells::U16(buf) => RefSamples::U16(unsafe {
                std::slice::from_raw_parts(buf.as_ptr().cast::<u16>(), len)
            }),
        }
    }

    #[cfg(feature = "decoder")]
    /// The whole of `plane` once complete.
    pub(crate) fn full(&self, plane: usize) -> Option<RefSamples<'_>> {
        self.is_complete().then(|| self.readable(plane))
    }

    #[cfg(feature = "decoder")]
    /// Block until at least `luma_rows` luma rows (and the matching
    /// chroma rows) are published, or every row when `luma_rows`
    /// reaches the frame height.
    ///
    /// ## Errors
    ///
    /// The producing frame's decode failed.
    pub(crate) fn wait_rows(&self, luma_rows: u32) -> Result<(), Error> {
        let need = if luma_rows >= self.luma_height() {
            COMPLETE
        } else {
            luma_rows
        };
        let ready = |p: u32| p == COMPLETE || (p != FAILED && need != COMPLETE && p >= need);
        let p = self.published.load(Ordering::Acquire);
        if ready(p) {
            return Ok(());
        }
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let p = self.published.load(Ordering::Acquire);
            if ready(p) {
                return Ok(());
            }
            if p == FAILED {
                return Err(Error::PartitionWalkOutOfRange);
            }
            g = self.cond.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(feature = "decoder")]
    /// Block until every row is final.
    ///
    /// ## Errors
    ///
    /// The producing frame's decode failed.
    pub(crate) fn wait_complete(&self) -> Result<(), Error> {
        self.wait_rows(u32::MAX)
    }

    #[cfg(feature = "decoder")]
    fn set_published(&self, p: u32) {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.published.store(p, Ordering::Release);
        self.cond.notify_all();
    }
}

#[cfg(feature = "decoder")]
/// The unique writer of a [`RefPlanes`]: writes unpublished rows and
/// publishes them top-down. Dropping it before [`Self::finish`] marks
/// the planes failed.
pub(crate) struct RefPlanesWriter {
    planes: Arc<RefPlanes>,
    /// Luma rows published by this writer (mirrors `planes.published`).
    published: u32,
}

impl std::fmt::Debug for RefPlanesWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RefPlanesWriter")
            .field("published", &self.published)
            .finish_non_exhaustive()
    }
}

impl RefPlanesWriter {
    #[cfg(feature = "decoder")]
    /// The planes this writer fills.
    pub(crate) fn planes(&self) -> &Arc<RefPlanes> {
        &self.planes
    }

    #[cfg(feature = "decoder")]
    /// Write plane rows `[ y0, y1 )` of `plane` from `src`, whose row
    /// `y0` starts at `src[ 0 ]` with `src_stride` samples per row (at
    /// least the plane width). The rows must lie at or below the
    /// published prefix (panics otherwise — a published row is never
    /// written again). A byte-per-sample store keeps the low byte (its
    /// pictures are 8-bit).
    pub(crate) fn write_rows(
        &mut self,
        plane: usize,
        y0: usize,
        y1: usize,
        src: &[u16],
        src_stride: usize,
    ) {
        let first_unpublished = self.planes.plane_rows(plane, self.published);
        let (w, h) = self.planes.dims[plane];
        assert!(
            y0 >= first_unpublished && y0 <= y1 && y1 <= h as usize,
            "reference rows {y0}..{y1} of plane {plane} are published or out of range"
        );
        let w = w as usize;
        if w == 0 || y0 == y1 {
            return;
        }
        assert!(src_stride >= w, "source rows narrower than the plane");
        let len = (y1 - y0) * w;
        // SAFETY: rows `y0..y1` are unpublished, so no reader slice
        // covers them, and `&mut self` keeps each slice below the only
        // live mutable slice of the planes.
        match &self.planes.bufs[plane] {
            PlaneCells::U8(buf) => {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        UnsafeCell::raw_get(buf.as_ptr().add(y0 * w)),
                        len,
                    )
                };
                for (d, s) in dst.chunks_exact_mut(w).zip(src.chunks(src_stride)) {
                    for (d, &s) in d.iter_mut().zip(&s[..w]) {
                        *d = s as u8;
                    }
                }
            }
            PlaneCells::U16(buf) => {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        UnsafeCell::raw_get(buf.as_ptr().add(y0 * w)),
                        len,
                    )
                };
                for (d, s) in dst.chunks_exact_mut(w).zip(src.chunks(src_stride)) {
                    d.copy_from_slice(&s[..w]);
                }
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// Publish the first `luma_rows` luma rows (and the matching chroma
    /// rows); `luma_rows >=` the frame height publishes everything.
    pub(crate) fn publish(&mut self, luma_rows: u32) {
        if luma_rows >= self.planes.luma_height() {
            self.published = COMPLETE;
            self.planes.set_published(COMPLETE);
        } else if luma_rows > self.published {
            self.published = luma_rows;
            self.planes.set_published(luma_rows);
        }
    }

    #[cfg(feature = "decoder")]
    /// Publish every row.
    pub(crate) fn finish(mut self) {
        self.publish(u32::MAX);
    }
}

impl Drop for RefPlanesWriter {
    fn drop(&mut self) {
        if self.published != COMPLETE {
            self.planes.set_published(FAILED);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The readable prefix as widened samples.
    fn wide(samples: RefSamples<'_>) -> Vec<u16> {
        (0..samples.len()).filter_map(|i| samples.get(i)).collect()
    }

    #[test]
    fn readers_see_published_prefix_only() {
        for eight_bit in [false, true] {
            let (planes, mut w) =
                RefPlanes::with_writer(vec![(4, 8), (2, 4), (2, 4)], 1, eight_bit);
            assert_eq!(planes.readable(0).len(), 0);
            w.write_rows(0, 0, 4, &[7u16; 16], 4);
            // A wider source: only the plane's columns are taken.
            w.write_rows(1, 0, 2, &[9, 9, 5, 9, 9, 5], 3);
            w.publish(4);
            assert_eq!(wide(planes.readable(0)), [7u16; 16]);
            assert_eq!(wide(planes.readable(1)), [9u16; 4]);
            assert!(planes.full(0).is_none());
            w.write_rows(0, 4, 8, &[1u16; 16], 4);
            w.finish();
            assert_eq!(planes.full(0).map(|s| s.len()), Some(32));
            assert_eq!(planes.readable(2).len(), 8);
            assert_eq!(
                matches!(planes.readable(0), RefSamples::U8(_)),
                eight_bit,
                "a byte per sample exactly for an 8-bit store"
            );
        }
    }

    #[test]
    fn complete_planes_keep_their_samples_at_either_width() {
        let luma: Vec<u16> = (0..32).map(|v| v * 8 % 256).collect();
        let chroma: Vec<u16> = (0..8).map(|v| 255 - v).collect();
        for eight_bit in [false, true] {
            let planes = RefPlanes::complete(
                &[&luma, &chroma, &chroma],
                vec![(4, 8), (2, 4), (2, 4)],
                1,
                eight_bit,
            );
            assert!(planes.is_complete());
            assert_eq!(wide(planes.full(0).unwrap()), luma);
            assert_eq!(wide(planes.full(2).unwrap()), chroma);
        }
        // 10-bit samples keep every bit in the 16-bit store.
        let deep: Vec<u16> = (0..32).map(|v| 1023 - v * 3).collect();
        let planes = RefPlanes::complete(&[&deep], vec![(4, 8)], 0, false);
        assert_eq!(wide(planes.full(0).unwrap()), deep);
    }

    #[test]
    #[should_panic(expected = "published or out of range")]
    fn published_rows_are_never_rewritten() {
        let (_planes, mut w) = RefPlanes::with_writer(vec![(4, 8)], 0, false);
        w.publish(4);
        w.write_rows(0, 2, 6, &[0u16; 16], 4);
    }

    #[test]
    fn dropped_writer_fails_waiters() {
        let (planes, w) = RefPlanes::with_writer(vec![(4, 8)], 0, true);
        let reader = {
            let planes = Arc::clone(&planes);
            std::thread::spawn(move || planes.wait_rows(6))
        };
        drop(w);
        assert!(reader.join().unwrap().is_err());
        assert!(planes.wait_complete().is_err());
    }

    #[test]
    fn threaded_rows_arrive_in_order() {
        for eight_bit in [false, true] {
            let (planes, mut w) =
                RefPlanes::with_writer(vec![(8, 64), (4, 32), (4, 32)], 1, eight_bit);
            let readers: Vec<_> = (0..3)
                .map(|k| {
                    let planes = Arc::clone(&planes);
                    std::thread::spawn(move || {
                        for need in (8..=64).step_by(8) {
                            planes.wait_rows(need).unwrap();
                            let rows = wide(planes.readable(0));
                            assert!(rows.len() >= (need as usize).min(64) * 8, "reader {k}");
                            for (i, &v) in rows.iter().enumerate() {
                                assert_eq!(v, (i / 8) as u16);
                            }
                            let c = planes.readable(1);
                            assert!(c.len() >= (need as usize / 2) * 4);
                        }
                    })
                })
                .collect();
            for band in 0..8usize {
                let rows: Vec<u16> = (0..64).map(|i| (band * 8 + i / 8) as u16).collect();
                w.write_rows(0, band * 8, band * 8 + 8, &rows, 8);
                w.write_rows(1, band * 4, band * 4 + 4, &[band as u16; 16], 4);
                w.write_rows(2, band * 4, band * 4 + 4, &[band as u16; 16], 4);
                w.publish(((band + 1) * 8) as u32);
            }
            w.finish();
            for r in readers {
                r.join().unwrap();
            }
        }
    }
}
