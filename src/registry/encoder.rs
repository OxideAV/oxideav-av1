//! The framework encoder: [`make_encoder`], its option schema
//! ([`Av1EncoderOptions`]) and the frame-to-packet wrapper (compiled
//! under the `encoder` feature).

use oxideav_core::{
    CodecId, CodecParameters, Encoder, Error as CoreError, ExecutionContext, Frame as CoreFrame,
    Packet, PixelFormat, Result as CoreResult, TimeBase, VideoFrame, VideoPlane,
};

use super::CODEC_ID_STR;

use crate::codec_config::Av1CodecConfig;
use crate::encoder::{
    ChromaFormat, DEFAULT_STILL_BASE_Q_IDX, GopEffort, GopOptions, StillOptions, StillSpeed,
    YuvFrame, encode_gop_yuv_with_options, encode_key_frame_yuv_with_options, encode_still_yuv,
    quality_to_base_q_idx,
};

/// The `CodecOptions` schema of the framework encoder (r460) — the
/// string-bag twin of [`StillOptions`].
///
/// | key              | kind                              | default                      |
/// |------------------|-----------------------------------|------------------------------|
/// | `still`          | `true` / `false`                  | `false`                      |
/// | `q`              | `base_q_idx` 0..=255 (0 lossless) | `DEFAULT_STILL_BASE_Q_IDX`   |
/// | `quality`        | 0..=100 (100 lossless); overrides `q` | —                        |
/// | `lossless`       | `true` forces `base_q_idx = 0`    | `false`                      |
/// | `speed`          | `fast` / `balanced` / `thorough`  | `fast` (r464 — the measured production point) |
/// | `tile_cols_log2` | §5.9.15 `TileColsLog2`            | `0`                          |
/// | `tile_rows_log2` | §5.9.15 `TileRowsLog2`            | `0`                          |
/// | `full_range`     | `true` / `false` (§5.5.2 `color_range`) | from the pixel format (`YuvJ*` full) |
/// | `color_primaries` / `transfer_characteristics` / `matrix_coefficients` | H.273 code points (§5.5.2 colour description; all three or none) | unspecified |
/// | `threads`        | tile-search threads (`auto` = the [`ExecutionContext`] budget); > 1 derives an automatic tile layout unless `tile_*_log2` are given | `auto` (r464; serial until the caller grants a budget through `set_execution_context`) |
/// | `gop`            | frames per group of pictures, `1..=64`: `1` = every frame a KEY frame; `N > 1` = one KEY frame followed by `N - 1` inter (P) frames | `1` |
/// | `effort`         | inter search effort when `gop > 1`: `fastest` / `fast` / `balanced` / `thorough` / `best` ([`GopEffort`]) | `balanced` |
///
/// `still = true` codes every frame as an independent still picture
/// (`still_picture = 1` + `reduced_still_picture_header = 1`, one
/// temporal unit per packet — the AVIF / HEIF `av01` item payload);
/// `still = false` codes every frame as a KEY frame under a full
/// sequence header repeated per temporal unit (an all-intra AV1
/// video every packet of which is a sync sample).
///
/// r489 — `gop = N > 1` (with `still = false`) codes inter frames: the
/// encoder collects `N` frames, codes them as one group — a KEY frame
/// (carrying the sequence header) and `N - 1` P frames predicted from
/// the frames before them — and emits one packet per frame, the first
/// flagged as the sync sample. Packets therefore arrive `N` frames at
/// a time (`receive_packet` reports `NeedMore` in between; `flush`
/// codes a shorter last group). Every group is an independent coded
/// video sequence, so any sync sample is a valid seek point. `speed`
/// plays no part in this mode (`effort` does).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Av1EncoderOptions {
    /// See the schema table.
    pub still: bool,
    /// The resolved `base_q_idx`.
    pub base_q_idx: u8,
    /// Search effort.
    pub speed: StillSpeed,
    /// §5.9.15 `TileColsLog2`.
    pub tile_cols_log2: u32,
    /// §5.9.15 `TileRowsLog2`.
    pub tile_rows_log2: u32,
    /// §5.5.2 `color_range`.
    pub full_range: bool,
    /// §5.5.2 colour description `(cp, tc, mc)` when all three keys
    /// are given.
    pub color_description: Option<(u8, u8, u8)>,
    /// Tile-search threads. `None` = `auto`: the
    /// [`ExecutionContext`] budget the caller grants (serial until
    /// then).
    pub threads: Option<usize>,
    /// Derive the tile layout from the thread count (set when no
    /// explicit `tile_*_log2` was given; only matters when more than
    /// one thread runs).
    pub auto_tiles: bool,
    /// Frames per group of pictures (`1` = all KEY frames).
    pub gop: usize,
    /// Inter search effort of the `gop > 1` mode.
    pub effort: GopEffort,
}

impl Av1EncoderOptions {
    /// Set `gop`.
    pub fn with_gop(mut self, gop: usize) -> Self {
        self.gop = gop;
        self
    }

    /// Set `effort`.
    pub fn with_effort(mut self, effort: GopEffort) -> Self {
        self.effort = effort;
        self
    }

    /// Set `still`.
    pub fn with_still(mut self, still: bool) -> Self {
        self.still = still;
        self
    }

    /// Set `base_q_idx`.
    pub fn with_base_q_idx(mut self, base_q_idx: u8) -> Self {
        self.base_q_idx = base_q_idx;
        self
    }

    /// Set `speed`.
    pub fn with_speed(mut self, speed: StillSpeed) -> Self {
        self.speed = speed;
        self
    }

    /// Set `tile_cols_log2`.
    pub fn with_tile_cols_log2(mut self, tile_cols_log2: u32) -> Self {
        self.tile_cols_log2 = tile_cols_log2;
        self
    }

    /// Set `tile_rows_log2`.
    pub fn with_tile_rows_log2(mut self, tile_rows_log2: u32) -> Self {
        self.tile_rows_log2 = tile_rows_log2;
        self
    }

    /// Set `full_range`.
    pub fn with_full_range(mut self, full_range: bool) -> Self {
        self.full_range = full_range;
        self
    }

    /// Set `color_description`.
    pub fn with_color_description(mut self, color_description: Option<(u8, u8, u8)>) -> Self {
        self.color_description = color_description;
        self
    }

    /// Set `threads`.
    pub fn with_threads(mut self, threads: Option<usize>) -> Self {
        self.threads = threads;
        self
    }

    /// Set `auto_tiles`.
    pub fn with_auto_tiles(mut self, auto_tiles: bool) -> Self {
        self.auto_tiles = auto_tiles;
        self
    }
}

impl Av1EncoderOptions {
    /// Parse the option bag (see the schema table). `full_range`
    /// defaults from `pixel_format` (`YuvJ*` = full range).
    ///
    /// ## Errors
    ///
    /// `Error::invalid` on an unparsable value or unknown key.
    pub fn from_params(params: &CodecParameters) -> CoreResult<Self> {
        let mut o = Self {
            still: false,
            base_q_idx: DEFAULT_STILL_BASE_Q_IDX,
            speed: StillSpeed::Fast,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            full_range: matches!(
                params.pixel_format,
                Some(PixelFormat::YuvJ420P | PixelFormat::YuvJ422P | PixelFormat::YuvJ444P)
            ),
            color_description: None,
            threads: None,
            auto_tiles: true,
            gop: 1,
            effort: GopEffort::default(),
        };
        let mut cicp: [Option<u8>; 3] = [None; 3];
        let mut explicit_tiles = false;
        let bad = |k: &str, v: &str| CoreError::invalid(format!("oxideav-av1: option {k}={v:?}"));
        let parse_bool = |k: &str, v: &str| -> CoreResult<bool> {
            match v {
                "true" | "1" | "yes" => Ok(true),
                "false" | "0" | "no" => Ok(false),
                _ => Err(bad(k, v)),
            }
        };
        let mut quality: Option<u8> = None;
        let mut lossless = false;
        for (k, v) in params.options.iter() {
            match k {
                "still" => o.still = parse_bool(k, v)?,
                "q" | "base_q_idx" => o.base_q_idx = v.parse().map_err(|_| bad(k, v))?,
                "quality" => {
                    let q: u8 = v.parse().map_err(|_| bad(k, v))?;
                    if q > 100 {
                        return Err(bad(k, v));
                    }
                    quality = Some(q);
                }
                "lossless" => lossless = parse_bool(k, v)?,
                "speed" => {
                    o.speed = match v {
                        "fast" => StillSpeed::Fast,
                        "balanced" => StillSpeed::Balanced,
                        "thorough" => StillSpeed::Thorough,
                        _ => return Err(bad(k, v)),
                    }
                }
                "tile_cols_log2" => {
                    o.tile_cols_log2 = v.parse().map_err(|_| bad(k, v))?;
                    explicit_tiles = true;
                }
                "tile_rows_log2" => {
                    o.tile_rows_log2 = v.parse().map_err(|_| bad(k, v))?;
                    explicit_tiles = true;
                }
                "threads" => {
                    o.threads = if v == "auto" {
                        None
                    } else {
                        Some(v.parse::<usize>().map_err(|_| bad(k, v))?.max(1))
                    }
                }
                "gop" => {
                    o.gop = v.parse().map_err(|_| bad(k, v))?;
                    if o.gop == 0 || o.gop > crate::encoder::inter_frame::GOP_MAX_FRAMES {
                        return Err(bad(k, v));
                    }
                }
                "effort" => {
                    o.effort = match v {
                        "fastest" => GopEffort::Fastest,
                        "fast" => GopEffort::Fast,
                        "balanced" => GopEffort::Balanced,
                        "thorough" => GopEffort::Thorough,
                        "best" => GopEffort::Best,
                        _ => return Err(bad(k, v)),
                    }
                }
                "full_range" => o.full_range = parse_bool(k, v)?,
                "color_primaries" => cicp[0] = Some(v.parse().map_err(|_| bad(k, v))?),
                "transfer_characteristics" => cicp[1] = Some(v.parse().map_err(|_| bad(k, v))?),
                "matrix_coefficients" => cicp[2] = Some(v.parse().map_err(|_| bad(k, v))?),
                _ => {
                    return Err(CoreError::invalid(format!(
                        "oxideav-av1: unknown option {k:?}"
                    )));
                }
            }
        }
        match cicp {
            [None, None, None] => {}
            [Some(cp), Some(tc), Some(mc)] => o.color_description = Some((cp, tc, mc)),
            _ => {
                return Err(CoreError::invalid(
                    "oxideav-av1: color_primaries / transfer_characteristics / \
                     matrix_coefficients must be given together",
                ));
            }
        }
        if let Some(q) = quality {
            o.base_q_idx = quality_to_base_q_idx(q);
        }
        if lossless {
            o.base_q_idx = 0;
        }
        o.auto_tiles = !explicit_tiles;
        if o.still && o.gop > 1 {
            return Err(CoreError::invalid(
                "oxideav-av1: still = true codes independent pictures; gop must be 1",
            ));
        }
        Ok(o)
    }

    /// The `gop > 1` mode's options at a resolved thread count (the
    /// tile layout follows the same rule as the intra modes: explicit
    /// `tile_*_log2`, else derived from the thread count above one
    /// thread).
    pub(super) fn gop_options(&self, budget: usize, width: u32, height: u32) -> GopOptions {
        let threads = self.threads.unwrap_or(budget).max(1);
        let (cols, rows) = if self.auto_tiles && threads > 1 {
            crate::encoder::still::auto_tile_layout(width, height, threads)
        } else {
            (self.tile_cols_log2, self.tile_rows_log2)
        };
        GopOptions::new(self.base_q_idx)
            .with_effort(self.effort)
            .with_threads(threads)
            .with_tiles_log2(cols, rows)
            .with_full_range(self.full_range)
            .with_color_description(self.color_description)
    }

    /// The encoder options at a resolved thread count (`budget` = the
    /// [`ExecutionContext`] budget, used when `threads` is `auto`).
    /// The automatic tile layout only engages above one thread, so a
    /// serial encode keeps the spec-minimum layout.
    pub(super) fn still_options(&self, budget: usize) -> StillOptions {
        let threads = self.threads.unwrap_or(budget).max(1);
        StillOptions {
            base_q_idx: self.base_q_idx,
            tile_cols_log2: self.tile_cols_log2,
            tile_rows_log2: self.tile_rows_log2,
            speed: self.speed,
            full_range: self.full_range,
            reduced_header: true,
            color_description: self.color_description,
            threads,
            auto_tiles: self.auto_tiles && threads > 1,
        }
    }
}

/// Map a framework pixel format onto the encoder's `(bit depth,
/// chroma format)` pairing.
pub(super) fn pixel_format_layout(pf: PixelFormat) -> Option<(u8, ChromaFormat)> {
    Some(match pf {
        PixelFormat::Yuv420P | PixelFormat::YuvJ420P => (8, ChromaFormat::Yuv420),
        PixelFormat::Yuv422P | PixelFormat::YuvJ422P => (8, ChromaFormat::Yuv422),
        PixelFormat::Yuv444P | PixelFormat::YuvJ444P => (8, ChromaFormat::Yuv444),
        PixelFormat::Gray8 => (8, ChromaFormat::Monochrome),
        PixelFormat::Yuv420P10Le => (10, ChromaFormat::Yuv420),
        PixelFormat::Yuv422P10Le => (10, ChromaFormat::Yuv422),
        PixelFormat::Yuv444P10Le => (10, ChromaFormat::Yuv444),
        PixelFormat::Gray10Le => (10, ChromaFormat::Monochrome),
        PixelFormat::Yuv420P12Le => (12, ChromaFormat::Yuv420),
        PixelFormat::Yuv422P12Le => (12, ChromaFormat::Yuv422),
        PixelFormat::Yuv444P12Le => (12, ChromaFormat::Yuv444),
        PixelFormat::Gray12Le => (12, ChromaFormat::Monochrome),
        _ => return None,
    })
}

/// Encoder factory — the [`CodecInfo::encoder`](oxideav_core::CodecInfo::encoder) callback (r460).
///
/// Needs `width`, `height` and a planar YUV / gray `pixel_format`
/// (8-bit 4:2:0 / 4:2:2 / 4:4:4 / gray, the `YuvJ*` full-range
/// variants, and the 10 / 12-bit little-endian siblings incl.
/// `Gray10Le` / `Gray12Le`). Options per [`Av1EncoderOptions`].
/// [`Encoder::output_params`] carries the `av1C` record bytes in
/// `extradata` (no `configOBUs` — av1-avif §2.2.1), so a container
/// writer fills its codec-configuration property directly.
///
/// ## Errors
///
/// `Error::invalid` on missing / unsupported geometry or format and on
/// bad options.
pub fn make_encoder(params: &CodecParameters) -> CoreResult<Box<dyn Encoder>> {
    let width = params
        .width
        .ok_or_else(|| CoreError::invalid("oxideav-av1: encoder needs width"))?;
    let height = params
        .height
        .ok_or_else(|| CoreError::invalid("oxideav-av1: encoder needs height"))?;
    // No declared layout: 8-bit 4:2:0, the Main profile's format and
    // the layout a pipeline converts to when the source has none.
    let pf = params.pixel_format.unwrap_or(PixelFormat::Yuv420P);
    let (bit_depth, format) = pixel_format_layout(pf).ok_or_else(|| {
        CoreError::invalid(format!("oxideav-av1: unsupported pixel format {pf:?}"))
    })?;
    let opts = Av1EncoderOptions::from_params(params)?;
    // Probe the geometry the same way the encoder will so a bad size
    // fails at construction, not at the first frame. r487 — both
    // arms of this encoder (the still and the all-intra KEY) code any
    // extent (the picture is padded to the §5.9.5 mi grid and the
    // true `frame_size` is coded), so the probe is the any-extent
    // one; it used to demand multiples of 8 the encode never needed.
    YuvFrame::filled(width, height, bit_depth, format, 0)
        .validate_any_extent()
        .map_err(|e| CoreError::invalid(format!("oxideav-av1: unsupported geometry: {e}")))?;
    // The av1C fields follow from the pairing + size alone (the tool
    // gates the encoder opens do not appear in the record).
    let mut seq = crate::encoder::build_intra_only_seq_yuv(width, height, bit_depth, format)
        .map_err(|e| CoreError::invalid(format!("oxideav-av1: {e}")))?;
    if opts.still {
        crate::encoder::still::apply_still_picture_shape(&mut seq);
    }
    seq.color_config.color_range = opts.full_range;
    if let Some((cp, tc, mc)) = opts.color_description {
        seq.color_config.color_description_present_flag = true;
        seq.color_config.color_primaries = cp;
        seq.color_config.transfer_characteristics = tc;
        seq.color_config.matrix_coefficients = mc;
    }
    let mut out = params.clone();
    out.codec_id = CodecId::new(CODEC_ID_STR);
    out.pixel_format = Some(pf);
    out.extradata = Av1CodecConfig::from_sequence_header(&seq).to_bytes();
    let time_base = match params.frame_rate {
        Some(r) if r.num > 0 && r.den > 0 => TimeBase::new(r.den, r.num),
        _ => TimeBase::new(1, 25),
    };
    Ok(Box::new(Av1Encoder {
        codec_id: CodecId::new(CODEC_ID_STR),
        params: out,
        opts,
        width,
        height,
        bit_depth,
        format,
        time_base,
        next_pts: 0,
        queue: std::collections::VecDeque::new(),
        eof: false,
        thread_budget: 1,
        pending: Vec::new(),
    }))
}

/// Frame-to-packet wrapper around [`encode_still_yuv`] /
/// [`encode_key_frame_yuv_with_options`] and, in the `gop > 1` mode,
/// [`encode_gop_yuv_with_options`].
struct Av1Encoder {
    codec_id: CodecId,
    params: CodecParameters,
    opts: Av1EncoderOptions,
    width: u32,
    height: u32,
    bit_depth: u8,
    format: ChromaFormat,
    time_base: TimeBase,
    next_pts: i64,
    queue: std::collections::VecDeque<Packet>,
    eof: bool,
    /// r464 — the [`ExecutionContext`] thread budget (serial until
    /// the caller grants one).
    thread_budget: usize,
    /// r489 — the frames of the group being collected (`gop > 1`),
    /// with their presentation times.
    pending: Vec<(YuvFrame, i64)>,
}

impl std::fmt::Debug for Av1Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Av1Encoder")
            .field("opts", &self.opts)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("bit_depth", &self.bit_depth)
            .field("format", &self.format)
            .field("queued", &self.queue.len())
            .finish()
    }
}

impl Av1Encoder {
    /// r489 — code the collected frames as one group (KEY + P frames)
    /// and queue one packet per frame.
    fn encode_pending(&mut self) -> CoreResult<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let (frames, pts): (Vec<YuvFrame>, Vec<i64>) = self.pending.drain(..).unzip();
        let opts = self
            .opts
            .gop_options(self.thread_budget, self.width, self.height);
        let gop = encode_gop_yuv_with_options(&frames, &opts)
            .map_err(|e| CoreError::invalid(format!("oxideav-av1: {e}")))?;
        for (i, (tu, pts)) in gop.temporal_units.into_iter().zip(pts).enumerate() {
            self.queue.push_back(
                Packet::new(0, self.time_base, tu)
                    .with_pts(pts)
                    .with_dts(pts)
                    .with_duration(1)
                    .with_keyframe(i == 0),
            );
        }
        Ok(())
    }

    /// Lift a framework frame's planes into the encoder's `u16`
    /// representation (little-endian pairs at 10 / 12 bit).
    fn to_yuv(&self, frame: &VideoFrame) -> CoreResult<YuvFrame> {
        let planes = frame.image_planes();
        let need = usize::from(self.format.num_planes());
        if planes.len() < need {
            return Err(CoreError::invalid(format!(
                "oxideav-av1: frame carries {} planes, format needs {need}",
                planes.len()
            )));
        }
        let bps: usize = if self.bit_depth > 8 { 2 } else { 1 };
        let lift = |p: &VideoPlane, w: usize, h: usize| -> CoreResult<Vec<u16>> {
            let row_bytes = w * bps;
            if p.stride < row_bytes || p.data.len() < p.stride * (h - 1) + row_bytes {
                return Err(CoreError::invalid(
                    "oxideav-av1: frame plane shorter than the declared geometry",
                ));
            }
            let mut out = Vec::with_capacity(w * h);
            for y in 0..h {
                let row = &p.data[y * p.stride..y * p.stride + row_bytes];
                if bps == 1 {
                    out.extend(row.iter().map(|&b| u16::from(b)));
                } else {
                    out.extend(
                        row.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| u16::from_le_bytes([c[0], c[1]])),
                    );
                }
            }
            Ok(out)
        };
        let (w, h) = (self.width as usize, self.height as usize);
        let probe = YuvFrame::filled(self.width, self.height, self.bit_depth, self.format, 0);
        let (cw, ch) = (
            probe.chroma_width() as usize,
            probe.chroma_height() as usize,
        );
        let y = lift(&planes[0], w, h)?;
        let (u, v) = if need > 1 {
            (lift(&planes[1], cw, ch)?, lift(&planes[2], cw, ch)?)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(YuvFrame {
            width: self.width,
            height: self.height,
            bit_depth: self.bit_depth,
            format: self.format,
            y,
            u,
            v,
        })
    }
}

impl Encoder for Av1Encoder {
    fn codec_id(&self) -> &CodecId {
        &self.codec_id
    }

    fn output_params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &CoreFrame) -> CoreResult<()> {
        let vf = match frame {
            CoreFrame::Video(vf) => vf,
            // The coded size, layout and sequence header are fixed at
            // construction (`output_params` / the `av1C` extradata
            // already describe them), so a mid-stream input-shape
            // change is not re-configured.
            CoreFrame::StreamParams(_) => {
                return Err(CoreError::unsupported(
                    "oxideav-av1: encoder cannot re-configure for a mid-stream input-shape change",
                ));
            }
            _ => {
                return Err(CoreError::invalid(
                    "oxideav-av1: encoder takes video frames",
                ));
            }
        };
        let input = self.to_yuv(vf)?;
        if self.opts.gop > 1 {
            // r489 — inter mode: collect the group, code it when full.
            let pts = vf.pts.unwrap_or(self.next_pts);
            self.next_pts = pts + 1;
            self.pending.push((input, pts));
            if self.pending.len() >= self.opts.gop {
                self.encode_pending()?;
            }
            return Ok(());
        }
        let opts = self.opts.still_options(self.thread_budget);
        let tu = if self.opts.still {
            encode_still_yuv(&input, &opts)
                .map_err(|e| CoreError::invalid(format!("oxideav-av1: {e}")))?
                .temporal_unit_bytes
        } else {
            // r464 — the all-intra arm rides the same quality / speed /
            // tile / thread controls under a full, non-still sequence
            // header.
            encode_key_frame_yuv_with_options(&input, &opts)
                .map_err(|e| CoreError::invalid(format!("oxideav-av1: {e}")))?
                .temporal_unit_bytes
        };
        let pts = vf.pts.unwrap_or(self.next_pts);
        self.next_pts = pts + 1;
        self.queue.push_back(
            Packet::new(0, self.time_base, tu)
                .with_pts(pts)
                .with_dts(pts)
                .with_duration(1)
                .with_keyframe(true),
        );
        Ok(())
    }

    fn receive_packet(&mut self) -> CoreResult<Packet> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.eof => Err(CoreError::Eof),
            None => Err(CoreError::NeedMore),
        }
    }

    fn flush(&mut self) -> CoreResult<()> {
        // r489 — a shorter last group.
        self.encode_pending()?;
        self.eof = true;
        Ok(())
    }

    fn set_execution_context(&mut self, ctx: &ExecutionContext) {
        self.thread_budget = ctx.threads.max(1);
    }
}
