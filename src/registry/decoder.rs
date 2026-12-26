//! The framework decoder: [`make_decoder`] and the packet-to-frame
//! wrapper around [`SpecDecodeSession`] (compiled under the `decoder`
//! feature).

use oxideav_core::{
    CodecId, CodecParameters, ColorSignal, Decoder, Error as CoreError, ExecutionContext,
    Frame as CoreFrame, Packet, PixelFormat, Rational, Result as CoreResult, VideoFrame,
    VideoPlane,
};

use crate::codec_config::Av1CodecConfig;
use crate::decoder::{PendingSpecFrame, SpecDecodeSession, SpecFrame};
use crate::sequence_header::SequenceHeader;

/// Decoder factory — the [`CodecInfo::decoder`](oxideav_core::CodecInfo::decoder) callback.
///
/// The AV1 elementary-stream framing is self-describing (the sequence
/// header OBU normally arrives in-band), so a stream needs no setup
/// from [`CodecParameters`]. r460 — when `params.extradata` carries
/// the container's codec configuration it is honoured too: either an
/// `av1C` record ([`crate::codec_config::Av1CodecConfig`] — the AVIF /
/// HEIF `av01` item property or the ISOBMFF `av01` sample-entry box
/// payload, whose `configOBUs` tail may hold a Sequence Header OBU) or
/// a bare OBU sequence (a Sequence Header OBU, optionally preceded by
/// a temporal delimiter). Those OBUs are fed to the session before the
/// first packet, so an item / sample whose payload omits the sequence
/// header still decodes; a payload that repeats it (the av1-avif §2.1
/// "exactly one Sequence Header OBU" shape) simply re-caches it.
/// `params.codec_id` is threaded through so [`Decoder::codec_id`]
/// reports the resolved id.
///
/// ## Options
///
/// | key | values | default |
/// |---|---|---|
/// | `film_grain` | `true` / `false` — synthesise §7.18.3 film grain on the output frames; `false` outputs the pre-grain reconstruction and skips the synthesis | `true` (the conformant output) |
/// | `inter_tile_parallel` | `true` / `false` — reconstruct the tiles of an inter frame on workers under the thread budget; `false` walks them one after the other (same samples) | `true` |
///
/// ## Errors
///
/// Construction fails when the extradata's configuration OBUs are
/// malformed or one of the options carries an unknown value
/// (`Error::invalid`); an empty / unconfigured stream is represented by
/// an idle decoder that returns `NeedMore` until fed.
pub fn make_decoder(params: &CodecParameters) -> CoreResult<Box<dyn Decoder>> {
    let mut session = SpecDecodeSession::new();
    // r489 — the decoder options: `film_grain` (`true` — the default,
    // conformant output — or `false`: frames are output without
    // §7.18.3 grain synthesis) and `inter_tile_parallel` (`true` — the
    // default — or `false`: the serial tile walk of inter frames). See [`SpecDecodeSession::set_film_grain`] /
    // [`SpecDecodeSession::set_inter_tile_parallel`].
    for (k, v) in params.options.iter() {
        if k != "film_grain" && k != "inter_tile_parallel" {
            continue;
        }
        let on = match v {
            "true" | "1" | "on" => true,
            "false" | "0" | "off" => false,
            _ => {
                return Err(CoreError::invalid(format!("oxideav-av1: option {k}={v:?}")));
            }
        };
        if k == "film_grain" {
            session.set_film_grain(on);
        } else {
            session.set_inter_tile_parallel(on);
        }
    }
    let config_obus = codec_config_obus(&params.extradata);
    if !config_obus.is_empty() {
        session
            .decode_temporal_unit(config_obus)
            .map_err(|e| CoreError::invalid(format!("oxideav-av1: extradata: {e}")))?;
    }
    Ok(Box::new(Av1Decoder {
        codec_id: params.codec_id.clone(),
        session,
        queue: std::collections::VecDeque::new(),
        eof: false,
        shown: None,
        generation: 0,
        held: None,
        config_pixel_format: Av1CodecConfig::parse(&params.extradata)
            .as_ref()
            .and_then(config_record_pixel_format),
    }))
}

/// The configuration OBUs an extradata blob carries: the `configOBUs`
/// tail of an `av1C` record, or the blob itself when it is a bare OBU
/// sequence starting with a Sequence Header / temporal delimiter OBU
/// (§5.3.1: forbidden bit clear, `obu_type` 1 or 2). Anything else
/// yields an empty slice (ignored).
fn codec_config_obus(extradata: &[u8]) -> &[u8] {
    if let Some(cfg) = crate::codec_config::Av1CodecConfig::parse(extradata) {
        let n = cfg.config_obus.len();
        return &extradata[extradata.len() - n..];
    }
    match extradata.first() {
        Some(&b) if b & 0x80 == 0 && matches!((b >> 3) & 0xF, 1 | 2) => extradata,
        _ => &[],
    }
}

/// Packet-to-frame wrapper driving [`SpecDecodeSession`].
struct Av1Decoder {
    codec_id: CodecId,
    /// The cross-packet §7.20 session-state stack.
    session: SpecDecodeSession,
    /// Frames recovered from already-sent packets, awaiting drain by
    /// `receive_frame`, in output order with their packet's pts. Under
    /// a worker budget a non-reference frame may still be decoding.
    queue: std::collections::VecDeque<(PendingSpecFrame, Option<i64>, SeqShape)>,
    eof: bool,
    /// The output description of the frame `receive_frame` returned
    /// last (`None` before the first one).
    shown: Option<OutputShape>,
    /// `Decoder::output_params_generation` — bumped (wrapping) when a
    /// returned frame's shape differs from the previous one's, as the
    /// `Frame::StreamParams` event announcing it is returned.
    generation: u64,
    /// The first frame of a new shape, held back for one call while
    /// the `Frame::StreamParams` event announcing it is returned
    /// (`shown` already describes it).
    held: Option<VideoFrame>,
    /// The layout an `av1C` extradata record states — the answer
    /// before any sequence header was seen (a record without
    /// `configOBUs` carries no size).
    config_pixel_format: Option<PixelFormat>,
}

/// The stream-level part of the output description a §5.5 sequence
/// header fixes: the §5.5.2 colour configuration (pixel layout and
/// colour signal) and the §5.5.3 timing info. Captured per temporal
/// unit, so a queued frame keeps the header it was decoded under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SeqShape {
    /// The emitted planes' layout: §5.5.2 `BitDepth` × `mono_chrome` ×
    /// `subsampling_x` / `subsampling_y`.
    pixel_format: Option<PixelFormat>,
    /// §5.5.2 `color_range` + the colour description code points
    /// (`CP_UNSPECIFIED` / `TC_UNSPECIFIED` / `MC_UNSPECIFIED` when the
    /// description is absent).
    color: ColorSignal,
    /// §5.5.3 `time_scale / (num_units_in_display_tick ×
    /// (num_ticks_per_picture_minus_1 + 1))`, only when
    /// `equal_picture_interval` makes it a picture rate.
    pub(super) frame_rate: Option<Rational>,
    /// §5.5.1 `max_frame_width_minus_1 + 1` × `max_frame_height_minus_1
    /// + 1` — the size the stream announces before any frame header.
    max_size: (u32, u32),
}

impl SeqShape {
    pub(super) fn of(seq: &SequenceHeader) -> Self {
        let cc = &seq.color_config;
        let pixel_format = emitted_pixel_format(
            cc.bit_depth,
            cc.mono_chrome,
            cc.subsampling_x,
            cc.subsampling_y,
        );
        let color = ColorSignal::from_code_points(
            cc.color_primaries,
            cc.transfer_characteristics,
            cc.matrix_coefficients,
            cc.color_range,
        );
        let frame_rate = seq.timing_info.as_ref().and_then(|t| {
            if !t.equal_picture_interval || t.num_units_in_display_tick == 0 || t.time_scale == 0 {
                return None;
            }
            let ticks = u64::from(t.num_ticks_per_picture_minus_1.unwrap_or(0)) + 1;
            let den = u64::from(t.num_units_in_display_tick) * ticks;
            Some(Rational::new(i64::from(t.time_scale), den as i64).reduced())
        });
        Self {
            pixel_format,
            color,
            frame_rate,
            max_size: (
                seq.max_frame_width_minus_1.saturating_add(1),
                seq.max_frame_height_minus_1.saturating_add(1),
            ),
        }
    }
}

/// The [`PixelFormat`] of the planes [`spec_frame_to_video_frame`]
/// emits for a §5.5.2 colour configuration: `[Y]` alone for
/// `mono_chrome`, else `[Y, U, V]` subsampled per `subsampling_x` /
/// `subsampling_y`; one byte per sample at 8-bit, little-endian `u16`
/// at 10 / 12-bit. `None` for a pairing AV1 does not define.
fn emitted_pixel_format(bit_depth: u8, mono: bool, ss_x: bool, ss_y: bool) -> Option<PixelFormat> {
    Some(match (bit_depth, mono, ss_x, ss_y) {
        (8, true, ..) => PixelFormat::Gray8,
        (10, true, ..) => PixelFormat::Gray10Le,
        (12, true, ..) => PixelFormat::Gray12Le,
        (8, false, true, true) => PixelFormat::Yuv420P,
        (8, false, true, false) => PixelFormat::Yuv422P,
        (8, false, false, false) => PixelFormat::Yuv444P,
        (10, false, true, true) => PixelFormat::Yuv420P10Le,
        (10, false, true, false) => PixelFormat::Yuv422P10Le,
        (10, false, false, false) => PixelFormat::Yuv444P10Le,
        (12, false, true, true) => PixelFormat::Yuv420P12Le,
        (12, false, true, false) => PixelFormat::Yuv422P12Le,
        (12, false, false, false) => PixelFormat::Yuv444P12Le,
        _ => return None,
    })
}

/// The [`PixelFormat`] of the planes `frame` really holds: `stated` (its
/// temporal unit's sequence header) when that describes them, else the
/// format of the same bit depth that does.
///
/// They differ when a damaged stream shows, after a new sequence header,
/// a picture decoded under the previous one (§7.21
/// `show_existing_frame`): 8-bit planes described as 10-bit are half as
/// long as the consumer is told.
fn held_pixel_format(frame: &SpecFrame, stated: Option<PixelFormat>) -> Option<PixelFormat> {
    let (w, h) = frame.plane_dims.first().copied()?;
    let mono = frame.planes.len() == 1;
    let mut fitting = [(true, true), (true, false), (false, false)]
        .into_iter()
        .filter_map(|(ss_x, ss_y)| emitted_pixel_format(frame.bit_depth, mono, ss_x, ss_y))
        .filter(|format| {
            frame
                .plane_dims
                .iter()
                .enumerate()
                .all(|(i, &dims)| format.plane_dimensions(i, w, h) == Some(dims))
        })
        .peekable();
    // A one-pixel-wide picture fits several subsamplings: keep `stated`.
    let first = fitting.peek().copied();
    fitting.find(|&format| Some(format) == stated).or(first)
}

/// The layout an `av1C` record states (AV1 ISOBMFF Binding §2.3:
/// `high_bitdepth` / `twelve_bit` / `monochrome` /
/// `chroma_subsampling_x` / `_y` mirror the sequence header's
/// §5.5.2 fields, `BitDepth` derived as there).
fn config_record_pixel_format(cfg: &Av1CodecConfig) -> Option<PixelFormat> {
    let bit_depth = match (cfg.seq_profile, cfg.high_bitdepth, cfg.twelve_bit) {
        (2, true, true) => 12,
        (_, true, _) => 10,
        _ => 8,
    };
    emitted_pixel_format(
        bit_depth,
        cfg.monochrome,
        cfg.chroma_subsampling_x,
        cfg.chroma_subsampling_y,
    )
}

/// The full output description of one emitted frame.
#[derive(Clone, Copy, Debug)]
struct OutputShape {
    /// Luma plane size as emitted (`UpscaledWidth × FrameHeight`).
    size: (u32, u32),
    seq: SeqShape,
}

impl OutputShape {
    /// Whether `self` and `other` describe the same output (the
    /// announced maximum size is not part of the description).
    fn same_output(&self, other: &Self) -> bool {
        self.size == other.size
            && self.seq.pixel_format == other.seq.pixel_format
            && self.seq.color == other.seq.color
            && self.seq.frame_rate == other.seq.frame_rate
    }

    fn to_params(self, codec_id: &CodecId) -> CodecParameters {
        let mut p = CodecParameters::video(codec_id.clone());
        p.width = Some(self.size.0);
        p.height = Some(self.size.1);
        p.pixel_format = self.seq.pixel_format;
        p.frame_rate = self.seq.frame_rate;
        p.color_signal = self.seq.color;
        p
    }
}

impl std::fmt::Debug for Av1Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Av1Decoder")
            .field("codec_id", &self.codec_id)
            .field("queued", &self.queue.len())
            .field("eof", &self.eof)
            .finish()
    }
}

/// The IVF file-header magic (`DKIF`) — distinguishes a whole-file IVF
/// packet from a raw temporal-unit packet.
const IVF_MAGIC: &[u8; 4] = b"DKIF";

impl Decoder for Av1Decoder {
    fn codec_id(&self) -> &CodecId {
        &self.codec_id
    }

    fn send_packet(&mut self, packet: &Packet) -> CoreResult<()> {
        // Each frame is queued with the sequence-header shape current
        // right after its temporal unit decoded (a new coded video
        // sequence starts with its header, ahead of its frames).
        let push = |queue: &mut std::collections::VecDeque<_>,
                    session: &SpecDecodeSession,
                    frames: Vec<PendingSpecFrame>| {
            let Some(shape) = session.sequence_header().map(SeqShape::of) else {
                return;
            };
            for frame in frames {
                queue.push_back((frame, packet.pts, shape));
            }
        };
        if packet.data.len() >= 4 && &packet.data[..4] == IVF_MAGIC {
            // Whole IVF v0 buffer: walk the frame records in file
            // order through the persistent session (identical to
            // `decode_av1_spec`, but the reference state carries into
            // subsequent packets).
            let reader = crate::ivf::IvfReader::new(&packet.data)
                .map_err(|e| CoreError::invalid(format!("oxideav-av1: {e:?}")))?;
            let records = reader
                .read_all()
                .map_err(|e| CoreError::invalid(format!("oxideav-av1: {e:?}")))?;
            for record in records {
                let frames = self
                    .session
                    .decode_temporal_unit_pipelined(&record.payload)
                    .map_err(|e| CoreError::invalid(format!("oxideav-av1: {e}")))?;
                push(&mut self.queue, &self.session, frames);
            }
        } else {
            // One §7.5 temporal-unit body per packet (the container
            // demuxer framing).
            let frames = self
                .session
                .decode_temporal_unit_pipelined(&packet.data)
                .map_err(|e| CoreError::invalid(format!("oxideav-av1: {e}")))?;
            push(&mut self.queue, &self.session, frames);
        }
        // The session bounds the frames in flight on its workers.
        Ok(())
    }

    fn receive_frame(&mut self) -> CoreResult<CoreFrame> {
        // The frame whose shape change was announced on the previous
        // call comes out first.
        if let Some(frame) = self.held.take() {
            return Ok(CoreFrame::Video(frame));
        }
        // A frame still decoding holds back the queue until the caller
        // flushes (then it is waited for).
        let ready = match self.queue.front() {
            Some((f, _, _)) => self.eof || f.is_ready(),
            None => false,
        };
        if !ready {
            return Err(if self.eof && self.queue.is_empty() {
                CoreError::Eof
            } else {
                CoreError::NeedMore
            });
        }
        let (frame, pts, mut seq) = self.queue.pop_front().expect("front checked above");
        let frame = frame
            .into_frame()
            .map_err(|e| CoreError::invalid(format!("oxideav-av1: {e}")))?;
        let size = frame
            .plane_dims
            .first()
            .copied()
            .unwrap_or((frame.width, frame.height));
        seq.pixel_format = held_pixel_format(&frame, seq.pixel_format);
        let shape = OutputShape { size, seq };
        // The first frame resolves the description (no bump, no
        // event). A later frame of a different shape — a new sequence
        // header's layout / colour signal / picture rate, or a new
        // frame size (§5.9.5 / §5.9.7 / §5.9.8 superres, a §7.21
        // `show_existing_frame` of a slot holding another size) — is
        // announced first: the generation moves and a
        // `Frame::StreamParams` event carrying the new description is
        // returned, with the frame held for the next call. The queue is
        // in output order, so every frame of the old shape (the ones
        // still decoding included) has already been returned.
        let changed = self.shown.is_some_and(|prev| !prev.same_output(&shape));
        self.shown = Some(shape);
        let video = spec_frame_to_video_frame(frame, pts);
        if changed {
            self.generation = self.generation.wrapping_add(1);
            self.held = Some(video);
            return Ok(CoreFrame::StreamParams(Box::new(
                shape.to_params(&self.codec_id),
            )));
        }
        Ok(CoreFrame::Video(video))
    }

    fn flush(&mut self) -> CoreResult<()> {
        self.eof = true;
        Ok(())
    }

    fn reset(&mut self) -> CoreResult<()> {
        // A seek discontinuity: drop undrained frames and the §7.20
        // reference store (the landing point must be a KEY frame,
        // which rebuilds every slot); keep the cached sequence header
        // (containers need not repeat it mid-stream).
        // A frame held behind its `StreamParams` event is dropped too:
        // the event was returned, so `shown` (the shape the next
        // frame is compared against) stays the announced one.
        self.queue.clear();
        self.held = None;
        self.session.reset_references();
        self.eof = false;
        Ok(())
    }

    /// The emitted frames' description: after a frame was returned,
    /// that frame's size / layout / colour signal / §5.5.3 picture
    /// rate (after a `Frame::StreamParams` event, the held frame's —
    /// the event's payload is exactly this answer); before, the sequence header's (from the extradata
    /// configuration OBUs or the first temporal unit), with the
    /// §5.5.1 maximum frame size as the size; before any sequence
    /// header, the layout alone from an `av1C` extradata record.
    fn output_params(&self) -> Option<CodecParameters> {
        let shape = self.shown.or_else(|| {
            let seq = SeqShape::of(self.session.sequence_header()?);
            Some(OutputShape {
                size: seq.max_size,
                seq,
            })
        });
        match shape {
            Some(shape) => Some(shape.to_params(&self.codec_id)),
            None => {
                let mut p = CodecParameters::video(self.codec_id.clone());
                p.pixel_format = Some(self.config_pixel_format?);
                Some(p)
            }
        }
    }

    fn output_pixel_format(&self) -> Option<PixelFormat> {
        self.output_params().and_then(|p| p.pixel_format)
    }

    fn output_params_generation(&self) -> u64 {
        self.generation
    }

    fn set_execution_context(&mut self, ctx: &ExecutionContext) {
        // r475 — the worker budget: a multi-tile intra frame walks its
        // tiles `threads`-wide and the post-filters run by row band,
        // byte-identical to the serial decode for any budget.
        self.session.set_threads(ctx.threads.max(1));
    }
}

/// Convert a decoded [`SpecFrame`] into an `oxideav-core`
/// [`VideoFrame`].
///
/// Planes are emitted in the decoder's plane-major order (luma, then
/// chroma when present). `SpecFrame::planes` already holds tight
/// row-major bytes — one byte per sample at 8-bit, packed little-endian
/// `u16` at 10/12-bit — so each plane moves verbatim with its byte
/// stride (`width` samples × 1 or 2 bytes).
fn spec_frame_to_video_frame(frame: SpecFrame, pts: Option<i64>) -> VideoFrame {
    let bytes_per_sample: usize = if frame.bit_depth > 8 { 2 } else { 1 };
    // r475 — the plane bytes MOVE into the framework frame (the
    // pre-r475 clone was a second copy of every output plane).
    let planes = frame
        .planes
        .into_iter()
        .zip(frame.plane_dims.iter())
        .map(|(data, &(w, _h))| VideoPlane {
            stride: (w as usize) * bytes_per_sample,
            data,
        })
        .collect();
    VideoFrame { pts, planes }
}
