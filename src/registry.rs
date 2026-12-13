//! `oxideav-core` framework integration: codec registration plus the
//! [`oxideav_core::Decoder`] implementation that bridges the crate's
//! spec-faithful frame decoder
//! ([`crate::decoder::SpecDecodeSession`]) onto the packet-to-frame
//! trait surface.
//!
//! The wrapper does not re-implement any decode logic. Each [`Packet`](oxideav_core::Packet)
//! payload is either
//!
//! * a complete IVF v0 buffer (`DKIF` magic — the elementary-stream
//!   wrapper this crate's [`crate::encoder::ivf`] reader / writer
//!   round-trips): every frame record's payload is fed to the session
//!   in file order, or
//! * one §7.5 temporal-unit body (the low-overhead OBU bytestream a
//!   container demuxer extracts — the Matroska "Block contains one
//!   Temporal Unit" / ISOBMFF sample framing): fed to the session
//!   verbatim.
//!
//! The [`crate::decoder::SpecDecodeSession`] holds the §7.20
//! reference-frame store, the cached sequence header, and the per-slot
//! CDF / motion-field / segment-id state ACROSS packets, so a GOP
//! split one-temporal-unit-per-packet decodes identically to the same
//! bytes in one buffer. Recovered [`SpecFrame`](crate::decoder::SpecFrame)s are queued, and
//! successive `receive_frame` calls drain that queue one [`VideoFrame`](oxideav_core::VideoFrame)
//! at a time — returning `Error::NeedMore` while empty and `Error::Eof`
//! once the stream has been flushed and the queue is exhausted.
//!
//! A mid-stream change of the output shape (a new sequence header's
//! layout / colour signal / picture rate, a new frame size) is
//! announced in band: `receive_frame` returns one
//! `CoreFrame::StreamParams` event carrying the new
//! [`Decoder::output_params`](oxideav_core::Decoder::output_params) immediately before the first frame of
//! the new shape, after every frame of the old shape (one per change,
//! never for the first shape; `output_params_generation` moves with
//! it).
//!
//! Registration claims the three container identifiers an AV1
//! elementary stream is carried under:
//!
//! * the ISOBMFF / MP4 sample-entry type `av01` (AV1 ISOBMFF Binding
//!   Specification §2.2, `class AV1SampleEntry extends
//!   VisualSampleEntry('av01')`),
//! * the IVF codec FourCC `AV01`,
//! * the Matroska / WebM Codec ID `V_AV1` (the `V_<NAME>` video Codec
//!   ID convention WebM documents for `V_VP8` / `V_VP9`).
//!
//! Because `CodecTag::fourcc` upper-cases alphabetic bytes, the ISOBMFF
//! `av01` and IVF `AV01` sample-entry / FourCC identifiers collapse to a
//! single [`CodecTag::Fourcc`] claim.
//!
//! The registered surface equals [`crate::decoder::decode_av1_spec`]'s:
//! the full conformance-validated decoder — KEY / INTER GOPs with the
//! cross-frame session state, `show_existing_frame`, segmentation,
//! quantizer matrices, compound / OBMC / warped motion, film grain,
//! superres, 8/10/12-bit output. Out-of-scope streams surface the same
//! diagnosable [`crate::Error`] the direct API returns.

use oxideav_core::{
    CodecCapabilities, CodecId, CodecInfo, CodecRegistry, CodecTag, RuntimeContext,
};

#[cfg(feature = "decoder")]
mod decoder;
#[cfg(feature = "encoder")]
mod encoder;

#[cfg(feature = "decoder")]
pub use decoder::make_decoder;
#[cfg(feature = "encoder")]
pub use encoder::{Av1EncoderOptions, make_encoder};

/// Canonical codec id. `oxideav-meta::register_all` calls
/// `crate::__oxideav_entry`, which delegates to [`register`].
pub const CODEC_ID_STR: &str = "av1";

/// Register the AV1 codec into `reg`.
///
/// Installs the factories of the halves this build carries — the
/// spec-driver decoder factory (`make_decoder`, `decoder` feature) and
/// the encoder factory (`make_encoder`, `encoder` feature) — and
/// claims the three container identifiers (ISOBMFF `av01` / IVF `AV01`
/// FourCC, Matroska `V_AV1`). The advertised capabilities name only
/// what is compiled in; with neither half the call registers nothing.
pub fn register_codecs(reg: &mut CodecRegistry) {
    if !cfg!(any(feature = "decoder", feature = "encoder")) {
        let _ = reg;
        return;
    }
    let caps = CodecCapabilities::video("av1_sw");
    #[cfg(feature = "decoder")]
    let caps = caps.with_decode();
    #[cfg(feature = "encoder")]
    let caps = caps.with_encode();
    let info = CodecInfo::new(CodecId::new(CODEC_ID_STR)).capabilities(caps);
    #[cfg(feature = "decoder")]
    let info = info.decoder(make_decoder);
    #[cfg(feature = "encoder")]
    let info = info.encoder(make_encoder);
    reg.register(info.tags([CodecTag::fourcc(b"AV01"), CodecTag::matroska("V_AV1")]));
}

/// Unified entry point invoked by the macro-generated wrapper and by
/// `oxideav-meta::register_all`.
pub fn register(ctx: &mut RuntimeContext) {
    register_codecs(&mut ctx.codecs);
}

#[cfg(all(test, feature = "decoder", feature = "encoder"))]
mod tests {
    use super::decoder::*;
    use super::encoder::*;
    use super::*;
    use crate::codec_config::Av1CodecConfig;
    use crate::encoder::{
        ChromaFormat, StillSpeed, YuvFrame, encode_key_frame_yuv_with_options, encode_still_yuv,
    };
    use oxideav_core::{
        CodecParameters, Error as CoreError, ExecutionContext, Frame as CoreFrame, Packet,
        PixelFormat, ProbeContext, Rational, Result as CoreResult, VideoFrame, VideoPlane,
    };

    fn textured_frame(width: u32, height: u32, pf: PixelFormat) -> (VideoFrame, YuvFrame) {
        let (bd, fmt) = pixel_format_layout(pf).expect("supported");
        let mut yuv = YuvFrame::filled(width, height, bd, fmt, 0);
        let max = (1u32 << bd) - 1;
        for (i, s) in yuv.y.iter_mut().enumerate() {
            *s = ((i as u32 * 37 + (i as u32 / width) * 91) % max) as u16;
        }
        for (i, s) in yuv.u.iter_mut().enumerate() {
            *s = ((i as u32 * 13) % max) as u16;
        }
        for (i, s) in yuv.v.iter_mut().enumerate() {
            *s = ((i as u32 * 29 + 5) % max) as u16;
        }
        let pack = |p: &[u16], w: usize| -> VideoPlane {
            let mut data = Vec::new();
            for &s in p {
                if bd > 8 {
                    data.extend_from_slice(&s.to_le_bytes());
                } else {
                    data.push(s as u8);
                }
            }
            VideoPlane {
                stride: w * if bd > 8 { 2 } else { 1 },
                data,
            }
        };
        let mut planes = vec![pack(&yuv.y, width as usize)];
        if fmt != ChromaFormat::Monochrome {
            planes.push(pack(&yuv.u, yuv.chroma_width() as usize));
            planes.push(pack(&yuv.v, yuv.chroma_width() as usize));
        }
        (
            VideoFrame {
                pts: Some(7),
                planes,
            },
            yuv,
        )
    }

    fn video_params(width: u32, height: u32, pf: PixelFormat) -> CodecParameters {
        let mut p = CodecParameters::video(CodecId::new(CODEC_ID_STR));
        p.width = Some(width);
        p.height = Some(height);
        p.pixel_format = Some(pf);
        p
    }

    /// r460 — the framework encoder's still arm produces a
    /// reduced-header still per frame whose `av1C` extradata matches
    /// the in-band sequence header, and the framework decoder (fed
    /// that extradata + the packet) reproduces the direct-API
    /// reconstruction.
    #[test]
    fn framework_still_encode_round_trips_through_the_framework_decoder() {
        for (pf, opts) in [
            (PixelFormat::Yuv420P, [("still", "true"), ("quality", "60")]),
            (PixelFormat::Gray10Le, [("still", "true"), ("q", "80")]),
            (
                PixelFormat::YuvJ444P,
                [("still", "true"), ("lossless", "true")],
            ),
        ] {
            let mut params = video_params(32, 24, pf);
            for (k, v) in opts {
                params.options.insert(k, v);
            }
            let mut enc = make_encoder(&params).expect("encoder constructs");
            let (frame, yuv) = textured_frame(32, 24, pf);
            enc.send_frame(&CoreFrame::Video(frame))
                .expect("frame accepted");
            let pkt = enc.receive_packet().expect("one packet");
            assert!(pkt.flags.keyframe && pkt.pts == Some(7));
            assert!(matches!(enc.receive_packet(), Err(CoreError::NeedMore)));
            enc.flush().unwrap();
            assert!(matches!(enc.receive_packet(), Err(CoreError::Eof)));

            let extradata = enc.output_params().extradata.clone();
            let cfg = Av1CodecConfig::parse(&extradata).expect("av1C extradata");
            let seq = crate::sequence_header::parse_sequence_header(
                crate::obu::ObuIter::new(&pkt.data)
                    .filter_map(Result::ok)
                    .find(|d| d.obu_type == crate::obu::ObuType::SequenceHeader)
                    .expect("in-band sequence header")
                    .payload,
            )
            .expect("parses");
            assert!(seq.still_picture && seq.reduced_still_picture_header);
            assert!(cfg.matches_sequence_header(&seq), "{pf:?}: av1C mismatch");
            assert_eq!(seq.color_config.color_range, pf == PixelFormat::YuvJ444P);

            let opts = Av1EncoderOptions::from_params(&params).unwrap();
            let direct = encode_still_yuv(&yuv, &opts.still_options(1)).expect("direct still");
            assert_eq!(
                direct.temporal_unit_bytes, pkt.data,
                "{pf:?}: framework != direct"
            );

            let mut dparams = CodecParameters::video(CodecId::new(CODEC_ID_STR));
            dparams.extradata = extradata;
            let mut dec = make_decoder(&dparams).expect("decoder");
            dec.send_packet(&pkt).expect("decodes");
            let CoreFrame::Video(out) = dec.receive_frame().expect("frame") else {
                panic!("video frame expected");
            };
            let widen = |p: &[u8]| -> Vec<u16> {
                if cfg.bit_depth() > 8 {
                    p.chunks(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect()
                } else {
                    p.iter().map(|&b| u16::from(b)).collect()
                }
            };
            assert_eq!(widen(&out.planes[0].data), direct.recon_y);
            if opts.base_q_idx == 0 {
                assert_eq!(direct.recon_y, yuv.y, "{pf:?}: lossless luma");
            }
        }
    }

    /// r460 — the all-intra (video) arm emits KEY frames under a full
    /// sequence header, one packet per frame with running timestamps.
    #[test]
    fn framework_all_intra_encode_emits_one_key_packet_per_frame() {
        let mut params = video_params(16, 16, PixelFormat::Yuv420P);
        params.options.insert("q", "200");
        params.options.insert("speed", "fast");
        let mut enc = make_encoder(&params).expect("encoder constructs");
        assert_eq!(enc.output_params().extradata, vec![0x81, 0x00, 0x0c, 0x00]);
        for i in 0..2 {
            let (mut frame, _) = textured_frame(16, 16, PixelFormat::Yuv420P);
            frame.pts = None;
            enc.send_frame(&CoreFrame::Video(frame)).expect("frame");
            let pkt = enc.receive_packet().expect("packet");
            assert_eq!(pkt.pts, Some(i));
            let frames = crate::decoder::decode_av1_spec(&{
                let mut buf = Vec::new();
                let cur = std::io::Cursor::new(&mut buf);
                let mut w = crate::encoder::IvfWriter::new(
                    cur,
                    crate::encoder::ivf::FOURCC_AV01,
                    16,
                    16,
                    25,
                    1,
                )
                .unwrap();
                w.write_frame(&pkt.data, 0).unwrap();
                w.patch_frame_count().unwrap();
                buf
            })
            .expect("decodes");
            assert_eq!(frames.len(), 1);
        }
    }

    /// r487 — the framework encoder takes any extent on both arms
    /// (the still and the all-intra KEY), like the direct entries it
    /// wraps: the packet equals the direct encode and decodes to its
    /// reconstruction at the true extent. Zero and over-budget extents
    /// still fail at construction.
    #[test]
    fn framework_encoder_takes_extents_off_the_mi_grid() {
        for (w, h, pf) in [
            (33u32, 17u32, PixelFormat::Yuv420P),
            (34, 18, PixelFormat::Yuv420P10Le),
            (36, 20, PixelFormat::Yuv444P),
            (5, 9, PixelFormat::Gray8),
        ] {
            for still in ["true", "false"] {
                let mut params = video_params(w, h, pf);
                params.options.insert("still", still);
                params.options.insert("quality", "70");
                let mut enc = make_encoder(&params)
                    .unwrap_or_else(|e| panic!("{w}x{h} {pf:?} still={still}: {e}"));
                let (frame, yuv) = textured_frame(w, h, pf);
                enc.send_frame(&CoreFrame::Video(frame)).expect("frame");
                let pkt = enc.receive_packet().expect("packet");
                let opts = Av1EncoderOptions::from_params(&params).unwrap();
                let direct = if still == "true" {
                    encode_still_yuv(&yuv, &opts.still_options(1))
                } else {
                    encode_key_frame_yuv_with_options(&yuv, &opts.still_options(1))
                }
                .expect("direct encode");
                assert_eq!(direct.temporal_unit_bytes, pkt.data);
                let mut dparams = CodecParameters::video(CodecId::new(CODEC_ID_STR));
                dparams.extradata = enc.output_params().extradata.clone();
                let mut dec = make_decoder(&dparams).expect("decoder");
                dec.send_packet(&pkt).expect("decodes");
                let mut out = dec.receive_frame().expect("frame");
                if matches!(out, CoreFrame::StreamParams(_)) {
                    out = dec.receive_frame().expect("frame after stream params");
                }
                let CoreFrame::Video(out) = out else {
                    panic!("video frame expected");
                };
                let bps = if opts_bit_depth(pf) > 8 { 2 } else { 1 };
                let mut got = Vec::new();
                for y in 0..h as usize {
                    let row = &out.planes[0].data[y * out.planes[0].stride..][..w as usize * bps];
                    if bps == 2 {
                        got.extend(row.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
                    } else {
                        got.extend(row.iter().map(|&b| u16::from(b)));
                    }
                }
                assert_eq!(got, direct.recon_y, "{w}x{h} {pf:?} still={still}");
            }
        }
        assert!(make_encoder(&video_params(0, 16, PixelFormat::Yuv420P)).is_err());
        assert!(make_encoder(&video_params(16, 70000, PixelFormat::Yuv420P)).is_err());
    }

    fn opts_bit_depth(pf: PixelFormat) -> u8 {
        pixel_format_layout(pf).expect("supported").0
    }

    #[test]
    fn encoder_options_and_geometry_are_validated() {
        let mut params = video_params(16, 16, PixelFormat::Yuv420P);
        params.options.insert("speed", "warp");
        assert!(make_encoder(&params).is_err());
        let mut params = video_params(16, 16, PixelFormat::Yuv420P);
        params.options.insert("bogus", "1");
        assert!(make_encoder(&params).is_err());
        let params = video_params(16, 16, PixelFormat::Rgb24);
        assert!(make_encoder(&params).is_err());
        let mut params = video_params(16, 16, PixelFormat::Yuv420P);
        params.options.insert("quality", "100");
        let o = Av1EncoderOptions::from_params(&params).unwrap();
        assert_eq!(o.base_q_idx, 0);
        params.options.insert("full_range", "true");
        params.options.insert("tile_cols_log2", "1");
        let o = Av1EncoderOptions::from_params(&params).unwrap();
        assert!(o.full_range && o.tile_cols_log2 == 1);
        params.options.insert("color_primaries", "1");
        assert!(Av1EncoderOptions::from_params(&params).is_err());
        params.options.insert("transfer_characteristics", "13");
        params.options.insert("matrix_coefficients", "6");
        let o = Av1EncoderOptions::from_params(&params).unwrap();
        assert_eq!(o.color_description, Some((1, 13, 6)));
    }

    /// r464 — the production defaults: `speed = fast`, `threads =
    /// auto` (the execution-context budget; serial until granted, the
    /// automatic tile layout engaging above one thread), the all-intra
    /// arm riding the same options. A budgeted 4-thread encode of a
    /// multi-tile still equals the direct 4-thread encode byte for
    /// byte, and the serial encode is the single-tile one.
    #[test]
    fn defaults_are_fast_and_auto_threaded_under_the_execution_budget() {
        let params = video_params(512, 256, PixelFormat::Yuv420P);
        let o = Av1EncoderOptions::from_params(&params).unwrap();
        assert_eq!(o.speed, StillSpeed::Fast);
        assert_eq!(o.threads, None);
        assert!(o.auto_tiles);
        assert_eq!(o.still_options(1).threads, 1);
        assert!(!o.still_options(1).auto_tiles);
        let four = o.still_options(4);
        assert_eq!(four.threads, 4);
        assert!(four.auto_tiles);
        let mut explicit = params.clone();
        explicit.options.insert("threads", "2");
        explicit.options.insert("tile_rows_log2", "1");
        let e = Av1EncoderOptions::from_params(&explicit).unwrap();
        assert_eq!(e.still_options(8).threads, 2);
        assert!(!e.still_options(8).auto_tiles);
        let mut auto = params.clone();
        auto.options.insert("threads", "auto");
        assert_eq!(Av1EncoderOptions::from_params(&auto).unwrap().threads, None);

        let (frame, yuv) = textured_frame(512, 256, PixelFormat::Yuv420P);
        for still in [true, false] {
            let mut p = params.clone();
            p.options
                .insert("still", if still { "true" } else { "false" });
            let mut enc = make_encoder(&p).expect("encoder");
            enc.set_execution_context(&ExecutionContext::with_threads(4));
            enc.send_frame(&CoreFrame::Video(frame.clone()))
                .expect("frame");
            enc.flush().expect("flush");
            let pkt = enc.receive_packet().expect("packet");
            let direct = if still {
                encode_still_yuv(&yuv, &o.still_options(4)).expect("direct")
            } else {
                encode_key_frame_yuv_with_options(&yuv, &o.still_options(4)).expect("direct")
            };
            assert_eq!(pkt.data, direct.temporal_unit_bytes, "still={still}");
            let ti = direct.fh.tile_info.as_ref().expect("tile info");
            assert!(
                ti.tile_cols_log2 + ti.tile_rows_log2 > 0,
                "auto tiles engaged"
            );
            let seq = crate::sequence_header::parse_sequence_header(
                crate::obu::ObuIter::new(&pkt.data)
                    .filter_map(Result::ok)
                    .find(|d| d.obu_type == crate::obu::ObuType::SequenceHeader)
                    .expect("in-band sequence header")
                    .payload,
            )
            .expect("parses");
            assert_eq!(seq.still_picture, still);
            assert_eq!(seq.reduced_still_picture_header, still);
            let frames = crate::decoder::decode_av1_spec(&direct.ivf_bytes).expect("decodes");
            assert_eq!(frames.len(), 1);
            assert_eq!(
                frames[0].planes[0]
                    .iter()
                    .map(|&b| u16::from(b))
                    .collect::<Vec<_>>(),
                direct.recon_y
            );
        }
    }

    #[test]
    fn register_via_runtime_context_installs_decoder() {
        let mut ctx = RuntimeContext::new();
        register(&mut ctx);
        let codec_id = CodecId::new(CODEC_ID_STR);
        assert!(
            ctx.codecs.has_decoder(&codec_id),
            "codec registration should install a decoder factory"
        );
    }

    /// r460 — an `av1C` extradata whose `configOBUs` carry the
    /// sequence header lets an item payload that omits it decode; the
    /// same payload without the extradata is refused (no sequence
    /// header), and a payload that repeats the header decodes to the
    /// same pixels.
    #[test]
    fn av1c_extradata_config_obus_seed_the_sequence_header() {
        use crate::encoder::{StillOptions, Yuv420Frame, encode_still_yuv420};
        use crate::obu::{ObuIter, ObuType};
        let mut frame = Yuv420Frame::filled(32, 16, 60);
        for (i, s) in frame.y.iter_mut().enumerate() {
            *s = (i * 7 % 200) as u8 + 20;
        }
        let still = encode_still_yuv420(&frame, &StillOptions::new(90)).expect("encodes");
        // Split the temporal unit into its sequence header OBU and a
        // header-less payload (temporal delimiter + frame OBU).
        let mut seq_obu = Vec::new();
        let mut frame_obus = Vec::new();
        for desc in ObuIter::new(&still.temporal_unit_bytes) {
            let desc = desc.expect("well-formed OBU");
            let obu = crate::encoder::obu::ObuFrame::new(desc.obu_type, desc.payload.to_vec());
            if desc.obu_type == ObuType::SequenceHeader {
                seq_obu.push(obu);
            } else {
                frame_obus.push(obu);
            }
        }
        let config_obus = crate::encoder::obu::write_temporal_unit(&seq_obu);
        let payload = crate::encoder::obu::write_temporal_unit(&frame_obus);
        let mut av1c = still.codec_config.clone();
        av1c.config_obus = config_obus.clone();

        let decode_with = |extradata: Vec<u8>, packet: &[u8]| -> CoreResult<Vec<Vec<u8>>> {
            let mut params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
            params.extradata = extradata;
            let mut dec = make_decoder(&params)?;
            dec.send_packet(&Packet::new(
                0,
                oxideav_core::TimeBase::new(1, 1),
                packet.to_vec(),
            ))?;
            match dec.receive_frame()? {
                CoreFrame::Video(v) => Ok(v.planes.into_iter().map(|p| p.data).collect()),
                other => panic!("expected a video frame, got {other:?}"),
            }
        };
        let expected = decode_with(Vec::new(), &still.temporal_unit_bytes).expect("in-band");
        assert!(
            decode_with(Vec::new(), &payload).is_err(),
            "a header-less payload must be refused without extradata"
        );
        let via_av1c = decode_with(av1c.to_bytes(), &payload).expect("av1C configOBUs");
        assert_eq!(via_av1c, expected);
        let via_raw = decode_with(config_obus, &payload).expect("bare OBU extradata");
        assert_eq!(via_raw, expected);
        let repeated = decode_with(av1c.to_bytes(), &still.temporal_unit_bytes)
            .expect("repeated sequence header");
        assert_eq!(repeated, expected);
        // A record without configOBUs is accepted and ignored.
        let bare = decode_with(still.codec_config.to_bytes(), &still.temporal_unit_bytes)
            .expect("bare av1C");
        assert_eq!(bare, expected);
    }

    #[test]
    fn register_claims_container_tags() {
        let mut reg = CodecRegistry::new();
        register_codecs(&mut reg);

        // ISOBMFF sample-entry `av01` / IVF FourCC `AV01` collapse to a
        // single upper-cased Fourcc tag.
        let fourcc = CodecTag::fourcc(b"AV01");
        assert_eq!(
            reg.resolve_tag_ref(&ProbeContext::new(&fourcc))
                .map(oxideav_core::CodecId::as_str),
            Some(CODEC_ID_STR),
            "FourCC AV01 / sample-entry av01 must resolve to av1"
        );

        // Matroska / WebM Codec ID.
        let mkv = CodecTag::matroska("V_AV1");
        assert_eq!(
            reg.resolve_tag_ref(&ProbeContext::new(&mkv))
                .map(oxideav_core::CodecId::as_str),
            Some(CODEC_ID_STR),
            "Matroska V_AV1 must resolve to av1"
        );
    }

    /// §5.5.3 timing info states the picture rate only under
    /// `equal_picture_interval`: `time_scale / (num_units_in_display_tick
    /// × (num_ticks_per_picture_minus_1 + 1))`.
    #[test]
    fn timing_info_picture_rate() {
        let mut seq =
            crate::encoder::build_intra_only_seq_yuv(16, 16, 8, ChromaFormat::Yuv420).unwrap();
        assert_eq!(SeqShape::of(&seq).frame_rate, None);
        seq.timing_info = Some(crate::sequence_header::TimingInfo {
            num_units_in_display_tick: 1001,
            time_scale: 60_000,
            equal_picture_interval: true,
            num_ticks_per_picture_minus_1: Some(1),
        });
        assert_eq!(
            SeqShape::of(&seq).frame_rate,
            Some(Rational::new(30_000, 1001))
        );
        seq.timing_info = Some(crate::sequence_header::TimingInfo {
            num_units_in_display_tick: 1,
            time_scale: 25,
            equal_picture_interval: false,
            num_ticks_per_picture_minus_1: None,
        });
        assert_eq!(SeqShape::of(&seq).frame_rate, None);
    }
}
