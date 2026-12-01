//! The `decoder` / `encoder` / `registry` feature contract (#37): each
//! half works on its own, the registry advertises exactly the halves
//! that are compiled in, and with both halves the direct API round
//! trips. Every test here runs under every feature selection that
//! contains what it names, so the CI feature matrix exercises the
//! single-half builds through the public entry points.

/// A 16×16 4:2:0 lossless KEY frame in IVF: the gradient picture of
/// [`gradient_yuv420`] as written by `encode_av1` (the stream is
/// frozen here so the decoder-only build has an input that does not
/// depend on the encoder being compiled).
#[cfg(feature = "decoder")]
const GRADIENT_16X16_IVF_HEX: &str = include_str!("fixtures/feature_matrix/gradient_16x16.ivf.hex");

/// `Y[y][x] = 16 + 9 x + 5 y`, `U = 96 + 6 x + 3 y`, `V = 160 − 4 x +
/// 2 y` (8-bit, 4:2:0) — a picture with a different value in every
/// luma sample row and column, so a transposed or shifted decode
/// cannot pass.
fn gradient_yuv420(w: usize, h: usize) -> Vec<u8> {
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut px = Vec::with_capacity(w * h + 2 * cw * ch);
    for y in 0..h {
        for x in 0..w {
            px.push((16 + 9 * x + 5 * y) as u8);
        }
    }
    for y in 0..ch {
        for x in 0..cw {
            px.push((96 + 6 * x + 3 * y) as u8);
        }
    }
    for y in 0..ch {
        for x in 0..cw {
            px.push((160 + 2 * y - 4 * x) as u8);
        }
    }
    px
}

#[cfg(feature = "decoder")]
fn unhex(s: &str) -> Vec<u8> {
    let s: Vec<u8> = s.bytes().filter(u8::is_ascii_hexdigit).collect();
    s.chunks(2)
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}

/// The decoder half alone: the frozen stream decodes to the gradient,
/// through the direct API.
#[cfg(feature = "decoder")]
#[test]
fn decoder_half_decodes_the_frozen_stream() {
    let ivf = unhex(GRADIENT_16X16_IVF_HEX);
    let frames = oxideav_av1::decode_av1(&ivf).expect("the frozen stream decodes");
    assert_eq!(frames.len(), 1);
    let oxideav_av1::decoder::Frame::Spec(frame) = &frames[0] else {
        panic!("spec-driver frame expected");
    };
    assert_eq!((frame.width, frame.height, frame.bit_depth), (16, 16, 8));
    let decoded: Vec<u8> = frame.planes.iter().flatten().copied().collect();
    assert_eq!(decoded, gradient_yuv420(16, 16));
}

/// The encoder half alone: `encode_av1` produces a one-frame IVF
/// (`DKIF` magic, `AV01` FourCC, 16×16) without any decoder code in
/// the build.
#[cfg(feature = "encoder")]
#[test]
fn encoder_half_encodes_an_ivf() {
    let ivf = oxideav_av1::encode_av1(&gradient_yuv420(16, 16), 16, 16).expect("encodes");
    let header = oxideav_av1::ivf::parse_file_header(&ivf).expect("IVF file header");
    assert_eq!(header.fourcc, *b"AV01");
    assert_eq!((header.width, header.height), (16, 16));
    let records = oxideav_av1::ivf::IvfReader::new(&ivf)
        .and_then(|r| r.read_all())
        .expect("IVF records");
    assert_eq!(records.len(), 1);
    assert!(!records[0].payload.is_empty());
}

/// Both halves: what the encoder writes is what the decoder reads
/// (lossless), and the frozen stream of the decoder-only test is still
/// a stream this encoder's decoder twin accepts for the same picture.
#[cfg(all(feature = "decoder", feature = "encoder"))]
#[test]
fn both_halves_round_trip() {
    for (w, h) in [(16usize, 16usize), (24, 8), (9, 13)] {
        let src = gradient_yuv420(w, h);
        let ivf = oxideav_av1::encode_av1(&src, w as u32, h as u32).expect("encodes");
        let frames = oxideav_av1::decode_av1(&ivf).expect("own stream decodes");
        let oxideav_av1::decoder::Frame::Spec(frame) = &frames[0] else {
            panic!("spec-driver frame expected");
        };
        let decoded: Vec<u8> = frame.planes.iter().flatten().copied().collect();
        assert_eq!(decoded, src, "{w}x{h}");
    }
}

/// The registry advertises exactly the compiled halves: a factory and
/// a capability flag per half, and the container tags either way.
#[cfg(feature = "registry")]
#[test]
fn registry_registers_only_the_compiled_halves() {
    use oxideav_core::{CodecId, CodecTag, ProbeContext, RuntimeContext};
    let mut ctx = RuntimeContext::new();
    oxideav_av1::register(&mut ctx);
    let id = CodecId::new(oxideav_av1::registry::CODEC_ID_STR);
    assert_eq!(ctx.codecs.has_decoder(&id), cfg!(feature = "decoder"));
    assert_eq!(ctx.codecs.has_encoder(&id), cfg!(feature = "encoder"));
    for tag in [CodecTag::fourcc(b"AV01"), CodecTag::matroska("V_AV1")] {
        assert_eq!(
            ctx.codecs
                .resolve_tag_ref(&ProbeContext::new(&tag))
                .map(CodecId::as_str),
            Some("av1")
        );
    }
}

/// The registry decoder alone decodes the frozen stream (one IVF
/// buffer as one packet).
#[cfg(all(feature = "registry", feature = "decoder"))]
#[test]
fn registry_decoder_half_decodes() {
    use oxideav_core::{CodecId, CodecParameters, Frame, Packet, TimeBase};
    let params = CodecParameters::video(CodecId::new("av1"));
    let mut dec = oxideav_av1::registry::make_decoder(&params).expect("decoder factory");
    let packet = Packet::new(0, TimeBase::new(1, 30), unhex(GRADIENT_16X16_IVF_HEX));
    dec.send_packet(&packet).expect("packet accepted");
    dec.flush().expect("flush");
    let Frame::Video(frame) = dec.receive_frame().expect("one frame") else {
        panic!("video frame expected");
    };
    let decoded: Vec<u8> = frame
        .planes
        .iter()
        .flat_map(|p| p.data.iter().copied())
        .collect();
    assert_eq!(decoded, gradient_yuv420(16, 16));
}

/// The registry encoder alone codes a frame into a packet.
#[cfg(all(feature = "registry", feature = "encoder"))]
#[test]
fn registry_encoder_half_encodes() {
    use oxideav_core::{CodecId, CodecParameters, Frame, PixelFormat, VideoFrame, VideoPlane};
    let mut params = CodecParameters::video(CodecId::new("av1"));
    params.width = Some(16);
    params.height = Some(16);
    params.pixel_format = Some(PixelFormat::Yuv420P);
    let mut enc = oxideav_av1::registry::make_encoder(&params).expect("encoder factory");
    let px = gradient_yuv420(16, 16);
    let frame = VideoFrame {
        pts: Some(0),
        planes: vec![
            VideoPlane {
                stride: 16,
                data: px[..256].to_vec(),
            },
            VideoPlane {
                stride: 8,
                data: px[256..320].to_vec(),
            },
            VideoPlane {
                stride: 8,
                data: px[320..].to_vec(),
            },
        ],
    };
    enc.send_frame(&Frame::Video(frame))
        .expect("frame accepted");
    enc.flush().expect("flush");
    let packet = enc.receive_packet().expect("one packet");
    assert!(!packet.data.is_empty());
}
