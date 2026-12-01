//! IVF v0 container reader (shared by the decoder and the encoder's
//! writer in [`crate::encoder::ivf`]).
//!
//! IVF is a trivial public file format; the byte layout is the spec:
//!
//! ```text
//! File header — 32 bytes, little-endian:
//!     0..4   "DKIF"                 magic
//!     4..6   uint16  version        always 0
//!     6..8   uint16  header_length  always 32
//!     8..12  uint32  codec FOURCC   e.g. b"AV01"
//!    12..14  uint16  width          pixels
//!    14..16  uint16  height         pixels
//!    16..20  uint32  fps_num        timebase numerator
//!    20..24  uint32  fps_den        timebase denominator
//!    24..28  uint32  frame_count    may be left at 0 + patched
//!    28..32  uint32  unused / 0
//!
//! Per-frame header — 12 bytes, little-endian:
//!     0..4   uint32  frame_size     payload bytes (excludes header)
//!     4..12  uint64  pts            64-bit presentation timestamp
//! ```
//!
//! This module is compiled under either the `decoder` or the `encoder`
//! feature; the writer half lives in `encoder::ivf`, which re-exports
//! every item here so the historical `encoder::ivf::*` paths keep
//! working.

/// `b"AV01"` — the IVF codec FOURCC for AV1, matching the file
/// header of every `.ivf` fixture under `docs/video/av1/fixtures/`.
pub const FOURCC_AV01: [u8; 4] = *b"AV01";

/// `b"VP80"` — common alternate. Included so the writer is not
/// AV1-specific in case it lands a reuse in a sibling crate later.
pub const FOURCC_VP80: [u8; 4] = *b"VP80";

/// `b"VP90"` — common alternate.
pub const FOURCC_VP90: [u8; 4] = *b"VP90";

/// Length of the IVF v0 file header (`header_length` field value).
pub const IVF_FILE_HEADER_LEN: usize = 32;

/// Length of each per-frame IVF header.
pub const IVF_FRAME_HEADER_LEN: usize = 12;

/// One frame demuxed from an IVF v0 file. Owns its payload bytes so
/// callers can drop the source buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IvfFrame {
    /// 64-bit presentation timestamp in `1 / time_base` ticks per the
    /// IVF v0 layout — see the module docs.
    pub pts: u64,
    /// Frame payload bytes — the encoder's §7.5 temporal-unit body
    /// (TD + optional SH + per-frame OBU sequence) in the AV1 case.
    pub payload: Vec<u8>,
}

/// Parsed IVF v0 file header. Construct via [`parse_file_header`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IvfFileHeader {
    /// `version` field at bytes 4..6. The v0 layout has `version == 0`.
    pub version: u16,
    /// `header_length` field at bytes 6..8. The v0 layout has
    /// `header_length == 32`.
    pub header_length: u16,
    /// `codec` FOURCC at bytes 8..12 (e.g. `b"AV01"`).
    pub fourcc: [u8; 4],
    /// `width` (pixels) at bytes 12..14.
    pub width: u16,
    /// `height` (pixels) at bytes 14..16.
    pub height: u16,
    /// `fps_num` (timebase numerator) at bytes 16..20.
    pub fps_num: u32,
    /// `fps_den` (timebase denominator) at bytes 20..24.
    pub fps_den: u32,
    /// `frame_count` at bytes 24..28. Encoders that don't track the
    /// final count up front leave this at `0`.
    pub frame_count: u32,
}

/// IVF v0 demuxer error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IvfReadError {
    /// Buffer ended mid-header or mid-payload.
    UnexpectedEnd,
    /// File header magic was not `b"DKIF"`.
    BadMagic,
    /// File header `header_length` was not 32 (only the v0 layout is
    /// supported).
    UnsupportedHeaderLength(u16),
    /// File header `version` was not `0`.
    UnsupportedVersion(u16),
}

/// Parse the 32-byte IVF v0 file header. Returns the populated
/// [`IvfFileHeader`] on success.
pub fn parse_file_header(bytes: &[u8]) -> Result<IvfFileHeader, IvfReadError> {
    if bytes.len() < IVF_FILE_HEADER_LEN {
        return Err(IvfReadError::UnexpectedEnd);
    }
    if &bytes[0..4] != b"DKIF" {
        return Err(IvfReadError::BadMagic);
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != 0 {
        return Err(IvfReadError::UnsupportedVersion(version));
    }
    let header_length = u16::from_le_bytes([bytes[6], bytes[7]]);
    if header_length as usize != IVF_FILE_HEADER_LEN {
        return Err(IvfReadError::UnsupportedHeaderLength(header_length));
    }
    let mut fourcc = [0u8; 4];
    fourcc.copy_from_slice(&bytes[8..12]);
    let width = u16::from_le_bytes([bytes[12], bytes[13]]);
    let height = u16::from_le_bytes([bytes[14], bytes[15]]);
    let fps_num = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let fps_den = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let frame_count = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    Ok(IvfFileHeader {
        version,
        header_length,
        fourcc,
        width,
        height,
        fps_num,
        fps_den,
        frame_count,
    })
}

/// IVF v0 demuxer over an in-memory buffer.
///
/// Reads the 32-byte file header on construction and exposes an
/// iterator over the per-frame `(pts, payload)` records that follow.
/// The reader retains a borrow of the underlying byte slice; the
/// produced [`IvfFrame`] payloads are independent `Vec<u8>` copies so
/// callers can drop the source buffer once iteration ends.
#[derive(Debug)]
pub struct IvfReader<'a> {
    bytes: &'a [u8],
    cursor: usize,
    header: IvfFileHeader,
}

impl<'a> IvfReader<'a> {
    /// Parse the file header and position the reader at the first
    /// per-frame record.
    pub fn new(bytes: &'a [u8]) -> Result<Self, IvfReadError> {
        let header = parse_file_header(bytes)?;
        Ok(Self {
            bytes,
            cursor: IVF_FILE_HEADER_LEN,
            header,
        })
    }

    /// Parsed file header.
    pub fn header(&self) -> &IvfFileHeader {
        &self.header
    }

    /// Read the next frame's (pts, payload) pair. Returns `Ok(None)`
    /// when the buffer is exhausted at a frame boundary.
    pub fn read_next_frame(&mut self) -> Result<Option<IvfFrame>, IvfReadError> {
        if self.cursor >= self.bytes.len() {
            return Ok(None);
        }
        if self.cursor + IVF_FRAME_HEADER_LEN > self.bytes.len() {
            return Err(IvfReadError::UnexpectedEnd);
        }
        let size = u32::from_le_bytes([
            self.bytes[self.cursor],
            self.bytes[self.cursor + 1],
            self.bytes[self.cursor + 2],
            self.bytes[self.cursor + 3],
        ]) as usize;
        let pts = u64::from_le_bytes([
            self.bytes[self.cursor + 4],
            self.bytes[self.cursor + 5],
            self.bytes[self.cursor + 6],
            self.bytes[self.cursor + 7],
            self.bytes[self.cursor + 8],
            self.bytes[self.cursor + 9],
            self.bytes[self.cursor + 10],
            self.bytes[self.cursor + 11],
        ]);
        let payload_start = self.cursor + IVF_FRAME_HEADER_LEN;
        let payload_end = payload_start
            .checked_add(size)
            .ok_or(IvfReadError::UnexpectedEnd)?;
        if payload_end > self.bytes.len() {
            return Err(IvfReadError::UnexpectedEnd);
        }
        let payload = self.bytes[payload_start..payload_end].to_vec();
        self.cursor = payload_end;
        Ok(Some(IvfFrame { pts, payload }))
    }

    /// Drain every remaining frame into a `Vec<IvfFrame>`. Returns the
    /// first read error encountered.
    pub fn read_all(mut self) -> Result<Vec<IvfFrame>, IvfReadError> {
        let mut out = Vec::new();
        while let Some(frame) = self.read_next_frame()? {
            out.push(frame);
        }
        Ok(out)
    }
}
