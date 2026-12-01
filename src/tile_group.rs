//! §5.11.1 `tile_group_obu` body parser and the per-tile payload record
//! (shared by the decoder's frame driver and the encoder's writer in
//! `encoder::tile_group_obu`, which re-exports every item here so the
//! historical `encoder::tile_group_obu::*` paths keep working).

use crate::Error;

/// One tile's entropy-coded payload as it appears inside the §5.11.1
/// `tile_group_obu` body. `bytes` is the full output of a
/// `SymbolWriter::finish` call for the tile, including any §8.2.4
/// trailing zero padding the §8.2 decoder will consume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilePayload {
    /// Entropy-coded bytes — must be a complete §8.2 partition
    /// (`init_symbol(sz)` over `bytes.len()` would decode it cleanly).
    pub bytes: Vec<u8>,
}

impl TilePayload {
    /// Convenience constructor.
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }
}

/// Parser counterpart for round-trip tests: walks a §5.11.1
/// `tile_group_obu` body and surfaces the same fields the writer
/// emitted. Lives next to the writer because no production caller
/// drives a §5.11.1 parse yet — full per-block decode is the next
/// arc on the consumer side.
///
/// Returns the parsed `(tg_start, tg_end, tile_start_and_end_present_flag,
/// tile_payloads)` tuple; each payload is the raw entropy bytes for
/// that tile (the inverse of [`TilePayload::bytes`]).
///
/// `num_tiles`, `tile_cols_log2`, `tile_rows_log2`, `tile_size_bytes`
/// must match the values the encoder used (the spec sources them from
/// the active frame header, which is out-of-band relative to the
/// OBU body).
pub fn parse_tile_group_obu_body(
    body: &[u8],
    num_tiles: u32,
    tile_cols_log2: u32,
    tile_rows_log2: u32,
    tile_size_bytes: u32,
) -> Result<ParsedTileGroup, Error> {
    debug_assert!(num_tiles >= 1);
    debug_assert!((1..=4).contains(&tile_size_bytes));

    // §5.11.1 header reads. Use a fresh BitReader so the §5.11.1
    // `byte_alignment()` advances the bit position correctly.
    let mut br = crate::bitreader::BitReader::new(body);
    let (tg_start, tg_end, flag) = if num_tiles > 1 {
        let flag = br.f(1)? as u32;
        if flag != 0 {
            let tile_bits = tile_cols_log2 + tile_rows_log2;
            let tg_start = br.f(tile_bits)? as u32;
            let tg_end = br.f(tile_bits)? as u32;
            // §6.10.1 conformance: `tg_end >= tg_start` and every tile
            // index is `< NumTiles`. A stream violating either is
            // non-conformant — reject instead of underflowing the
            // `tg_end - tg_start` span below (2026-07-11 scheduled
            // fuzz finding: a crafted `tg_start > tg_end` panicked
            // with `attempt to subtract with overflow`).
            if tg_start > tg_end || tg_end >= num_tiles {
                return Err(Error::UnexpectedEnd);
            }
            (tg_start, tg_end, true)
        } else {
            (0, num_tiles - 1, false)
        }
    } else {
        (0, 0, false)
    };
    // §5.11.1 byte_alignment.
    while br.position() & 7 != 0 {
        let _ = br.f(1)?;
    }
    let header_bytes = br.position() / 8;
    let mut cursor = header_bytes;
    let last_idx = (tg_end - tg_start) as usize;
    let mut tiles: Vec<TilePayload> = Vec::with_capacity(last_idx + 1);
    let mut remaining = body.len() - header_bytes;
    for i in 0..=last_idx {
        let tile_size = if i == last_idx {
            // §5.11.1: last tile takes the residual.
            remaining
        } else {
            if cursor + tile_size_bytes as usize > body.len() {
                return Err(Error::UnexpectedEnd);
            }
            // le(TileSizeBytes) read.
            let mut tile_size_minus_1: u64 = 0;
            for b in 0..tile_size_bytes {
                tile_size_minus_1 |= u64::from(body[cursor + b as usize]) << (b * 8);
            }
            cursor += tile_size_bytes as usize;
            remaining -= tile_size_bytes as usize;
            let s = (tile_size_minus_1 + 1) as usize;
            if s > remaining {
                return Err(Error::UnexpectedEnd);
            }
            s
        };
        if cursor + tile_size > body.len() {
            return Err(Error::UnexpectedEnd);
        }
        tiles.push(TilePayload::new(body[cursor..cursor + tile_size].to_vec()));
        cursor += tile_size;
        remaining -= tile_size;
    }
    Ok(ParsedTileGroup {
        tg_start,
        tg_end,
        tile_start_and_end_present_flag: flag,
        tiles,
    })
}

/// Walked-back §5.11.1 body, surfaced by [`parse_tile_group_obu_body`].
/// Provides byte-equality round-trip checking against the writer's
/// input descriptor for the test harness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedTileGroup {
    pub tg_start: u32,
    pub tg_end: u32,
    pub tile_start_and_end_present_flag: bool,
    pub tiles: Vec<TilePayload>,
}
