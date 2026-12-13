# oxideav-av1

[![CI](https://github.com/OxideAV/oxideav-av1/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-av1/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-av1.svg)](https://crates.io/crates/oxideav-av1) [![docs.rs](https://docs.rs/oxideav-av1/badge.svg)](https://docs.rs/oxideav-av1) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust AV1 (AOMedia Video 1) codec — a clean-room implementation
built from the public AV1 Bitstream & Decoding Process Specification.
Part of the [oxideav](https://github.com/OxideAV/oxideav-workspace)
framework.

[Engineering notes](ENGINEERING.md) cover bitstream syntax, decoder conformance, GOP decisions, AVIF still pictures and WebAssembly builds.

## Decode an OBU stream

The example uses the `decoder` feature in the [Cargo configuration](#cargo-features).
The direct API takes AV1 bitstream bytes. Demux a container such as MP4
or WebM before passing the coded data to the decoder.

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read("video.obu")?;
    let frames = oxideav_av1::decode_av1(&bytes)?;
    println!("{} frames", frames.len());
    Ok(())
}
```

## Cargo features

| Feature | In `default` | What it compiles |
|---|---|---|
| `decoder` | yes | The decode half: OBU / header parsing, the symbol decoder and the §5.11 syntax walk, reconstruction, the in-loop filter drivers; `decode_av1*`, `decoder::*`, `tile_list`. |
| `encoder` | yes | The encode half: the still / key-frame / GOP encoders, their searches and elections, the bitstream writers; `encode_av1`, `encoder::*`. |
| `registry` | yes | The `oxideav-core` integration (`registry` module, `register`, the `register!` entry). Registers whichever halves are compiled, with matching capability flags. Without it the crate has **no dependency**. |

To call the direct decoder without the registry, use this dependency.

```toml
[dependencies]
oxideav-av1 = { version = "0.1.24", default-features = false, features = ["decoder"] }
```

The two halves share the code both need — CDF tables, intra / inter
prediction, the inverse transforms, the filter kernels, the header
records — and nothing else: the shared modules are gated item by item
from a reachability analysis of each half, so a decoder-only build
compiles no writer, search or forward-transform code and an
encoder-only build compiles no symbol decoder, syntax walk or bitstream
parser (the encoder reconstructs through the shared prediction /
transform / filter kernels, not through the decoder). Every selection
builds, passes `cargo clippy --all-targets -- -D warnings` (no dead
code in a single-half build) and passes `cargo test` with the tests it
keeps; a build with neither half stops at one `compile_error!` naming
the two features. The IVF reader (`oxideav_av1::ivf`) is available to
either half.

## Scope and limitations

- No black-box cross-check exists for assembled §5.12 tile-list
  output (external decoders cannot take an external anchor array);
  the coded camera tiles themselves ride the corpus-validated §5.11
  walk. (r433: the camera WRITE arm codes full 2-D grids — heights
  in multiples of 64 force one §7.3.1-conformant tile row per
  superblock row, addressed via `anchor_tile_row` /
  `anchor_tile_col`.)
- The §5.9.8 superres election on INTER frames is GOP-driver-scoped
  (the B-pyramid / adaptive / temporal-ladder / spatial-SVC drivers
  keep the opener-only election), and the §7.3 camera mode is
  SPEC-BARRED from the pairing (§7.3.1 requires
  `enable_superres = 0`).
- Spatial-SVC inter-layer prediction references the NEXT-LOWER layer
  only (single-reference GOLDEN, no compound with the own-layer LAST)
  and the enhancement openers stay `INTRA_ONLY`; the inter-layer
  driver takes no per-layer tile layouts / tile groups and runs no
  superres pre-pass (those ride the independent-layer driver).
- The §5.9.30 film-grain election is GOP-scoped (≥ 2 frames;
  exactness-demand regions and the auto-lossless election stay out
  — grain on a demanded region would break the pixel contract); the
  correlation-match term scores HORIZONTAL lags only (vertical /
  diagonal structure reaches the ladder through the least-squares
  fit, not the score).
- Intra-block-copy × superres is SPEC-BARRED (§5.9.2 reads
  `allow_intrabc` only when `UpscaledWidth == FrameWidth`), so the
  composition never appears on either side of the crate.
- Conformance-grade encoding lives on
  `encoder::encode_still_yuv{420,}` /
  `encoder::encode_key_frame_yuv{420,}{,_with_q}` /
  `encoder::encode_gop_yuv{420,}{,_with_q,...}` /
  `encoder::encode_pyramid_gop_yuv{420,}_with_q` /
  `encoder::encode_adaptive_gop_yuv{420,}_with_q` — every §6.4.1
  (bit depth, chroma format) pairing.

## Clean-room policy

All syntax tables and decoding logic are written from the public AV1
Bitstream & Decoding Process Specification (AOMedia), staged under
`docs/video/av1/`. No third-party AV1 codec source is consulted;
`aomenc` / external decoders are used only as black-box CLI tools to
generate test fixtures.

## License

MIT.
