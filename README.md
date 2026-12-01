# oxideav-av1

[![CI](https://github.com/OxideAV/oxideav-av1/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-av1/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-av1.svg)](https://crates.io/crates/oxideav-av1) [![docs.rs](https://docs.rs/oxideav-av1/badge.svg)](https://docs.rs/oxideav-av1) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust AV1 (AOMedia Video 1) codec — a clean-room implementation
built from the public AV1 Bitstream & Decoding Process Specification.
Part of the [oxideav](https://github.com/OxideAV/oxideav-workspace)
framework.

## Cargo features

| Feature | In `default` | What it compiles |
|---|---|---|
| `decoder` | yes | The decode half: OBU / header parsing, the symbol decoder and the §5.11 syntax walk, reconstruction, the in-loop filter drivers; `decode_av1*`, `decoder::*`, `tile_list`. |
| `encoder` | yes | The encode half: the still / key-frame / GOP encoders, their searches and elections, the bitstream writers; `encode_av1`, `encoder::*`. |
| `registry` | yes | The `oxideav-core` integration (`registry` module, `register`, the `register!` entry). Registers whichever halves are compiled, with matching capability flags. Without it the crate has **no dependency**. |

```toml
# everything (what you get today)
oxideav-av1 = "0.1"

# decode only, through the oxideav-core registry
oxideav-av1 = { version = "0.1", default-features = false, features = ["decoder", "registry"] }

# decode only, direct API (`decode_av1`, `decoder::SpecDecodeSession`), zero dependencies
oxideav-av1 = { version = "0.1", default-features = false, features = ["decoder"] }

# encode only (add "registry" for the framework encoder)
oxideav-av1 = { version = "0.1", default-features = false, features = ["encoder"] }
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

Measured on this crate at the commit that introduced the features
(Apple M5 Max, `cargo build --release -j 4` of a minimal consumer
binary from a clean target, best wall of three / rustc CPU seconds;
sizes from the same builds):

| Selection | Clean release build (wall / CPU) | `.rlib` | Linked binary (stripped) |
|---|---|---|---|
| default (`decoder` + `encoder` + `registry`, builds `oxideav-core` too), decode + encode | 20.2 s / 51.4 s | 12.6 MiB | 2.56 MiB (2.20 MiB) |
| `decoder` + `encoder`, decode + encode | 16.6 s / 40.7 s | 12.4 MiB | 2.56 MiB (2.20 MiB) |
| `decoder`, decodes an IVF file | **6.7 s / 18.0 s** | **7.1 MiB** | 1.59 MiB (1.36 MiB) |
| `encoder`, encodes a key frame | 10.9 s / 30.6 s | 10.1 MiB | 1.77 MiB (1.51 MiB) |

The linker already dropped the unused half from a binary — the same
decode-only program against the default features links to 1.59 MiB as
well (encode-only: 1.81 MiB) — so the saving is in what is compiled:
a decoder-only build takes 60 % less wall time and 56 % less compiler
CPU than both halves and its `.rlib` is 43 % smaller; an encoder-only
build saves 34 % wall / 25 % CPU and 19 % of the `.rlib`.

## Status

Clean-room rebuild in progress. The bitstream-syntax and header layers
are broadly complete (OBU framing, sequence header, full
uncompressed-frame-header syntax tree, tile info), and — as of r390 —
**every stream in the independent conformance corpus (16 of 16)
decodes to pixels byte-identical to a third-party decoder's output**:
the full intra surface, KEY + P inter, multi-frame GOPs with
`show_existing_frame`, and 10/12-bit Professional-profile 4:2:2. On
top of the r387 inter driver, r390 lands the cross-frame session
state: §8.3.1 `load_cdfs` / §7.20 `save_cdfs` / §8.4
`frame_end_update_cdf` forwarding with the §6.8.21 counter reset,
§7.9 `motion_field_estimation` over §7.19/§7.20-stored motion fields,
§5.9.2 `load_previous()` (loop-filter delta + `PrevGmParams`
forwarding), §5.9.22 skip-mode (`SkipModeFrame[]` derivation +
walker threading), the §7.21 KEY-frame `show_existing_frame` reload,
and the 10/12-bit output surface. Three decode bugs fell out of the
corpus work: the missing §5.11.5 inter `YModes[]` grid-fill (whose
absence starved §7.10.2.8 `has_newmv` and desynchronised the
arithmetic decoder on NEWMV-adjacent blocks), forwarding CDF symbol
counts that §6.8.21 says restart at zero, and a double-subsampled
§7.11.3.5 chroma-warp clamp.

r394 grows the corpus to **26 byte-exact streams** and closes four
subsystems: (1) §7.12.3 **quantizer-matrix** dequantization — the
§5.9.2 `SegQMLevel[ plane ][ segmentId ]` derivation feeds the
long-landed §9.5.3 table arm on real streams (intra + inter GOPs at
matrix levels 0/1/4); (2) **segmentation-enabled inter frames** — the
§5.11.14 `seg_feature_active` gates are derived per block at the
block's own `segment_id` from the FeatureEnabled/FeatureData tables,
§5.11.19 `predictedSegmentId` is the real §5.11.21 `get_segment_id()`
over `PrevSegmentIds` (§7.20 `SavedSegmentIds` per slot + §5.9.2
`load_previous_segment_ids()`), and §5.9.14 `segmentation_update_data
== 0` reloads the primary reference's saved feature tables
(cyclic-refresh GOPs incl. a `segmentation_temporal_update` frame
decode byte-exact); (3) the §8.3.2 `compound_idx` **distance context**
is per block (`fwd == bck` over the block's own reference pair —
`InterFrameContext` carries `order_hints`, retiring the frame-scope
`dist_equal` bool); (4) four §7.11.3 fixes caught against
highest-effort encoder streams — the frame walk's swapped
per-direction interpolation-filter slots (§7.11.3.4 reads slot 1
horizontally, slot 0 vertically), candidate-cell filters on the
§5.11.33 sub-8×8 chroma stitch and §7.11.3.9 OBMC overlap bands,
`ObmcNeighbour::axis_pos4` (a skipped intra candidate advances the
§7.11.3.9 walk without producing an overlap, so band positions are
not re-derivable from the qualifying list), and clipped `CurrFrame`
stitches for §5.11.4 bottom/right-edge overhanging inter blocks.

r405 lands scaled-reference motion compensation (references of a
DIFFERENT resolution through the §7.11.3.3 scaling process, luma-unit
dimension contract), §7.11.3.1 intra-block-copy prediction, the
§5.11.2/§5.11.7 `ReadDeltas` delta-q lifecycle, and the SIMPLE-GLOBALMV
global-warp arm — 32 streams pinned. r408 closes three
spec-conformance root causes found against textured (mandelbrot /
testsrc) GOP sweeps: (1) the §7.10.2.12 extra-search single-pred tail —
`RefStackMv[ idx ][ 0 ] = GlobalMvs[ 0 ]` for `idx = NumMvFound..2`
without incrementing `NumMvFound` — was omitted entirely, so every
NEARESTMV/NEARMV block with an empty ref-MV stack on a global-motion
frame (top-edge blocks of zooming content) predicted a zero MV instead
of the warp-projected global MV; (2) §7.11.3.5 block-warp rounding uses
the §3 PLAIN `Round2` for `offs` / `intermediate` / `pred` — the
previous `Round2Signed` picked the adjacent warp-filter phase whenever
the shear walked `sx` negative, leaving isolated ±1 sample diffs on
compound GLOBAL_GLOBALMV blocks that propagated through the reference
chain; (3) §5.11.27 `is_scaled( refFrame )` divides by the CODED
`FrameWidth`/`FrameHeight` per the spec body, so a superres inter
frame's references are correctly "scaled" even though every upscaled
extent matches — the upscaled-vs-upscaled shortcut desynchronised the
arithmetic decoder (`motion_mode` read where the encoder wrote
`use_obmc`) on the first superres inter frame. With all three fixed,
full-superres GOPs (every frame coded at denominator 12 with loop
restoration at the §7.17 upscaled extent), resize-mode GOPs, and
default alt-ref-pyramid GOPs over textured content decode byte-exact —
a 54-config black-box encoder sweep (superres fixed/random, resize
fixed/random, global-motion on/off, order-hint off, cq 0-50, cpu-used
1-6, 10/12-bit, 4:4:4 / 4:2:2 / monochrome, screen content + intrabc,
128×128 superblocks, 2×2 tiles, error-resilient, S-frames, film grain,
arnr, three synthetic sources) passes with zero mismatches. The sweep
uncovered and r408 fixed four more root causes: §5.11.2
`clear_above_context()` at every tile entry (multi-tile-ROW frames
desynced their second tile row's coefficient contexts), the
§7.11.3.1 `useWarp = 2` arm on the INTER HALF of inter-intra blends
(GLOBALMV interintra leaves translated where the spec warps), §7.20
film-grain forwarding (`save_grain_params` / the §5.9.30
`update_grain == 0` predicted load / grain on `show_existing_frame`
outputs), and the §7.11.5 CfL luma TU-overhang store (spec
`CurrFrame[ 0 ]` extends past the mi grid; the `MaxLumaW` clamp reads
it). 39 streams pinned.

### Conformance-validated decode (r384 intra, r387 inter, r390 session state, r394 QM / segmentation / edge cases)

`decoder::decode_av1_spec(ivf_bytes) -> Vec<SpecFrame>` is the
spec-faithful frame driver: IVF + §7.5 OBU walk (including the combined
§5.10 `OBU_FRAME`), §5.9 header-derived state, per-tile §8.2.2/§8.3.1
symbol-decoder + CDF init (with the q-context coefficient-CDF slice),
the §5.11.2 `decode_tile` superblock loop (with the §5.11.57 `read_lr`
interleave and per-tile `begin_tile` resets), and the full §7.4
post-pass chain on mi-grid-padded planes — §7.14 deblock (gated on
nonzero luma filter levels), §7.15 CDEF, §7.16 superres upscaling of
both the CDEF output and the post-deblock frame, §7.17 loop restoration
(Wiener / self-guided / switchable), the §7.18.2 crop, and §7.18.3 film
grain. `tests/fixture_conformance.rs` pins 57 streams byte-exact against
independent-decoder output (the 16-stream corpus staged under
`docs/video/av1/fixtures/` plus 10 r394 validator-produced streams —
QM intra/inter, dual-filter + OBMC, jnt-comp pyramids, cyclic-refresh
segmentation, a segmentation+QM+jnt composition, bottom-edge
overhang; encoder and decoder used as opaque black-box tools): the full
intra feature surface — lossy quant at every coded TX size (including
the 64-wide compact-`tw` dequant layout), lossless WHT, palette (luma +
chroma, in-walk §5.11.35 `predict_palette`), CfL, filter-intra,
directional prediction including V/H-with-angle-delta and the
§7.11.2.9-12 edge filter + upsample pre-pass, monochrome, 128×128
superblocks, multi-superblock and multi-tile frames, film grain,
superres on a non-mi-aligned width — plus the inter surface: GLOBALMV
and NEWMV motion (mv-stack prediction, `drl_mode`, §5.11.32 mv
coding), var-tx trees with TX_SET_INTER_1/2/3 transform types,
SIMPLE / OBMC / LOCALWARP motion modes (§7.11.3.8 least-squares fit +
§7.11.3.5 warp filter on luma AND ≥8×8 chroma), compound references,
skip-mode blocks, primary-ref CDF forwarding across a 29-header GOP,
§7.9 temporal MV projection, `show_existing_frame` replays (including
the §7.21 KEY reload), and 10/12-bit 4:2:2 output (`yuv422p1{0,2}le`
little-endian packing).

The r384 conformance debugging also fixed five spec deviations that
encoder-mirror round-trips could never catch (both sides shared the
same deviation): the §5.11.39 `all_zero`-before-`transform_type` read
order (encoder writer reordered in lockstep), the §7.12.3
`Quant[i*tw+j]` compact layout for 64-wide transforms, the §7.4 rule
that zero luma filter levels skip deblocking entirely, the
§7.11.2.1 rule that V_PRED / H_PRED with a non-zero angle delta run the
full directional process, and the §5.11.49 palette-cache left gate at a
mid-frame tile's first column.

The **full inter decoder** is reachable through the runtime codec
registry (r394): `register` installs an `oxideav_core::Decoder` factory
for codec id `av1` and claims the container identifiers an AV1
elementary stream is carried under — the ISOBMFF sample entry `av01` /
IVF FourCC `AV01` and the Matroska / WebM Codec ID `V_AV1`. The wrapper
bridges `decoder::SpecDecodeSession`, which owns the cross-packet
session state (§7.20 reference store, cached sequence header, per-slot
CDF / motion-field / segment-id state), and accepts BOTH packet
framings: a whole IVF buffer (`DKIF` magic) or one §7.5 temporal unit
per packet (the Matroska / ISOBMFF sample framing) — a KEY + INTER GOP
split one-TU-per-packet decodes byte-identical to the same bytes in one
buffer. As of r409 the historical direct API reaches **full parity
with the spec driver**: `decode_av1` tries the encoder-mirror path
first (this crate's own constrained non-conformant intra streams keep
their bit-exact round-trip and historical `Frame` shapes), then falls
back to `decoder::decode_av1_spec` for everything else, surfacing each
shown frame as `Frame::Spec(SpecFrame)`. Per-fixture parity assertions
pin public-API output == spec-driver output across the whole 44-stream
conformance corpus.

### What parses

- **OBU bytestream** (§5.2/§5.3) — low-overhead and length-delimited
  framing, `obu_type` / extension / `temporal_id` / `spatial_id` /
  `obu_size`, LEB128 sizes, per-unit payload slices.
- **Sequence header OBU** (§5.5) — `sequence_header_obu`,
  `color_config`, `timing_info`, `decoder_model_info`,
  `operating_parameters_info`, surfaced as a typed `SequenceHeader`.
- **Uncompressed frame header** (§5.9) — the full intra-path syntax
  tree: frame/render size + superres, tile info, quantization,
  segmentation, delta-Q / delta-LF, loop filter, CDEF, loop
  restoration, TX mode, global motion, skip-mode, and film-grain
  parameter blocks.

### What decodes / encodes (intra pixel pipeline)

(HISTORICAL until r428 — the encoder-mirror surface described in this
section's first paragraph was retired in r428: the mirror emit arms,
`decode_av1`'s mirror-acceptance arm, and the historical `Frame`
variants are gone; `decode_av1` rides the spec-faithful driver
exclusively and `encode_av1` has been conformance-grade since r409.
The reconstruction-layer notes below describe decoder modules that
remain fully live.) The retired constrained intra-only profile
covered:

- 4:2:0 8-bit YUV or 8-bit monochrome.
- Intra-only key frames, single tile per frame.
- The 13-mode `INTRA_MODES` luma set plus chroma-from-luma
  (`UV_CFL_PRED`) on the chroma path.
- Palette-coded intra blocks: the §5.11.46 palette-colour reads,
  §5.11.49 `palette_tokens` colour-index map, §7.11.4 per-TU
  `predict_palette` leaf, and the §5.11.35 per-block walker bridge
  (`reconstruct_palette_block_into_curr_frame`) that drives the leaf
  across a block's transform-block grid into `CurrFrame[plane]`.
- Lossless arm (`base_q_idx == 0`, inverse WHT, bit-exact
  encode/decode round-trip) and a lossy inverse-DCT arm
  (`base_q_idx > 0`, encoder/decoder self-consistency).
- In-loop / post passes (loop filter, CDEF, loop restoration) are
  present as modules; on the lossless intra dyn parameter set they are
  no-ops (`loop_filter_level = 0`, `enable_cdef = 0`,
  `enable_restoration = 0`).
- §7.16 **superres** and §7.18.3 **film-grain synthesis** are wired into
  the public dynamic-extent decode path (`decode_frame_dyn` /
  `decode_frame_dyn_y`), running in §7.4 decode order (superres before
  film grain). Both gate on the parsed frame header: `use_superres == 0`
  / `apply_grain == 0` (every encoder-produced fixture) make the passes
  verbatim no-ops, preserving byte-for-byte parity; when active, superres
  upscales each plane horizontally to `upscaled_width` and film grain
  blends §7.18.3 noise into the (post-superres) planes in place.

The inter-prediction reconstruction layer covers the §7.11.3.1 single-
reference translational (SIMPLE), compound (AVERAGE / DISTANCE / WEDGE /
DIFFWTD), and inter-intra arms, plus the §7.11.3.5 **warped-motion**
(LOCALWARP `useWarp == 1` / GLOBAL_GLOBALMV `useWarp == 2`) arm —
`reconstruct_inter_block_warp` and its `PartitionWalker` bridge
(`reconstruct_inter_block_warp_into_curr_frame`) drive `block_warp` into
`CurrFrame[plane]`, and the §5.11.33 frame walk dispatches a decoded
`motion_mode == WARPED_CAUSAL` leaf to the warp path (via the opt-in
`InterModeInfoGrid.warp` context). §7.11.3.9-10 **OBMC** (overlapped
block motion compensation) now also has a reconstruction-surface entry:
`reconstruct_inter_block_obmc` and its `PartitionWalker` bridge
(`reconstruct_inter_block_obmc_into_curr_frame`) drive a decoded
`motion_mode == OBMC` leaf — the block's own §7.11.3.1 prediction plus
the §7.11.3.9 above/left neighbour walk's §7.11.3.10 overlap-blend
contributions — into `CurrFrame[plane]` from a caller-resolved
`ObmcParams` neighbour bundle, the OBMC counterpart of the per-block warp
bridge. As of r378 the §5.11.33 frame walk **dispatches OBMC leaves
automatically**, as it already does for warp: `InterModeInfoGrid` carries
an opt-in `obmc` context (`GridObmcContext`), and `reconstruct_inter_frame`'s
single-reference arm routes a leaf whose per-cell `motion_modes` ordinal is
`OBMC` through a frame-walk `obmc_dispatch_leaf` helper. That helper runs
the §7.11.3.9 outer `(x4, y4, step4, nLimit)` neighbour scan against the
grid's own `mi_sizes` / `ref_frames` / `mvs` slices (above candidate
`(MiRow - 1, x4 | 1)`, left candidate `(y4 | 1, MiCol - 1)`, keeping
`RefFrames[cand][0] > INTRA_FRAME` candidates), resolves each kept
neighbour's MV + per-plane reference buffer into an `ObmcNeighbour`, and
drives `reconstruct_inter_block_obmc` per plane — so a real OBMC leaf
decoded from a bitstream reconstructs its overlap blend end-to-end. The
walker bridge (`reconstruct_inter_frame_into_curr_frame`) threads the
`obmc` context from the walker's persisted `motion_modes` grid plus per-cell
`AvailU` / `AvailL` derived from the tile geometry.

The **encoder** now has a single-reference (P-frame) inter pixel pipeline
(`encoder::inter_predict`). The intra dyn driver builds a leaf's
reconstruction as `recon = pred + Q^-1(Q(T(input - pred)))` where `pred`
is the §7.11.2 intra prediction; the inter arm differs in exactly one
place — `pred` is the §7.11.3.1 motion-compensated reference. The
encode-side primitives supply that one difference and share every
downstream stage verbatim: `predict_inter_block_single` takes the
prediction straight from the **decoder's** `reconstruct_inter_block`, so
the prediction the encoder codes its residual against is bit-identical to
what the decoder reproduces from the same `(RefFrame[0], Mv)` — there is
no second prediction implementation. `encode_inter_block_residual_4x4` is
the §5.11.39 TX_4X4 residual leaf (forward transform + quantize on the
lossless-WHT / lossy-DCT_DCT arm, the matching dequant + inverse, and the
`recon = Clip1(pred + inv_residual)` stitch). Motion estimation is a
deterministic SAD search: `estimate_motion_4x4_full_search` over an
integer-pel window, then `estimate_motion_4x4_subpel` refines through the
half/quarter/eighth-pel MV grid the interpolation filter supports
(steepest-descent diamond, strict-improvement acceptance). Frame-scope
entries `encode_inter_frame_y` / `encode_inter_frame_y_opt` (luma) and
`encode_inter_frame_yuv` (4:2:0; each chroma 4×4 reuses the collocated
luma MV `cand = (mi >> sub) << sub` through the chroma arm so the
§7.11.3.2 chroma MV scaling matches the decoder) produce the per-cell
motion field + running reconstruction. The round-trip is verified
end-to-end against the decoder: feeding the encoder's motion field into
the **independent** `reconstruct_inter_frame` frame walk reproduces the
exact MC prediction the encoder coded against (integer-pel, sub-pel, and
3-plane chroma), and the lossless arm reconstructs every plane
byte-for-byte.

The spec-faithful §5.11 syntax walker (`PartitionWalker`, separate from
the encoder-mirror pixel driver above) now reconstructs **intra pixels**
end-to-end from a real bitstream: every intra transform block runs the
§7.11.2.1 general intra prediction (`predict_intra_into_curr_frame` —
DC / V / H / PAETH / SMOOTH{,_V,_H} / directional, deriving the
`AboveRow[]` / `LeftCol[]` neighbours from the already-reconstructed
`CurrFrame[plane]`) ahead of the §5.11.39 coefficient read + §7.12.3
dequant + §7.13 inverse transform + step-3 residual merge, realising the
§5.11.35 `reconstruct()` body `CurrFrame = Clip1(pred + residual)`. The
new §5.11.2 `decode_tile_syntax` superblock loop drives this across a
whole tile, so after the walk the per-plane `curr_frame` buffers hold
the reconstructed intra tile (pre loop-filter / CDEF / loop-restoration
post passes). As of r363 the **directional** modes additionally run the
§7.11.2.4 step-4 edge pre-pass — the §7.11.2.7 filter corner, the
§7.11.2.9/§7.11.2.12 intra edge filter, and the §7.11.2.10/§7.11.2.11
intra edge upsample — applied to `AboveRow[]` / `LeftCol[]` before the
directional kernel projects them, gated on the frame's
`enable_intra_edge_filter` and the §7.11.2.8 `get_filter_type`
neighbour smooth-mode check. Both planes are covered: the luma check
reads the §6.10.4 `YModes[]` grid; the chroma check reads the §5.11.22
`UVModes[]` grid (now stamped per-block) at the §7.11.2.8 sub-sampled
neighbour coordinates. As of r367 the **chroma-from-luma (CfL)** AC
contribution is also wired: a `UV_CFL_PRED` chroma TU writes the §7.11.2
`DC_PRED` base, then `predict_chroma_from_luma_into_curr_frame` (§7.11.5)
layers the reconstructed-luma high frequencies on top — subsampling
`CurrFrame[0]` into `L[i][j]` with 3 fractional bits, deriving `lumaAvg`,
and rewriting each sample as `Clip1(dc + Round2Signed(CflAlpha{U,V} *
(L - lumaAvg), 6))`, clamped to the §5.11.35 `MaxLumaW` / `MaxLumaH`
per-luma-TU extent (now tracked on the walker). The §5.11.45-decoded
signed alphas thread onto `ResidualContext`, so CfL blocks reconstruct
their full DC + luma-AC prediction rather than DC-only. Also as of r367
the §7.11.2.3 **recursive intra (filter-intra)** luma arm is wired: a
`use_filter_intra == 1` block routes its luma plane through
`predict_intra_recursive` (the §3 `Intra_Filter_Taps` 7-tap kernel + the
`Round2Signed(.., INTRA_FILTER_SCALE_BITS)` per-`4×2`-sub-block walk) as
the §7.11.2.1 first dispatch arm, reusing the head-extended edge
buffers; such blocks now stay on the intra reconstruction path rather
than being skipped. IntraBC and the lossy-quant post-pass chain remain
follow-ups before this path produces validated bit-exact keyframe
pixels.

The §5.11 walker now also reconstructs **inter pixels** at frame scope:
the §5.11.18 → §5.11.23 → §5.11.31 inter-syntax cascade stamps each
single-reference leaf's `IsInters[]` / `RefFrames[]` / `Mvs[]` /
`InterpFilters[]` / `MiSizes[]` grids during the syntax walk, and the new
`reconstruct_inter_frame_into_curr_frame` `PartitionWalker` bridge reads
those grids back out and drives every single-reference translational
(SIMPLE, `RefFrame[1] == NONE`) leaf through the shared
`reconstruct_inter_frame` walk, stitching each leaf's §7.11.3.1
motion-compensated (8-tap sub-pel) prediction into `CurrFrame[plane]`
against a caller-supplied §7.11.3.3 reference-frame store. This closes
the §5.11.33 frame walk on the single-ref path — a real single-reference
inter leaf decoded from a bitstream (the seg-globalmv `GLOBALMV` arm)
reconstructs to validated pixels end-to-end, and multi-leaf frames with
distinct per-leaf sub-pel MVs reconstruct leaf-by-leaf matching the
per-block driver. As of r359 the §5.11.23 inter cascade also stamps the
§5.11.29 / §5.11.28 / §5.11.27 **side-data grids** (`compound_types`,
`compound_wedge_{indices,signs}`, `compound_mask_types`,
`interintra_modes`, `wedge_interintras`, `interintra_wedge_indices`,
`motion_modes`) over each leaf's `bh4 × bw4` footprint, and the frame
bridge feeds them into the `InterModeInfoGrid` — so the frame walk now
dispatches **compound** (AVERAGE / DISTANCE / WEDGE / DIFFWTD) and
**inter-intra** leaves automatically through their §7.11.3 combine arms,
not translationally. The COMPOUND_DISTANCE (`enable_jnt_comp`) arm reads
its §7.11.3.15 order-hint context through the new
`reconstruct_inter_frame_into_curr_frame_with_order_hints` entry (the
no-hint entry delegates with the identity-zero context, correct for
frames with no distance-weighted compound leaves). Warped-causal leaves
remain on the opt-in `InterModeInfoGrid.warp` per-block context; threading
the LOCALWARP fit grid into the frame walk plus reference-frame buffer
management across a GOP remain the follow-ups toward a full inter AV1
frame.

The §5.11 walker also drives the **in-loop filter chain** at frame
scope, in the §7.4 decode order, straight from its persisted decode
grids — no separate filter-state mirror. `loop_filter_frame_from_grid`
(§7.14 deblock) wires the per-mi `Skips[]` / `RefFrames[][][0]` /
`YModes[]` / `SegmentIds[]` / `TxSizes[]` / `InterTxSizes[]` /
`MiSizes[]` grids into the §7.14 edge driver, reconstructing the
§7.14.2 `LoopfilterTxSizes` lookup on the fly (per-mi luma transform
for plane 0, the §5.11.37 `get_tx_size` chroma mapping for planes 1/2);
`cdef_frame_from_idx` (§7.15) and `loop_restore_frame_from_grid`
(§7.17) follow on the `cdef_idx[]` / §5.11.58 unit grids. An
integration test composes all three over one reconstructed
`CurrFrame[plane]` in order (deblock → CDEF → loop-restoration),
verifying the buffer plumbing and the identity case on a flat field.
As of r378 the §7.14.4 `DeltaLFs` term is bridged for **both**
`delta_lf_present` cases: the walker persists a per-mi `DeltaLFs[][][]`
grid (`delta_lfs`), stamped from the §5.11.13 accumulator over each
decoded block's footprint at `decode_delta_lf` (and in the encoder-mirror
`stamp_encoder_block_syntax`). `loop_filter_frame_from_grid` reads it via
`delta_lf_at` with the §7.14.4 `delta_lf_multi` slot indexing, so the
`delta_lf_present == 1` path now deblocks with the correct per-mi strength
rather than refusing.

The public `encode_av1` entry is, as of r409, the conformance-grade
KEY-frame encoder (`[8, 4096]`-per-axis lossless as of r410; see the
"Conformance-grade encoding" section above). Lossy quant is on
`encoder::encode_key_frame_yuv420_with_q`; monochrome and the
historical mirror drivers stay on the crate-public `encoder::*`
entries. Streams outside the supported scope return a typed `Error`
(commonly `Error::PartitionWalkOutOfRange`).

### Conformance-grade encoding (r409, generalised r410; every §6.4.1 format pairing r427)

`encoder::encode_key_frame_yuv420{,_with_q}` is the
**conformance-grade** encode path: it emits real §5.11 keyframe syntax
through the spec-faithful write side (§5.11.7 `intra_frame_mode_info`
with the neighbour-CDF `intra_frame_y_mode`, §5.11.22 `uv_mode` +
§5.11.45 CFL alphas, §5.11.34 per-TU residual with live §8.3.2
contexts), assembled as IVF → TD + SH + the combined §5.10 `OBU_FRAME`.
r427: the general-format siblings `encoder::encode_key_frame_yuv{,_with_q}`,
`encode_gop_yuv{,_with_q}`, `encode_pyramid_gop_yuv_with_q` and
`encode_adaptive_gop_yuv_with_q` take a `YuvFrame` (`u16` planes +
`bit_depth` + `ChromaFormat`) at **every §6.4.1 (bit depth, chroma
format) pairing** — 8/10/12-bit × 4:2:0 / 4:2:2 / 4:4:4 / monochrome —
with per-pairing §6.4.1 `seq_profile` election and §5.5.2
`color_config` synthesis; the whole encoder pixel pipeline (recon,
reference stores, motion search, CfL, quantiser rows, λ) runs at the
stream depth, the §5.11.38 4:2:2 partition-admissibility rule gates
the RD ladders, and the historical 8-bit 4:2:0 entries route through
the same core byte-identically. 12/12 pairings round-trip KEY + inter
through the in-tree spec driver; the 24-stream matrix (one KEY + one
GOP per pairing) decodes byte-identical in three independent
black-box reference decoders (72/72), and the 22 non-8-bit-4:2:0
streams are pinned in the conformance corpus.
Scope (r410): dims multiples of 8 in [8, 4096] per axis
(multi-superblock beyond 64), **full square partition-tree RD search**
— every in-frame node from BLOCK_64X64 down to BLOCK_8X8 trial-encoded
leaf-vs-split with region/state snapshot-restore (frame-edge nodes take
the §5.11.4 forced-split arms) — **all 13 §6.10.x intra modes** on both
pickers (the directional D-modes run §7.11.2.4 against §7.11.2.1
neighbours built with the real `haveAboveRight`/`haveBelowLeft`
availability off an encoder-side §6.10.3 `BlockDecoded[]` mirror, plus
a full §5.11.42/§5.11.43 `-3..=3` angle-delta search), chroma CFL over
an (αU, αV) grid at any TU size (general §7.11.5 kernel with the
`MaxLumaW/H` clamps; the §8.3.2 lossless-arm `cfl_allowed` gate is
honoured), **TX_MODE_SELECT** on the lossy arm — each leaf's luma
TU grid RD-searched down the §5.11.15 `Split_Tx_Size` ladder from
`Max_Tx_Size_Rect` (TX_4X4…TX_64X64, the 64-wide sizes emitting the
§7.12.3 compact-`tw` coefficient layout; chroma rides §5.11.38
`get_tx_size`, TX_4X4…TX_32X32), a **§5.11.47 per-TU luma
transform-type RD search** over the full §5.11.48 intra sets
(ADST/IDTX/V_DCT/H_DCT arms live), and **§5.11.24 filter-intra** (the
five §7.11.2.3 recursive modes on eligible ≤32×32 blocks). Lossless WHT arm (`q = 0`: decode ==
input bit-exact) and lossy DCT arm at any `base_q_idx` in 1..=255
(decode == encoder reconstruction bit-exact). Validated four ways: the
in-tree spec driver and THREE independent reference decoders (run as
black-box binaries) all produce byte-identical output on a 310-stream
matrix (12 geometries incl. 512×8 / 8×512 extremes and 1280×720 × q ∈
{0, 20, 50, 100, 160, 255} × gradient / noise / mixed /
diagonal-stripe / sharp-stripe content; 1080p and 4K spot-validated);
five self-encoded streams are pinned in the conformance corpus (44
total). Encoder-side conformance root causes found across the two
rounds: §5.3.4 `trailing_bits` placed bit-precisely by the OBU body
writers, the §8.2.4 arithmetic-coder termination
(`SymbolWriter::finish` lands the trailing one-bit exactly at
`trailingBitPosition`), and the §8.3.2 lossless-arm `cfl_allowed`
derivation (subsampled chroma residual must be 4×4 — the lossy
`Max(w,h) <= 32` arm does not apply).

### Conformance-grade inter P-frame GOPs (r411)

`encoder::encode_gop_yuv420{,_with_q}` extends the keyframe driver
into a **conformant KEY + P GOP encoder**: each INTER P-frame predicts
from the previous frame's reconstruction (single reference LAST_FRAME,
every §7.20 slot refreshed per frame) through the REAL §5.11.18
`inter_frame_mode_info()` syntax — the new r411 write arm of
`write_partition_tree_syntax` (§5.11.18 prologue with mirror-derived
§8.3.2 contexts, the §5.11.25 reference cascade, §7.10.2
`find_mv_stack` against the write mirror, the §5.11.24 single-pred
mode cascade + drl loop + §5.11.31 MV write, and the §5.11.22
intra-in-inter composite). P-frame headers ride §5.9.2
`error_resilient_mode` (`PRIMARY_REF_NONE`, per-frame default CDFs),
identity §5.9.24 global motion, `EIGHTTAP`, quarter-pel MVs and no
order hints. The RD search (BLOCK_64X64 down to a BLOCK_8X8 P-frame
leaf floor) trials an INTER leaf — integer motion search plus
half/quarter-pel refinement scored through the decoder's OWN §7.11.3
leaf driver, coding `NEWMV` or zero-vector `GLOBALMV` — against a
§5.11.22 INTRA leaf and the recursive split; inter leaves RD-select a
uniform §5.11.17 `txfm_split` depth (TUs coded in §5.11.36
transform-tree quadtree order) and run the §5.11.47 transform-type
search over the full §5.11.48 INTER sets (all 16 types at 4×4/8×8,
FLIPADST family included via the §7.12.3 step-3 destination remap)
with the §5.11.40 chroma inheritance; `skip = 1` on pred-exact leaves.
Validated four ways: the spec driver and THREE independent reference
decoders decode a 45-config GOP sweep (5 geometries × q ∈ {0, 30, 50,
100, 160, 255} × moving / static / content-cut / noise / half-pel
content + an 8-frame P-chain) byte-identical to the encoder's
per-frame reconstruction — lossless GOPs equal the input exactly.
Three self-encoded GOP streams are pinned in the conformance corpus
(47 total).

### Inter encoder: modes, filters, rect partitions, compound (r412)

r412 works the r411 follow-up ladder to exhaustion. (1)
**NEARESTMV / NEARMV mode selection** through a snapshotable
driver-side §7.10.2 MV-prediction mirror: the RD search owns a
`PartitionWalker` twin of the write-pass mirror (committed leaves
stamped, trials rolled back via a rect snapshot of every stamped
grid), so each leaf trials the full §5.11.24 candidate set — NEWMV at
the searched vector with the `drl_mode` index minimising the §5.11.32
difference bits, NEARESTMV / drl-reachable NEARMV slots straight from
the stack (no MV bits), GLOBALMV at the §7.10.2.1 derivation. (2)
**SWITCHABLE interpolation filters**: `is_filter_switchable = 1`
headers, the per-leaf §5.11.x `interp_filter` S() against the §8.3.2
neighbour ctx, and a per-leaf EIGHTTAP / SMOOTH / SHARP distortion
search through the decoder's own §7.11.3.4 kernel. (3) **HORZ / VERT
rectangular partitions**: `SyntaxNode::{Horz,Vert}` write dispatch +
the whole inter leaf pipeline generalised to rectangular blocks (rect
`Max_Tx_Size_Rect` transforms with the SPLIT-aware §5.11.36/§5.11.17
recursion — 2 children per rect split). (4) **Two-slot reference
rotation + per-block LAST/GOLDEN selection**: frame `k` refreshes
§7.20 slot `(k-1) & 1` with explicit `ref_frame_idx[]`, and the
candidate ladder runs per reference (a flash GOP provably selects
GOLDEN). (5) **COMPOUND_AVERAGE two-reference prediction**:
`reference_select = 1`, the §5.11.25 unidirectional { LAST, GOLDEN }
cascade, compound modes NEAREST_NEARESTMV / NEAR_NEARMV /
GLOBAL_GLOBALMV / NEW_NEWMV with both §5.11.31 MV lists
§5.11.26-checked, and the bit-silent §5.11.29 COMPOUND_AVERAGE
derivation. Validated four ways per feature: dedicated
selection-proving unit tests, the decode-walker syntax round trips,
a 66-config black-box sweep (moving / static / cut / noise / band /
flash / blend content, 5 geometries, q 0-255) byte-exact in THREE
independent reference decoders, and three more self-encoded streams
pinned in the conformance corpus (50 total).

### Inter encoder: order hints, skip mode, segmentation, EXT partitions, temporal MVs (r413)

r413 works the r412 follow-up ladder further down. (1) **Order
hints**: every encoded sequence header carries `enable_order_hint`
(`OrderHintBits = 7`); the §5.9.2 error-resilient `ref_order_hint[]`
block round-trips the TRUE per-slot stored hints through the new
`FrameHeader::ref_order_hints`. (2) **Skip-mode P-frames**: the
§5.9.22 `skip_mode_params()` write twin derives `skipModeAllowed`
from real reference state (also fixing a latent phantom-bit desync in
the pre-r413 writer), and every >= 8×8 inter leaf RD-trials the
§5.11.10 `skip_mode = 1` pure-derivation block — ONE S() coding a
compound NEAREST_NEARESTMV over `SkipModeFrame[]` with no residual
(static content provably selects it). (3) **SEG_LVL_ALT_Q
segmentation** (`encode_gop_yuv420_with_q_seg`): §5.9.14 feature
tables per P-frame header, the §5.11.19/§5.11.20 spatial segment map
with the bit-silent skip-leaf `pred` inheritance, and per-segment
residual quantisation through a deterministic luma-activity policy.
(4) **EXT-alphabet partitions**: `SyntaxNode` + write dispatch +
RD trials for HORZ_A / HORZ_B / VERT_A / VERT_B T-shapes and
HORZ_4 / VERT_4 four-strip shapes (tri-motion content provably
selects a T-shape). (5) **`use_ref_frame_mvs = 1` P-frames**: the
§7.9 motion-field estimation moves into a shared core
(`inter_pred::motion_field_estimation_core`) the decode driver and
the encoder's write mirror both run — the encoder keeps its own §7.20
motion-field store (§7.19-filtered committed mirror grids per
rotation slot) so the §7.10.2.5 temporal scan sees identical
candidates at search, write and decode time; headers drop error
resilience (coded `primary_ref_frame = PRIMARY_REF_NONE`). Validated
per feature by selection-proving unit tests, a 230-config black-box
sweep (5 geometries × 6 q × 7 contents + 20 segmentation configs)
byte-exact in THREE independent reference decoders, and three more
self-encoded streams pinned in the conformance corpus (53 total).

### Inter encoder: B-pyramid GOPs + masked compound (r415)

r415 lands the backward-reference arc. **B-pyramid GOPs**
(`encoder::encode_pyramid_gop_yuv420{,_with_q}`): each mini-GOP of up
to four frames codes OUT OF ORDER as a two-level pyramid — the last
frame first as a decoded-not-shown ALT reference (`show_frame = 0`,
coded `showable_frame = 1`), the midpoint as a not-shown MID
reference predicting forward (LAST) and backward (BWDREF/ALTREF —
§7.8 sign bias 1, §7.9 bidirectional temporal projection), shown B
frames between the anchors with `{ LAST, BWDREF }` / `{ LAST,
ALTREF }` bidirectional COMPOUND_AVERAGE pairs (the §5.11.25
`BIDIR_COMP_REFERENCE` cascade) and §5.9.22 forward/backward skip
mode, and §5.9.2 `show_existing_frame` short headers at each
not-shown frame's display position. Order-hint-tracked three-slot
§7.20 rotation hands the ALT slot to the next mini-GOP as its anchor;
temporal units follow the "exactly one shown frame per unit"
conformance rule (not-shown frames ride the next shown frame's unit).
**Masked compound**: every sequence header now opens
`enable_masked_compound` — compound leaves code the §5.11.29
`comp_group_idx` cascade and the RD ladder trials all 32
COMPOUND_WEDGE `(index, sign)` pairs plus both COMPOUND_DIFFWTD mask
types through the decoder's own §7.11.3.11/§7.11.3.12 mask blends
(wedge-blend content provably commits WEDGE leaves). Validated by
selection-proving witnesses, spec-driver round trips over GOP
lengths 1-9 × the full content/q matrix, a 30-config pyramid
black-box sweep plus P-GOP re-validation byte-exact in THREE
independent reference decoders, and four more self-encoded streams
pinned in the conformance corpus (57 total).

### Inter encoder: jnt-comp + sub-8×8 leaves (r416)

r416 works the r415 follow-up ladder. **Jnt-comp** (§7.11.3.15
distance-weighted compound): every sequence header now opens
`enable_jnt_comp` — compound leaves code the §5.11.29 `compound_idx`
S() (per-block §8.3.2 `fwd == bck` order-hint ctx seed, derived
identically at search, write and decode time) and the RD ladder
trials the COMPOUND_DISTANCE blend (`Quant_Dist_Weight` /
`Quant_Dist_Lookup` over the real frame order-hint deltas) against
the coded-AVERAGE arm; distance-blend content provably commits
DISTANCE leaves. **Sub-8×8 inter leaves**: the partition-search floor
drops from BLOCK_8X8 to BLOCK_4X4 — HORZ / VERT at BLOCK_8X8 (8×4 /
4×8), PARTITION_SPLIT to four BLOCK_4X4 leaves, and the 16×4 / 4×16
HORZ_4 / VERT_4 strip alphabet at BLOCK_16X16. Sub-8 leaves are
single-reference per the §5.11.25 `Min( bw4, bh4 ) >= 2` forcing;
residual coding lands the §5.11.34 `HasChroma` gate (the bottom/right
cell of each 2×2 group codes the WHOLE group's chroma at the §5.11.38
plane residual size, predicted through the decoder's own §5.11.33
per-luma-cell chroma tiling). Selection witnesses pin
4×4-checkerboard motion → BLOCK_4X4 SPLIT leaves and 4-row band
motion → HORZ_4 strips + HORZ 8×4 halves. The black-box sweep matrix
gains `fine` / `bands` content kinds; the 30-config pyramid sweep and
all three r416 self-encoded streams decode byte-exact in THREE
independent reference decoders (corpus 60 total).

### Inter encoder: inter-intra blends + sub-8×8 intra leaves (r417)

r417 works the r416 follow-up ladder. **Inter-intra blends**
(§7.11.3.14): every sequence header now opens
`enable_interintra_compound` — single-reference 8×8..32×32 leaves
code the §5.11.28 cascade, and the RD ladder trials all four
§6.10.27 II modes through the §7.11.3.13 smooth intra-variant mask
plus the 16 §7.11.3.11 wedge masks (where `Wedge_Bits > 0`), the
intra half predicted into the search scratch through a
buffer-parameterised split of the decode walker's own §7.11.2 core
(one code path for decode and search — the r416 "missing piece").
Blend content provably commits inter-intra leaves. **Sub-8×8 intra
leaves in inter frames**: BLOCK_4X4 nodes RD-trial the §5.11.22
intra arm against the searched inter leaf, and committed intra
winners stamp `RefFrame[ 0 ] = INTRA_FRAME` into the driver grids so
the §5.11.33 `someUseIntra` chroma arm (whole-region group chroma at
the inter leaf's own MV) fires identically at search and decode
time; mixed-group content provably commits intra 4×4 leaves beside
inter ones. The sweep matrix gains the `iifade` kind; the 30-config
pyramid sweep and both r417 self-encoded streams decode byte-exact
in THREE independent reference decoders (corpus 62 total).

### Screen-content encoding: palette + intra-block-copy search (r418)

r418 builds the SEARCH side of the screen-content tools (the write
arms landed earlier). **§5.11.46 palette election**: every eligible
square leaf (8×8..64×64, fully on-screen) builds palette candidates —
exact colour lists where a block carries ≤ 8 distinct values, and
(new) k-means-clustered quantised palettes beyond that (weighted 1-D
luma / 2-D joint-(U,V) Lloyd with a size-RD pick of `k ∈ 2..=8` and a
density gate `distinct ≤ samples/8`) — and RD-trials every available
combination (luma / chroma / both) at every §5.11.15 TX shape against
the plain intra leaf, on the lossy and the lossless arm, in KEY
frames and (via the shared leaf encoder) intra leaves inside inter
frames. **§5.11.7 intra-block-copy election** (KEY frames): the
§5.9.20 gate opens content-adaptively (duplicate-64×64-tile scan,
§6.10.24-reachability-checked), and eligible leaves RD-trial a
bounded even-offset DV set filtered by a full §6.10.24 `is_mv_valid`
transcription (raster delay + wavefront), coded on the
`use_intrabc = 1` arm with the `is_inter = 1` residual layout.
Selection witnesses prove palette (exact + clustered, luma + chroma,
KEY + P-frame) and intrabc leaves are committed; the sweep matrix
gains the `screen` kind; the 30-config pyramid sweep, 18 ad-hoc
screen/palette/intrabc streams, and both r418 self-encoded pins
decode byte-exact in THREE independent reference decoders (corpus 64
total).

### Inter encoder: motion-mode election + intra tools in inter frames (r419)

r419 closes the remaining inter-tool ELECTION axes. **§5.11.27
motion-mode election**: every inter frame codes
`is_motion_mode_switchable = 1` and `allow_warped_motion = 1` (the
§5.5.2 `enable_warped_motion` sequence gate opens), so every eligible
single-reference leaf codes the `use_obmc` / 3-way `motion_mode` S();
the leaf search trials — after the mode/MV/filter selection — the
§7.11.3.9-10 **OBMC** overlap blend (per codable filter, through the
decoder's own neighbour-scan dispatch over the committed grids) and,
where the arm-B gates open (`NumSamples > 0` on the §7.10.4 scan,
unscaled reference), the §7.11.3.5 **WARPED_CAUSAL** warp with the
§7.11.3.8 least-squares fit (committed only when `setup_shear`-valid;
committed filters collapse to the reader's bit-silent EIGHTTAP per
`needs_interp_filter( )`). The write arm re-derives the reader's full
§5.11.27 cascade from the write mirror
(`has_overlappable_candidates( )`, `find_warp_samples( )` at the
committed post-`assign_mv` vector) and rejects uncodable commitments;
search/write/decode stamp identical `MotionModes[]` grids, and the
§5.11.5 driver grids join the search's snapshot/rollback discipline
(the OBMC neighbour scan reads committed above/left cells through
them). **Filter-intra + CfL inside inter frames**: the intra-leaf arm
rides the shared leaf encoder, and two witnesses prove reachability
end-to-end — a P-frame region constructed as the §7.11.2.3 prediction
of its own decode-time neighbours commits `use_filter_intra = 1`
leaves, and a fresh region whose chroma tracks the subsampled luma AC
commits `UV_CFL_PRED` leaves. Selection witnesses pin sheared motion →
OBMC leaves and zooming motion (a true affine field) → WARPED_CAUSAL
leaves; measured on the witness contents, warp saves 1.4-3.0% bytes
AND gains 0.3-0.4 dB luma PSNR on affine content, OBMC adds ~0.03 dB
at ~equal rate on shear content, and the always-coded motion-mode
S() costs ≈ 0.4% on translational content. The sweep matrix gains the
`shear` / `zoom` kinds; the 30-config pyramid sweep and three r419
self-encoded pins decode byte-exact in THREE independent reference
decoders (corpus 67 total).

### True bit-accounting rate costs: the search-side rate twin (r421)

r421 replaces every RD ladder's heuristic rate proxy with the real
thing. The encoder now carries a **rate twin** — a shadow of the
tile's live write state (the §8.3.1 working CDFs, the §5.11
neighbour-context mirror, the §8.2.6 arithmetic-coder `range`) that
the search runs candidate symbol sequences through WITHOUT emitting,
reading off each candidate's exact fractional bit cost (1/256-bit
fixed point: renormalisation bits plus the `log2(range)` drift,
deterministic integer arithmetic throughout). The twin re-implements
no syntax: pricing and committing run the SAME
`write_partition_tree_syntax` / `write_block_syntax` / partition-arm
functions the emitting pass runs, only with a counting symbol writer
(identical §8.2.6 range trajectory and §8.3 adaptation, no `low`
accumulator) — so it cannot drift from the writer's arm selection,
and the driver asserts the committed twin equals the writer's CDFs +
coder range after every superblock's real emission (an end-to-end
witness additionally pins the summed per-superblock costs to the
emitted tile payload within the §8.2.4 termination slack). Elections
priced with exact bits: KEY — leaf-vs-split partitions, tx-depth
ladder, palette combos, intra-bc; INTER — the full §5.11.4 shape
election (multi-block shapes thread a running fork so later blocks
are searched and validated under their siblings' committed stamps),
inter-vs-intra, skip-mode, depth ladder, and the §5.11.27 motion-mode
election (SIMPLE / OBMC / WARPED_CAUSAL priced through the writer's
own arm derivation against the current adaptive rows). The twin's
write-path validation also surfaced and fixed two search/header
inconsistencies (compound candidates offered without
`reference_select`; filter trials under a non-SWITCHABLE frame
filter). Measured on the committed A/B matrices (heuristic → twin,
same inputs, joint `SSE + λ·bits` objective never worse): 66-config
inter GOP **−3.06% bytes** at −0.05 dB (twin smaller on 62/66);
30-config pyramid **−4.98% bytes** at −0.19 dB (smaller on 27/30);
315-config intra +0.41% bytes for **+0.15 dB** mean PSNR (smaller on
159/315 — the byte regressions pair with outsized PSNR gains, e.g.
+4.1 dB on q200 noise). The r419 OBMC-at-q60 flag re-judged: on
q60 shear content the twin saves 2.9% bytes AND gains 0.13 dB, and
the OBMC selection witness still commits OBMC leaves under exact
costs. The pre-r421 heuristics stay selectable through hidden
`*_rate_model` entry points as the measurement baseline
(`tests/rate_twin_ab.rs`, env-gated full measurement + always-on
conformance A/B); the full 411-stream twin sweep decodes
byte-identical in THREE independent black-box reference decoders, and
two representative improved streams are pinned in the conformance
corpus — the re-judged q60 shear GOP and the −27% q255 shear pyramid
(corpus 69 total).

### Global warped-motion election (r422)

r422 lands the frame header's last identity-only stub: the §5.9.24
`global_motion_params()` write arm now emits real models. The
§5.9.25 `read_global_param` inverse (recenter forward, §5.9.28
bucket-ladder subexp encoder, both §5.9.27 recenter arms, the
per-type coefficient order with the derived ROTZOOM `[4]/[5]` pair)
is byte-exact against the crate's own parser on synthetic ordinal
sweeps, and a frame-level election feeds it: a coarse per-reference
motion pre-pass (exhaustive half-resolution scan over 2×2-mean
planes — fine-texture aliasing and reference coding blur wash out —
then full-pel + 1/8-pel bilinear refinement), least-squares fits of
TRANSLATION / ROTZOOM / AFFINE, §5.9.25 grid quantization BEFORE
scoring, §7.11.3.6 `setup_shear` validation, and a residual-energy
gate with ratio + absolute-margin class upgrades. The elected
`(GmType, gm_params)` live in ONE shared bundle feeding the §7.10.2.1
`GlobalMvs` derivation and the §7.11.3 global-warp prediction of
search mirror, write pass and decoder alike — the model can only
change which streams the RD ladder prefers, never desync one.
Witnesses prove pan content elects TRANSLATION at the exact coded
vector, zoom and rotation content elect ROTZOOM, and static content
stays IDENTITY (bit-identical stream). Measured on the committed
30-config A/B matrix (identity-only → elected, same inputs): +0.92%
bytes for **+0.53 dB** mean PSNR, warp content decisive —
rotation-64×64-q60 **+1.30 dB** at +6 B, zoom-64×64-q100 +1.42 dB;
all 30 elected-model streams decode byte-identical in THREE
independent black-box reference decoders
(`tests/global_motion_ab.rs` joint-objective smoke + env-gated
matrix). Two streams pinned: `self-gop-64x64-q60-gm-zoom-warp` and
`self-gop-64x64-q60-gm-rotation` (corpus 71 total).

r422 also converts the last big INTER-path heuristic to the twin:
the §5.11.23 mode-cascade candidate rates. The mode + MV prefix
(§5.11.25 reference cascade, four-arm `YMode` dispatch, `drl_mode`
loop, NEWMV `read_mv` differences) is factored into ONE writer body
(`write_inter_mode_mv_prefix`) that both the emitting pass and the
twin's `price_inter_mode` run, so every leaf candidate — NEWMV drl
slot choice included — is priced with exact fractional bits against
the current adaptive CDFs. The refreshed twin-vs-heuristic matrices:
66-config inter GOP **−3.49% bytes** at −0.07 dB (smaller on 63/66,
was −3.06% under the r421 proxy mode rates), 30-config pyramid
−5.02% at −0.17 dB; the full 411-stream twin sweep re-validates
byte-identical in THREE independent black-box reference decoders
(1233/1233 decoder runs).

### Cross-frame state carry: primary-reference election + temporal segment maps (r423)

r423 ends the encoder's per-frame statelessness. P-frames elect
§5.9.2 `primary_ref_frame = 0` (LAST): a §7.20 per-slot carry store
tracks every refreshed frame's end state — the §8.4 `save_cdfs`
frame-end CDF table, `SavedSegmentIds`, `SavedGmParams` — and each
INTER frame starts from its primary slot per the spec loads (§6.8.21
`load_cdfs` with symbol counts zeroed, §7.21 `load_previous()` — the
§5.9.24 subexp coefficients now recenter against the CARRIED
`PrevGmParams` — and `load_previous_segment_ids()`). The §5.9.14
flag triple becomes real coded bits, and the §5.11.19
`segmentation_temporal_update` write arm goes live end-to-end: per
block, the §5.11.21 `get_segment_id()` prediction, the §8.3.2
seg-pred ctx read before the block's own stamp, the
`seg_id_predicted` S() with the §5.11.20 spatial fallback, and both
spec-mandated `SegPredContext[]` stamp arms on the write mirror.
`temporal_update` is elected per frame by EXACT realized bits: the
main pass searches and emits under the spatial arm (trees
bit-identical to the temporal-disabled baseline), the committed
trees replay under the temporal arm from the same frame-start CDFs,
and the smaller tile wins — so the elected stream is
smaller-or-equal per frame by construction. Measured on the
committed 12-config persistent-segment matrix: the carry is worth
**−1.52%** total bytes (12/12 smaller), the temporal election a
further −0.06% (12/12 smaller-or-equal, up to 4/5 P-frames elected).
r423 also fixes a latent skip-leaf invariant bug in the shared
intra-leaf ladder (trial candidates priced with the
constructor-default segment instead of the §5.11.9 forced pred,
hard-erroring segmented encodes). Witnesses + A/B harness in
`tests/temporal_segmentation.rs`; two streams pinned:
`self-gop-128x64-q72-seg-temporal-moving` and
`self-gop-192x128-q72-seg-temporal-static` (corpus 73 total).

### Deep B-pyramids, adaptive mini-GOPs, per-TU twin residue (r424)

r424 deepens the GOP structure end-to-end. The **B-pyramid planner**
generalizes from the fixed two-level mini-GOP to a recursive dyadic
pyramid of arbitrary depth (`encode_pyramid_gop_yuv420*` now codes
mini-GOPs up to 16 frames = four temporal layers): the ALT anchor
codes first decoded-not-shown, midpoints recurse level by level, and
shown non-reference B leaves bottom out gap-2 intervals — with
backward roles drawn from the enclosing-anchor chain (`BWDREF` the
nearest coded future frame, `ALTREF2` the next enclosing anchor,
`ALTREF` the mini-GOP ALT), the matching §5.11.25 BIDIR compound
pairs in the RD ladder, all eight §7.20 slots under a free-list
rotation, and per-layer quantiser offsets. The r423
**primary-reference carry flows through the pyramid** with a
per-frame exact-bytes election: the search runs under the LAST-slot
carry, the committed trees replay bit-exactly under the
nearest-backward anchor's carry and under per-frame defaults, and
the smallest total frame wins — pure rate, identical reconstruction
by construction. **Adaptive mini-GOP sizing**
(`encode_adaptive_gop_yuv420_with_q`): a motion-compensated MAD
probe drives scene-cut detection (cuts are absorbed by flat P steps
— no mini-GOP spans one) and depth classes, with a twin-consistent
trial-encode election at the class boundary (deep chunk vs
half-depth splits over the identical frame span). Measured on the
36-config A/B matrix: deep −4.11% bytes at −0.15 dB vs the two-level
baseline; adaptive −2.85% bytes at **+0.16 dB** (smaller AND better —
the election puts depth only where it pays); the primary election
adopts a carried primary on essentially every coherent frame and
demotes to `PRIMARY_REF_NONE` exactly at post-cut frames. r424 also
lands the **per-TU twin residue** standing since r421: a running
`TuFork` threads the leaf residual chain so every §5.11.47 tx-type
candidate (inter, intra and intrabc arms) prices its ACTUAL §5.11.39
coefficient chain through the writer's own one-TU body against the
fork's running CDF / level-context state, and the §5.11.46 palette
k-means inner ladders surface per-`k` candidates settled by exact
full-leaf twin bits — the last proxy prices inside the residual
chain are gone. The screen-content ladder opens with the §5.11.46
**signed-delta V-plane arm election** (UV-palette leaves price both
V-entry coding arms and commit the exact-bits winner — witnessed on
tight-V-cluster content). Harnesses: `tests/pyramid_deep_ab.rs` +
`tests/screen_content_polish.rs`; three streams pinned:
`self-pyr-64x64-q60-len17-deep`, `self-adaptive-96x80-q60-cut-n13`
and `self-kf-64x64-q60-vdelta` — the first self-encoded signed-delta
V-plane stream on the wire (corpus 76 total).

### Screen-content completion: hash-match intrabc + rect/clipped palette (r425)

r425 closes the screen-content ladder item. **Hash-match DV
search**: a per-frame block-hash index (own design — FNV-1a 8×8 base
tier at every even input position, 16/32/64 tiers composed from
quadrant hashes, flat-block suppression, capped buckets) arms with
the §5.9.20 gate; eligible leaves probe it with their input samples
and exact-match sources seed the §5.11.7 DV search at ARBITRARY even
offsets, nearest-first, ahead of the r418 geometric strides — every
seed still passes the full §6.10.24 transcription, the
reconstruction-space SSD ranking and the exact-twin-bits election.
The frame gate grows a **glyph tier** (16×16 duplicate-cell scan at
§6.10.24-valid lags) for repeated patterns that never align to whole
superblocks. **Rectangular + clipped palette leaves**: the KEY RD
ladder trials `PARTITION_HORZ`/`PARTITION_VERT` with two intra
leaves at `BLOCK_16X16+`, and frame-edge half-straddle nodes elect
the `split_or_horz`/`split_or_vert` single-rect arm — a clipped
HORZ-top / VERT-left block whose §5.11.46 candidates build over the
ACTUAL on-screen sub-rectangle, whose colour maps carry the §5.11.49
off-screen replication fill, and whose residual walk skips
off-screen-origin TUs with clip-aware legs. Measured on the
18-config screen matrix: screen tools code **5.49× smaller than
natural coding** (6.97× on the 11 pixel-exact-luma configs; r418
stood at 4.6×), the hash index alone is worth **−34.9%** on the
repeated-glyph page. Two streams pinned:
`self-kf-256x144-q60-screen-rect` (hash-seeded off-stride DVs, the
corpus's first rectangular AND first clipped palette leaves) and
`self-gop-192x112-q60-screen-scroll` (scrolling page GOP, elected —
not forced — edge partitions), byte-identical in THREE independent
reference decoders (corpus 78 total).

### Per-segment lossless mixing: pixel-exact regions in lossy frames (r426)

r426 lands ladder item 6. A §5.9.14 `SEG_LVL_ALT_Q` segment whose
§7.12.2 `get_qindex` clamps to 0 flips the full §5.9.2
`LosslessArray[]` leaf semantics for its blocks INSIDE an
otherwise-lossy frame — TX_4X4-only §5.11.34 row-major TU walk,
§7.13.2.10 WHT residuals (bit-exact), no tx-size / tx-type symbols —
exactly the decoder's per-block `Lossless = LosslessArray[
segment_id ]` derivation (the spec decode driver was already
per-segment; no decode gap found). The encoder resolves `Lossless`
from each leaf's OWN committed segment across the residual/depth
ladder, mirror stamps, skip-mode guard and intra fallback, with two
§5.11.9 skip-inheritance corners: the bit-silent `segment_id = pred`
short-circuit is frame-type-agnostic (segmented KEY frames too), and
a skip leaf whose pred segment flips its `Lossless` derivation
reverts its tx commitment to the spec-forced default. **Exactness
demand**: `encode_gop_yuv420_with_q_lossless_regions` turns caller
`LosslessRegion` pixel rectangles into an mi-cell mask (2×2-mi group
dilation covers the sub-8×8 `HasChroma` coder + 4:2:0 cositing);
every overlapping leaf is FORCED onto the lossless segment on every
arm, so the region decodes pixel-exact against the INPUT on EVERY
frame — asserted per-sample across aligned/unaligned rects,
multi-superblock frames and lossy-delta ladders. Measured on the
5-config typing-panel matrix: mixed streams run **18–56 % of
full-lossless** while keeping the panel exact, and at 64×64 q60 the
mixed stream (575 B) UNDERCUTS plain lossy (907 B) — exact
references collapse later panel blocks to skips, cross-frame value
the per-leaf greedy election cannot see. The content-driven
`auto_detect` election (synthetic leaves outside the mask trial the
lossless segment on twin bits + distortion) measured honestly inert
on this matrix — ≤8-alphabet panels are already palette-exact
(r425), and the 12-value irregular panel keeps the lossy arm at
q100. Two streams pinned byte-identical in THREE independent
reference decoders: `self-gop-64x64-q60-mixll-typing` and
`self-gop-96x80-q160-mixll-bigpanel` (mi-unaligned 43×30 panel,
su(1+8) `-160` delta; corpus 80 total).

### Segmentation inter overrides: SKIP / GLOBALMV / REF_FRAME pinned (r426)

r426 closes ladder item 8. The encoder codes all three §5.9.14
inter-override features: the writer derives every
§5.11.10/§5.11.11/§5.11.20/§5.11.23/§5.11.25 gate per BLOCK from the
committed segment id (a frame-level any-segment collapse in the
decode-side intra prefix — which mis-forced `skip = 1` on mixed
tables — is fixed with it), `SegIdPreSkip = 1` moves segment-id
coding to the pre-skip arm on every block, and three twin-priced
per-leaf trials elect the segments (pure-derivation SKIP blocks,
mode/ref-silent GLOBALMV blocks over the full depth ladder,
REF_FRAME re-labels of single-LAST winners). Three streams pinned
byte-identical in THREE independent reference decoders —
`self-gop-96x80-q80-seg-skip`, `self-gop-96x80-q72-seg-globalmv`,
`self-gop-64x64-q60-seg-refframe` (corpus 83) — closing the
decoder's last unpinned §5.11 segmentation paths. The GLOBALMV work
surfaced and fixed a latent r422 bug: §7.10.2.1 stores TRANSLATION
models in (row, col) order while the affine projection is x-first —
the estimator packed x-first for every class, so TRANSLATION
GLOBALMV predictions ran on a swapped vector (conformant, never
elected).

### High-precision MVs: the eighth-pel arm (r428)

r428 opens encoder-election ladder item 1. Every conformance-grade
inter driver arms §5.9.2 `allow_high_precision_mv`: the sub-pel
refinement adds an eighth-pel (±1 in 1/8-luma units) pass through
the real §7.11.3.4 kernels, the §7.10.2 stacks run the §7.10.2.10
no-op precision arm, and every §5.11.32 difference component codes
the `mv_hp` cascade at exact twin-priced bits. The header flag is
elected per frame by EXACT realized bits: the committed trees replay
under the quarter-pel arm (self-validating — an odd committed
component or a rounded-away derivation errors the replay out) and
the smaller tile wins, with ties preferring the conservative
quarter-pel wire shape. Measured on the 18-config A/B sweep
(`tests/hp_mv_ab.rs`): **−1.1% bytes at +0.33 dB mean** vs the
quarter-pel baseline. Pinned: `self-gop-96x80-q60-hpmv` — the
corpus's first `allow_high_precision_mv = 1` stream, byte-identical
through three independent black-box reference decoders (corpus 106).

### Per-superblock delta-q: elected adaptive quantisation (r428)

r428 closes encoder-election ladder item 2. Unsegmented lossy inter
frames probe per-superblock source activity into an absolute
§5.9.17 `CurrentQIndex` plan (flats refine, texture coarsens;
`delta_q_res = 3`), run a second full search under it — per-SB λ
tracks the running index, the twin forks thread the §5.11.2
lifecycle so exactly each superblock's first coded block carries the
§5.11.13 symbol, full-SB skip leaves honour the short-circuit arm —
and elect the better arm per frame by exact realized bytes under a
masking-weighted (variance-normalising) joint objective. Measured
(`tests/delta_q_ab.rs`): the banding-prone flat region gains
**+0.72 dB at −3.0% bytes** (128×128 q100) with the plain-PSNR trade
reported honestly; the uniform-spread control stays bit-identical.
Pinned: `self-gop-128x128-q100-deltaq` — the corpus's first
`delta_q_present = 1` stream, byte-identical through three
independent black-box reference decoders (corpus 107). r431 lands
the KEY-frame twin: the shared complexity probe plans per-superblock
`CurrentQIndex` units on unsegmented lossy KEY frames, a second full
search encodes under the plan, and the masking-weighted
exact-realized-bytes election keeps the better arm (corpus 115,
`self-key-128x128-q140-delta-q`). The segmentation × delta-q pairing
stays open.

### Frame-level CDEF election (r428)

r428 closes encoder-election ladder item 3 at frame granularity. The
sequence `enable_cdef` gate is open on every conformance-grade
stream: each lossy frame's committed reconstruction is filtered
through the decoder's own §7.15 driver over the write mirror's
§5.11.56 `cdef_idx[]` anchors and 8×8 skip conjunction, a bounded
strength search scores candidates against the source, and a winner
that beats the unfiltered frame lands in the header and in the
§7.20 reference store (encoder recon stays byte-exact with the
decoder, filter live). `cdef_bits = 0` — zero tile bits, the
election is pure distortion. Hard-gated off on lossless / intrabc /
exactness-demand / auto-lossless configurations (segmented
configurations joined in r436).
Measured (`tests/cdef_ab.rs`): **+0.28 dB at −1.2% bytes** on
ringing-prone edges (96×80 q140). Pinned:
`self-gop-96x80-q140-cdef` — the corpus's first self-encoded stream
with non-zero §5.9.19 strengths, byte-identical through three
independent black-box reference decoders (corpus 108). r429 deepens
both in-loop filters to UNIT granularity: per-64×64 `cdef_bits > 0`
election (multi-set §5.9.19 headers, §5.11.56 per-unit strength-id
literals via tile re-emission; corpus 110) and the §5.9.20/§5.11.57/
§7.17 loop-restoration election — per-unit Wiener (alternating-LS
fit) + self-guided (projection fit over all 16 Sgr sets) mirrored on
the encoder recon path with exact-realized-bytes settlement (+0.32 dB
at ~2 B/frame on detail content; corpus 111). r436 lifts the
segmented-frame gates on the CDEF, delta-q AND loop-restoration
elections (see the segmentation-pairings section).

### Mirror-path retirement (r428)

The historical encoder-mirror surface is GONE: the fixed-16×16 and
dyn-extent intra mirror encoders (whose non-conformant streams only
the matching writer-inverse decode arm could read), `decode_av1`'s
mirror-acceptance arm, and the historical `Frame::Yuv420_16x16` /
`Frame::Yuv420Dyn` / `Frame::YDyn` variants (the enum is
`#[non_exhaustive]`; only `Frame::Spec` remains). Every stream —
including everything `encode_av1` emits — decodes through the
spec-faithful driver. The shared SH/FH scaffolding the mirror module
housed (`Yuv420Frame`, the intra-only header builders,
`sb_grid_origins`) moved to `encoder::yuv_frame`. The public-API
round-trip gate (`tests/encode_decode_pixel_roundtrip.rs`) was
rewritten onto the conformance-grade encoders over the same
dimension / quantiser / content axes.

### Annex B length-delimited bitstream (r428)

The `annexb` module reads and writes the Annex B.2 packing
(`temporal_unit_size` / `frame_unit_size` / `obu_length` nesting):
`decoder::decode_av1_annexb` converts each temporal unit to its §5.2
low-overhead equivalent (enforcing the Annex B.3 size-consistency
and temporal-delimiter-placement rules) and drives the same spec
decode session as the IVF path; `annexb::build_from_temporal_units`
wraps this crate's own streams into Annex B framing (one frame unit
per frame). Both arms are triple-validated: an external `--annexb`
stream decodes byte-exact to the three-decoder reference digest, and
the crate's own repacked KEY / GOP / pyramid streams decode
byte-identically in all three external decoders
(`tests/annexb_conformance.rs`; fixtures `ext-annexb-96x80` +
`self-annexb-96x80-q80`).

### Scalability: operating points + temporal layers (r430)

The §5.3.3 OBU extension headers the walker always parsed are now
HONOURED end to end. Decode side: `SpecDecodeSession::
set_operating_point` / `decode_av1_at_operating_point` select a
§6.7.5 operating point (default: entry 0), `OperatingPointIdc`
re-derives at every sequence-header parse per §5.5.1, and the §5.3.1
`drop_obu()` rule skips every extension-carrying OBU outside the
point's temporal/spatial layer set before any payload parse — a
temporally scalable stream decodes to exactly the shown frames of
the surviving layers (out-of-range selections surface
`Error::OperatingPointOutOfRange`, the §6.7.5 abandon arm). Encode
side: `encoder::encode_temporal_layered_gop_yuv{420,}_with_q` codes
a dyadic 2..4-layer ladder in display order (zero latency, one
temporal unit per frame, layer `t` predicting only from layers
`<= t`, per-layer §7.20 slot policy + LAST-slot CDF carry) with the
§6.7.5 operating-point list on the wire and extension headers on
every frame OBU. A three-layer stream decodes byte-exact in two
independent reference decoders at ALL THREE operating points (and a
third on the full decode); corpus stream 112 pins the full + both
reduced subsets (`tests/temporal_layers.rs`,
`tests/scalability_op.rs`; fixture
`self-gop-64x64-q72-temporal-layers`).

### Large-scale-tile mode: §5.12 tile lists + §7.3 decoding (r430)

AV1's second operating mode (§7.1). The `tile_list` module parses
and writes the §5.12.1/.2 tile-list OBU under the §6.11 conformance
bounds, and `tile_list::decode_tile_list{,_stream}` runs the §7.3.1
ordered steps: per entry, the selected anchor (an externally
supplied decoded frame — §6.11.2 `AnchorFrames`) is installed as
`FrameStore[ ref_frame_idx[0] ]`, the §7.3.2 decode-camera-tile
process decodes the entry's `coded_tile_data` (fresh symbol decoder,
frame-start CDFs, single tile, no post-processing, no reference
update), and the tile lands in the output frame in raster order —
uncovered tiles stay untouched. The whole mode is gated on the
§7.3.1 constraint list (`Error::TileListInvalid` otherwise); general
decode sessions skip tile-list OBUs per the §7.3.1 note. The write
arm (`encoder::encode_camera_frame_yuv420`) produces §7.3-conformant
single-tile `W×64` camera frames through the generic inter driver
under an order-hint-free frozen-CDF shape (`InterFrameConfig::
freeze_cdfs`; the §5.9.3 zero-`OrderHintBits` distance arm and the
sequence-gate-derived `use_ref_frame_mvs` landed with it); a 2×2
output assembled from four camera tiles over four anchors decodes
byte-identical to the per-frame encoder reconstructions, and the
lossless arm reproduces the source exactly
(`tests/large_scale_tile.rs`).

### Multi-tile encoding: the §5.9.15 write arm (r431)

The encoder codes real tile grids. Every conformance-grade encode
path takes a uniform `(TileColsLog2, TileRowsLog2)` layout
(`encode_key_frame_yuv{,420}_with_q_tiles`, `GopTuning::tiles`; r433
extends this to the B-pyramid / adaptive driver via
`PyramidTuning::tiles` and the temporal ladder via
`encode_temporal_layered_gop_yuv{,420}_with_q_tiles`): per-tile §8.2
symbol partitions from the §8.3.1 frame-start CDF state, §5.11.2
`begin_tile` re-scoping (clear_above, tile-scoped availability,
LR-reference resets) on the write driver AND the search context,
§5.11.1 `tile_size_minus_1` fields at the minimal realized §6.8.14
`TileSizeBytes`, tile-0 §8.4 CDF donation, and every post-tile
exact-bytes election (hp / temporal-seg / primary-ref / CDEF / LR)
re-emitting ALL tiles. `(0, 0)` reproduces the single-tile streams
byte for byte. §7.3 camera frames split into tile COLUMNS
(`encode_camera_frame_yuv420_tiles` — one §5.12.2 `coded_tile_data`
run per column for `anchor_tile_col`-addressed tile-list entries).
Corpus stream 113 (`self-gop-192x128-q72-tiles-2x2`) pins the first
multi-tile stream, byte-identical across three independent black-box
reference decoders.

r433 adds the §5.9.15 **non-uniform** arm
(`uniform_tile_spacing_flag = 0`): `TileInfo::explicit_layout` (the
parser-twin derivation under the `maxTileWidthSb` /
recomputed-`maxTileAreaSb` / widest-column `maxTileHeightSb` bounds)
drives `encode_key_frame_yuv{,420}_with_q_tile_layout` and
`encode_gop_yuv{,420}_with_q_tile_layout` — uneven splits no uniform
layout can express (1+2 / 2+1 / 1+3+1 columns, 1+2 rows) round-trip
pixel-exact and decode byte-identical in three independent reference
decoders.

### Multi-tile-group frames (r433)

Both arms of the §5.11.1 tile-group SPLIT wire shape. Decode: the
OBU walk accumulates a frame's tiles across several
`OBU_TILE_GROUP` OBUs under the §5.9.1 `SeenFrameHeader` discipline
— §6.10.1 running-`TileNum` ordering enforced, decode fires only at
`tg_end == NumTiles - 1`, `OBU_REDUNDANT_FRAME_HEADER` accepted
mid-frame iff its §6.8.1 `frame_header_copy` bytes match the
original, mid-frame `OBU_FRAME_HEADER` / flagged `OBU_FRAME` groups /
temporal units ending mid-frame all reject with the typed
`Error::TileGroupInvalid`. Encode:
`encode_key_frame_yuv{,420}_with_q_tile_groups`,
`GopTuning::tile_groups` and `PyramidTuning::tile_groups` emit a
standalone `OBU_FRAME_HEADER` (§5.3.4 trailing bits) plus N
tile-group OBUs with contiguous `tg_start ..= tg_end` slices — the
per-tile entropy payloads are byte-identical to the single-group
stream (framing-only change), and `tile_groups <= 1` reproduces the
§5.10 `OBU_FRAME` packing bit for bit. Every repacked grouping,
native split KEY / GOP / pyramid / layered-ladder stream decodes
byte-identical through three independent black-box reference
decoders.

### Segmentation pairings: delta-q, CDEF and LR (r436)

The r428/r429 scope gates are lifted: §5.9.17 per-superblock
delta-q, §5.9.19/§7.15 CDEF (frame-level + per-unit ids) AND
§5.9.20/§7.17 loop restoration all run on ACTIVELY segmented
frames. A non-zero-segment block of a delta-stepped
superblock quantises at the §7.12.2 step-3 composition
`Clip3(0, 255, CurrentQIndex + FeatureData)` (an encoder-side
per-segment bundle previously baked `base_q_idx + data` — fixed);
tables carrying a lossless segment conservatively stay on the
single-quantiser arm per the §7.12.2 note. Corpus streams 120–122
(`self-gop-128x128-q120-seg-delta-q`,
`self-gop-128x96-q140-seg-cdef`, `self-gop-128x96-q140-seg-lr`) pin
all three pairings byte-identical through three independent
black-box reference decoders.

### `context_update_tile_id` election (r436)

On multi-tile GOPs the §6.8.14 field is ELECTED, not fixed: each
P-frame replays its committed trees from EVERY tile of its primary
frame's frame-end CDF states (§6.8.21 `load_cdfs`) and keeps the
start state realizing the smallest assembled §5.11.1 body — then
the primary frame's already-emitted fixed-width field is patched in
place (nothing else on the wire moves). `GopTuning::ctx_update_elect
= false` keeps the tile-0 donation bit for bit. On a designed
flat-tile/textured-tile GOP, 4 of 5 P-frames elect tile 1 and every
elected frame is strictly smaller (3298 → 3258 total bytes). Corpus
stream 119 (`self-gop-128x64-q80-ctx-update-elect`) pins the first
non-zero `context_update_tile_id` fields — three independent
black-box reference decoders ride the patched donations
byte-identically. The §6.7.5 temporal-ladder driver elects too,
under the multi-consumer discipline: a slot's donor set FREEZES at
its first consumption (several frames may chain off the same slot —
the KEY seeds all eight), so every later consumer replays the
committed donation, and every operating point decodes the patched
stream bit-exact.

r439 closes the election on the two remaining drivers. The
**B-pyramid / adaptive** encoder elects through its out-of-order
refresh graph: the donor election follows the frame's ELECTED
§5.9.2 primary (the r424 ordinal election may commit the
nearest-backward anchor — the replay candidates then come from THAT
carry and the patch lands in THAT frame's field), and both patch
paths of the multi-frame temporal units are live — a donor frame
still pending inside the current chunk's open unit is patched in
its OBU body, a flushed one through the unit's frame-ordinal walk.
The **spatial-SVC** driver elects per layer chain (openers included)
at each layer's own multi-tile layout, patching at `(temporal unit,
spatial-layer ordinal)` wire locations; every §6.7.5 operating
point decodes the patched stream bit-exact.
`PyramidTuning::ctx_update_elect` is the A/B switch (default on;
inert on single-tile layouts). Pinned:
`self-pyr-128x64-q80-tiles-ctx-elect` (the first out-of-order stream
with a patched donation) and `self-svc-128-256-q80-ctx-elect` (the
first spatially scalable one, digested at both operating points) —
byte-identical through three independent black-box reference
decoders (corpus 126 with the two QM pins).

### Quantizer-matrix election (r439)

The §5.9.12 `using_qmatrix` / `qm_y` / `qm_u` / `qm_v` write arm goes
live with a frame-level election — the encoder side of the §9.5.3
dequant tables the conformance corpus has exercised decode-side
since r394. On an unsegmented lossy frame whose luma carries real
high-frequency energy (a mean-absolute-second-difference probe —
smooth gradients skip the arm and stay bit-identical), a second
full search runs under `using_qmatrix = 1` at a quantiser-keyed
§9.5.3 level on all three planes: every quantise/dequantise step of
the residual chain rides the §7.12.3 QM-scaled
`q2 = Round2( q * Quantizer_Matrix[..], 5 )` through the same
`SegQMLevel[ plane ][ 0 ]` row the decoder derives per §5.9.2, and
the per-TU rate twin prices the actual QM-quantised coefficient
chains. The election is the plain joint objective
`D·256 + λ·R_bits256` over exact realized bytes, per frame (KEY and
inter alike), and the winner feeds the §5.9.17 delta-q election —
the arms compose on the wire. The second full search is spent only
inside the MEASURED win regime (`base_q_idx` 88..=176, luma extent
≥ 96×80 — at fine quantisers the election trades bytes for
distortion the flat lattice already serves, at very coarse ones it
essentially never fires): an election-scoping choice, not a
conformance constraint. Default-on for every conformance-grade
driver; the §7.3 camera mode arms it through
`encode_camera_frame_yuv420_tiles_qm` (r450 — §7.3.1's constraint
list never bars `using_qmatrix`, and the §7.3.2 camera-tile decode
dequantizes through the same header, witnessed byte-exact in
`tests/large_scale_tile.rs`); `GopTuning::qm` /
`PyramidTuning::qm` A/B switches, `tests/qm_ab.rs` harness. Measured
on the committed natural-texture matrix: up to **−14.85% bytes at
−0.067 dB** (96×80 q100 GOP) and −5.39% at **+0.20 dB** (128×128
q140); gradients stay bit-identical. Pinned:
`self-kf-128x128-q140-qm` and `self-gop-96x80-q100-qm` — the
corpus's first self-encoded `using_qmatrix = 1` streams,
byte-identical through three independent black-box reference
decoders.

### QM × segmentation + the multi-level QM ladder (r441)

The r439 election's segmented-frame gate is lifted: on an actively
segmented lossy frame the QM arm runs with the per-segment §5.9.2
`SegQMLevel[ plane ][ segment_id ]` derivation (a lossless segment
takes the no-QM sentinel 15), and the per-segment quantiser bundle
carries each block's own row through the residual chain — every
SEG_LVL feature trial prices its QM-quantised coefficients through
the same bundles, and the winner still feeds the §5.9.17 delta-q
election (three-way composition on the wire). r441 also grows the
arm into a **multi-level ladder**: the quantiser-keyed §9.5.3 level
plus its lighter neighbour both run full searches, settled by the
same exact-realized-bytes joint objective (refinement discipline —
the neighbour runs only when the keyed level already won). Pinned:
`self-gop-128x96-q120-seg-qm` — the first stream pairing
`segmentation_enabled = 1` with `using_qmatrix = 1`, byte-identical
through three independent black-box reference decoders.

### Superres election (r441; every driver + the §7.17 pairing r444)

The §5.9.8 write arm goes live. On a lossy single-tile KEY frame
inside the arming window (`base_q_idx` ≥ 60, extent ≥ 96×80, a
horizontal-second-difference content probe — §7.16 resamples columns
only), each legal candidate denominator codes the frame at the
§5.9.8 downscaled width, the reconstruction is upscaled through the
decoder's own §7.16 driver, and the plain joint objective over
ORIGINAL-extent SSE + exact realized bytes keeps the winner. Wire
shape: `frame_size_override_flag = 0` seeds `FrameWidth` from the
sequence maximum (the upscaled width) and §5.9.8 re-derives the
coded width; `allow_intrabc` follows its §5.9.5 gate. A
superres-elected KEY feeds the P chain its upscaled §7.20 reference.
Measured (`tests/superres_ab.rs`): on probe-passing content the arm
wins across the band — 128×96 q100 −9.3 % bytes at +1.09 dB,
192×128 q220 −20 %; horizontal-detail content collapses (18 →
14 dB) and stays probe-gated bit-identical.

r444 closes the r441 scope tails. **LR × superres**: the intra core
runs the §7.4 order end to end — CDEF settles at the coded extent,
the reconstruction and the pre-CDEF stripe snapshot are
§7.16-upscaled, and the §7.17 loop-restoration election fits, prices
and applies at the UPSCALED extent against the original source (the
§5.11.57 write window maps superblock columns through the §5.9.8
denominator ratio; the inner QM / delta-q elections of a superres
arm also score at the upscaled extent). **Every driver**: segmented
GOPs (the segmented P chain's §5.11.19 temporal prediction rides the
extent-checked all-zero `load_previous_segment_ids()` arm), the
B-pyramid / adaptive driver (`PyramidTuning::superres`), the §6.7.5
temporal ladder (the multi-OP repack preserves the elected sequence
gate), and the spatial-SVC driver — a per-layer PRE-PASS election
decides the shared header's `enable_superres` before any layer
codes, and elected openers ride BOTH §5.9.5 arms
(`frame_size_override_flag = 1` base KEY with the DISPLAY width in
the override fields; `INTRA_ONLY` enhancement openers off the
sequence maximum). Pinned: `self-gop-128x96-q180-superres` (r441),
plus the r444 pins `self-gop-128x96-q140-superres-lr` (the first
`use_superres = 1` stream with live §7.17 restoration),
`self-gop-128x96-q180-seg-superres` (the first
segmentation × superres pairing) and `self-svc-96-192-q180-superres`
(the first spatially scalable stream with superres openers, digested
at both operating points) — all byte-identical through three
independent black-box reference decoders.

r447 lifts the single-tile-frame scope: uniform §5.9.15 layouts and
tile-group packaging ride the arm — each candidate re-validates its
layout at the DOWNSCALED width and against the Annex A rule that a
`use_superres = 1` frame's non-rightmost tiles are ≥ 128 luma
samples wide (reference decoders enforce it; layouts violating it
are filtered per denominator). Pinned:
`self-gop-320x96-q180-superres-tiles` — the first
superres × multi-tile stream.

### Superres on inter frames: the §7.11.3.3 scaled-reference arm (r456)

The election leaves the opener. The P-frame driver grows a §5.9.8
arm (`InterFrameConfig::superres`): the frame codes at the
downscaled width while every reference stays at the UPSCALED extent
the §7.20 store holds, so `is_scaled( refFrame )` (§5.11.27) fires
for all seven references — the search context carries the
references' own `RefUpscaledWidth` / `RefFrameHeight` into the
decoder's `FrameStore` views, every prediction the RD ladder scores
(single, compound, OBMC, inter-intra, sub-pel refinement) runs
through the decoder's own §7.11.3.3 scaled sampling path, the
`motion_mode` read collapses to the `use_obmc` arm exactly as the
syntax twin prices it, the §7.11.3.1 step-7 global warp is barred
(the §5.9.24 election keeps identity models), and the integer-pel
SSD walk reads a coded-extent resample of each reference (a
selection aid only). The wire codes `use_superres = 1` +
`coded_denom` on the §5.9.5 implicit arm (the sequence maximum is
the upscaled width); the reconstruction is §7.16-upscaled between
the CDEF and §7.17 stages — the LR election fits at the upscaled
extent against the original source — and the returned mirror lives
at the upscaled extent, so the next frame's references are exactly
the decoder's. The §7.9 motion-field projection and the §5.11.19
segment-map carry already take the spec's extent-checked arms
across the mi-grid mismatch. Mid-GOP election on the GOP driver
(`GopTuning::superres`, the KEY switch): inside the KEY arm's regime,
each probe-passing P-frame trials a bounded candidate set (the
KEY-elected denominator or the ladder midpoint, plus the strongest
legal ratio — every one inside the §6.8.2 `2 * FrameWidth >=
RefUpscaledWidth` bound and the Annex A superres tile-width rule)
and the joint objective over original-extent SSE + exact realized
temporal-unit bytes keeps the winner; arming opens the sequence gate
for the whole GOP, probe-failing content stays bit-identical.
Witnesses in `tests/superres_inter.rs` (election + wire audit
against the references' true stored extents + bit-exact decode; the
off arm; detail content bit-identical to the off tuning). Measured
on the designed 128×96 q180 drift: every P-frame elects
`SuperresDenom = 16`, 364 → 335 bytes (−8.0 %) at −0.84 dB luma PSNR
(36.87 → 36.03 — the joint objective's trade, reported honestly).
Pinned: `self-gop-128x96-q180-superres-inter` — the corpus's first
self-encoded stream whose inter frames predict through scaled
references, byte-identical through three independent black-box
reference decoders (corpus 156).

**Explicit (non-uniform) layouts ride both superres arms** (r456):
a §5.9.15 explicit column layout is remapped per candidate
denominator onto the DOWNSCALED superblock grid — proportional
widths, column count preserved (a primary frame's per-tile donor
CDFs keep lining up), every non-rightmost column at least 128 luma
samples per the Annex A superres rule, the §5.9.15 legality window
re-validated at the coded width; candidates with no legal remap are
filtered. Witness in `tests/superres_inter.rs` (the 320-wide
`[3, 2]` layout: `[2, 1]` at 160, `[2, 2]` at 256, three P-frames
elected at denominators 16 / 16 / 10). En route a latent writer bug:
the explicit tile-info writer took the superblock FLOOR of the last
column / row and underflowed on every frame whose extent is not a
superblock multiple (§5.9.15 sets `MiColStarts[ TileCols ] =
MiCols`, so the coded size is the CEILING) — fixed, regression in
`tests/non_uniform_tiles.rs`. Pinned:
`self-gop-320x96-q180-superres-explicit-tiles` — the corpus's first
non-uniform-layout stream carrying `use_superres = 1` frames,
byte-identical through three black-box reference decoders (corpus
159 with the two film-grain pairings).

### Film-grain election (r441; AR taps + chroma points r444)

The §5.9.30 write arm goes live with estimated parameters. On an
unsegmented lossy GOP whose content passes the noise probe (real
residual energy against a 3×3-binomial denoised twin, spatially
modelable at lag 1, temporally decorrelated across the first two
frames — static texture and clean content are rejected up front),
the grain arm codes the DENOISED frames with a full §5.9.30 block on
every header (per-frame `grain_seed` schedule, scaling points
calibrated through the decoder's own §7.18.3 synthesis) and
publishes §7.18.3-synthesized output planes while the reference
chain stays pre-grain (§7.20). Elected under a documented
"perceptually-neutral rate" objective — structure fidelity plus
noise-amplitude mismatch penalties against the plain arm's
source-matched SSE — with a strict realized-bytes win required.
r444 grows the parameter surface into a CANDIDATE ladder: the r441
white luma-only shape, plus fitted §7.18.3 causal-neighbourhood AR
taps at lag 1 and lag 2 (each ring a separate candidate — the
parameter bytes ride every header, so depth belongs to the score;
chroma coefficient lists carry the jointly-fitted luma-correlation
tap) and per-plane four-point chroma scaling under identity index
mults, gated by a chroma twin of the luma probe with the §5.9.30
4:2:0 both-or-neither rule enforced; the objective adds chroma
amplitude terms and a luma correlation-match term, and the
strictly-fewer-bytes mandate applies per candidate. Measured
(`tests/film_grain_ab.rs`): −9.4 % bytes at amp-6 q60, −6.1 % at
amp-3 q60, with the honest plain-PSNR trade reported (~1–2 dB vs
the noisy source — definitional for synthetic grain).
`GopTuning::film_grain` (default on). Pinned:
`self-gop-128x96-q60-film-grain` (r441, white) and
`self-gop-128x96-q60-film-grain-ar` (r444 — the corpus's first
self-encoded `ar_coeff_lag > 0` stream), byte-identical through
three independent black-box reference decoders (corpus 133 with the
four r444 pins).

r447 closes the ladder's last §5.9.30 field: each fitted AR shape
offers a `chroma_scaling_from_luma` TWIN — no chroma points, no
mult/offset fields (§7.18.3.4 reads the LUMA points for all three
planes; the blend indexes at the co-located average luma), the
chroma AR lists still coded per the §5.9.30 csfl gates. Offered when
both chroma noise gates fire, settled by the same score +
strictly-fewer-bytes mandate: luma-tracking three-plane noise elects
csfl (670 B vs 763 B for the points shape); chroma-dominant noise
keeps the points shape via the amplitude-mismatch terms. Pinned:
`self-gop-128x96-q60-film-grain-csfl` — the corpus's first
`chroma_scaling_from_luma = 1` stream.

r450 walks the election across the §6.4.1 chroma/bit-depth axis —
no encoder change needed beyond witnesses (the estimation runs in
8-bit-normalized units and the synthesis mirror is the decoder's
own depth-aware §7.18.3 driver): MONOCHROME grain (the §5.9.30
header suppresses the `chroma_scaling_from_luma` bit and the whole
chroma surface; luma-only synthesis; −44 % bytes at amp-12 q40),
10/12-bit grain (`generate_grain` seeds at the `12 − bit_depth`
shift, the §7.18.3.4 LUT interpolates through the `bit_depth − 8`
index split, the blend clips at depth range), and 4:2:2 / 4:4:4
grain with the per-plane chroma gates UNCOUPLED (the
both-or-neither rule binds only 4:2:0), putting a legal
`num_cb_points > 0, num_cr_points == 0` header on the wire.
Witnesses (`tests/film_grain_formats.rs`) cover mono 8/12-bit,
4:2:0 10-bit, 4:2:2 Cb-only and 4:4:4 12-bit, all bit-exact.
Pinned: `self-gop-96x80-q40-mono-film-grain`,
`self-gop-96x80-q60-10bit-film-grain` and
`self-gop-96x80-q60-422-cb-film-grain` — the corpus's first mono,
first >8-bit and first single-chroma-plane grain streams (corpus
140).

r450 also lifts the election's UNSEGMENTED gate for the plain
SEG_LVL_ALT_Q ladder: the grain arm codes the denoised frames under
the same §5.9.14 table, so a P header carries BOTH the feature
table and the full §5.9.30 block (ladders with a lossless segment
keep the plain shape — grain on an exactness-contracted region
would break the pixel contract). The witness also caught a HARNESS
desync: the ref-less header parse mis-derived §5.9.22
`skipModeAllowed` (its two-forward fallback needs true slot hints),
so the wire audit now tracks §7.20 reference state across frames.
Pinned: `self-gop-128x96-q60-seg-film-grain` — the corpus's first
segmentation × grain stream (corpus 151).

### Film grain: the `ar_coeff_lag = 3` ring (r456)

The r452 measurement stood because the objective's correlation-match
term reached lag 1 only. r456 scores horizontal lags 1..=3 (`samples ·
Σ_lag (ρ_src − ρ_syn)² · σ_src²` — white and lag-1 content leave the
deeper gaps at ~0, so the r444 settlement is unchanged there) and
offers the 24-tap ring as a candidate where the first frame's
residual carries distance-3 structure (`|ρ(3)| >= 0.2` — each
candidate is a full re-encode). On grain correlated ONLY three
columns apart (ρ(1) = ρ(2) = 0, ρ(3) = ½) the ring now wins:
192×160 q60, 1 415 → 1 228 bytes (−13.2 %) at the best neutrality
score of the ladder; on a 4-frame 128×96 GOP it still outscores
every shallower ring but forfeits the strictly-fewer-bytes RATE
mandate (four lag-3 headers outrun the denoising saving), so a
shallower ring is elected — the mandate governs. Witnesses in `tests/film_grain_lag3.rs`.
Pinned: `self-gop-192x160-q60-film-grain-lag3` — the corpus's first
self-encoded `ar_coeff_lag = 3` stream, byte-identical through three
black-box reference decoders (corpus 162).

### Film grain × feature-extra / lossless-segment tables (r456)

The two segmentation gates the r450 election kept are lifted:
FEATURE-EXTRA tables (SEG_LVL_SKIP / SEG_LVL_GLOBALMV /
SEG_LVL_REF_FRAME — the grain arm re-runs the r426 twin-priced
feature trials over the denoised frames under the same table) and
SEG_LVL_ALT_Q tables carrying a LOSSLESS segment (a
`-base_q_idx`-clamped entry is a quantiser choice, not a pixel
contract: the pre-grain §7.20 reference stays WHT-exact for the
blocks the ladder puts there and §7.18.3 synthesis is output-only).
Exactness-demand regions and the auto-lossless election stay out.
Witnesses in `tests/film_grain_seg_extras.rs` (SKIP, GLOBALMV +
REF_FRAME and `[0, -60]` tables elect on noisy split content, every
P header carries BOTH the table and an `apply_grain = 1` block,
bit-exact decode; clean content bit-identical). Pinned:
`self-gop-128x96-q60-seg-skip-film-grain` and
`self-gop-128x96-q60-lossless-seg-film-grain` — the corpus's first
feature-table × grain and lossless-segment × grain streams,
byte-identical through three black-box reference decoders.

### Film grain on the pyramid drivers (r452)

The election is now driver-agnostic (`elect_film_grain`: probe,
candidate ladder, perceptually-neutral-rate settlement) and
`PyramidTuning::film_grain` (default on) rides it on the B-pyramid
and adaptive drivers: the arm re-runs the whole out-of-order refresh
graph over the denoised frames with full §5.9.30 parameters on every
coded header — KEY, ALT, MID and B alike, each seeded at its own
`order_hint`, so a `show_existing_frame` output carries the §7.21
`load_grain_params()` synthesis of the frame it displays. Pinned:
`self-pyr-96x80-q40-film-grain` — the corpus's first grained
out-of-order stream, 16 201 → 1 885 bytes at a better neutrality
score, byte-identical through three black-box reference decoders
(corpus 153).

### Short reference signaling: the §7.8 `set_frame_refs()` write twin (r452)

`GopTuning::short_ref_signaling` codes plain P-frames with
`frame_refs_short_signaling = 1`: only `last_frame_idx` /
`gold_frame_idx` go on the wire (7 bits instead of the explicit
22) and the decoder derives the whole seven-entry `ref_frame_idx[]`
through §7.8 from its stored `RefOrderHint[]`. The encoder ADOPTS
that derivation as its own reference map — LAST / GOLDEN stay on the
rotation slots (§7.8 seeds them from the explicit indices), the
unsearched ordinals land on the derived slots, and every downstream
twin (§7.8 sign bias, §5.9.22 skip mode, §7.9 projection) runs over
the adopted map. The §5.9.22 skip-mode twin resolves its second
forward reference by ORDINAL order over equal hints, so a derived
ordinal can name an out-of-rotation slot: those slots carry the
all-refresh FLOOR reconstruction, exactly the decoder's §7.20 store.
SWITCH / coded-error-resilient positions keep the explicit shape.
Pinned: `self-gop-96x64-q80-shortrefs` — the corpus's first stream
on the short arm, byte-identical through three black-box reference
decoders (corpus 152).

### Short reference signaling through the B-pyramid (r453)

`PyramidTuning::short_ref_signaling` (default on) carries the §7.8
lockstep into the out-of-order refresh graph: a coded role whose
`set_frame_refs()` derivation over the TRUE stored `RefOrderHint[]`
state — seeded from the role's LAST / GOLDEN slot — still names every
slot its RD ladder searches (the mini-GOP ALT, the nearest backward
midpoint, the enclosing midpoint) adopts the derived map, re-addresses
its search ordinals, primary-reference candidates and §6.8.14 donor
settlement onto the ordinals the derivation gave those slots, and
codes only `last_frame_idx` / `gold_frame_idx` (7 wire bits replace
the explicit 22) — decoded-not-shown ALT / MID frames included. On
the pyramid's role geometry the derivation lands the backward chain
exactly (ALT is the latest backward, the nearest midpoint the
earliest, the enclosing midpoint the next earliest), so every non-KEY
frame rides the short arm; a role whose searched slot the derivation
cannot reach keeps the explicit shape. The adaptive driver rides the
same adoption. Pinned: `self-pyr-96x80-q60-shortrefs` — the corpus's
first short-signaled out-of-order stream, byte-identical through
three black-box reference decoders (corpus 154).

### Decoder memory footprint (r453)

Peak decode RSS on a 1080p stream dropped ~35 % with byte-identical
output (measured 171.5 MB → 100–118 MB across runs on a 4-frame
1920×1080 inter stream; 5.36 MB → 4.34 MB on the largest corpus
stream): the §7.20 reference stores share ONE immutable payload per
`refresh_frame_flags` set (`Arc`, an all-refresh KEY no longer holds
eight deep copies of planes + grids + CDFs) and the store payload
moves out of the decode result instead of being cloned; the frame
driver takes ownership of the walker's `CurrFrame[]` planes after the
tile walk instead of copying them, and borrows the §7.17 deblocked
copy as the §7.15 CDEF source instead of cloning a third full-frame
buffer; the `DeltaLFs[]` grid stores the §5.11.13 post-Clip3 deltas
at their spec-bounded width (`i8`, ±63), and `PaletteColors[]` — the
walker's largest grid — is materialized only when a §5.11.46 palette
actually lands.

### Delta-q on lossless-segment tables: the exact §7.12.2 guard (r453)

The conservative r436 rule (any lossless segment ⇒ single-quantiser
arm) is replaced by the exact §7.12.2 condition: `LosslessArray[]` is
derived with `ignoreDeltaQ = 1` (`base_q_idx + data`) while a block
dequantizes at `get_qindex( 0, segmentId ) = Clip3( 0, 255,
CurrentQIndex + data )`, so a lossless segment stays lossless under
delta-q exactly when every realized `CurrentQIndex` keeps
`CurrentQIndex + data <= 0`. The plan is absolute, so its upward units
are capped at `floor(((-data) - base_q_idx) / (1 << delta_q_res))`
over the lossless segments — a `-255` table (the spec note's
approach) keeps the full ±2 span, a table whose lossless data sits
exactly at `-base_q_idx` keeps only the downward (refining) swings,
and the cap is never negative. Witnesses in
`tests/delta_q_lossless_seg.rs` (the delta arm elected on every
P-frame of a `-255` table with an exactness-demand region coded
pixel-exact inside the walk; the headroom-0 table; the off arm).
Pinned: `self-gop-128x128-q100-dq-lossless-seg` — the corpus's first
`delta_q_present = 1` stream on a lossless-segment table,
byte-identical through three black-box reference decoders (corpus
155).

### Switch frames: the §5.9.2 S-frame cadence (r447)

`GopTuning::s_frame_period` codes every N-th inter frame as a
`frame_type = SWITCH_FRAME` — the spec's chunk-boundary frame:
all eight §7.20 slots overwritten without intra coding, so a
same-geometry stream can splice its §7.5 temporal units in at the
boundary. The wire rides the four §5.9.2 inferred (bit-free) fields
— `error_resilient_mode = 1`, `frame_size_override_flag = 1` (the
frame size codes explicitly), `refresh_frame_flags = allFrames`,
`primary_ref_frame = PRIMARY_REF_NONE` — plus the coded
`ref_order_hint[]` block over the true slot hints and the
error-resilient derivations `use_ref_frame_mvs = 0` and
`allow_warped_motion = 0` on both twins. Every cross-frame decode
dependency except the reference SAMPLES re-anchors at the switch
point (default CDFs; motion-field / segment-id / gm carries reload
from the S-frame's own committed state), and the S-frame still rides
the frame-level elections (hp-mv / delta-q / QM / CDEF / LR, tiles,
film-grain headers). Witnesses (`tests/s_frames.rs`): cadence GOPs
byte-exact through the spec driver, the SWITCH header shape parsed
back off the wire, and a CROSS-RATE SPLICE — q60 units 0..3 + q140
units 3.. decode end-to-end, byte-identical through three
independent black-box reference decoders on the spliced bytes.
Pinned: `self-gop-96x64-q80-sframes` (the corpus's first
`SWITCH_FRAME` stream) and `self-splice-96x64-q60-q140-sframe` (the
switch frame's symbols decoding against reference samples coded at
a different rate) — corpus 135.

### Coded error resilience: mid-GOP re-anchor frames (r450)

`GopTuning::error_resilient_period` codes every N-th inter frame
with the §5.9.2 `error_resilient_mode` f(1) set — the SWITCH
frame's re-anchor semantics WITHOUT the switch shape: the frame
stays a plain INTER frame (ordinary single-slot
`refresh_frame_flags`, references predicting across the boundary,
every frame-level election riding), but every cross-frame DECODE
dependency resets: §5.9.2 infers `primary_ref_frame =
PRIMARY_REF_NONE` (the f(3) is not coded — default CDFs +
`setup_past_independence`), `use_ref_frame_mvs = 0` and
`allow_warped_motion = 0` (neither f(1) coded), the
`ref_order_hint[]` block goes on the wire over the true §7.20 slot
hints (a mismatch marks the slot invalid), and the writer bypasses
`frame_size_with_refs`. Witnesses (`tests/error_resilient.rs`):
cadence GOPs byte-exact (lossy + lossless), the coded shape parsed
back off the wire, composition with the SWITCH cadence and with
tiles/elections. Pinned: `self-gop-96x80-q72-erm` — the corpus's
first CODED `error_resilient_mode = 1` stream (corpus 141).

### Explicit tile spans: the §5.11.1 flag-1 single group (r450)

`GopTuning::tile_spans` closes a read-only wire shape:
`tile_start_and_end_present_flag = 1` on a SINGLE tile group
covering the whole frame (`tg_start = 0`, `tg_end = NumTiles − 1`).
§5.10 requires the flag to be 0 inside an `OBU_FRAME`, so the arm
takes the split packaging — `OBU_FRAME_HEADER` + one
`OBU_TILE_GROUP` coding its span. The per-tile entropy payloads are
byte-identical to the flag-0 twin (witnessed), single-tile frames
and `tile_groups > 1` splits stay bit-identical to their baselines,
and the shape decodes byte-exact (`tests/tile_spans.rs`). Pinned:
`self-gop-128x128-q100-tilespans` (corpus 142).

### Spatial scalability: the SVC write arm (r431)

`encode_spatial_layered_gop_yuv{,420}_with_q` codes 2..=4
INDEPENDENTLY CODED spatial layers under ONE sequence header
(top-layer dimension budget; smaller layers ride §5.9.5
`frame_size_override_flag = 1`, inter frames the §5.9.7 no-found-ref
arm), §5.3.3 `spatial_id` extension headers on every frame OBU, one
shown frame per layer per §7.5 temporal unit, and nested §6.7.5
operating points (every sub-bitstream opens on the layer-0 KEY).
Layer 0 opens with the stream's only KEY frame; each enhancement
layer opens with a §5.9.2 `INTRA_ONLY` frame refreshing only its own
§7.20 slot pair, then predicts LAST-only inside its own rotation
with the §8.3.1 primary-reference CDF chain riding the same pair.
Corpus stream 114 (`self-svc-64-128-q72-spatial-layers`) pins the
first `spatial_id > 0` stream at BOTH operating points against
independent reference decoders' operating-point output.

r436 adds PER-LAYER tile layouts:
`encode_spatial_layered_gop_yuv{,420}_with_q_tiles` codes each
spatial layer under its own §5.9.15 uniform layout (validated
against that layer's legality window) on every frame of the layer,
plus §5.11.1 tile-group packaging clamped per frame to the layer's
realized tile count — split frames ride `OBU_FRAME_HEADER` +
`OBU_TILE_GROUP` OBUs with the §5.3.3 extension header on every
frame-carrying OBU per §7.5. Corpus stream 118
(`self-svc-tiles-128-256-q84`) pins a 2×1-tiled base under a
4×2-tiled enhancement, both split across two tile groups,
byte-identical through three independent black-box reference
decoders at both operating points.

r450 pins the first THREE-operating-point stream:
`self-svc3-64-128-q84` (64×64 / 128×64 / 128×128 spatial layers,
§6.7.5 idc masks `0x701 / 0x301 / 0x101`) — every point's output
byte-identical through two independent black-box reference decoders
AT THAT POINT (full interleave, two-layer prefix, base layer).

### Spatial × temporal scalability: the §6.7.5 product ladder (r456)

`encoder::encode_spatial_temporal_layered_gop_yuv{420,}_with_q(layers,
q, temporal_layers)` composes the two r430/r431 shapes: the
independently coded spatial layers each carry the dyadic
`temporal_layers`-deep ladder (display position `i` rides
`temporal_layer_of( i, T )` in every spatial layer, so each §7.5
temporal unit is homogeneous in `temporal_id`), §7.20 slots are
partitioned `8 / S` per spatial layer (temporal layer `t < T - 1`
refreshes the layer's slot `t`, top-layer frames are non-reference,
every frame predicts LAST-only from its own layer's frame at `i -
(1 << (T - 1 - t))` with the §8.3.1 primary chain on the same slot),
and the sequence header lists the `S × T` product of §6.7.5 points —
`operating_point_idc = (spatial mask << 8) | temporal mask` for every
`(S - k, T - j)` pair — so any spatial suffix, any temporal suffix or
both drop cleanly (two spatial layers admit four temporal layers,
three or four admit three). The pure spatial driver is the same core
at `T = 1`, bit for bit; results grow `temporal_ids` and
`operating_points`. Witnesses in `tests/spatial_temporal_svc.rs`
(2×2, 2×3 and 3×2 ladders decoded at EVERY operating point against
the per-layer reconstructions, extension-header + idc wire audit,
budget rejects). Pinned: `self-svc-st-64-128-q84-t2` (4 points) and
`self-svc-st-64-128-q72-t3` (6 points) — the corpus's first product
operating-point lists, every point byte-identical through two
independent black-box reference decoders at that point (corpus
161).

### Spatial scalability with inter-layer prediction (r456)

`encoder::encode_spatial_layered_gop_yuv{420,}_with_q_inter_layer(layers,
q, temporal_layers)` (`temporal_layers = 1..=4`; 1 is the plain
spatial shape plus the inter-layer reference) makes every
enhancement-layer inter frame carry the NEXT-LOWER layer's
reconstruction of the SAME instant as its GOLDEN reference
(`ref_frame_idx[ 3 ]` names the lower layer's §7.20 slot — refreshed
moments earlier in the same temporal unit, lower layers code first)
alongside its own layer's LAST, and the RD ladder picks per block.
The reference sits at the lower layer's OWN extent, so the search
context's `FrameStore` views now carry PER-REFERENCE
`RefUpscaledWidth` / `RefFrameHeight` (`InterFrameConfig::ref_dims`),
`is_scaled( GOLDEN_FRAME )` fires while `is_scaled( LAST_FRAME )`
does not, every candidate prediction runs the decoder's own
§7.11.3.3 scaled path in BOTH axes (a 2× upscale — the §6.8.2
`FrameWidth <= 16 · RefUpscaledWidth` side of the bound), the
integer-pel walk reads a bilinear resample of the lower frame as its
selection aid, and the §5.9.24 election keeps identity models on
scaled frames. Openers stay `INTRA_ONLY`; lower layers never
reference upper ones, so every spatial-suffix drop leaves the
surviving frames bit-identical; top-temporal-layer instants (lower
frame non-reference) predict within their own layer. Witnesses in
`tests/spatial_inter_layer.rs` (wire audit of the GOLDEN slot against
the tracked per-slot extents, every operating point bit-exact on
2-layer / 3-layer chains and the 2×2 ladder). Measured honestly: on
a fresh texture at every instant (own-layer LAST useless) the
inter-layer stream is **2 433 B against 4 682 B independent
(−48 %)**; on a smooth pan the own-layer LAST already predicts
near-perfectly and the extra reference costs its signalling (1 736 B
vs 1 713 B). Pinned: `self-svc-il-64-128-q84-cuts` (2 points) and
`self-svc-il-64-128-q84-t2` (4 points) — the corpus's first streams
whose enhancement layers predict from a scaled lower layer, every
point byte-identical through two independent black-box reference
decoders (corpus 164).

### External tool-combination battery (r450)

The r450 decode-tail sweep (`tests/external_sweep.rs`, an env-gated
harness that decodes `<name>.ivf` / `<name>.yuv` pairs through the
public entry and localizes the first diverging frame/plane) ran an
independent-encoder battery over previously untested pairings —
every stream decoded byte-exact on the FIRST run, zero fixes
needed, and all seven are pinned: coded
`error_resilient_mode` inter chains with hidden ALTREFs
(`ext-erm`), frame-parallel CDF freezing
(`disable_frame_end_update_cdf = 1`, `ext-frame-parallel`),
film-grain × reference scaling (`ext-grain-resize`), monochrome
INTER with `show_existing_frame` repeats (`ext-mono-inter`),
reference scaling × §5.9.8 superres on the SAME frame — two
downscales, three live extents, inside the 2× conformance bound
(`ext-resize-ss`), reference scaling × multi-tile
(`ext-resize-tiles`), and a 4:4:4 10-bit INTER chain
(`ext-444-10bit-inter`). With the 3-operating-point SVC pin the
corpus stands at 150.

### Not yet supported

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

### Still pictures — AVIF / HEIF `av01` items (r460)

`encoder::encode_still_yuv(&YuvFrame, &StillOptions)` (8-bit 4:2:0
sibling `encode_still_yuv420`) codes one intra frame under a §6.4.1
`still_picture = 1` + `reduced_still_picture_header = 1` sequence
header — the shape every AVIF / HEIF image item carries (av1-avif
§2.1) and the one every third-party AVIF producer measured this round
emits — at every §6.4.1 (bit depth, chroma format) pairing including
monochrome (an alpha auxiliary item). `StillOptions`: `base_q_idx`
(0 = lossless; `StillOptions::from_quality(0..=100)` maps a quality
dial onto it, `DEFAULT_STILL_BASE_Q_IDX = 120`), `tile_cols_log2` /
`tile_rows_log2`, `speed` (`Fast` — the default since r464 — the
production ladders; `Balanced` adds the rect partition arms and
fuller filter elections; `Thorough` the exhaustive search plus the
QM / delta-q / superres elections — see the performance section),
`full_range` (§5.5.2 `color_range`) and `reduced_header`
(`false` codes `still_picture = 1` under a full header). Every field
§5.5.1 / §5.9.2 infers on the reduced arm is set to its inferred
value (`OrderHintBits = 0`, the inter tool gates closed,
`disable_frame_end_update_cdf = 1`, `refresh_frame_flags =
allFrames`), and operating point 0 carries the Annex A level elected
from the picture size (`elect_seq_level_idx`: the smallest level
whose `MaxPicSize` / `MaxHSize` / `MaxVSize` admit the frame — 3.0
for 640×480, 4.0 for 1080p, 5.0 for 4K, 6.0 for a 12 MP still; `31`
beyond 6.3). `EncodedStill` carries the bare temporal unit (the AV1
Image Item Data), the IVF wrapper, the reconstruction planes, the
header descriptors and `codec_config: Av1CodecConfig` — the `av1C`
record fields (`seq_profile`, `seq_level_idx`, `seq_tier`,
`high_bitdepth`, `twelve_bit`, `monochrome`,
`chroma_subsampling_x/y`, `chroma_sample_position`,
`initial_presentation_delay`, `config_obus`) with
`from_sequence_header` / `to_bytes` / `parse` /
`matches_sequence_header`, so a container writer fills its property
without touching the bitstream (this crate writes no ISOBMFF boxes).
Decoded output equals the reconstruction planes sample for sample on
every pairing; lossless stills reproduce the input.

**Quality and speed (r460)**: the forward transform's per-size gain
was wrong at every transform size but 16×16 (the decoder rebuilt 4×4
residuals at a quarter of their amplitude, 32×32 at four times) —
fixed, the `Fast` still preset moved from +70.7 % to +17.1 % BD-rate
(PSNR) against a third-party encoder at its default speed on a
640×480 textured still. The `speed` presets tighten the RD ladders,
run a §7.14 deblocking-level election (the pre-r460 intra frames
never deblocked), elect the §7.17 restoration unit size from the
64 / 128 / 256 ladder, quantise AC with a dead zone, and gate the
screen-content tools behind a colour-count probe.
`StillOptions::threads(n)` (encoder option `threads`) searches a
multi-tile still `n`-wide over an automatically derived tile layout,
bit-identical to the sequential encode of the same layout. Layouts
below the §5.9.15 floor are raised to the legal minimum (a 12 MP
picture cannot be one tile).

#### Still-picture performance (r464)

Measured on one 4032×3024 (12 MP) 8-bit 4:2:0 photograph at
`base_q_idx = 128`, release build, Apple M4 Max; wall / CPU seconds
and peak RSS of a process that holds the source (54 MiB of the RSS is
the harness's own input copies) and encodes once. "Before" is 0.1.19
(the r460 presets). The reference encoder is the third-party one at
speed 6 (all-intra, `cq-level 32`, `deltaq-mode 0`): 0.55 s, 109 431
bytes at 39.15 dB luma; BD-rate is Bjontegaard on luma PSNR over four
quantisers (`base_q_idx` 96 / 128 / 160 / 192 vs its `cq-level` 24 /
32 / 40 / 48).

**Where the time went before** (`Fast`, one thread, 84 s; sampled at
5 ms over the whole run):

| Stage | Share |
|---|---|
| Tile search (§5.11.4 partition / mode / TX RD walk) | 31.5 % |
| — of which intra mode pre-screen (66 candidate predictions per leaf) | 34 % of the search |
| — rate-twin symbol pricing | 20 % of the search |
| — forward + inverse transforms | 11 % of the search |
| — TX-availability / CfL / allocation | 14 % of the search |
| Per-superblock syntax-mirror clone (`RateTwin::snapshot`) | 2.9 % |
| §7.17 loop-restoration election (256-sample units only) | 34.7 % |
| §7.15 CDEF election (coarse + refine sweep, two dampings) | 27.7 % |
| §7.14 deblock election | 1.3 % |
| Tile assembly, re-emission, headers | ~1 % |

The restoration election spent 98 % of its time in the §7.17.3 box
filter (the spec's per-4×4-block, per-position `(2r + 1)²` window
re-fetch), the CDEF election 87 % in the §7.15.3 kernel run over all
three planes for every candidate of either plane set, and both
elections first copied every plane to frame-sized `i32` buffers.

**After** (this round; `Fast` one thread is now 55 % tile search,
15 % CDEF, 11 % restoration, 5 % deblock, the rest assembly):

| Preset | Threads | Wall before → after | CPU after | Peak RSS before → after | Bytes | PSNR Y / U / V after |
|---|---|---|---|---|---|---|
| Fast | 1 | 83.8 s → **6.7 s** | 6.7 s | 558 → 378 MiB | 116 173 | 39.15 / 40.48 / 40.08 |
| Fast | 4 | 61.5 s → **2.0 s** | 6.9 s | 1059 → 474 MiB | 116 963 | 39.16 / 40.48 / 40.08 |
| Fast | 8 | 58.0 s → **1.2 s** | 7.4 s | 1526 → 489 MiB | 118 000 | 39.16 / 40.49 / 40.08 |
| Balanced | 1 | 474.8 s → **17.7 s** | 17.7 s | 682 → 377 MiB | 113 211 | 39.12 / 40.43 / 40.01 |
| Balanced | 4 | 308.6 s → **5.5 s** | 18.4 s | 1225 → 473 MiB | 114 156 | 39.12 / 40.43 / 40.02 |
| Balanced | 8 | 287.7 s → **3.4 s** | 19.5 s | 1670 → 502 MiB | 115 646 | 39.13 / 40.43 / 40.04 |
| Thorough | 1 | > 1 h → **928 s** | 927 s | — → 412 MiB | 104 855 | 37.69 / 40.93 / 40.48 |
| Thorough | 8 | 1485.7 s → **136 s** | 1037 s | 2242 → 666 MiB | 108 445 | 37.70 / 40.93 / 40.53 |
| Decode (Fast stream) | 1 | 0.66 s → 0.64 s | | 228 → 211 MiB | | |
| Decode (third-party stream) | 1 | 0.40 s → 0.38 s | | 191 → 173 MiB | | |

BD-rate against the third-party speed-6 encoder: `Fast` **+12.1 % →
+7.9 %**, `Balanced` (the r464 shape) **+7.2 %**. The `Fast` preset
was re-tuned on this picture: the largest transform size only (the
split-size trial cost 1.9 % BD-rate AND a third of the search), the
intra-mode pre-screen (`±1` around the two best directional modes —
the wider refinements cost 0.6 %; chroma on a six-mode shortlist +
the luma mode), proxy-priced TU transform-type choice, partition
early termination at `4/65536 · step²` per sample (free; `8` costs
1.1 % for −14 % search), every eighth self-guided set, one Wiener
round, the CDEF sweep on one unit in 16. The §5.9.17 delta-q election
is `Thorough`-only (it cost 0.26 % BD-rate and doubled `Balanced`).
Exact (bit-identical) speedups: one rate twin per tile, the running-
cost split abort, TU-rect pricing scopes, the O(samples) box filter,
the per-unit CDEF / restoration engines, the luma-only / chroma-only
deblock trials. The threaded walk runs each tile on tile-sized state
(the r460 walk cloned the frame per thread). Memory: sparse
coefficient storage in the committed trees (69 MiB dense before),
lazy local-warp grid, stripe-boundary rows instead of a pre-CDEF
frame copy, band-sampled deblock trials. Every stream decodes to the
encoder's reconstruction sample for sample; the decoder's resident
set is three frame-sized `i32` in-loop buffers plus the mirror
(`PlaneBuffer<i32>` kernels — a `u16` pipeline is the next step
towards the 120 MiB target).

#### Still-picture memory (r479) — the resident set is a window, not the picture

Measured with `examples/encode_bench` (a counting allocator samples
its live bytes, its high-water mark since the previous boundary and
the process RSS at every boundary the encoder's stage probe fires —
`encoder::stage_probe`, doc-hidden; `--trace N` prints every
allocation of at least `N` MiB with its stage, `--sample N` buckets
every `N`-th allocation by call site) on the same 4032 × 3024 device
sample the AVIF crate measures (`docs/image/heif/device-samples/
iphone_13_pro_max.HEIC` decoded by a black-box tool to 8-bit 4:2:0,
10-bit 4:2:0 and 8-bit 4:4:4), `base_q_idx = 102` (`quality = 60`),
`Fast`, one item; `/usr/bin/time -l` peak RSS around a process that
holds the raw bytes plus the `u16` frame (52 MiB at 8-bit 4:2:0 —
the two copies the AVIF registry bench holds too) and nothing else.
The 0.1.21 encoder measured 448 / 563 / 573 MiB at 1 / 4 / 8 workers
here, which reconciles the two earlier figures: the AVIF crate's
465 / 553 / 607 MiB (r478, `quality = 60`, 0.1.21) and the r464 table
above (378 / 474 / 489 MiB at `base_q_idx = 128` on 0.1.19 — the
quantiser moves the committed trees, and 0.1.21 at `q = 128` measures
431 MiB on one worker).

**Where the bytes were** (0.1.21, 8-bit 4:2:0, peak of the live
allocation during each stage; the harness's 52 MiB included):

| Stage | 1 worker | 4 workers | 8 workers | Owner |
|---|---|---|---|---|
| frame state | 126 | 126 | 126 | `u16` reconstruction 36 MiB + the syntax mirror (`PartitionWalker`, 53 bytes per mi) 37 MiB — allocated before the search on every path |
| tile search | 230 | 343 | 343 | per worker: the source cropped to the tile, a tile reconstruction, a tile mirror, the rate twin's clone of it (one picture's worth of each across the workers) + the committed trees (47 MiB: boxed `SyntaxBlock`s + 8 bytes per non-zero coefficient, over-capacity vectors) |
| §7.14 deblock election | 268 | 268 | 268 | a frame-sized `i32` copy of the luma plane (46 MiB) + a `u16` result (23 MiB) per trial, eight trials |
| §7.15 CDEF election + apply | 268 | 268 | 268 | the replay's second frame-scope mirror (37 MiB) + every unit's filtered rectangles held as `i32` (70 MiB) before the first write-back |
| §7.17 restoration election + apply | 249 | 242 | 239 | the replay's mirror again + a frame-sized `u16` copy of each plane under restoration |

**What moved** (every change byte-identical: eleven configurations
pinned against 0.1.21 — 8-bit 4:2:0 at 1 / 4 / 8 workers `Fast` and
1 / 8 `Balanced`, 10-bit 4:2:0 and 8-bit 4:4:4 at 1 / 4 / 8):

* The §7.14 election runs its trials and its final filter on ROW
  WINDOWS (`lf_elect`): the sampled probe keeps the r464 semantics
  (both passes over the band's edges, the rows around the band
  unfiltered, `i32` for one band plus 16-row skirts); the exact
  frame process is a rolling window — pass 0 (vertical edges) is
  applied to rows as they enter, pass 1 (horizontal edges) band by
  band in §7.14.1 order, and a row leaves once no later edge reaches
  it (an edge at row `e` reads `e - 7 ..= e + 6` and writes
  `e - 6 ..= e + 5`, §7.14.6.2 / §7.14.6.4). Applied in place.
* The §7.15 apply writes a superblock row back once the next row's
  windows are built (§7.15 reads unfiltered samples up to 8 luma rows
  past a unit); the §7.17 apply parks one stripe's outputs (a
  rectangle reaches `LOCAL_MARGIN = 4` rows into the neighbouring
  stripes).
* The committed trees ride a compact form (`encoder::committed_tree`):
  a pre-order shape string, a 32-byte record per leaf, one arena of
  transform-unit headers and one of `(raster index, value)` pairs at
  4 bytes each (values outside `i16` escape to a side table), a full
  `SyntaxBlock` only for palette / intra-block-copy / inter /
  variable-transform / delta-lf leaves; the CDEF and restoration
  re-emissions expand one superblock at a time. 47 → 16 MiB.
* `PartitionWalker` materialises `Mvs[]`, `InterpFilters[]`, the
  §5.11.27-29 side-data grids, `DeltaLFs[]` and `LocalValid[]` lazily
  — only an inter or intra-block-copy leaf stamps them, every reader
  treats the empty grid as its pre-fill, and the encoder's snapshot /
  restore / tile-import paths skip them while they are absent. 53 →
  32 bytes per mi on an intra walker; the encoder keeps up to four
  alive (frame, tile, twin, replay), the decoder one.
* The threaded tile-local walk builds the frame-scope reconstruction
  and mirror AFTER the search (they are only stitched into); each
  re-emission receives the previous mirror by value and drops it
  before building its own.
* The search reads the source through `SourceView` (window-local
  coordinates over the frame's planes) and copies each superblock's
  samples into contiguous per-worker scratch (`SbSource`, 12 KiB)
  before its RD search — no per-tile crop, and no 8 KiB-stride reads
  from eight workers (that alone cost the threaded walk 10 %).

**After** (same harness; the rows the AVIF crate's table carries, re-
measured on 0.1.21 and on this round, interleaved on the same machine
under the same load; wall = best of two):

| Layout | Workers | Wall 0.1.21 → r479 | Peak live r479 (search / deblock / CDEF / LR stage) | Peak RSS 0.1.21 → r479 | Bytes |
|---|---|---|---|---|---|
| 8-bit 4:2:0 | 1 | 7.71 → 7.42 s | 153 (153 / 127 / 129 / 151) | 448 → 221 MiB | 1 953 597 |
| 8-bit 4:2:0 | 4 | 3.02 → 2.96 s | 180 (180 / 129 / 141 / 144) | 563 → 247 MiB | 1 964 984 |
| 8-bit 4:2:0 | 8 | 3.02 → 3.00 s | 181 (181 / 130 / 141 / 151) | 573 → 259 MiB | 1 982 434 |
| 8-bit 4:2:0 `Balanced` | 1 | 19.0 → 17.8 s | 151 | 462 → 237 MiB | 1 804 505 |
| 8-bit 4:2:0 `Balanced` | 8 | 6.2 → 6.0 s | 179 | 574 → 270 MiB | 1 820 873 |
| 10-bit 4:2:0 | 1 | 7.61 → 7.21 s | 170 | 440 → 229 MiB | 1 986 994 |
| 10-bit 4:2:0 | 4 | 3.07 → 3.02 s | 198 | — → 264 MiB | 1 998 342 |
| 10-bit 4:2:0 | 8 | 2.73 → 2.70 s | 198 | 601 → 276 MiB | 2 015 980 |
| 8-bit 4:4:4 | 1 | 11.15 → 10.88 s | 249 | 666 → 309 MiB | 2 186 191 |
| 8-bit 4:4:4 | 4 | 4.11 → 4.11 s | 304 | — → 382 MiB | 2 200 731 |
| 8-bit 4:4:4 | 8 | 3.82 → 3.78 s | 304 | 895 → 388 MiB | 2 222 521 |

(The harness holds 70 MiB of the 10-bit rows and 105 MiB of the 4:4:4
rows. This machine was shared with other builds during the round, so
the 4-worker and 8-worker walls do not reach the r464 table's idle-
machine figures; the before / after pairs ran back to back.)

**What stays, and why.** The resident set at 8 workers on 8-bit 4:2:0
is now 52 (harness) + 36 (frame `u16` reconstruction) + 23 (frame
mirror) + 36 (eight tile reconstructions) + 23 + 23 (eight tile
mirrors and their rate twins) + 16 (trees) MiB during the search:

* The frame-scope reconstruction has to exist in full before the
  §7.4 in-loop chain: §7.14 reads reconstructed samples across tile
  boundaries, §7.15 reads deblocked samples 8 rows past a unit, §7.17
  reads CDEF output across unit boundaries and pre-CDEF samples at
  stripe skirts — each stage consumes the previous stage's complete
  output, so the planes cannot be windowed below one frame without
  changing the order the samples are produced in (the elections then
  measure different distortions).
* The committed trees must be retained until the last re-emission:
  the §8.2 arithmetic coder's state is continuous across a tile, so
  stamping the §5.11.56 `cdef_idx` literals or interleaving the
  §5.11.57 `write_lr` symbols means re-running the writer from the
  tile's first symbol.
* A worker's tile reconstruction and mirror are the tile's §5.11
  state; eight tiles in flight on eight workers are one picture's
  worth of each by construction. The rate twin needs its own mirror
  because it commits and restores trial subtrees.
* Samples are `u16` at every bit depth (`ReconState`, the recon the
  API returns, the mirrors' plane views): an 8-bit storage path for
  8-bit layouts would take 18 MiB off the frame reconstruction and 18
  off the tile reconstructions at 8 workers — the next step, left
  for a round that can touch every sample access in the search.
* On this platform freed memory stays in the allocator's zones
  (medium-size chunks are retained per thread and only reused by
  same-sized requests), so peak RSS runs 40–80 MiB above the peak
  live allocation; the gap is the eight workers' freed tile state
  plus the per-unit scratch of the threaded elections.

For the AVIF crate: a single 12 MP item now costs 259 MiB at 8
workers against its 512-pixel grid's 162 MiB (+2.8 % bytes), and a
1024-pixel 4 × 3 grid's 299 MiB — the `auto` threshold could rise from
1 MP to the point where the single item and the grid meet (about
4 MP at 8 workers: the single item's resident set is ~95 MiB plus the
per-worker tile state, the grid's is per tile), and the 1024-pixel
grid is no longer cheaper than the single item.

**Any extent** (r460): a picture whose width / height is not a
multiple of 8 — 257×131, 7×3, 1×1 — is replicated out to the §5.9.5
mi grid internally (the decoder reconstructs every mi block in full,
so the encoder's reconstruction and neighbour mirror span the padded
extent), coded under its TRUE `frame_size` / sequence maximum / §7.17
restoration geometry, and the returned reconstruction is cropped back
(chroma at the rounded-up `(w + ss_x) >> ss_x` extent). r487: the
same holds on every multi-frame entry — the plain GOP, the B-pyramid
and adaptive mini-GOP drivers, the temporal ladder, spatial layers
with and without inter-layer prediction and the spatial × temporal
product (layers may mix on-grid and off-grid extents) — where each
reference plane is additionally replicated out from its TRUE extent
(§7.11.3.3 clamps every reference fetch to the reference's last
column / row; the §7.11.3.3 scale factors and the §6.8.2 bounds use
the true extents), and on the framework (registry) encoder, whose
construction-time probe used to demand multiples of 8 the encode never
needed. `tests/off_grid_extents.rs` runs odd / ×2 / ×4 / one-axis /
sub-mi-block extents × 8- and 10-bit 4:2:0 / 4:4:4 (plus 4:2:2 and
monochrome on the plain GOP) through this crate's decoder and a
black-box decoder. The §5.9.8 superres elections and the
exactness-demand rectangles stay on-grid arms (an off-grid GOP simply
does not arm them). The per-axis
ceiling is `KEY_FRAME_MAX_DIM = 16384` (Annex A level 6.x
`MaxHSize`). Odd-extent stills decode byte-identical through two
independent black-box reference decoders, and wrapped into AVIF by a
black-box muxer they are read by four independent readers (a
`libdav1d`-backed converter byte-exact, an image-processing suite, a
HEIF converter and the OS image framework at the right extent / depth).
`StillOptions::color_description` / the `color_primaries` /
`transfer_characteristics` / `matrix_coefficients` encoder options
signal the §5.5.2 H.273 triple in the sequence header (readers apply
range / matrix conversion from the bitstream, so a container's `colr`
should agree).

The framework `Encoder` (`registry::make_encoder`, registered with
`CodecCapabilities::with_encode`) takes planar YUV / gray frames at
every pairing (`Yuv420P` / `Yuv422P` / `Yuv444P`, the `YuvJ*`
full-range variants, `Gray8`, and the `*P10Le` / `*P12Le` /
`Gray10Le` / `Gray12Le` siblings) and emits one temporal unit per
packet (`keyframe` set, running pts). `CodecOptions` keys
(`registry::Av1EncoderOptions`): `still` (`true` = reduced-header
still per frame — the `av01` item payload; default `false` = KEY
frames under a full sequence header, an all-intra video), `q` /
`base_q_idx` (0..=255, default 120), `quality` (0..=100, overrides
`q`), `lossless`, `speed` (`fast` / `balanced` / `thorough`; default
`fast` since r464 — the measured production point, see the
performance section), `threads` (a count, or `auto` — the default —
which follows the `ExecutionContext` budget the caller grants through
`set_execution_context`: serial until granted, the automatic tile
layout engaging above one thread), `tile_cols_log2` /
`tile_rows_log2` (explicit layouts win over the automatic one),
`full_range` (default from the pixel format), `color_primaries` /
`transfer_characteristics` / `matrix_coefficients`. The `still =
false` all-intra arm rides the same controls (r464;
`encoder::encode_key_frame_yuv_with_options`). `output_params().extradata`
carries the `av1C` record bytes (no `configOBUs`), so a container
writer fills its codec-configuration property directly.

**Decode interop** (r460): 114 stills from four real-world producers
(a libheif-driven encoder via `heif-enc` and ImageMagick, an SVT-AV1
encoder through a black-box AVIF muxer, `aomenc --allintra`) across
1×1 .. 12 MP extents, 8/10/12-bit, 4:2:0 / 4:2:2 / 4:4:4 / monochrome,
alpha auxiliaries, lossless, several qualities, superres / film-grain
/ palette / intra-bc / QM / delta-q / tile / 128-superblock toggles
and both `reduced_still_picture_header` shapes decode byte-identical
to an independent reference decoder with no decoder change; 25 of
them are pinned in `tests/still_interop_conformance.rs` (with the
producers' `av1C` records checked against the in-band sequence
header and fed to the framework decoder as extradata).

The framework decoder honours codec configuration in
`CodecParameters::extradata`: an `av1C` record whose `configOBUs`
carry a Sequence Header OBU, or a bare OBU sequence, is fed to the
session before the first packet, so an `av01` item / sample whose
payload omits the sequence header still decodes (a payload that
repeats it simply re-caches it). Item payloads with or without a
leading temporal delimiter decode alike.

**Mid-stream shape changes** (r482, oxideav-core 0.1.43): the
framework decoder states its output at the stream level
(`output_params()`: the planes' size `UpscaledWidth × FrameHeight`,
the pixel layout, the colour signal, the §5.5.3 picture rate) and
announces every later change in band: `receive_frame` returns one
`Frame::StreamParams` event — payload equal to `output_params()`,
`output_params_generation()` already moved — immediately before the
first frame of the new shape. That covers a new sequence header
(bit depth, subsampling, monochrome, colour, rate) and a new frame
size inside one sequence (§5.9.5 `frame_size_override_flag`, §5.9.7
`frame_size_with_refs`, superres on a resized frame, a §7.21
`show_existing_frame` of a slot at another size). Superres alone is
not a change: the emitted size is the upscaled one. The §5.9.6 render
size is not the emitted size. Frames are queued in output order, so
every old-shape frame (still decoding on a worker or not) comes out
first, at every worker budget and while draining after `flush()`; no
event for the first shape or a constant stream; after `reset()` the
next frame is compared against the last shape announced. Pinned on the
corpus (every stream through the registry decoder at 1 / 2 / 3 / 8
workers: the eight streams with size changes get one event per change,
the rest none, frames byte-identical) and on five black-box `aomenc` /
`SvtAv1EncApp` resize / superres streams in `tests/stream_params.rs`
(byte-identical to two independent reference decoders). The encoder
rejects the event with `Error::Unsupported` (its coded size and
sequence header are fixed at construction).

#### Still-image decode budgets (r475)

Measured on a 4032×3024 (12 MP) 8-bit 4:2:0 single-frame AV1 stream
from a third-party encoder (`cpu-used 6`, `cq-level 32`, deblock +
CDEF + loop restoration on, one tile), release build, Apple M4 Max.
`examples/decode_bench` prints the wall per §7.4 stage through the
direct session (`SpecDecodeSession::last_stage_timings`) and the
end-to-end wall through the registry decoder (the path a HEIF / AVIF
consumer takes) with a digest of the output planes; peak RSS is
`/usr/bin/time -l` on the registry path alone (`mode=registry`; the
harness holds 0.2 MiB of source). Every row decodes byte-identical to
the previous one and to two black-box reference decoders.

| Step | Threads | Wall | Peak RSS | Stage split (ms) |
|---|---|---|---|---|
| r474 (0.1.20) | 1 | 0.640 s | 320 MiB | parse 0 · tiles 190 · deblock 164 · CDEF 225 · LR 55 · store 1 · output 1 |
| hot loops: interior CDEF kernel, sliding-window wide filter, stack DCT scratch | 1 | 0.361 s | 320 MiB | tiles 128 · deblock 81 · CDEF 82 · LR 51 |
| buffers: in-place CDEF (rolling window) + in-place LR (stripe copy + boundary rows), walker released before output, no output clone, still-header store skip | 1 | 0.344 s | 188 MiB (AVIF `reduced_still_picture_header`: 179 MiB, peak live 156 MiB) | tiles 129 · deblock 83 · CDEF 72 · LR 42 |
| threads: tile-parallel intra walk + band-parallel deblock / CDEF / LR (tiled AVIF payload, 4 tiles) | 1 | 0.312 s | 181 MiB (peak live 156 MiB) | tiles 143 · deblock 101 · CDEF 49 |
| | 2 | 0.186 s | peak live 202 MiB | tiles 88 · deblock 52 · CDEF 27 |
| | 4 | 0.122 s | peak live 236 MiB | tiles 61 · deblock 27 · CDEF 15 |
| | 8 | 0.097 s | 321 MiB (peak live 270 MiB) | tiles 51 · deblock 16 · CDEF 10 |
| same, 8-tile IVF still with loop restoration | 1 / 2 / 4 / 8 | 0.328 / 0.187 / 0.119 / 0.092 s | peak live 160 / 204 / 240 / 289 MiB | 8 workers: tiles 41 · deblock 13 · CDEF 13 · LR 5 |

The worker budget is the core `ExecutionContext` the caller grants
through `set_execution_context` (`SpecDecodeSession::set_threads` on
the direct API); the bytes equal the serial decode for any budget
(`tests/decode_threads.rs`), the allocation budget is pinned by
`tests/decode_alloc_budget.rs`. Where the time goes at one thread
now: the §5.11 tile walk ~45 % (symbol decoding, inverse transforms,
intra prediction, reconstruction merge), §7.14 deblocking ~30 %,
§7.15 CDEF ~16 %, §7.17 restoration ~10 %. Still open: the per-mi
grids (~45 MiB at 12 MP; `palette_colors` is 35 MiB of them whenever
palette is enabled) and the `i32` `CurrFrame` (73 MiB; a `u16`
pipeline would halve it), the per-tile state of the parallel walk
(one tile-sized walker per worker in flight), and NEON / AVX2
kernels for CDEF and deblocking.

#### Frame-parallel video decode (r480)

Under a worker budget every frame decodes on a worker thread as soon
as its tiles are in. The split that makes this exact: everything a
later frame's HEADER reads from a reference slot — the §5.9.2 order
hints, frame sizes and `RefFrameType`, §7.20 `SavedGmParams`, the
saved loop-filter deltas and segmentation parameters — is derived
from the storing frame's own header, so the session updates its
`RefInfo` as each header is parsed and the parse never waits for a
decode. The §7.20 payload (planes, §7.19 motion field, CDFs, segment
ids, grain state) lives in a per-slot cell the decode fills in later;
a worker waits for exactly the slots its frame reads (the seven
`ref_frame_idx` entries, which cover the primary reference, and a
predicted film-grain source) and then decodes from the same inputs as
the serial decode. A `show_existing_frame` output waits on its slot's
cell. At most `4 × threads` frames are in flight and at most
`threads` decode at once — a frame waiting on its references holds no
worker — so the independent branches of a hierarchical group and the
next group's anchor decode together. Inside each frame the r475
tile-parallel walk and band-parallel deblock / CDEF / restoration
still run on the same budget (forcing them serial under frame
parallelism costs 15–35 %). A failed or panicking worker marks its
slot failed (readers error instead of hanging), the panic is
re-raised to the caller, and a hidden frame's error surfaces at the
next frame the session admits.

`SpecDecodeSession::decode_temporal_unit_pipelined` returns the shown
frames as `PendingSpecFrame`s (`into_frame` waits); the registry
decoder queues them in output order and answers `NeedMore` while the
head is still decoding (until `flush`). `decode_temporal_unit` and the
serial budget decode in line as before.

1920×1080 8-bit 4:2:0, 120 frames, SVT-AV1 preset 8 (one tile,
16-frame hierarchical groups), release build, Apple M4-class, one
temporal unit per packet (`examples/decode_bench … stream=1`), best
of two; every frame byte-identical to `dav1d` at every budget:

| Step | 1 worker | 2 | 4 | 8 | Peak live (1 / 8) |
|---|---|---|---|---|---|
| 0.1.21 | 28.7 fps | | | 28.6 fps | 95 MiB |
| #27 interior taps + `i32` sums, #28 phase-0 paths, #30 row-slice mirror | 48.4 fps | | | 51 fps | |
| #31 non-reference frames on workers | 50 fps | 79 | | 84 | |
| #32 every frame on a worker | 50 fps | 83 | 132 | 170 | 95 / 373 MiB |

The 8-worker run keeps about four cores busy: a frame starts only
when its references have finished every in-loop pass, so the
hierarchical chain sets the pace and faster per-frame decode raises
the threaded rate in proportion. A 1080p libaom stream with two tile
columns goes 33 → 87 fps at 8 workers.

#### Row-granular frame-parallel decode (r481)

Under a worker budget a frame that later frames read is decoded in two
walks. The first is syntax only (every symbol read and every
mode-info / context grid stamped exactly as in the full walk — AV1
parsing never reads a sample — but nothing predicted or reconstructed);
it stores the frame's §7.20 payload (frame-end CDFs, §7.19 motion
field, segment ids, grain state) at once, so the next frame's walk
waits for this frame's parse rather than its whole decode. The full
walk then runs the §7.4 in-loop passes behind itself in 8-row units
(`decoder::inloop_pipeline`: deblocking pass 0 once a unit is 4 rows
above the walk, pass 1 once pass 0 covers its edges' reach, the
§7.17.6 boundary rows captured once deblocked for good, CDEF once 8
rows below are deblocked, restoration stripe by stripe) and publishes
each row into the slot's planes (`decoder::ref_planes`, a published
prefix readable by any thread) as soon as it is final — about 40 rows
behind the walk. A later frame's walk waits, per inter leaf, for the
rows its references' motion vectors reach (plus the §7.11.3.4 taps;
the whole frame for warped or scaled prediction) and predicts from
that prefix. Multi-tile inter syntax walks parse their tiles
concurrently. The serial and still-picture paths are unchanged, and
every corpus stream decodes byte-identical at 2 / 3 / 8 workers
(`tests/fixture_conformance.rs`).

1920×1080, 300 frames (10 s at 30 fps), one temporal unit per packet
through the registry decoder (`examples/decode_bench … stream=1`),
Apple M5-class on a shared host, release build, best of two; every
frame byte-identical to `dav1d` at every budget. Seconds per clip
before (0.1.21 + r480) → after, peak RSS after:

| Clip | 1 worker | 4 | 8 | 16 | Peak RSS 1 / 8 / 16 |
|---|---|---|---|---|---|
| SVT-AV1 preset 8, 8-bit, one tile | 4.78 → 3.77 s | 1.48 → 1.19 s | 1.37 → 0.77 s | 1.24 → 0.54 s | 113 / 561 / 1021 MiB |
| SVT-AV1 preset 8, 10-bit | 6.05 → 4.50 s | 1.75 → 1.38 s | 1.61 → 0.85 s | 1.46 → 0.59 s | 114 / 645 / 1162 MiB |
| libaom `cpu-used 8`, 2×2 tiles, row-mt | 9.12 → 5.27 s | 6.26 → 2.25 s | 5.98 → 1.88 s | 6.03 → 1.65 s | 115 / 613 / 921 MiB |
| libaom `cpu-used 8`, one tile | 8.80 → 5.14 s | 5.98 → 2.00 s | 5.71 → 1.78 s | 5.66 → 1.65 s | 120 / 524 / 688 MiB |

Where the time goes now. One worker: the tile walk (symbol decoding,
coefficient contexts, inter prediction, inverse transforms) is ~60 %,
deblocking 10–30 % (content dependent), CDEF ~10 %. Many workers:
the syntax walks form the serial chain — each frame's parse needs its
primary reference's frame-end CDFs — at ~4–5 ms per 1080p frame
(libaom one tile: ~150 fps), and a multi-column frame's full walk
publishes rows only as its last tile column passes them. The resident
set grows with the workers (one frame-sized walker and `i32`
`CurrFrame` per running frame).

#### Threading model at a glance

All three levels are in and run together on one budget: tiles of a
frame (§5.11 walks in parallel, intra and inter), the in-loop filters
(deblocking / CDEF / restoration by row band on stills, in 8-row units
behind the walk on video) and frames (each frame on a worker, waiting
per inter leaf only for the reference rows its motion vectors reach).
Threads are plain `std::thread` (no thread-pool dependency); the
budget is the core `ExecutionContext` (`Decoder::set_execution_context`)
or `SpecDecodeSession::set_threads`, serial by default, and every
budget is byte-identical to the serial decode. On targets that cannot
start a thread (bare WebAssembly) every budget runs serial.

r484, Apple M5 Max (18 cores), release build, one temporal unit per
packet through the registry decoder (`examples/decode_bench …
stream=1`), synthetic `testsrc2` content; every output byte-identical
to `dav1d` (MD5 of all planes) at 16 workers:

| Clip | 1 worker | 2 | 4 | 8 | 16 | Peak RSS 1 / 16 |
|---|---|---|---|---|---|---|
| 1080p, 300 frames, SVT-AV1 preset 8, one tile | 75 fps | 139 | 215 | 366 | 504 fps | 146 / 969 MiB |
| 1080p, 300 frames, libaom `cpu-used 8`, 2×2 tiles | 55 fps | | 129 | 156 | 178 fps | 135 / 1026 MiB |
| 2160p, 120 frames, SVT-AV1 preset 8 | 21 fps | | | 96 | 134 fps | 464 / 2790 MiB |

#### Entropy coding and kernel throughput (r487)

Byte-identical work only: every coded byte of the encoder and every
decoded sample equal 0.1.23 (the digests of each row below agree
before and after; the conformance corpus pins are unchanged).

What changed, each derived from the spec's process description:

- **§8.2 symbol decoder** — `SymbolValue` and the unread partition
  bits share one 64-bit register. §8.2.6 step 6, `SymbolValue =
  paddedData ^ ( ( ( SymbolValue + 1 ) << bits ) - 1 )`, is `(
  SymbolValue << bits ) | ~paddedData` over the low `bits` bits, so
  with the partition bits held inverted beneath the value a
  renormalisation is one shift, the search compares the top 16 bits and
  `SymbolValue -= cur` subtracts `cur << 48`; the register refills up
  to seven bytes at a time. CDFs of length 3 / 4 / 5 (the coefficient
  alphabets) are read at a compile-time length: `cur` strictly
  decreases with the candidate index, so the search COUNTS the
  candidates above `SymbolValue` instead of branching, and the §8.3
  adaptation is a fixed-length select between its two arms.
- **Symbol writer** — `low` is a byte vector plus a 64-bit window with
  carry propagation (the earlier form kept one `bool` per bit and
  rippled every offset through it).
- **§5.11.39 coefficients** — the writer keeps the running levels in
  the decoder's padded `u8` layout, so the §8.3.2 neighbour sums need
  no in-block test and one `coeff_br` context serves a coefficient.
- **§7.13.2.3 inverse DCT** — the butterfly schedule is recorded once
  per size and replayed over eight rows, then eight columns, at a time
  in fixed-width lanes. A magnitude bound propagated through the
  recorded schedule gives the largest input for which nothing can
  leave 32 bits; groups under it run in 32-bit lanes, the rest in
  64-bit lanes, both computing the same integers.
- **Forward DCT** — the inverse transform's response matrix has
  mirror-symmetric even columns (equal, on their first half, to the
  half-size matrix) and antisymmetric odd ones, so the transpose inner
  products fold: a third of the multiplies at 64 points, the same
  exact sums.
- **§7.15 CDEF** — interior filter rows and the direction search in
  16-bit lanes (every quantity of the sample process fits).
- **§7.17 restoration** — Wiener passes tap by tap across a row; the
  self-guided `a2` from a table, the never-read `A` / `B` rows of the
  first pass not computed.
- **§5.11.50 palette context** — resolved once per neighbour triple
  (729 entries) and looked up.
- **§7.11.2.4 directional prediction** — `base` advances by a fixed
  step along a row (or a column) and `shift` is constant along it, so
  each row / column is one blend over a run of the edge.
- Residual merge and intra prediction store row slices and allocate
  nothing per block.

Each rewrite is pinned by a test against the form it replaces (the
bit-serial writer, the scalar transform kernels, the dense forward
inner products, the per-sample CDEF process, the literal palette
process over every neighbour triple, the per-sample directional
predictor over every size, angle and upsampling flag).

One 4032×3024 (12 MP) photograph, `speed = fast` (the default and the
fastest preset), `base_q_idx = 120` (the default) and `0` (lossless),
release build, Apple M5 Max (18 cores) on a host shared with other
jobs (load average 5–7 during the runs). "Before" (0.1.23) and
"after" ran interleaved; every figure is the MEDIAN of 3 (encode), 5
(still decode) or 4 (video) runs. Decode is through the registry
decoder on the 8-tile streams the 8-thread encodes produced; peak RSS
is the whole process (`/usr/bin/time -l`; the encoder's includes
52 MiB of source the harness holds).

| Operation | Workers | Wall before → after | Ratio | Peak RSS before → after |
|---|---|---|---|---|
| Encode, 8-bit lossy | 1 | 11.52 → 7.72 s | 1.49× | 225 → 222 MiB |
| | 8 | 2.76 → 2.25 s | 1.23× | 318 → 306 MiB |
| Encode, 8-bit lossless | 1 | 2.36 → 1.39 s | 1.70× | 385 → 331 MiB |
| | 8 | 0.78 → 0.68 s | 1.15× | 456 → 402 MiB |
| Encode, 10-bit lossy | 1 | 4.50 → 3.79 s | 1.19× | 173 → 171 MiB |
| | 8 | 1.42 → 1.30 s | 1.09× | 244 → 234 MiB |
| Encode, 10-bit lossless | 1 | 3.04 → 1.52 s | 1.99× | 409 → 321 MiB |
| | 8 | 0.79 → 0.64 s | 1.23× | 478 → 370 MiB |
| Decode, 8-bit lossy | 1 | 0.241 → 0.181 s | 1.33× | 160 → 160 MiB |
| | 8 | 0.062 → 0.051 s | 1.22× | 278 → 276 MiB |
| Decode, 8-bit lossless | 1 | 0.785 → 0.568 s | 1.38× | 178 → 178 MiB |
| | 8 | 0.197 → 0.099 s | 1.99× | 296 → 294 MiB |
| Decode, 10-bit lossy | 1 | 0.253 → 0.188 s | 1.35× | 137 → 137 MiB |
| | 8 | 0.065 → 0.054 s | 1.20× | 238 → 230 MiB |
| Decode, 10-bit lossless | 1 | 1.044 → 0.791 s | 1.32× | 172 → 172 MiB |
| | 8 | 0.221 → 0.137 s | 1.61× | 263 → 256 MiB |

1080p 8-bit 4:2:0 inter decode, one temporal unit per packet through
the registry decoder (`examples/decode_bench … stream=1`), synthetic
`testsrc2` content, same host and method:

| Clip | Workers | Before → after | Ratio | Peak RSS before → after |
|---|---|---|---|---|
| 300 frames, one tile, hierarchical groups (third-party encoder A) | 1 | 75.0 → 93.6 fps | 1.25× | 121 → 128 MiB |
| | 8 | 365 → 471 fps | 1.29× | 579 → 539 MiB |
| 120 frames, 2×2 tiles (third-party encoder B) | 1 | 53.1 → 56.2 fps | 1.06× | 105 → 121 MiB |
| | 8 | 145 → 154 fps | 1.06× | 567 → 626 MiB |

The resident set is unchanged by design (the sample planes are still
`i32`); the encoder's lossless peak drops because the symbol writer no
longer holds one byte per coded bit. The video figures vary by about
±20 MiB between identical runs (allocator reuse and, when threaded,
how many frames happen to be in flight).

Where the remaining time goes (sampled, one worker):

- **Lossless decode** — still the §5.11.39 walk: the coefficient loop
  itself 25 % (scan and level bookkeeping, two passes per 4×4 block),
  symbol reads and renormalisation 30 %, the §8.3.2 base context 8 %,
  WHT + dequantisation 15 %, intra prediction 5 %.
- **Lossy decode** — CDEF 30 % (the filter rows narrow each `i32`
  sample run to 16 bits before they can use the lanes), deblocking
  17 % (the per-edge table walk more than the filters), inverse
  transforms 11 %, restoration 4 %, coefficients + symbols 10 %.
- **Lossy 8-bit encode** — no single kernel any more: symbol pricing
  14 % (the counting writer, its CDF adaptation and the palette
  colour-map pricing — every palette candidate is priced by writing
  its whole map, a search-side cost; 10-bit pictures, where the
  palette election is closed, encode twice as fast), intra prediction
  and mode screening 15 %, the restoration election 10 %, forward
  transforms 9 %, price-scope snapshots 5 %, the CDEF election 4 %.
- **Lossless encode** — the coefficient writer 21 %, symbol writes
  21 %, directional intra prediction 8 %, per-block allocation 6 %.
- **1080p inter decode** — the §7.11.3.4 convolution 15 %, inverse
  transforms 7 %, CDEF 9 %, coefficients + symbols 20 %.

(The `i32` sample planes this section ends on were replaced in r488,
below.)

#### 16-bit sample planes (r488)

Byte-identical work only: every decoded sample and every coded byte
equal 0.1.24 (the digests of each row below agree before and after;
the conformance corpus pins are unchanged).

- **`CurrFrame` is 16 bits per sample.** A stored sample is always
  post-`Clip1` (`0 ..= (1 << BitDepth) - 1`, at most 4095), so the
  frame being decoded no longer needs `i32` cells: the block walk
  (prediction, the §7.12.3 residual merge, palette, CfL), the tile
  merge, every in-loop stage, the film-grain copy and the §7.3
  tile-list output run on `u16` planes, and the §7.20 reference store
  (already `u16`) is a plain row copy. Wider values exist only inside
  the kernels that compute them.
- **In-loop kernels generic over the storage type.** `loop_filter`,
  `cdef`, `loop_restoration`, `superres` and `film_grain` take
  `PlaneBuffer<'_, S>` with `S: Sample` (`u8`, `u16`, `i32`): load
  widens to the `i32` the spec's process computes with, store narrows
  the clipped result. The CDEF filter rows and the direction search
  fill their 16-bit lanes straight from the plane (no per-run
  narrowing), the deblocking edge kernel gathers its taps once, and
  the restoration kernels read through the stripe source as before.
  The encoder's elections keep calling the same kernels on their own
  planes.
- **No prediction scratch.** Inter prediction used to mirror each
  leaf into a second full-frame `u16` copy of every plane and back;
  with a 16-bit `CurrFrame` the §7.11.3 process writes its leaf in
  place.
- **Encoder price scopes** reuse the previous scope's buffers
  (30.7 M → 25.8 M allocations on the 12 MP lossy encode below; the
  wall clock is within the noise).

Same pictures, clips, host and method as the r487 tables (Apple M5
Max, release build, "before" = 0.1.24 and "after" interleaved on a
host shared with other jobs; MEDIAN of 5 still decodes, 3 video
decodes, 3 encodes; peak RSS is the whole process). The wall-clock
columns moved with the host load between the two rounds — compare
within a row.

| Operation | Workers | Wall before → after | Peak RSS before → after |
|---|---|---|---|
| Decode 12 MP, 8-bit lossy | 1 | 0.197 → 0.180 s | 160 → 124 MiB |
| | 8 | 0.076 → 0.065 s | 281 → 205 MiB |
| Decode 12 MP, 8-bit lossless | 1 | 0.846 → 0.851 s | 178 → 143 MiB |
| | 8 | 0.179 → 0.187 s | 287 → 219 MiB |
| Decode 12 MP, 10-bit lossy | 1 | 0.201 → 0.188 s | 137 → 100 MiB |
| | 8 | 0.086 → 0.065 s | 248 → 162 MiB |
| Decode 12 MP, 10-bit lossless | 1 | 1.065 → 1.139 s | 172 → 137 MiB |
| | 8 | 0.273 → 0.266 s | 260 → 189 MiB |
| 1080p, 300 frames, one tile | 1 | 55.3 → 58.7 fps | 133 → 120 MiB |
| | 8 | 205 → 216 fps | 570 → 385 MiB |
| | 16 | 458 → 485 fps | 917 → 711 MiB |
| 1080p, 120 frames, 2×2 tiles | 1 | 57.5 → 63.2 fps | 100 → 94 MiB |
| | 8 | 123 → 125 fps | 510 → 365 MiB |
| | 16 | 130 → 135 fps | 757 → 546 MiB |
| Encode 12 MP, 8-bit lossy | 1 | 9.82 → 9.66 s | 222 → 220 MiB |
| | 8 | 3.30 → 2.31 s | 317 → 318 MiB |
| Encode 12 MP, 8-bit lossless | 1 | 2.09 → 2.11 s | 343 → 340 MiB |
| | 8 | 0.93 → 0.85 s | 403 → 408 MiB |
| Encode 12 MP, 10-bit lossy | 1 | 4.66 → 4.69 s | 184 → 181 MiB |
| | 8 | 1.51 → 1.50 s | 239 → 236 MiB |
| Encode 12 MP, 10-bit lossless | 1 | 1.82 → 1.67 s | 323 → 330 MiB |
| | 8 | 1.00 → 0.99 s | 383 → 382 MiB |

The decoder's own high-water mark (counting allocator) on the
one-tile clip at 16 workers went from 736 to 543 MiB. The encoder is
unchanged in time and memory this round (its planes were already
16-bit; the 8-worker lossy row is host noise), and so is lossless
decode time (bound by the coefficient walk, not by sample storage).

Where the time goes now (sampled, one worker; the encoder sampled
before the price-scope change): 12 MP lossy still —
CDEF filter 28 %, deblocking 13 %, inverse transforms 10 %, symbol
reads 9 %; 1080p inter (2×2-tile clip) — deblocking 18 % plus 4 % for
its edge table, the §7.11.3.4 convolution 18 %, coefficients +
symbols 14 %, CDEF 5 %; 12 MP lossy encode — symbol pricing 22 %
(counting writer + CDF adaptation), palette colour-map pricing 11 %,
forward DCT 11 %, price-scope snapshot / restore 8 %.

Still open: 8-bit storage of the picture being reconstructed (the
reference store keeps 8-bit pictures a byte per sample since r497 —
see below; the walker's `CurrFrame` is 16-bit), a deblocking pass that decides filter lengths per edge run
before filtering, the encoder's per-candidate CDF-context copy and
per-mode prediction buffers, and the frame-parallel residue of the
2×2-tile clip (8 → 16 workers gains 8 %).

#### Inter encode effort, single-parse frame-parallel decode, tile-parallel inter decode (r489)

**Encoder — `encode_gop_yuv_with_options` / `GopEffort`.** The KEY + P
GOP encoder had one speed: exhaustive. A sample of it on 8 frames of
320×240 (`testsrc2`, `base_q_idx` 120, 92 s on a quiet machine) shows
where the time went. By structure: every square node from 64×64 down to 4×4 codes an
inter leaf, an intra leaf, eight rectangular / T / strip shapes and
the recursive split; every inter leaf scans a 9×9 step-4 grid over ±16
plus a 7×7 refinement per reference (about 130 block SSDs, each sample
edge-clamped), refines 16–24 sub-pel positions and scores some 18 mode candidates, 34
masked-compound, 20 inter-intra, three filter and the OBMC / warp arms
— each a full three-plane prediction through the decoder's leaf driver
— then runs a transform-depth ladder with up to 16 transform types per
unit under exact bit pricing; and the frame is searched two to four
times over (quantiser-matrix ladder, delta-q arm), the GOP again for
each film-grain candidate. By self time: 16 % copying (rate-twin
writer-state clones and per-unit price forks), 14 % the sub-pel
convolution, 10 % the leaf mode loop, 7 % the allocator, 6 % mask
blends, 5 % transforms.

`GopEffort::Best` keeps that search (byte-identical to
`encode_gop_yuv_with_q`). The four bounded levels restructure it:

- **Partition walk** top-down to 8×8. Each node is coded as one inter
  leaf first; a leaf whose residual quantises to nothing, or whose
  distortion is at the quantiser's noise floor, ends the descent; the
  intra arm runs only on unsettled nodes; `PARTITION_SPLIT` is
  abandoned as soon as the children coded so far cost more than the
  leaf. Node decisions are priced by the real symbol sequence, on one
  rate twin per tile that moves by block-scope snapshots (the
  exhaustive walk clones the whole-frame write state per superblock
  and per candidate).
- **Motion search.** The §7.10.2 stack predictors are scored first and
  end the leaf's search when one predicts to within the noise floor.
  Otherwise one integer search per reference, seeded by the stack and
  by the vectors already settled for the parent and neighbouring
  blocks — a shrinking four-point pattern on SAD with a row-wise early
  exit — then sub-pel refinement around its winner only. The second
  reference and the compound pair are searched only while the block is
  still above the floor.
- **Candidates** are scored on a luma-only prediction (the decoder's
  own §7.11.3 kernel); chroma is predicted once, for the winner. One
  residual pass per leaf with dead-zone rounding.
- **Frames** code a fixed `EIGHTTAP` filter and no motion-mode /
  skip-mode symbols, and are searched once.

Apple M-series, release build, one thread, medians of five in one
quiet session (the exhaustive row is one run; on the same machine
shared with a dozen other builds the default level measured up to
1.2 s and the exhaustive encoder 99.9 s); `cargo run --release --example gop_bench -- --raw
<clip>.yuv --size WxH --frames 8 --q Q --effort E`; clips from `ffmpeg
-f lavfi -i testsrc2=…` / `mandelbrot=…` / `testsrc2,noise=alls=6`.
Every stream decodes to the encoder's reconstruction in this crate's
decoder and in a black-box decoder process.

| 8 frames | effort | time | bytes | luma PSNR |
|---|---|---|---|---|
| `testsrc2` 320×240, q 120 | all-intra (`StillSpeed::Fast`) | 0.36 s | 16 549 | 45.55 dB |
| | `Fastest` | 0.14 s | 12 315 | 44.19 dB |
| | `Fast` | 0.19 s | 11 609 | 45.26 dB |
| | `Balanced` (default) | 0.56 s | 10 523 | 44.42 dB |
| | `Thorough` | 1.37 s | 10 372 | 44.63 dB |
| | `Best` (the pre-r489 encoder) | 91.8 s | 4 972 | 39.55 dB |
| `mandelbrot` zoom 320×240, q 90 | all-intra | 0.47 s | 93 963 | 41.69 dB |
| | `Fastest` / `Fast` | 0.15 s / 0.33 s | 33 041 / 31 359 | 41.03 / 41.80 dB |
| | `Balanced` / `Thorough` | 0.75 s / 1.62 s | 27 415 / 27 475 | 41.52 / 41.61 dB |
| noisy `testsrc2` 352×288, q 90 | all-intra | 0.59 s | 68 084 | 38.32 dB |
| | `Fastest` / `Fast` | 0.51 s / 0.76 s | 50 245 / 43 039 | 37.90 / 38.27 dB |
| | `Balanced` / `Thorough` | 1.59 s / 2.62 s | 33 159 / 32 851 | 38.12 / 38.14 dB |

The exhaustive encoder lands on a different operating point at the
same `base_q_idx` (its exact-priced skip-mode and residual elections
trade about 5 dB for half the bytes), so compare by rate at matched
quality: on the `testsrc2` clip `Balanced` reaches 38.43 dB in 5 455 B
(q 160) and 51.45 dB in 15 649 B (q 60); all-intra needs 11 339 B for
40.12 dB and 23 078 B for 51.78 dB; `Best` codes 39.55 dB in 4 972 B
and 46.20 dB in 12 442 B (q 60, 111 s). Interpolated at 39.55 dB the
default costs about 6.4 kB — some 40 % under all-intra and some 30 %
over the exhaustive search, at well under 1 % of its time. Not in the
bounded search: rectangular and 4×4 partitions, masked / inter-intra
compounds, OBMC and warped motion, switchable filters, the skip-mode
leaf (its election at this encoder's λ costs more than it saves once
it stops the partition descent — measured).

**Encoder threading for inter frames.** Under `GopOptions::threads`
(serial by default) the bounded efforts search the tiles of a
multi-tile frame on workers: each worker searches its share of the
tiles on its own search state — a tile reads nothing another tile of
its frame writes — and the shares are stitched (reconstruction and
motion-vector mirror by tile rectangle, trees in tile order, the write
state rebuilt by the one write pass that produces the bytes). The KEY
frame's tile search and the CDEF election ride the same budget. The
stream is identical at every budget (`tests/gop_effort.rs`). 8 frames
of 1280×720 `testsrc2`, `Balanced`, q 120, 4×2 tiles (`gop_bench …
--tiles 2x1 --threads N`), medians of five: 2.73 s at 1 thread,
1.79 s at 2, 1.45 s at 4, 1.03 s at 8 (85 646 B, 43.04 dB at each). What still
runs serial per frame: the stitch's write pass, the CDEF
application, and the frame chain itself.

**Through the framework.** The registry encoder used to code every
frame as a KEY frame. Options `gop = N` (`1..=64`; default `1`, the
behaviour so far) and `effort` (`fastest` … `best`, default
`balanced`) switch it to inter coding: it collects `N` frames, codes
them as one KEY + P group and emits one packet per frame, the first of
each group flagged as the sync sample (`flush` codes a shorter last
group). Quality (`q` / `quality` / `lossless`), the colour signalling,
the tile options and the `ExecutionContext` thread budget apply as on
the intra modes; every group is an independent coded video sequence.

**Decoder — one parse per frame.** Under a worker budget a referenced
frame walks its syntax first (so the next frame's walk can start from
its end CDFs, motion field and segment map) and then walks again to
reconstruct. The second walk decoded every symbol a second time. The
syntax walk now records the value of every symbol and bool it reads —
one byte each — and the reconstruction walk replays that tape: no
arithmetic decoding and no CDF adaptation the second time round (the
one-tile row of the table below is this change alone).

**Decoder — tile-parallel inter frames.** Intra tiles already decoded
on tile-sized walkers in parallel; inter tiles did not, because the
inter arms read frame-level state at frame positions. Each tile worker
now owns one frame-scope walker, walks the tiles it draws on it (tiles
write disjoint rectangles), and the frame walker imports each finished
rectangle (mode-info grids, samples, restoration units); the in-loop
filters advance, and the §7.20 rows publish, as each tile row
completes. The workers come out of the session's budget: a frame
decoding on a frame worker holds one turn and takes — without waiting
— only the turns that are free at that moment, so frames and tiles
together never run more than the granted threads (a frame that finds
no free turn walks its tiles serially, on no second walker). Output is
identical at every budget (`tests/decode_inter_tiles.rs`: 2×2 / 4×2
layouts, 4:2:0 / 4:4:4, with CDEF and loop restoration, 1 / 2 / 3 / 4
/ 8 workers through the registry decoder and a direct session). The
same work fixed a latent frame-parallel fault: a leaf whose vector
reaches above the frame clamps every read to the top rows but waited
for none of them, so the first such leaf of a frame could read a
reference before its first rows were published (decode error, never
wrong pixels).

1080p, 120 frames, a black-box encoder at its preset 8 (`testsrc2`),
one temporal unit per packet through the registry decoder
(`examples/decode_bench <clip> threads=N stream=1 mode=registry`),
frames per second, median of five runs, before and after measured in
the same quiet session; the digests of all planes agree before / after
and across budgets.

| Clip | 1 worker | 2 | 4 | 8 |
|---|---|---|---|---|
| random-access GOP, one tile | 109.5 → 108.5 | 199.6 → 206.4 | 316.7 → 320.7 | 471.3 → 492.2 |
| random-access GOP, 2×2 tiles | 114.9 → 113.4 | 187.1 → 211.0 | 339.8 → 338.4 | 484.3 → 492.5 |
| low-delay GOP, 4×2 tiles | 97.2 → 96.6 | 170.3 → 184.7 | 237.3 → 258.8 | 237.5 → 262.1 |

One worker takes neither path (no syntax-only walk, no tile threads).
The gains are modest because the frame level already spends the
budget: with frames on every turn there are few free ones for tiles,
and a turn is held by a frame even while it waits for reference rows.
A first version that gave every frame `threads` tile workers on top of
the frame workers measured 231 / 448 / 562 fps on the 2×2 clip and
199 / 308 / 326 fps on the low-delay clip — by running several times
the granted thread count (and tripling the resident set), which the
threading policy rules out. The headroom it shows is real, though: a
turn that is released while its frame waits on a reference would let
the tile workers of the frame being waited on use it within the
budget. Peak resident set on the low-delay clip is unchanged (232 →
217 MiB at 4 workers, 345 → 339 MiB at 8).
`SpecDecodeSession::set_inter_tile_parallel(false)` (registry decoder
option `inter_tile_parallel=false`) keeps the serial tile walk of
inter frames with the same samples.

**Decoder — film-grain opt-out.** `SpecDecodeSession::set_film_grain(
false)` (registry decoder option `film_grain=false`) outputs frames
without §7.18.3 synthesis — the pre-grain reconstruction, exactly the
samples the reference store holds, and what a black-box decoder
outputs with its own grain switch off (`tests/film_grain_opt_out.rs`).
The default is the conformant, grained output.

## WebAssembly

The decoder and encoder run on `wasm32-unknown-unknown` (no clock, no
threads): the per-stage decode timings read zero there and every
worker budget runs serial, with output byte-identical to the native
build. CI checks the library for that target and runs `wasm-probe/`
— a resize + superres decode through the registry decoder and a still
encode, both under a multi-thread budget — under Node, comparing its
digest with the native one.

#### In-loop filters, film grain and the 8-bit reference store (r497)

Byte-identical work: every stream below decodes to the same digest
before and after, each equals `dav1d`'s output (MD5 of all planes),
and the conformance pins are unchanged.

A wider black-box matrix ran on the final code as well: 296 streams
from `aomenc` and `SvtAv1EncApp` — five extents from 64×64 to 640×360
including the odd 201×113, 8 and 10 bits, 4:2:0 / 4:4:4 / 4:2:2 /
monochrome, eight tool settings each (two quantisers with and without
lagged alt-refs, loop restoration, film grain, 2×2 tiles, superres,
dynamic resize, screen content) — decoded at 1 and 4 workers and
compared with `dav1d` plane for plane: 592 of 592 comparisons
identical (40 combinations an encoder refused to produce are not
counted).

Method: Apple M5 Max, release build, `examples/decode_bench`; streams
made with black-box encoders from a synthetic source (`testsrc2` +
noise blended with `mandelbrot`): `aomenc --cpu-used=8 --cq-level=34
--tile-columns=1 --tile-rows=1` and `SvtAv1EncApp --preset 9 --crf
34`, 16 frames at 1080p and 8 at 2160p, 8 and 10 bits; a
loop-restoration stream (`aomenc --cpu-used=4 --enable-restoration=1`)
and a film-grain stream (`--film-grain-test=3`), 10 frames at 1080p.
The host was shared with other builds during the runs, so wall times
are the best of 7 – 8 and the retired-instruction counts
(`/usr/bin/time -l`), which do not depend on the load, are given too.

Stage times, one worker, whole clip (`mode=direct`), before → after:

| Clip | Deblocking | CDEF | Film grain | All stages |
|---|---|---|---|---|
| 1080p 8-bit, `aomenc` | 119.8 → 65.7 ms | 43.3 → 31.1 ms | | 357 → 317 ms |
| 1080p 10-bit, `aomenc` | 119.4 → 62.9 ms | 60.9 → 42.5 ms | | 389 → 300 ms |
| 2160p 8-bit, `aomenc` | 213.6 → 123.7 ms | 126.8 → 73.3 ms | | 785 → 672 ms |
| 2160p 10-bit, SVT-AV1 | 73.3 → 43.7 ms | 43.2 → 43.9 ms | | 506 → 479 ms |
| 1080p 8-bit, loop restoration | 58.2 → 32.7 ms | 31.5 → 19.8 ms | | 263 → 218 ms |
| 1080p 8-bit, film grain | 89.5 → 42.0 ms | 33.1 → 21.6 ms | 141.4 → 45.7 ms | 419 → 243 ms |
| 1080p 10-bit, film grain | 74.8 → 39.8 ms | 42.6 → 30.0 ms | 148.8 → 68.6 ms | 403 → 274 ms |

Loop restoration itself was 14 ms of the restoration clip before and
after (5 % of the decode; its row-wise kernels were left as they
are). What remains is the tile walk (parse + prediction + inverse
transforms): 55 – 75 % of a one-worker decode.

End to end through the registry decoder, one temporal unit per packet
(`mode=registry stream=1`), before → after:

| Clip | fps, 1 worker | Instructions (1 worker) | fps, 4 workers | fps, 8 | fps, 16 | Peak RSS, 1 worker |
|---|---|---|---|---|---|---|
| 1080p 8-bit, `aomenc` 2×2 tiles | 59.4 → 74.2 | 6.26 → 4.65 G | 64.5 → 89.9 | 66.7 → 104.2 | 65.5 → 97.9 | 110 → 89 MiB |
| 1080p 8-bit, SVT-AV1 | 87.1 → 95.3 | 3.77 → 3.45 G | 129.4 → 143.2 | 142.4 → 155.0 | 168.9 → 198.0 | 97 → 79 MiB |
| 1080p 10-bit, `aomenc` | 55.7 → 69.5 | 6.55 → 4.91 G | 63.8 → 78.9 | 66.8 → 84.4 | 62.8 → 82.4 | 112 → 117 MiB |
| 1080p 10-bit, SVT-AV1 | 85.9 → 90.6 | 3.64 → 3.39 G | 140.5 → 148.1 | 159.5 → 170.1 | 168.4 → 180.1 | 96 → 97 MiB |
| 2160p 8-bit, `aomenc` | 15.1 → 18.7 | 11.35 → 8.72 G | 18.8 → 23.8 | 18.5 → 27.4 | 19.6 → 26.5 | 319 → 235 MiB |
| 2160p 8-bit, SVT-AV1 | 20.0 → 21.2 | 7.79 → 6.96 G | 37.1 → 41.3 | 47.3 → 51.4 | 49.3 → 52.9 | 232 → 183 MiB |
| 2160p 10-bit, `aomenc` | 13.2 → 15.8 | 11.14 → 8.58 G | 17.0 → 19.1 | 16.9 → 22.7 | 20.1 → 24.8 | 332 → 333 MiB |
| 2160p 10-bit, SVT-AV1 | 17.7 → 18.6 | 7.39 → 6.65 G | 39.9 → 44.9 | 48.7 → 52.7 | 48.4 → 53.2 | 237 → 233 MiB |
| 1080p 8-bit, film grain | 25.8 → 41.5 | 7.65 → 4.08 G | 56.2 → 75.7 | 60.7 → 74.7 | 59.0 → 72.9 | 168 → 68 MiB |
| 1080p 10-bit, film grain | 25.3 → 40.9 | 8.24 → 4.85 G | 44.9 → 56.1 | 45.6 → 56.2 | 44.8 → 55.0 | 165 → 105 MiB |

(Worker counts are the opt-in `ExecutionContext` budget; the library
default is serial. 8-frame / 16-frame clips leave little for frame
threading to chew on — the 300-frame figures of the r484 table above
are the ones to read for scaling.)

What changed:

* **Deblocking (§7.14).** The four-line edge kernel is one routine
  per tap count the edge reads (4, the chroma 6, 8, 14) with
  constant-length lane loops: a vertical edge gathers one contiguous
  run per line, a horizontal one one run per tap; the §7.14.6.2 masks
  are lane-wise; the §7.14.6.4 wide filters are one sliding sum over
  all four lanes. The frame's edge table takes a block's four levels
  from a per-frame table of its (segment, reference, `modeType`) class
  when the block carries no loop-filter delta.
* **CDEF (§7.15).** A tap of zero strength is not evaluated: a flat
  block (`var = 0`, primary strength 0) runs the eight secondary taps
  only, a zero secondary strength the four primary ones. Where only
  one strength is in play the neighbour min / max is not computed
  either: the weights of one group total 12 of 16, so `x + delta`
  already lies between the neighbours the sum read and the final
  `Clip3` is the identity.
* **Film grain (§7.18.3).** Noise stripes are built by row (a slice of
  the 73 × 82 template plus the left-edge blend) into 16-bit storage,
  and each output row takes its noise straight from the stripes — the
  full-size noise image, an `i32` per sample per plane, is gone (most
  of the resident-set drop of the grain rows above). Planes without scaling points build no stripes; the
  interpolated `scale_lut` of a 10 / 12-bit stream is computed once
  per frame.
* **8-bit pictures are stored a byte per sample.** The §7.20 reference
  store was 16 bits at every depth. The §7.11.3.4 convolutions and the
  §7.11.3.5 warp filter are now generic over the stored sample type
  and dispatch once per block; the picture being reconstructed stays
  16-bit (one per frame in flight), so no reconstruction code is
  duplicated and the store narrows rows as they become final. Peak
  live heap of a streamed one-worker decode: 1080p 64 → 43 MiB, 2160p
  170 → 122 MiB; decode speed is unchanged by it (3.448 → 3.455 G
  instructions on the 1080p SVT-AV1 clip). Going further — an 8-bit
  `CurrFrame` — would take one more picture per frame in flight
  (3 MiB at 1080p, 12 MiB at 2160p per worker) at the price of making
  the §5.11 walker, intra prediction and reconstruction generic over
  the sample type; sized against that cost, it was left.

## Module layout

`obu`, `sequence_header`, `frame_header`, `tile_info`,
`uncompressed_header_tail`, `symbol_decoder`, `cdf`, `scan`,
`transform`, `qmatrix`, `superres`, `loop_filter`, `loop_restoration`,
`cdef`, `film_grain`, `inter_pred`, and the `decoder` / `encoder`
pipelines.

## Fuzzing

`fuzz/` holds three `cargo fuzz` libFuzzer targets, each driving only
this crate's public Rust API (no external decoder / oracle linked):

- `decode` — attacker bytes through the `SpecDecodeSession` IVF entry
  (IVF → OBU walk → headers → tile / partition / reconstruction),
  capped at a 2^20-luma-sample picture ceiling so the harness's RSS
  limit measures panics rather than legitimate frame storage (the
  library default is `decoder::MAX_PICTURE_SIZE`, Annex A's largest
  defined `MaxPicSize`).
- `obu` — the framing layer in isolation (`parse_leb128`, `parse_obu`,
  `ObuIter`, `parse_sequence_header`).
- `roundtrip` — derives dimensions from input bytes, encodes a YUV
  4:2:0 blob via `encode_av1`, then re-decodes the IVF output.

Run with `cargo +nightly fuzz run decode` from `fuzz/`.

## Clean-room policy

All syntax tables and decoding logic are written from the public AV1
Bitstream & Decoding Process Specification (AOMedia), staged under
`docs/video/av1/`. No third-party AV1 codec source is consulted;
`aomenc` / external decoders are used only as black-box CLI tools to
generate test fixtures.

## License

MIT.
