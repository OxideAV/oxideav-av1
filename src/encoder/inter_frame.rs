//! Conformance-grade single-reference inter P-frame encoder (r411).
//!
//! Extends the r409/r410 KEY-frame driver ([`super::key_frame`]) into
//! a GOP encoder: [`encode_gop_yuv420_with_q`] emits one KEY frame
//! followed by INTER P-frames, each predicting from the previous
//! frame's reconstruction (`LAST_FRAME`, every §7.20 slot refreshed
//! per frame), through the REAL §5.11.18 `inter_frame_mode_info()`
//! syntax (the r411 [`super::partition_tree`] write arm, whose output
//! the spec decode walker replays bit-for-bit).
//!
//! ## Scope (r411, extended r412; every §6.4.1 format pairing r427)
//!
//! * Any §6.4.1 (bit depth, chroma format) pairing ([`YuvFrame`] —
//!   8 / 10 / 12-bit × 4:2:0 / 4:2:2 / 4:4:4 / monochrome; the
//!   historical [`Yuv420Frame`] entries widen into the same core),
//!   any extent in `[1, KEY_FRAME_MAX_DIM]` per axis (r487: a picture
//!   off the 8-sample grid is padded to the §5.9.5 mi grid, coded
//!   under its true `frame_size`, and every reference plane is
//!   replicated out from its true extent — the §7.11.3.3 fetch
//!   clamp). Under 4:2:2 the §5.11.38
//!   admissibility rule bars the tall partition shapes from the RD
//!   ladder.
//! * P-frame header: `error_resilient_mode = 1` (forcing
//!   `primary_ref_frame = PRIMARY_REF_NONE` — per-frame default CDFs),
//!   the r412 two-slot reference rotation (frame `k` refreshes slot
//!   `(k - 1) & 1`; LAST reads the previous frame's slot, GOLDEN the
//!   frame before it), identity §5.9.24 global motion, SWITCHABLE
//!   frame filter (per-leaf §5.11.x `interp_filter` selection),
//!   `force_integer_mv = 0` / `allow_high_precision_mv = 0`; r413
//!   adds 7-bit order hints (true §5.9.2 `ref_order_hint[]`
//!   surfacing), §5.9.22 skip-mode from `p_index = 2` on, and
//!   optional §5.9.14 `SEG_LVL_ALT_Q` spatial segmentation
//!   ([`encode_gop_yuv420_with_q_seg`]); `TxMode = ONLY_4X4` on the
//!   `CodedLossless` arm (`base_q_idx == 0`) or `TX_MODE_SELECT`
//!   otherwise.
//! * Per-node RD search (leaf vs HORZ vs VERT vs split, `BLOCK_64X64`
//!   down to `BLOCK_8X8` — inter frames stop above the sub-8×8 chroma
//!   `someUseIntra` stitching): every square node trials one INTER
//!   leaf (per-reference LAST/GOLDEN integer motion search +
//!   half/quarter-pel refinement through the real §7.11.3.4 kernel,
//!   §5.11.24 mode selection over NEWMV / NEARESTMV / NEARMV /
//!   GLOBALMV via the r412 driver-side §7.10.2 mirror) against one
//!   INTRA leaf (the §5.11.22 arm with the KEY driver's 13-mode +
//!   §5.11.15 tx_depth pickers), the §5.11.4 PARTITION_HORZ /
//!   PARTITION_VERT pairs of rectangular inter halves, and the
//!   recursive split. Inter leaves additionally RD-select their
//!   §5.11.17 uniform `txfm_split` depth (`Max_Tx_Size_Rect` down to
//!   two `Split_Tx_Size` steps), coding the recursion's TUs in
//!   §5.11.36 transform-tree order.
//! * `skip = 1` on leaves whose every TU quantises to zero.
//!
//! ## Why the reconstruction loop is exact
//!
//! Inter prediction runs through the DECODER'S OWN §7.11.3 driver
//! (`crate::inter_pred::reconstruct_inter_leaf_at`) over grid state
//! stamped exactly like the §5.11.5 walker's (`MiSizes` / `IsInters` /
//! `RefFrames` / `Mvs` / `InterpFilters` / `MotionModes` / `YModes`),
//! reading the previous frame's reconstruction as the §7.20
//! `FrameStore`. The residual chain is the KEY driver's
//! (`super::key_frame::residual_tx` — the decoder's dequant +
//! inverse + `Clip1(pred + residual)` merge), so the encoder's recon
//! tracks the decoder's `CurrFrame` sample-for-sample by induction
//! along the dispatch order, frame over frame.
//!
//! Spec provenance: `docs/video/av1/av1-spec.txt` §5.9.2 (inter frame
//! header), §5.9.24 (global motion), §5.11.18-§5.11.31 (inter block
//! syntax), §7.10.2 (MV prediction), §7.11.3 (inter prediction),
//! §7.20 (reference frame update).

use crate::Error;
use crate::cdf::{
    BLOCK_4X4, BLOCK_8X8, BLOCK_64X64, DCT_DCT, EIGHTTAP, FindMvStackResult, GM_TYPE_IDENTITY,
    MAX_TX_SIZE_RECT, MAX_VARTX_DEPTH, MODE_GLOBAL_GLOBALMV, MODE_GLOBALMV, MODE_NEAR_NEARMV,
    MODE_NEAREST_NEARESTMV, MODE_NEARESTMV, MODE_NEARMV, MODE_NEW_NEWMV, MODE_NEWMV,
    MOTION_MODE_OBMC, MOTION_MODE_SIMPLE, MOTION_MODE_WARPED_CAUSAL, NUM_4X4_BLOCKS_HIGH,
    NUM_4X4_BLOCKS_WIDE, PARTITION_HORZ, PARTITION_VERT, PartitionWalker, QuantizerParams,
    SPLIT_TX_SIZE, SWITCHABLE, TX_4X4, TX_HEIGHT, TX_SIZE_SQR_UP, TX_WIDTH, TileCdfContext,
    TileGeometry, get_tx_size, inter_tx_type_set, tx_size_sqr_index,
};
use crate::encoder::block_mode_info::assign_mv_pred_mv;
use crate::encoder::ivf::{FOURCC_AV01, IvfWriter};
use crate::encoder::key_frame::{
    BlockDecodedMirror, ReconState, RegionSnapshot, encode_leaf_sq, lambda_for, leaf_rate,
    region_distortion, region_distortion_wh, residual_tx, restore_region, save_region,
    save_region_wh, tu_bd_stamp,
};
use crate::encoder::obu::{ObuFrame, build_temporal_unit};
use crate::encoder::partition_tree::{
    PartitionSyntaxWriter, SyntaxBlock, SyntaxFrameParams, SyntaxInterBlock,
    SyntaxInterFrameParams, SyntaxNode, VarTxSyntaxTree, write_partition_tree_syntax,
};
use crate::encoder::rate_twin::{RateModel, RateTwin, TuCtx, TuFork, score256};
use crate::encoder::symbol_writer::SymbolWriter;
use crate::encoder::tile_group_obu::{TileGroupObu, TilePayload, write_tile_group_obu};
use crate::encoder::yuv_frame::YuvFrame;
use crate::encoder::yuv_frame::{
    Yuv420Frame, build_intra_only_yuv420_8bit_fh_with_q, sb_grid_origins,
};
use crate::frame_header::{
    ALL_FRAMES_PUB, FrameHeader, FrameType, InterFrameRefs, PRIMARY_REF_NONE,
};
use crate::inter_pred::RefSamples;
use crate::inter_pred::{
    InterModeInfoGrid, PlaneReconContext, RefFrameStoreEntry, reconstruct_inter_leaf_at,
};
use crate::obu::ObuType;
use crate::sequence_header::SequenceHeader;
use crate::uncompressed_header_tail::{
    FilmGrainParams, InterpolationFilter, REFS_PER_FRAME, TOTAL_REFS_PER_FRAME, TxMode,
};
use crate::uncompressed_header_tail::{GOLDEN_FRAME, LAST_FRAME};

/// One frame's reconstructed planes (row-major; U/V at
/// `(width/2) × (height/2)`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GopFrameRecon {
    /// Luma plane.
    pub y: Vec<u8>,
    /// Cb plane.
    pub u: Vec<u8>,
    /// Cr plane.
    pub v: Vec<u8>,
}

/// r427 — general-format sibling of [`GopFrameRecon`]: `u16` planes
/// at the stream's bit depth, chroma at the subsampled extent (empty
/// on the monochrome arm).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GopFrameReconYuv {
    /// Luma plane.
    pub y: Vec<u16>,
    /// Cb plane.
    pub u: Vec<u16>,
    /// Cr plane.
    pub v: Vec<u16>,
}

/// r427 — result of [`encode_gop_yuv_with_q`]: the general-format
/// sibling of [`EncodedGop`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EncodedGopYuv {
    /// Complete IVF v0 file (header + one record per frame).
    pub ivf_bytes: Vec<u8>,
    /// The bare §7.5 temporal units, one per frame.
    pub temporal_units: Vec<Vec<u8>>,
    /// Per-frame encoder reconstruction — the decoded output equals
    /// these sample-for-sample (and the inputs too at `base_q_idx ==
    /// 0`).
    pub recon: Vec<GopFrameReconYuv>,
    /// The emitted sequence header descriptor.
    pub seq: SequenceHeader,
}

/// r427 (hidden) — [`EncodedGopYuv`] plus the per-P-frame election
/// outcomes: the general-format sibling of [`TunedGop`].
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TunedGopYuv {
    pub gop: EncodedGopYuv,
    pub seg_temporal_updates: Vec<bool>,
    pub p_segment_maps: Vec<Vec<i32>>,
    /// r428 — each P-frame's elected §5.9.2 `allow_high_precision_mv`
    /// header flag (index 0 is the first P-frame).
    pub hp_mv_elections: Vec<bool>,
    /// r428 — each P-frame's elected §5.9.17 `delta_q_present` header
    /// flag (index 0 is the first P-frame).
    pub delta_q_elections: Vec<bool>,
    /// r439 — each P-frame's elected §5.9.12 `using_qmatrix` header
    /// flag (index 0 is the first P-frame).
    pub qm_elections: Vec<bool>,
    /// r428 — each P-frame's frame-level §5.9.19 CDEF election
    /// (index 0 is the first P-frame).
    pub cdef_elections: Vec<bool>,
    /// r429 — each P-frame's §5.9.20 loop-restoration election
    /// (index 0 is the first P-frame).
    pub lr_elections: Vec<bool>,
    /// r436 — each P-frame's §6.8.14 donor election: `Some(t)` when
    /// the frame elected tile `t != 0` of its PRIMARY frame as the
    /// CDF donor (the primary frame's `context_update_tile_id` was
    /// patched to `t` on the wire); `None` when the tile-0 donation
    /// stood (index 0 is the first P-frame).
    pub ctx_donor_elections: Vec<Option<u32>>,
    /// r441 — whether the §5.9.30 film-grain arm won the GOP-level
    /// election (the `recon` planes then carry the §7.18.3 synthesis,
    /// exactly the decoder's output).
    pub film_grain_elected: bool,
    /// r456 — each P-frame's §5.9.8 INTER superres election:
    /// `Some(SuperresDenom)` when the frame coded at the downscaled
    /// width against its upscaled-extent references, `None` on the
    /// flat shape (index 0 is the first P-frame).
    pub superres_inter_elections: Vec<Option<u32>>,
}

/// Result of [`encode_gop_yuv420_with_q`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EncodedGop {
    /// Complete IVF v0 file (header + one record per frame).
    pub ivf_bytes: Vec<u8>,
    /// The bare §7.5 temporal units, one per frame (the KEY frame's
    /// carries TD + SH + `OBU_FRAME`; P-frames carry TD +
    /// `OBU_FRAME`).
    pub temporal_units: Vec<Vec<u8>>,
    /// Per-frame encoder reconstruction — the decoded output equals
    /// these byte-for-byte (and the inputs too at `base_q_idx == 0`).
    pub recon: Vec<GopFrameRecon>,
    /// The emitted sequence header descriptor.
    pub seq: SequenceHeader,
}

/// r423 (hidden) — [`EncodedGop`] plus the per-P-frame §5.9.14
/// `segmentation_temporal_update` election outcomes (index 0 is the
/// first P-frame; empty on unsegmented GOPs). Returned by the
/// tuned measurement entry point only — [`EncodedGop`] itself stays
/// field-stable for the public constructors.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TunedGop {
    pub gop: EncodedGop,
    pub seg_temporal_updates: Vec<bool>,
    /// r426 — each P-frame's committed §5.11.20 `SegmentIds[]` grid
    /// (row-major `mi_rows × mi_cols`; index 0 is the first P-frame;
    /// empty on unsegmented GOPs). Lets the measurement harnesses
    /// locate the per-segment-lossless blocks without re-deriving the
    /// election.
    pub p_segment_maps: Vec<Vec<i32>>,
    /// r428 — each P-frame's elected §5.9.2 `allow_high_precision_mv`
    /// header flag (index 0 is the first P-frame).
    pub hp_mv_elections: Vec<bool>,
    /// r428 — each P-frame's elected §5.9.17 `delta_q_present` header
    /// flag (index 0 is the first P-frame).
    pub delta_q_elections: Vec<bool>,
    /// r439 — each P-frame's elected §5.9.12 `using_qmatrix` header
    /// flag (index 0 is the first P-frame).
    pub qm_elections: Vec<bool>,
    /// r428 — each P-frame's frame-level §5.9.19 CDEF election
    /// (index 0 is the first P-frame).
    pub cdef_elections: Vec<bool>,
    /// r429 — each P-frame's §5.9.20 loop-restoration election
    /// (index 0 is the first P-frame).
    pub lr_elections: Vec<bool>,
    /// r436 — each P-frame's §6.8.14 donor election: `Some(t)` when
    /// the frame elected tile `t != 0` of its PRIMARY frame as the
    /// CDF donor (the primary frame's `context_update_tile_id` was
    /// patched to `t` on the wire); `None` when the tile-0 donation
    /// stood (index 0 is the first P-frame).
    pub ctx_donor_elections: Vec<Option<u32>>,
    /// r441 — whether the §5.9.30 film-grain arm won (see
    /// [`TunedGopYuv::film_grain_elected`]).
    pub film_grain_elected: bool,
    /// r456 — each P-frame's §5.9.8 INTER superres election:
    /// `Some(SuperresDenom)` when the frame coded at the downscaled
    /// width against its upscaled-extent references, `None` on the
    /// flat shape (index 0 is the first P-frame).
    pub superres_inter_elections: Vec<Option<u32>>,
}

/// GOP length bound (KEY + P-frames).
pub const GOP_MAX_FRAMES: usize = 64;

/// r427 — narrow a general-format GOP result back to the 8-bit
/// [`EncodedGop`] shape (caller guarantees an 8-bit stream — the
/// legacy 4:2:0 entry points).
pub(crate) fn narrow_gop_8bit(g: EncodedGopYuv) -> EncodedGop {
    let narrow = |p: Vec<u16>| p.into_iter().map(|s| s as u8).collect::<Vec<u8>>();
    EncodedGop {
        ivf_bytes: g.ivf_bytes,
        temporal_units: g.temporal_units,
        recon: g
            .recon
            .into_iter()
            .map(|r| GopFrameRecon {
                y: narrow(r.y),
                u: narrow(r.u),
                v: narrow(r.v),
            })
            .collect(),
        seq: g.seq,
    }
}

/// r413 — one §7.20 slot's stored motion-field payload on the encode
/// side (the §7.19 `SavedMvs` / `SavedRefFrames` filter output plus
/// `SavedOrderHints`), mirroring the decode driver's per-slot store so
/// the §7.9 projection runs on identical inputs.
#[derive(Debug, Clone)]
pub(crate) struct SavedMotionField {
    mf_mvs: Vec<i16>,
    mf_ref_frames: Vec<i8>,
    saved_order_hints: [i32; 8],
    mi_rows: u32,
    mi_cols: u32,
    frame_is_intra: bool,
}

impl SavedMotionField {
    /// The KEY frame's slot payload (`FrameIsIntra = 1` — §7.9.2
    /// skips intra sources, so the grids stay empty).
    pub(crate) fn intra(mi_rows: u32, mi_cols: u32) -> Self {
        SavedMotionField {
            mf_mvs: Vec::new(),
            mf_ref_frames: Vec::new(),
            saved_order_hints: [0; 8],
            mi_rows,
            mi_cols,
            frame_is_intra: true,
        }
    }
}

/// r423 — one §7.20 slot's stored cross-frame decode state on the
/// encode side, mirroring the §5.9.2 primary-reference loads field by
/// field:
///
/// * `cdfs` — the §8.4 frame-end CDF table `save_cdfs( i )` deposits
///   (the `context_update_tile_id` tile's adapted state;
///   `disable_frame_end_update_cdf = 0` on every header this encoder
///   emits). A frame electing this slot as its primary reference
///   starts from a clone with the per-row symbol counts zeroed
///   (§6.8.21 `load_cdfs`).
/// * `segment_ids` — `SavedSegmentIds[ i ][ row ][ col ]` (row-major
///   over `mi_rows × mi_cols`), the §5.9.2
///   `load_previous_segment_ids()` source feeding the §5.11.21
///   `get_segment_id()` prediction.
/// * `gm_params` — `SavedGmParams[ i ]`, the §7.21 `load_previous()`
///   `PrevGmParams` source the §5.9.24 subexp recentering codes
///   against.
#[derive(Debug, Clone)]
pub(crate) struct RefSlotCarry {
    pub(crate) cdfs: Box<TileCdfContext>,
    pub(crate) segment_ids: Vec<i32>,
    pub(crate) mi_rows: u32,
    pub(crate) mi_cols: u32,
    pub(crate) gm_params: [[i32; 6]; crate::uncompressed_header_tail::TOTAL_REFS_PER_FRAME],
    /// r436 — §6.8.14 DONOR CANDIDATES: every tile's frame-end
    /// adapted CDF state, in tile order (`donor_cdfs[ t ]` = tile
    /// `t`'s state; `donor_cdfs[ 0 ] == cdfs` — the header was
    /// emitted with `context_update_tile_id = 0`). Populated only
    /// when the frame was encoded with
    /// [`InterFrameConfig::collect_donor_cdfs`] on a multi-tile
    /// layout; EMPTY otherwise, and cleared by the driver once a
    /// consumer frame's election commits the donor (later consumers
    /// of the same slot must load the COMMITTED donation, not
    /// re-elect).
    pub(crate) donor_cdfs: Vec<Box<TileCdfContext>>,
    /// r436 — the position of this frame's §5.9.15
    /// `context_update_tile_id` field on the wire: `(bit offset from
    /// the start of the frame-header payload, field width in bits)`.
    /// `Some` exactly when the layout codes the field
    /// (`TileColsLog2 + TileRowsLog2 > 0`); the driver patches the already-emitted
    /// frame in place when a later consumer's election lands (the
    /// field is fixed-width `f(n)` and nothing after it depends on
    /// its value, so the patch is length- and meaning-preserving for
    /// every other syntax element).
    pub(crate) ctx_update_span: Option<(u32, u32)>,
}

/// r424 — one INTER frame's auxiliary election outcomes, returned by
/// [`encode_inter_frame_generic`] alongside the OBU: the §5.9.14
/// `segmentation_temporal_update` arm the exact-bits election kept
/// (r423) and the §5.9.2 `primary_ref_frame` ordinal the exact-bytes
/// election committed (r424; equals the config's ordinal when no
/// [`InterFrameConfig::alt_primaries`] were offered).
#[derive(Debug, Clone, Copy)]
pub(crate) struct InterFrameAux {
    pub(crate) seg_temporal: bool,
    pub(crate) primary_ref: u8,
    /// r428 — the elected §5.9.2 `allow_high_precision_mv` header
    /// flag (the eighth-pel search arm may still be flipped back to
    /// quarter-pel by the exact-bytes replay election).
    pub(crate) hp_mv: bool,
    /// r428 — the elected §5.9.17 `delta_q_present` header flag (the
    /// per-superblock delta-q arm won the frame-level joint-objective
    /// election over the single-quantiser arm).
    pub(crate) delta_q: bool,
    /// r439 — the elected §5.9.12 `using_qmatrix` header flag (the
    /// quantizer-matrix arm won the frame-level joint-objective
    /// election over the flat-quantiser arm).
    pub(crate) qm: bool,
    /// r428 — the elected frame-level §5.9.19 CDEF strengths (`true`
    /// when a non-zero strength set beat the unfiltered frame and
    /// landed in the header + reconstruction).
    pub(crate) cdef: bool,
    /// r429 — the elected §5.9.20 loop-restoration plan (`true` when
    /// a per-unit Wiener/self-guided plan won the exact-bytes
    /// settlement and landed in the header + reconstruction).
    pub(crate) lr: bool,
    /// r436 — the §6.8.14 donor election outcome: `Some(t)` when the
    /// exact-bytes replay election found that starting THIS frame's
    /// §8.3.1 CDF chain from the PRIMARY frame's tile-`t` frame-end
    /// state (`t != 0`) realizes a smaller frame than the committed
    /// tile-0 donation. The caller must then patch the primary
    /// frame's already-emitted `context_update_tile_id` field to `t`
    /// (via its carry's [`RefSlotCarry::ctx_update_span`]) and fix
    /// the stored carry so `cdfs` is the elected tile's state.
    pub(crate) donor_elected: Option<u32>,
}

/// Integer-pel motion-search radius (luma samples per axis).
const SEARCH_RANGE: i32 = 16;

/// r428 — §5.9.17 `delta_q_res` this encoder codes on delta-q-elected
/// frames: reduced units scale by `1 << 3 = 8` quantiser-index steps,
/// keeping the per-superblock §5.11.13 symbols in the cheap
/// `|reduced| <= 2` literal range while covering a ±16 index swing.
pub(crate) const DELTA_Q_RES: u8 = 3;

/// r439 — the §5.9.12 quantizer-matrix level candidate for a frame
/// quantiser. §9.5.3 levels run 0..=14 (0 = steepest deviation from
/// the flat quantiser, 14 nearly flat; 15 is the §7.12.3 no-QM
/// short-circuit). Coarser base quantisers take steeper matrices —
/// at low q the flat quantiser is already near the joint optimum and
/// only a gentle reshape can win; at high q the high-frequency
/// coefficients' rate dominates and a steeper reshape pays. The map
/// was settled by measurement on the `qm_ab` harness; the per-frame
/// election only KEEPS the arm where it wins, so the map needs to be
/// good, not perfect.
pub(crate) fn qm_level_for_q(base_q_idx: u8) -> u8 {
    match base_q_idx {
        0..=80 => 10,
        81..=160 => 8,
        _ => 6,
    }
}

/// r441 — the multi-level QM LADDER: the quantiser-keyed level plus
/// its LIGHTER §9.5.3 neighbour two steps up (levels rise toward the
/// flat lattice at 15). The keyed banding is a coarse fit — near a
/// band edge, or on content whose spectrum sits between the bands'
/// design points, the neighbour reshapes better; the election settles
/// each candidate by the same exact-realized-bytes joint objective,
/// so the ladder can only improve the elected stream. Two candidates
/// keep the extra full searches inside the tiered-CI budget (an
/// election-scoping choice).
pub(crate) fn qm_ladder_for_q(base_q_idx: u8) -> Vec<u8> {
    let keyed = qm_level_for_q(base_q_idx);
    let lighter = (keyed + 2).min(12);
    if lighter == keyed {
        vec![keyed]
    } else {
        vec![keyed, lighter]
    }
}

/// r441 — the ladder's REFINEMENT discipline: candidates past the
/// first run only when the keyed level already beat the flat arm.
/// Measured on the committed matrix, the lighter neighbour refines
/// wins but never overturns a loss — so the extra full search is
/// spent only on frames already paying for the tool (the r440
/// CI-budget lesson applied up front).
pub(crate) const QM_LADDER_REFINES_ONLY: bool = true;

/// r439 — the QM arm's ARMING WINDOW: the measured win regime. The
/// `qm_ab` matrix showed the joint objective electing the arm in the
/// MID-RATE band (level-8 territory — e.g. −14.85% bytes at
/// −0.067 dB at q100, −5.39% at +0.20 dB at q140) while at fine
/// quantisers the election trades bytes for distortion the flat
/// lattice already serves (q60: +4.7..+20% bytes) and at very coarse
/// ones it essentially never fires (q180+: ≤ ±3%, mostly inert).
/// Tiny frames' fixed header cost dominates any reshape. So the
/// second full search is only spent where the tool measurably pays:
/// `base_q_idx` in `88..=176` and a luma extent of at least 96×80.
/// An encoder election-scoping choice, not a conformance constraint
/// (the decode side handles every §5.9.12 configuration).
pub(crate) fn qm_arm_allowed(base_q_idx: u8, width: usize, height: usize) -> bool {
    (88..=176).contains(&base_q_idx) && width * height >= 96 * 80
}

/// r439 — the QM arm's content gate: mean absolute horizontal +
/// vertical luma second difference, in 1/16ths of an 8-bit-normalized
/// sample step. Smooth content (flat fills, gradients) has
/// essentially no high-frequency energy for a §9.5.3 matrix to
/// reshape — the arm cannot win there, and skipping the second full
/// search keeps smooth-content streams bit-identical to the
/// baseline.
pub(crate) fn qm_probe(input: &YuvFrame) -> bool {
    let (w, h) = (input.width as usize, input.height as usize);
    let mut sum = 0u64;
    let mut count = 0u64;
    for r in 0..h {
        for c in 1..w.saturating_sub(1) {
            let m = i64::from(input.y[r * w + c]);
            sum += (2 * m - i64::from(input.y[r * w + c - 1]) - i64::from(input.y[r * w + c + 1]))
                .unsigned_abs();
            count += 1;
        }
    }
    for r in 1..h.saturating_sub(1) {
        for c in 0..w {
            let m = i64::from(input.y[r * w + c]);
            sum +=
                (2 * m - i64::from(input.y[(r - 1) * w + c]) - i64::from(input.y[(r + 1) * w + c]))
                    .unsigned_abs();
            count += 1;
        }
    }
    if count == 0 {
        return false;
    }
    let mean16 = (sum * 16) / count / (1u64 << (input.bit_depth - 8));
    mean16 >= 8
}

/// r428 — the §5.9.17 complexity probe: map per-superblock source
/// luma activity (variance over the superblock's samples) to reduced
/// §5.11.13 delta units. Textured superblocks (activity well above
/// the frame median) coarsen (`+units` — masking hides the extra
/// quantisation), flat superblocks (well below) refine (`-units` —
/// banding shows first where nothing masks it); the mapping is
/// `round( ln2( activity / median ) / 2 )` clamped to `[-2, 2]`.
/// Returns `None` when every superblock lands on zero (flat spread —
/// the delta arm would only add wire cost). Encoder heuristic, free
/// choice: the plan is simply what the frame-level exact election
/// scores against the single-quantiser arm.
pub(crate) fn delta_q_plan_units(input: &YuvFrame, mi_rows: u32, mi_cols: u32) -> Option<Vec<i32>> {
    let w = input.width as usize;
    let h = input.height as usize;
    let sbs = sb_grid_origins(mi_rows, mi_cols);
    let mut acts: Vec<f64> = Vec::with_capacity(sbs.len());
    for &(sb_r, sb_c) in &sbs {
        let y0 = (sb_r as usize) * 4;
        let x0 = (sb_c as usize) * 4;
        let y1 = (y0 + 64).min(h);
        let x1 = (x0 + 64).min(w);
        let n = ((y1 - y0) * (x1 - x0)) as u64;
        let mut sum = 0u64;
        let mut sum2 = 0u128;
        for r in y0..y1 {
            for c in x0..x1 {
                let v = u64::from(input.y[r * w + c]);
                sum += v;
                sum2 += u128::from(v * v);
            }
        }
        let mean = sum as f64 / n as f64;
        let var = (sum2 as f64 / n as f64) - mean * mean;
        acts.push(var.max(0.0));
    }
    // Geometric-mean reference: activity spread maps SYMMETRICALLY
    // (textured superblocks coarsen and pay for the flats'
    // refinement, keeping the armed frame's rate near the baseline).
    let log_mean = acts.iter().map(|&a| a.max(1.0).log2()).sum::<f64>() / acts.len() as f64;
    let units: Vec<i32> = acts
        .iter()
        .map(|&a| (((a.max(1.0).log2() - log_mean) * 0.5).round() as i32).clamp(-2, 2))
        .collect();
    units.iter().any(|&u| u != 0).then_some(units)
}

/// r415 — one leaf's committed §5.11.29 compound selection for the
/// prediction driver ([`PSearchCtx::predict_leaf`] stamps it into the
/// §5.11.5 side-data grids the decoder's leaf driver reads).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CompoundSel {
    ctype: u8,
    wedge_index: u8,
    wedge_sign: u8,
    mask_type: u8,
}

impl CompoundSel {
    /// The §5.11.29 line-1/2 pre-set shape (every single-reference
    /// leaf and every compound leaf whose masked arms lost or are
    /// gated shut).
    const AVERAGE: CompoundSel = CompoundSel {
        ctype: crate::inter_pred::COMPOUND_AVERAGE,
        wedge_index: 0,
        wedge_sign: 0,
        mask_type: 0,
    };
}

/// r419 — one leaf's committed §5.11.27 motion-mode selection for the
/// prediction driver ([`PSearchCtx::predict_leaf`] stamps the ordinal
/// into the `MotionModes[]` grid and — on the warp arm — the
/// §7.11.3.8 fit into the per-cell `LocalWarpParams` slice the
/// decoder's leaf driver reads).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MotionSel {
    /// §5.11.27 `SIMPLE` — the translational §7.11.3.1 path.
    Simple,
    /// §5.11.27 `OBMC` — the leaf's own prediction plus the
    /// §7.11.3.9-10 above/left overlap blend, resolved by the leaf
    /// driver from the committed neighbour grids.
    Obmc,
    /// §5.11.27 `WARPED_CAUSAL` — the §7.11.3.5 warp with the carried
    /// §7.11.3.8 least-squares fit (already `setup_shear`-validated
    /// by the caller; an invalid fit is never committed).
    Warp([i32; 6]),
}

impl MotionSel {
    /// The committed §5.11.27 ordinal.
    fn ordinal(self) -> u8 {
        match self {
            MotionSel::Simple => MOTION_MODE_SIMPLE,
            MotionSel::Obmc => MOTION_MODE_OBMC,
            MotionSel::Warp(_) => MOTION_MODE_WARPED_CAUSAL,
        }
    }
}

/// r419 — one driver-grid cell's saved state (see
/// [`PSearchCtx::snapshot_grids_rect`]).
#[derive(Debug, Clone, Copy)]
struct DriverGridCell {
    mi_size: usize,
    is_inter: u8,
    ref_frames: [i8; 2],
    mvs: [i16; 4],
    interp_filters: [u8; 2],
    motion_mode: u8,
    y_mode: u8,
    compound_type: u8,
    wedge_index: u8,
    wedge_sign: u8,
    mask_type: u8,
    interintra_mode: u8,
    wedge_interintra: u8,
    interintra_wedge_index: u8,
    local_warp: [i32; 6],
    local_warp_valid: u8,
}

/// r419 — a rect snapshot of the §5.11.5 driver grids (row-major
/// cells over `[mi_row, r1) × [mi_col, c1)`).
struct DriverGridSnapshot {
    mi_row: u32,
    mi_col: u32,
    r1: u32,
    c1: u32,
    cells: Vec<DriverGridCell>,
}

/// r417 — one §5.11.28 inter-intra selection for
/// [`PSearchCtx::predict_leaf`]: the §7.11.5-translated intra half is
/// predicted into the search scratch (reading reconstructed
/// neighbours from `neigh` through the decode walker's own §7.11.2
/// core), then the decoder's §7.11.3.14 mask blend combines it with
/// the single-reference inter prediction.
#[derive(Clone, Copy)]
struct InterIntraTrial<'a> {
    /// §6.10.27 `interintra_mode` ordinal
    /// (`II_DC_PRED..=II_SMOOTH_PRED`).
    mode: u8,
    /// `Some(wedge_index)` selects the `wedge_interintra == 1` sub-arm
    /// (§7.11.3.11 luma-grid wedge mask, sign fixed `0` per §5.11.28);
    /// `None` the §7.11.3.13 smooth intra-variant mask.
    wedge: Option<u8>,
    /// The committed running reconstruction — the §7.11.2 neighbour
    /// source (the decode walker's intra half reads its own
    /// `CurrFrame[ plane ]`, whose encoder twin is this recon state,
    /// sample-exact by the module's induction argument).
    neigh: &'a ReconState,
}

/// Lossless (`base_q_idx = 0`) GOP encode — see
/// [`encode_gop_yuv420_with_q`].
pub fn encode_gop_yuv420(frames: &[Yuv420Frame]) -> Result<EncodedGop, Error> {
    encode_gop_yuv420_with_q(frames, 0)
}

/// Encode a KEY + P GOP of 8-bit 4:2:0 frames at `base_q_idx` into a
/// spec-conformant IVF stream (see the module docs for the exact
/// scope and the reconstruction-exactness argument).
///
/// ## Errors
///
/// * Empty input, more than [`GOP_MAX_FRAMES`] frames, mismatched
///   dimensions across frames, or dimensions outside the KEY-frame
///   rules — [`Error::PartitionWalkOutOfRange`].
pub fn encode_gop_yuv420_with_q(
    frames: &[Yuv420Frame],
    base_q_idx: u8,
) -> Result<EncodedGop, Error> {
    encode_gop_yuv420_with_q_seg(frames, base_q_idx, &[])
}

/// r413 — GOP encode with §5.9.14 `SEG_LVL_ALT_Q` segmentation on the
/// P-frames: `alt_q[ s ]` is segment `s`'s signed quantiser delta
/// (`get_qindex( s ) = Clip3( 0, 255, base_q_idx + alt_q[ s ] )`).
/// The encoder assigns segments per leaf by luma activity (flat
/// blocks take the higher-index segments), codes the spatial
/// §5.11.19/§5.11.20 segment map (skip leaves inherit the §5.11.20
/// `pred` cascade with no bits, per spec), and quantises each leaf's
/// residual at its segment's q-index. An empty `alt_q` disables
/// segmentation (the pre-r413 configuration). The KEY frame stays
/// unsegmented (its `segmentation_enabled = 0` header is unchanged;
/// every P-frame header re-codes the full feature table under the
/// `PRIMARY_REF_NONE` forced `update_data = 1`).
///
/// r426 — **per-segment lossless mixing**: a segment whose §5.9.14
/// `get_qindex( s ) = Clip3( 0, 255, base_q_idx + alt_q[ s ] )`
/// reaches 0 takes the full §5.9.2 `LosslessArray[ s ]` leaf
/// semantics inside the otherwise-lossy frame — its blocks code the
/// `TX_4X4`-only §5.11.34 row-major TU grid through the §7.13.2.10
/// WHT chain (bit-exact residual round-trip), read no §5.11.15 /
/// §5.11.16 tx-size symbols and no §5.11.47 tx-type symbol, exactly
/// as the decode side derives per block from
/// `Lossless = LosslessArray[ segment_id ]`. Blocks in the other
/// segments stay on the lossy ladder. `CodedLossless` stays 0 (the
/// frame still codes `TX_MODE_SELECT`, and segment 0 rides
/// `base_q_idx > 0`), so the mix is purely per-block.
///
/// ## Errors
///
/// [`Error::PartitionWalkOutOfRange`] on the
/// [`encode_gop_yuv420_with_q`] conditions, plus:
///
/// * `alt_q.len() > MAX_SEGMENTS = 8` or `alt_q.len() == 1`;
/// * `alt_q[ 0 ] != 0` (intra leaves code segment 0 at the frame
///   quantiser — the residual chain requires the identity delta);
/// * `base_q_idx == 0` with a non-empty `alt_q` (a `base_q_idx = 0`
///   GOP is the `CodedLossless` configuration — segment deltas would
///   make segment 0 the only lossless segment while the header
///   builder still derives the ONLY_4X4 frame shape);
/// * any `alt_q[ s ]` outside the §5.9.14 `su(1+8)` range
///   `-255..=255`, or any segment's `base_q_idx + alt_q[ s ] > 255`
///   (the §7.12.2 clamp makes over-255 deltas unreachable dead
///   weight; deltas that clamp BELOW zero are the per-segment
///   lossless election and are accepted).
pub fn encode_gop_yuv420_with_q_seg(
    frames: &[Yuv420Frame],
    base_q_idx: u8,
    alt_q: &[i16],
) -> Result<EncodedGop, Error> {
    encode_gop_yuv420_with_q_seg_rate_model(frames, base_q_idx, alt_q, RateModel::Twin)
}

/// r421 — [`encode_gop_yuv420_with_q_seg`] with an explicit
/// [`RateModel`], kept public (hidden) so the sweep harnesses can A/B
/// the twin-priced elections against the pre-r421 heuristic baseline.
#[doc(hidden)]
pub fn encode_gop_yuv420_with_q_seg_rate_model(
    frames: &[Yuv420Frame],
    base_q_idx: u8,
    alt_q: &[i16],
    model: RateModel,
) -> Result<EncodedGop, Error> {
    encode_gop_yuv420_with_q_seg_rate_model_gm(frames, base_q_idx, alt_q, model, true)
}

/// r422 — [`encode_gop_yuv420_with_q_seg_rate_model`] with an explicit
/// global-motion switch, kept public (hidden) so the measurement
/// harness can A/B the §5.9.24 election against the identity-only
/// baseline on identical inputs. Production entry points always
/// enable it.
#[doc(hidden)]
pub fn encode_gop_yuv420_with_q_seg_rate_model_gm(
    frames: &[Yuv420Frame],
    base_q_idx: u8,
    alt_q: &[i16],
    model: RateModel,
    global_motion: bool,
) -> Result<EncodedGop, Error> {
    encode_gop_yuv420_with_q_seg_tuned(
        frames,
        base_q_idx,
        alt_q,
        GopTuning {
            model,
            global_motion,
            ..GopTuning::default()
        },
    )
    .map(|t| t.gop)
}

/// r423 — the P-GOP encoder's tuning switches, kept public (hidden)
/// so the measurement harnesses can A/B each cross-frame feature
/// against its baseline on identical inputs. Production entry points
/// always use [`GopTuning::default`] (everything on).
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct GopTuning {
    /// RD-election rate model (r421).
    pub model: RateModel,
    /// §5.9.24 global-motion election (r422).
    pub global_motion: bool,
    /// r423 — §5.9.2 `primary_ref_frame` election: P-frames inherit
    /// the previous frame's frame-end CDFs (§6.8.21 `load_cdfs`),
    /// segment map (`load_previous_segment_ids`) and gm reference
    /// state (`load_previous`) instead of per-frame defaults.
    pub primary_ref: bool,
    /// r423 — §5.9.14 / §5.11.19 temporal segment-map coding: allow
    /// the per-frame exact-bits election between the temporal
    /// (`seg_id_predicted`) and spatial segment-id arms. `false`
    /// forces spatial coding on every frame (the A/B baseline).
    /// Inert while `primary_ref` is off (the temporal arm requires
    /// real `PrevSegmentIds` state).
    pub temporal_seg: bool,
    /// r428 — §5.9.2 `allow_high_precision_mv` arm: eighth-pel MV
    /// search + wire precision, with the per-frame exact-bytes
    /// replay election back to the quarter-pel arm. `false` keeps
    /// the pre-r428 quarter-pel shape on every frame (the A/B
    /// baseline).
    pub high_precision_mv: bool,
    /// r428 — §5.9.17 per-superblock delta-q election on unsegmented
    /// lossy frames (complexity-probe plan + frame-level exact-bytes
    /// arm election). `false` keeps the single-quantiser shape on
    /// every frame (the A/B baseline).
    pub delta_q: bool,
    /// r439 — §5.9.12 quantizer-matrix election on unsegmented lossy
    /// frames (KEY + inter): a second full search under
    /// `using_qmatrix = 1` at the [`qm_level_for_q`] §9.5.3 level,
    /// elected per frame by the joint objective over exact realized
    /// bytes; the [`qm_probe`] high-frequency gate skips the arm on
    /// smooth content (bit-identical to the baseline there). `false`
    /// keeps the flat-quantiser shape on every frame (the A/B
    /// baseline).
    pub qm: bool,
    /// r428 — frame-level §5.9.19/§7.15 CDEF election on lossy
    /// frames (KEY + inter): decoder-mirror filtering on the recon
    /// path, source-scored strength search, zero tile bits. `false`
    /// keeps the all-zero-strength shape on every frame (the A/B
    /// baseline).
    pub cdef: bool,
    /// r429 — per-64×64 §5.11.56 CDEF strength ids: allow the
    /// election to propose `cdef_bits > 0` (up to 8 §5.9.19 strength
    /// sets, one id literal per unit, tile re-emitted with the exact
    /// `L(cdef_bits)` bits priced against λ). `false` caps the
    /// election at the r428 frame-level arm (the A/B baseline).
    /// Inert while [`Self::cdef`] is off.
    pub cdef_units: bool,
    /// r429 — §5.9.20/§7.17 loop-restoration election on lossy
    /// frames: per-64×64-unit Wiener / self-guided filters fitted on
    /// the encoder recon path, §5.11.57 unit payloads in the tile,
    /// exact-realized-bytes settlement. `false` keeps the
    /// all-RESTORE_NONE shape on every frame (the A/B baseline).
    pub lr: bool,
    /// r431 — the §5.9.15 uniform tile layout `(TileColsLog2,
    /// TileRowsLog2)` coded on EVERY frame of the GOP (KEY + inter).
    /// `(0, 0)` is the single-tile pre-r431 shape (bit-identical).
    /// Must sit inside the §5.9.15 legal window for the frame size.
    pub tiles: (u32, u32),
    /// r433 — §5.11.1 tile-group packaging on EVERY frame of the GOP:
    /// split each frame's tiles across this many `OBU_TILE_GROUP`
    /// OBUs (standalone `OBU_FRAME_HEADER` + contiguous
    /// `tg_start ..= tg_end` slices, `tile_start_and_end_present_flag
    /// = 1`) instead of the single §5.10 `OBU_FRAME`. `0` / `1` keep
    /// the historical one-OBU shape (bit-identical); clamps to each
    /// frame's realized tile count. Entropy payloads are
    /// byte-identical either way — only the OBU framing changes.
    pub tile_groups: u32,
    /// r436 — §6.8.14 `context_update_tile_id` election on
    /// multi-tile GOPs: each P-frame replays its committed trees
    /// from every tile-donor CDF state of its PRIMARY frame and
    /// keeps the smallest realized body; a win patches the primary
    /// frame's already-emitted (fixed-width) field in place — no
    /// other bit of the stream moves. `false` keeps the tile-0
    /// donation on every frame (the A/B baseline; bit-identical to
    /// the pre-r436 streams). Inert on single-tile layouts or with
    /// [`Self::primary_ref`] off.
    pub ctx_update_elect: bool,
    /// r441 — §5.9.8 SUPERRES election on the KEY frame of a
    /// single-tile GOP inside the measured win regime: each candidate
    /// denominator codes the KEY at the §5.9.8 downscaled width, the
    /// reconstruction upscales through the decoder's own §7.16
    /// driver (the P chain predicts from the upscaled reference,
    /// exactly the decoder's §7.20 store), and the joint objective
    /// over original-extent SSE + exact realized bytes keeps the
    /// winner. r444 — SEGMENTED GOPs ride the election too: the KEY
    /// of a plain segmented GOP is itself unsegmented, and a
    /// segmented P-frame's §5.11.19 temporal prediction over the
    /// KEY's mi-grid-mismatched `SavedSegmentIds` takes the
    /// §5.9.2 `load_previous_segment_ids()` all-zero arm both twins
    /// already mirror. `false` keeps the flat-width shape on every
    /// frame (the A/B baseline; bit-identical outside an elected
    /// win).
    pub superres: bool,
    /// r441 — §5.9.30 FILM-GRAIN election on unsegmented lossy GOPs
    /// whose content passes the noise probe (energy + spatial
    /// whiteness + temporal decorrelation): the grain arm codes the
    /// DENOISED frames with full §5.9.30 parameters on every header
    /// and publishes §7.18.3-synthesized output planes, elected under
    /// the documented perceptually-neutral-rate objective. `false`
    /// keeps the no-grain shape on every frame (the A/B baseline;
    /// probe-failing content is bit-identical either way).
    pub film_grain: bool,
    /// r447 — §5.9.2 SWITCH-frame cadence: every `s_frame_period`-th
    /// inter frame (display positions `s_frame_period,
    /// 2·s_frame_period, …`) codes `frame_type = SWITCH_FRAME` — the
    /// spec's chunk-boundary frame (§ "Switch Frame" definition):
    /// error-resilient (inferred `error_resilient_mode = 1`, no bit),
    /// all eight §7.20 slots overwritten (inferred
    /// `refresh_frame_flags = allFrames`, no bits), explicit frame
    /// size (inferred `frame_size_override_flag = 1`), per-frame
    /// default CDFs (inferred `primary_ref_frame = PRIMARY_REF_NONE`)
    /// and `use_ref_frame_mvs = 0` — so every cross-frame decode
    /// dependency except the reference SAMPLES re-anchors at the
    /// switch point, and a same-geometry stream may splice its
    /// temporal units in at that boundary. `0` keeps the all-P shape
    /// (bit-identical).
    pub s_frame_period: u32,
    /// r450 — §5.9.2 CODED error-resilient cadence: every
    /// `error_resilient_period`-th inter frame (display positions
    /// `error_resilient_period, 2·error_resilient_period, …`;
    /// S-frame positions keep the SWITCH shape — the flag is
    /// inferred there) codes `error_resilient_mode = 1` on the wire
    /// while staying a plain INTER frame: normal
    /// `refresh_frame_flags`, references predicting across the
    /// boundary, every frame-level election still riding — but every
    /// cross-frame DECODE dependency (CDFs, motion fields, segment
    /// ids, loop-filter deltas, gm carry) re-anchors at per-frame
    /// defaults, the §5.9.2 `ref_order_hint[]` block goes on the
    /// wire, and `use_ref_frame_mvs = allow_warped_motion = 0` per
    /// the parse-side inferences. `0` = never (the default).
    pub error_resilient_period: u32,
    /// r450 — §5.11.1 EXPLICIT tile spans: on multi-tile frames the
    /// single tile group codes `tile_start_and_end_present_flag = 1`
    /// with its full `tg_start = 0 ..= tg_end = NumTiles − 1` span,
    /// packaged as `OBU_FRAME_HEADER` + `OBU_TILE_GROUP` (the §5.10
    /// `OBU_FRAME` packing requires the flag to be 0). The per-tile
    /// entropy payloads are byte-identical to the flag-0 shape —
    /// only the OBU framing and the group prologue change. Inert on
    /// single-tile frames and when `tile_groups > 1` already splits
    /// the frame (each split group codes the flag anyway).
    pub tile_spans: bool,
    /// r452 — §5.9.2 `frame_refs_short_signaling = 1` on plain INTER
    /// frames: the header codes only `last_frame_idx` /
    /// `gold_frame_idx` (3 bits each) and the DECODER derives the
    /// whole seven-entry `ref_frame_idx[]` through §7.8
    /// `set_frame_refs()` from its stored `RefOrderHint[]` state —
    /// 7 wire bits replace 22. The encoder ADOPTS the §7.8
    /// derivation as its own reference map (the same slots land on
    /// the LAST / GOLDEN ordinals the RD ladder actually codes —
    /// §7.8 seeds them from the two explicit indices — while the
    /// unsearched ordinals move to the spec-derived slots, which
    /// feeds every downstream twin: §7.8 sign bias, §5.9.22 skip
    /// mode, §7.9 motion-field projection), so the write side and
    /// the parse side run the identical algorithm in lockstep.
    /// SWITCH-cadence and coded-error-resilient positions keep the
    /// explicit shape (their re-anchoring semantics are the point of
    /// those frames). `false` keeps the explicit 22-bit shape on
    /// every frame (the A/B baseline; bit-identical).
    pub short_ref_signaling: bool,
}

impl Default for GopTuning {
    fn default() -> Self {
        GopTuning {
            model: RateModel::Twin,
            global_motion: true,
            primary_ref: true,
            temporal_seg: true,
            high_precision_mv: true,
            delta_q: true,
            qm: true,
            cdef: true,
            cdef_units: true,
            lr: true,
            tiles: (0, 0),
            tile_groups: 1,
            ctx_update_elect: true,
            superres: true,
            film_grain: true,
            s_frame_period: 0,
            error_resilient_period: 0,
            tile_spans: false,
            short_ref_signaling: false,
        }
    }
}

/// r426 — one caller-supplied exactness-demand rectangle in LUMA
/// pixel coordinates (top-left `(x, y)`, `width × height`; clipped to
/// the frame). Every block overlapping the rectangle is coded on the
/// lossless segment (§5.9.14 `SEG_LVL_ALT_Q` to qindex 0 — the
/// §5.9.2 `LosslessArray[]` TX_4X4/WHT leaf semantics), so the
/// decoded region equals the input pixel-for-pixel on every frame
/// the encoder segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LosslessRegion {
    /// Left edge (luma samples).
    pub x: u32,
    /// Top edge (luma samples).
    pub y: u32,
    /// Width (luma samples; > 0).
    pub width: u32,
    /// Height (luma samples; > 0).
    pub height: u32,
}

/// r426 — build the row-major mi-cell exactness mask for the demand
/// rectangles: a 4×4 luma cell is demanded when it intersects any
/// (frame-clipped) rectangle, then the demand dilates to the full
/// 2×2-mi group so a sub-8×8 group's single §5.11.34 `HasChroma`
/// coder (the SE cell's leaf) and the 4:2:0 chroma cositing are
/// covered by the same lossless segment.
fn build_exact_mask(
    regions: &[LosslessRegion],
    width: u32,
    height: u32,
    mi_rows: u32,
    mi_cols: u32,
) -> Vec<bool> {
    let mut mask = vec![false; (mi_rows as usize) * (mi_cols as usize)];
    for reg in regions {
        let x0 = reg.x.min(width);
        let y0 = reg.y.min(height);
        let x1 = reg.x.saturating_add(reg.width).min(width);
        let y1 = reg.y.saturating_add(reg.height).min(height);
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        let (c0, r0) = (x0 / 4, y0 / 4);
        let (c1, r1) = (x1.div_ceil(4).min(mi_cols), y1.div_ceil(4).min(mi_rows));
        for r in r0..r1 {
            for c in c0..c1 {
                mask[(r * mi_cols + c) as usize] = true;
            }
        }
    }
    // 2×2-mi group dilation.
    let mut out = mask.clone();
    for r in 0..mi_rows {
        for c in 0..mi_cols {
            if mask[(r * mi_cols + c) as usize] {
                let (gr, gc) = (r & !1, c & !1);
                for rr in gr..(gr + 2).min(mi_rows) {
                    for cc in gc..(gc + 2).min(mi_cols) {
                        out[(rr * mi_cols + cc) as usize] = true;
                    }
                }
            }
        }
    }
    out
}

/// r426 — the pixel-exact-region GOP entry point: encode at
/// `base_q_idx` with the demand `regions` coded PIXEL-EXACT through
/// the per-segment lossless machinery (`alt_q = [ 0, -base_q_idx ]`
/// — segment 1's §7.12.2 qindex is exactly 0), optionally electing
/// additional synthetic leaves onto the lossless segment by twin
/// bits + distortion (`auto_detect`). The KEY frame is unsegmented
/// (r413 shape) — the exactness contract covers the P-frames; a
/// segmented-KEY arm is the follow-up.
pub fn encode_gop_yuv420_with_q_lossless_regions(
    frames: &[Yuv420Frame],
    base_q_idx: u8,
    regions: &[LosslessRegion],
    auto_detect: bool,
) -> Result<EncodedGop, Error> {
    if base_q_idx == 0 {
        // Already CodedLossless everywhere — the demand is vacuous.
        return encode_gop_yuv420_with_q(frames, 0);
    }
    let alt_q = [0i16, -i16::from(base_q_idx)];
    encode_gop_yuv420_with_q_seg_lossless_tuned(
        frames,
        base_q_idx,
        &alt_q,
        regions,
        auto_detect,
        GopTuning::default(),
    )
    .map(|t| t.gop)
}

/// r423 — [`encode_gop_yuv420_with_q_seg`] with explicit
/// [`GopTuning`] switches (the measurement-harness entry point).
#[doc(hidden)]
pub fn encode_gop_yuv420_with_q_seg_tuned(
    frames: &[Yuv420Frame],
    base_q_idx: u8,
    alt_q: &[i16],
    tuning: GopTuning,
) -> Result<TunedGop, Error> {
    encode_gop_yuv420_with_q_seg_lossless_tuned(frames, base_q_idx, alt_q, &[], false, tuning)
}

/// r426 — the full-surface GOP entry: segmentation deltas, exactness
/// demand rectangles, the auto-lossless election switch and the
/// [`GopTuning`] measurement switches. `regions`/`auto_detect`
/// require an `alt_q` table carrying a lossless segment (a delta
/// clamping the §7.12.2 qindex to 0).
#[doc(hidden)]
pub fn encode_gop_yuv420_with_q_seg_lossless_tuned(
    frames: &[Yuv420Frame],
    base_q_idx: u8,
    alt_q: &[i16],
    regions: &[LosslessRegion],
    auto_detect: bool,
    tuning: GopTuning,
) -> Result<TunedGop, Error> {
    encode_gop_yuv420_with_q_seg_extras_tuned(
        frames,
        base_q_idx,
        alt_q,
        regions,
        auto_detect,
        None,
        tuning,
    )
}

/// r426 — the full-surface GOP entry (ladder items 6 + 8):
/// segmentation deltas, exactness-demand rectangles, the
/// auto-lossless election, the three §5.9.14 inter-override features
/// and the [`GopTuning`] measurement switches. `extras` requires a
/// non-empty `alt_q` (the segmentation carrier), a feature-free
/// segment 0 (the encoder's intra/skip-mode fallback segment), no
/// SEG_LVL_SKIP on a lossless segment (a skip block codes no
/// residual — it cannot honour a qindex-0 exactness contract), and
/// SEG_LVL_REF_FRAME data within the P-GOP reference ladder.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn encode_gop_yuv420_with_q_seg_extras_tuned(
    frames: &[Yuv420Frame],
    base_q_idx: u8,
    alt_q: &[i16],
    regions: &[LosslessRegion],
    auto_detect: bool,
    extras: Option<&SegExtras>,
    tuning: GopTuning,
) -> Result<TunedGop, Error> {
    let wide: Vec<YuvFrame> = frames.iter().map(YuvFrame::from_yuv420_8bit).collect();
    let t = encode_gop_yuv_seg_extras_tuned(
        &wide,
        base_q_idx,
        alt_q,
        regions,
        auto_detect,
        extras,
        tuning,
    )?;
    Ok(TunedGop {
        gop: narrow_gop_8bit(t.gop),
        seg_temporal_updates: t.seg_temporal_updates,
        p_segment_maps: t.p_segment_maps,
        hp_mv_elections: t.hp_mv_elections,
        delta_q_elections: t.delta_q_elections,
        qm_elections: t.qm_elections,
        cdef_elections: t.cdef_elections,
        lr_elections: t.lr_elections,
        ctx_donor_elections: t.ctx_donor_elections,
        film_grain_elected: t.film_grain_elected,
        superres_inter_elections: t.superres_inter_elections,
    })
}

/// r427 — general-format lossless GOP encode: see
/// [`encode_gop_yuv_with_q`].
pub fn encode_gop_yuv(frames: &[YuvFrame]) -> Result<EncodedGopYuv, Error> {
    encode_gop_yuv_with_q(frames, 0)
}

/// r427 — encode a KEY + P GOP at any conformant (bit depth, chroma
/// format) pairing: the general-format sibling of
/// [`encode_gop_yuv420_with_q`] (whose 8-bit 4:2:0 arm now routes
/// through this driver). Every frame must carry the same dimensions,
/// bit depth and chroma format.
///
/// ## Errors
///
/// Same conditions as [`encode_gop_yuv420_with_q`] plus per-frame
/// [`YuvFrame::validate`] failures and cross-frame format mismatches
/// — [`Error::PartitionWalkOutOfRange`].
pub fn encode_gop_yuv_with_q(frames: &[YuvFrame], base_q_idx: u8) -> Result<EncodedGopYuv, Error> {
    encode_gop_yuv_seg_extras_tuned(
        frames,
        base_q_idx,
        &[],
        &[],
        false,
        None,
        GopTuning::default(),
    )
    .map(|t| t.gop)
}

/// r489 — search effort of the KEY + P GOP encoder
/// ([`encode_gop_yuv_with_options`]), from the quickest practical
/// search to the exhaustive one. Every level produces a conformant
/// stream whose decode equals the encoder's own reconstruction sample
/// for sample; the levels differ only in how much of the tool space is
/// searched.
///
/// The bounded levels (everything below [`GopEffort::Best`]) share one
/// search shape: a top-down partition walk down to 8×8 leaves that
/// stops at a leaf already coded to the quantiser's noise floor and
/// abandons a split as soon as its children cost more than the leaf;
/// per leaf, the §7.10.2 stack predictors first, then one
/// predictor-seeded integer motion search per reference (a shrinking
/// four-point pattern, not a window scan) with sub-pel refinement
/// around its winner only; candidates scored on luma; one residual
/// pass priced by the leaf's real symbol sequence. Their frames code a
/// fixed interpolation filter and no motion-mode / skip-mode symbols,
/// and run no second frame search (no delta-q, quantiser-matrix,
/// superres or film-grain election).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum GopEffort {
    /// One reference per leaf (the previous frame), quarter-pel
    /// refinement over the four axis neighbours, `DCT_DCT` residuals at
    /// the largest transform, the intra arm only where the inter
    /// prediction explains less than the block's own variance, no
    /// in-loop filter election; the KEY frame on the still-picture
    /// `Fast` ladders.
    Fastest,
    /// `Fastest` plus the second reference (searched only while the
    /// first leaves the block above the noise floor) and the reduced
    /// CDEF election.
    Fast,
    /// The default: `Fast` plus the eight-point sub-pel ring down to
    /// eighth-pel, compound-average trials over the two references,
    /// the whole inter transform-type set and one transform split
    /// level per leaf, and the intra arm trialled on every unsettled
    /// node; the KEY frame on the still-picture `Balanced` ladders.
    #[default]
    Balanced,
    /// `Balanced` with tighter early-termination thresholds, global
    /// motion estimation, the full CDEF sweep and the loop-restoration
    /// election.
    Thorough,
    /// The exhaustive pre-r489 search ([`encode_gop_yuv_with_q`]):
    /// every partition shape down to 4×4, every reference / compound /
    /// masked / inter-intra / motion-mode arm with exact bit
    /// accounting, and every frame-level election. Two to three orders
    /// of magnitude slower than the default.
    Best,
}

/// r489 — options of [`encode_gop_yuv_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GopOptions {
    /// §5.9.12 `base_q_idx` (0..=255); `0` codes the lossless arm.
    pub base_q_idx: u8,
    /// Search effort (default [`GopEffort::Balanced`]).
    pub effort: GopEffort,
    /// Worker threads granted to the encoder (`1` = serial, the
    /// default). The bounded efforts search the tiles of an inter
    /// frame `threads`-wide on a multi-tile layout (see
    /// [`GopOptions::with_tiles_log2`]) and stitch them in tile order:
    /// the stream is identical at every budget. One tile, or
    /// [`GopEffort::Best`], runs serial whatever the budget.
    pub threads: usize,
    /// §5.9.15 `TileColsLog2` of the uniform tile layout coded on every
    /// frame (`0` = one column).
    pub tile_cols_log2: u32,
    /// §5.9.15 `TileRowsLog2` (`0` = one row).
    pub tile_rows_log2: u32,
    /// §5.5.2 `color_range` — `true` signals full-range samples.
    /// Signalling only; the coding is unchanged.
    pub full_range: bool,
    /// §5.5.2 colour description `(color_primaries,
    /// transfer_characteristics, matrix_coefficients)` — H.273 code
    /// points; `None` codes the unspecified triple. Signalling only.
    pub color_description: Option<(u8, u8, u8)>,
}

impl GopOptions {
    /// Default-effort, single-thread, single-tile options at
    /// `base_q_idx`.
    #[must_use]
    pub fn new(base_q_idx: u8) -> Self {
        Self {
            base_q_idx,
            effort: GopEffort::default(),
            threads: 1,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            full_range: false,
            color_description: None,
        }
    }

    /// Set `full_range`.
    #[must_use]
    pub fn with_full_range(mut self, full_range: bool) -> Self {
        self.full_range = full_range;
        self
    }

    /// Set `color_description`.
    #[must_use]
    pub fn with_color_description(mut self, color_description: Option<(u8, u8, u8)>) -> Self {
        self.color_description = color_description;
        self
    }

    /// Set `effort`.
    #[must_use]
    pub fn with_effort(mut self, effort: GopEffort) -> Self {
        self.effort = effort;
        self
    }

    /// Set `threads`.
    #[must_use]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Set the §5.9.15 uniform tile layout.
    #[must_use]
    pub fn with_tiles_log2(mut self, cols_log2: u32, rows_log2: u32) -> Self {
        self.tile_cols_log2 = cols_log2;
        self.tile_rows_log2 = rows_log2;
        self
    }
}

/// r489 — search-effort limits on the inter RD ladders. The
/// [`InterLimits::exhaustive`] shape is the pre-r489 search (every
/// entry point that does not set limits stays bit-identical); the
/// [`GopEffort`] presets tighten them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InterLimits {
    /// `false` = the pre-r489 exhaustive search on every ladder; the
    /// remaining fields are then inert.
    pub bounded: bool,
    /// Tile-search threads of the bounded search (`1` = serial).
    pub threads: usize,
    /// Smallest square leaf the partition walk descends to.
    pub min_leaf: usize,
    /// Integer-pel search window per axis (luma samples).
    pub search_range: i32,
    /// Sub-pel refinement over the eight-point ring (`false` = the
    /// four axis neighbours).
    pub subpel_ring8: bool,
    /// Refine to eighth-pel where the header allows it.
    pub eighth_pel: bool,
    /// Single references searched per leaf at most.
    pub max_refs: usize,
    /// Trial COMPOUND_AVERAGE over the ladder pairs.
    pub compound: bool,
    /// Trial the §5.11.10 skip-mode leaf.
    pub skip_mode_trial: bool,
    /// Trial the three §5.11.26 interpolation filters on the winner
    /// (`false` = the frame codes a fixed EIGHTTAP).
    pub filter_trials: bool,
    /// Search the whole §5.11.48 inter transform-type set per luma TU
    /// (`false` = `DCT_DCT`).
    pub tx_full_set: bool,
    /// §5.11.17 uniform split levels trialled per leaf.
    pub tx_depth_max: u32,
    /// AC rounding offset of the residual quantiser, in 1/64 steps.
    pub quant_round_64: i64,
    /// Always trial the intra arm (`false` = only where the inter
    /// prediction explains less than the block's own variance).
    pub intra_always: bool,
    /// A leaf whose distortion is at most `samples · step² · k /
    /// 65536` ends the partition descent (`step` = the luma AC
    /// quantiser step in 1/8 sample units; `k = 85` is the uniform
    /// quantiser's noise power).
    pub split_floor_k64: u32,
    /// A candidate whose luma prediction error is at most `samples ·
    /// step² · k / 65536` ends the motion / reference / compound
    /// search of its leaf.
    pub good_enough_k64: u32,
    /// Frame-level §5.9.19 CDEF election: `None` = off, `Some(fast)`
    /// = on with the reduced sweep when `fast` is set.
    pub cdef: Option<bool>,
    /// Frame-level §5.9.20 loop-restoration election.
    pub lr: bool,
    /// Frame-level §5.9.24 global-motion estimation.
    pub global_motion: bool,
    /// §5.5.2 `color_range` of the sequence header the GOP codes
    /// (signalling carried with the per-encode knobs).
    pub full_range: bool,
    /// §5.5.2 colour description of the sequence header.
    pub color_description: Option<(u8, u8, u8)>,
}

impl InterLimits {
    /// The pre-r489 exhaustive search.
    pub(crate) const fn exhaustive() -> Self {
        Self {
            bounded: false,
            threads: 1,
            min_leaf: BLOCK_4X4,
            search_range: SEARCH_RANGE,
            subpel_ring8: true,
            eighth_pel: true,
            max_refs: usize::MAX,
            compound: true,
            skip_mode_trial: true,
            filter_trials: true,
            tx_full_set: true,
            tx_depth_max: MAX_VARTX_DEPTH,
            quant_round_64: crate::encoder::forward_quantize::QUANT_ROUND_HALF,
            intra_always: true,
            split_floor_k64: 0,
            good_enough_k64: 0,
            cdef: Some(false),
            lr: true,
            global_motion: true,
            full_range: false,
            color_description: None,
        }
    }

    /// The limits of one [`GopEffort`] level.
    pub(crate) fn for_effort(effort: GopEffort) -> Self {
        let fastest = Self {
            bounded: true,
            threads: 1,
            min_leaf: BLOCK_8X8,
            search_range: 32,
            subpel_ring8: false,
            eighth_pel: false,
            max_refs: 1,
            compound: false,
            skip_mode_trial: false,
            filter_trials: false,
            tx_full_set: false,
            tx_depth_max: 0,
            quant_round_64: 21,
            intra_always: false,
            split_floor_k64: 12,
            good_enough_k64: 6,
            cdef: None,
            lr: false,
            global_motion: false,
            full_range: false,
            color_description: None,
        };
        let balanced = Self {
            max_refs: 2,
            subpel_ring8: true,
            eighth_pel: true,
            compound: true,
            tx_full_set: true,
            tx_depth_max: 1,
            intra_always: true,
            split_floor_k64: 8,
            cdef: Some(true),
            ..fastest
        };
        match effort {
            GopEffort::Best => Self::exhaustive(),
            GopEffort::Fastest => fastest,
            GopEffort::Fast => Self {
                max_refs: 2,
                cdef: Some(true),
                ..fastest
            },
            GopEffort::Balanced => balanced,
            GopEffort::Thorough => Self {
                split_floor_k64: 4,
                good_enough_k64: 3,
                cdef: Some(false),
                lr: true,
                global_motion: true,
                ..balanced
            },
        }
    }
}

/// r489 — encode a KEY + P GOP at a chosen search effort: the
/// practical-speed sibling of [`encode_gop_yuv_with_q`] (which keeps
/// the exhaustive search — [`GopEffort::Best`] here). Every frame must
/// carry the same dimensions, bit depth and chroma format.
///
/// ## Errors
///
/// As [`encode_gop_yuv_with_q`], plus a tile layout outside the
/// §5.9.15 legal window — [`Error::PartitionWalkOutOfRange`].
pub fn encode_gop_yuv_with_options(
    frames: &[YuvFrame],
    opts: &GopOptions,
) -> Result<EncodedGopYuv, Error> {
    let mut limits = InterLimits::for_effort(opts.effort);
    limits.threads = crate::platform::clamp_threads(opts.threads);
    limits.full_range = opts.full_range;
    limits.color_description = opts.color_description;
    let tuning = gop_tuning_for(opts, &limits);
    if !limits.bounded {
        return gop_with_grain_election(
            frames,
            opts.base_q_idx,
            &[],
            &[],
            false,
            None,
            tuning,
            None,
            limits,
        )
        .map(|t| t.gop);
    }
    encode_gop_yuv_core_fg(
        frames,
        opts.base_q_idx,
        &[],
        &[],
        false,
        None,
        tuning,
        None,
        None,
        limits,
    )
    .map(|t| t.gop)
}

/// The frame-level election switches of one [`GopOptions`]: the
/// exhaustive level keeps every election; the bounded levels keep the
/// cross-frame carries (primary reference CDFs, high-precision vector
/// election — both free of a second search) and take the in-loop
/// filter elections from the level's [`InterLimits`].
fn gop_tuning_for(opts: &GopOptions, limits: &InterLimits) -> GopTuning {
    let tiles = (opts.tile_cols_log2, opts.tile_rows_log2);
    if !limits.bounded {
        return GopTuning {
            tiles,
            ..GopTuning::default()
        };
    }
    GopTuning {
        tiles,
        global_motion: limits.global_motion,
        high_precision_mv: limits.eighth_pel,
        delta_q: false,
        qm: false,
        cdef: limits.cdef.is_some(),
        cdef_units: limits.cdef.is_some(),
        lr: limits.lr,
        ctx_update_elect: false,
        superres: false,
        film_grain: false,
        ..GopTuning::default()
    }
}

/// r433 — KEY + P GOP with an explicitly configured §5.9.15
/// **NON-UNIFORM** tile layout on every frame
/// (`uniform_tile_spacing_flag = 0`): `widths_sb` / `heights_sb` in
/// superblock units per [`crate::tile_info::TileInfo::explicit_layout`].
///
/// ## Errors
///
/// * The layout is outside the §5.9.15 legal window, plus every
///   [`encode_gop_yuv_with_q`] reject —
///   [`Error::PartitionWalkOutOfRange`].
pub fn encode_gop_yuv_with_q_tile_layout(
    frames: &[YuvFrame],
    base_q_idx: u8,
    widths_sb: &[u32],
    heights_sb: &[u32],
) -> Result<EncodedGopYuv, Error> {
    encode_gop_yuv_seg_extras_tuned_layout(
        frames,
        base_q_idx,
        &[],
        &[],
        false,
        None,
        GopTuning::default(),
        Some((widths_sb, heights_sb)),
    )
    .map(|t| t.gop)
}

/// 8-bit 4:2:0 sibling of [`encode_gop_yuv_with_q_tile_layout`].
pub fn encode_gop_yuv420_with_q_tile_layout(
    frames: &[Yuv420Frame],
    base_q_idx: u8,
    widths_sb: &[u32],
    heights_sb: &[u32],
) -> Result<EncodedGop, Error> {
    let wide: Vec<YuvFrame> = frames.iter().map(YuvFrame::from_yuv420_8bit).collect();
    encode_gop_yuv_with_q_tile_layout(&wide, base_q_idx, widths_sb, heights_sb).map(narrow_gop_8bit)
}

/// r427 — the general-format GOP core: every entry point above
/// funnels here (through the r433 `_layout` sibling below, which
/// additionally threads a §5.9.15 non-uniform tile layout).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn encode_gop_yuv_seg_extras_tuned(
    frames: &[YuvFrame],
    base_q_idx: u8,
    alt_q: &[i16],
    regions: &[LosslessRegion],
    auto_detect: bool,
    extras: Option<&SegExtras>,
    tuning: GopTuning,
) -> Result<TunedGopYuv, Error> {
    encode_gop_yuv_seg_extras_tuned_layout(
        frames,
        base_q_idx,
        alt_q,
        regions,
        auto_detect,
        extras,
        tuning,
        None,
    )
}

/// r433 — [`encode_gop_yuv_seg_extras_tuned`] with an optional
/// §5.9.15 NON-UNIFORM tile layout (`(widths_sb, heights_sb)` in
/// superblock units, `uniform_tile_spacing_flag = 0` on every frame's
/// wire) overriding [`GopTuning::tiles`].
///
/// r441 — this wrapper additionally owns the §5.9.30 FILM-GRAIN
/// election, under the documented "perceptually-neutral rate"
/// objective (grain is OUTPUT-ONLY and its noise field is by design
/// not sample-matched, so the grain arm's distortion is STRUCTURE
/// fidelity — its pre-grain reconstruction against the DENOISED
/// source — plus a per-frame noise-AMPLITUDE mismatch penalty
/// `luma_samples · (σ_src − σ_syn)²`, while the plain arm keeps the
/// ordinary source-matched SSE; rate is exact realized IVF bytes on
/// both arms). The arm is spent only when the
/// [`crate::encoder::film_grain_elect::film_grain_probe`] content
/// gate fires (real noise energy, spatially white, temporally
/// decorrelated); probe-failing content stays bit-identical to the
/// baseline. On a win the published `recon` planes carry the §7.18.3
/// synthesis (the decoder's own driver — byte-identical to its
/// output) while the reference chain inside the encode stayed
/// pre-grain, exactly the decoder's §7.20 store.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn encode_gop_yuv_seg_extras_tuned_layout(
    frames: &[YuvFrame],
    base_q_idx: u8,
    alt_q: &[i16],
    regions: &[LosslessRegion],
    auto_detect: bool,
    extras: Option<&SegExtras>,
    tuning: GopTuning,
    explicit_tiles: Option<(&[u32], &[u32])>,
) -> Result<TunedGopYuv, Error> {
    gop_with_grain_election(
        frames,
        base_q_idx,
        alt_q,
        regions,
        auto_detect,
        extras,
        tuning,
        explicit_tiles,
        InterLimits::exhaustive(),
    )
}

/// The body of [`encode_gop_yuv_seg_extras_tuned_layout`] under
/// explicit per-encode knobs (`limits` carries the search shape and
/// the sequence header's colour signalling).
#[allow(clippy::too_many_arguments)]
fn gop_with_grain_election(
    frames: &[YuvFrame],
    base_q_idx: u8,
    alt_q: &[i16],
    regions: &[LosslessRegion],
    auto_detect: bool,
    extras: Option<&SegExtras>,
    tuning: GopTuning,
    explicit_tiles: Option<(&[u32], &[u32])>,
    limits: InterLimits,
) -> Result<TunedGopYuv, Error> {
    let plain = encode_gop_yuv_core_fg(
        frames,
        base_q_idx,
        alt_q,
        regions,
        auto_detect,
        extras,
        tuning,
        explicit_tiles,
        None,
        limits,
    )?;
    // r441 — §5.9.30 film-grain election gates: lossy twin-model
    // GOPs of at least two frames (the probe needs a
    // temporal-decorrelation witness). r450 lifts the unsegmented
    // gate for the plain SEG_LVL_ALT_Q ladder: the grain arm codes
    // the DENOISED frames under the same §5.9.14 table (the KEY of a
    // segmented GOP is itself unsegmented, so the grain block and
    // the feature table ride together only on the P headers). r456
    // lifts the two remaining table gates: FEATURE-EXTRA
    // segmentation (SEG_LVL_REF_FRAME / SKIP / GLOBALMV — the arm
    // re-runs the r426 twin-priced feature trials over the denoised
    // frames under the same table) and tables carrying a LOSSLESS
    // segment (a `-base_q_idx`-clamped SEG_LVL_ALT_Q entry is a
    // quantiser choice, not a pixel contract — the pre-grain §7.20
    // reference stays WHT-exact for the blocks the ladder puts
    // there, and §7.18.3 synthesis is output-only). Exactness-demand
    // regions and the auto-lossless election stay out: grain
    // synthesis on a demanded region would break the pixel contract.
    if !(tuning.film_grain
        && base_q_idx > 0
        && regions.is_empty()
        && !auto_detect
        && tuning.model == RateModel::Twin
        && frames.len() >= 2)
    {
        return Ok(plain);
    }
    let elected = elect_film_grain(
        frames,
        base_q_idx,
        plain.gop.seq.color_config.matrix_coefficients,
        plain.gop.ivf_bytes.len(),
        &plain.gop.recon,
        |denoised, fg| {
            encode_gop_yuv_core_fg(
                denoised,
                base_q_idx,
                alt_q,
                regions,
                auto_detect,
                extras,
                tuning,
                explicit_tiles,
                Some(fg),
                limits,
            )
        },
        |c: &TunedGopYuv| (c.gop.ivf_bytes.len(), c.gop.recon.as_slice()),
    )?;
    match elected {
        Some((cand, grained)) => {
            let mut out = cand;
            out.gop.recon = grained;
            out.film_grain_elected = true;
            Ok(out)
        }
        None => Ok(plain),
    }
}

/// r452 — the §5.9.30 film-grain ELECTION, driver-agnostic: the r441
/// probe, the r444/r447 parameter-set candidate ladder and the
/// perceptually-neutral-rate settlement (see
/// [`encode_gop_yuv_seg_extras_tuned_layout`]) over any driver that
/// can re-encode the DENOISED frames with an armed parameter set.
/// `encode(denoised, params)` runs the driver under the arm;
/// `view(&t)` exposes its realized IVF byte count and DISPLAY-order
/// pre-grain reconstructions. Returns the winning arm plus its
/// §7.18.3-synthesized output planes, or `None` when the plain arm
/// stands (probe failure, no candidate strictly under the plain
/// bytes, or no score win). `plain_bytes` / `plain_recon` describe
/// the caller's already-encoded plain arm; `mc` is the sequence's
/// `matrix_coefficients`.
pub(crate) fn elect_film_grain<T, F, V>(
    frames: &[YuvFrame],
    base_q_idx: u8,
    mc: u8,
    plain_bytes: usize,
    plain_recon: &[GopFrameReconYuv],
    mut encode: F,
    view: V,
) -> Result<Option<(T, Vec<GopFrameReconYuv>)>, Error>
where
    F: FnMut(&[YuvFrame], &FilmGrainParams) -> Result<T, Error>,
    V: Fn(&T) -> (usize, &[GopFrameReconYuv]),
{
    if frames.len() < 2 {
        return Ok(None);
    }
    use crate::encoder::film_grain_elect as fge;
    let dn01: Vec<YuvFrame> = frames[..2].iter().map(fge::denoise_frame).collect();
    if !fge::film_grain_probe(&frames[..2], &dn01) {
        return Ok(None);
    }
    let mut denoised = dn01;
    denoised.extend(frames[2..].iter().map(fge::denoise_frame));
    let est = fge::noise_estimate(&frames[0], &denoised[0]);
    let bit_depth = frames[0].bit_depth;
    let (width, height) = (frames[0].width, frames[0].height);
    let format = frames[0].format;
    let (ssx, ssy) = format.subsampling();
    let num_planes = format.num_planes();
    // r444 — the parameter-set CANDIDATE ladder. Candidate 0 is the
    // r441 shape (white luma-only grain — bit-identical params on
    // identical input); when the residual carries structure the spec
    // can model, further sets add fitted §5.9.30 AR taps (lag 1 and
    // lag 2 — each ring costs real parameter bytes on EVERY frame
    // header, so the depth choice belongs to the score settlement,
    // never to a fit statistic alone) and/or per-plane chroma
    // scaling points (the chroma gate mirrors the luma probe at the
    // chroma extent: energy + spatial modelability + temporal
    // decorrelation, so moving chroma texture never masquerades as
    // grain).
    let mut chroma_cb =
        num_planes > 1 && fge::chroma_noise_gate(&frames[..2], &denoised[..2], 1, est.cb_sigma16);
    let mut chroma_cr =
        num_planes > 1 && fge::chroma_noise_gate(&frames[..2], &denoised[..2], 2, est.cr_sigma16);
    // §5.9.30 bitstream conformance: with 4:2:0 subsampling, film
    // grain is applied to BOTH chroma components or to NEITHER
    // (`num_cb_points == 0` ⇔ `num_cr_points == 0`) — couple the
    // gates so a single-plane pass never puts a non-conformant
    // header on the wire.
    if ssx == 1 && ssy == 1 && !(chroma_cb && chroma_cr) {
        chroma_cb = false;
        chroma_cr = false;
    }
    if std::env::var_os("OXIDEAV_AV1_FG_DEBUG").is_some() {
        eprintln!(
            "fg-elect gates: cb {} cr {} (sigma16 y {} cb {} cr {})",
            chroma_cb, chroma_cr, est.sigma16, est.cb_sigma16, est.cr_sigma16
        );
    }
    let fit1 = fge::fit_ar_lag(&frames[0], &denoised[0], 1);
    let fit2 = fge::fit_ar_lag(&frames[0], &denoised[0], 2);
    // r456 — the `ar_coeff_lag = 3` ring joins the ladder, GATED on
    // the residual actually carrying distance-3 horizontal structure
    // (|ρ(3)| >= 0.2 on the first frame — the r452 measurement showed
    // the 24-tap header never pays where the deeper lags are flat,
    // and each candidate is a full re-encode). The correlation-match
    // term below scores lags 1..=3, so the ring is scored on exactly
    // the structure it models.
    let fit3 = {
        let (w, h) = (width as usize, height as usize);
        (fge::lag_h_rho(&frames[0].y, &denoised[0].y, w, h, 3).abs() >= 0.2)
            .then(|| fge::fit_ar_lag(&frames[0], &denoised[0], 3))
            .flatten()
    };
    let mut cand_params: Vec<FilmGrainParams> = vec![fge::build_grain_params(
        &est, bit_depth, ssx, ssy, mc, None, false, false, false,
    )];
    // r447 — the `chroma_scaling_from_luma` shape needs the chroma AR
    // lists on the wire too, so the white-grain csfl candidate rides
    // the lag-0 correlation-tap fit exactly like the points arm.
    let csfl_ok = chroma_cb && chroma_cr;
    let chroma_only: Option<fge::ArFit> = ((chroma_cb || chroma_cr) && fit1.is_none())
        .then(|| fge::fit_chroma_corr(&frames[0], &denoised[0]));
    for fit in [
        fit1.as_ref(),
        fit2.as_ref(),
        fit3.as_ref(),
        chroma_only.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        cand_params.push(fge::build_grain_params(
            &est,
            bit_depth,
            ssx,
            ssy,
            mc,
            Some(fit),
            chroma_cb,
            chroma_cr,
            false,
        ));
        // r447 — the csfl twin of each fitted shape: chroma rides the
        // LUMA scaling function (§7.18.3.4 reads the luma points for
        // every plane, the §7.18.3.5 blend indexes it at the
        // co-located average luma), `num_cb_points = num_cr_points =
        // 0` and no mult/offset fields — the whole per-plane point
        // surface is saved where the chroma noise amplitude tracks
        // luma. Offered only when BOTH chroma gates fire (csfl
        // synthesizes grain on both planes) and settled by the same
        // score + strictly-fewer-bytes mandate as every candidate.
        if csfl_ok {
            cand_params.push(fge::build_grain_params(
                &est,
                bit_depth,
                ssx,
                ssy,
                mc,
                Some(fit),
                false,
                false,
                true,
            ));
        }
    }
    // Perceptually-neutral-rate scoring (see the doc comment above;
    // r444 adds the chroma amplitude terms and a luma
    // CORRELATION-match term — `samples · (ρ_src − ρ_syn)² · σ_src²`
    // — so an AR candidate wins exactly where the white one leaves
    // spatial structure unmodelled).
    let sse_pair = |a: &GopFrameReconYuv, f: &YuvFrame| -> u64 {
        let mut d = 0u64;
        for (x, y) in
            a.y.iter()
                .zip(&f.y)
                .chain(a.u.iter().zip(&f.u))
                .chain(a.v.iter().zip(&f.v))
        {
            let diff = i64::from(*x) - i64::from(*y);
            d += (diff * diff) as u64;
        }
        d
    };
    let d_plain: u64 = plain_recon
        .iter()
        .zip(frames)
        .map(|(rc, f)| sse_pair(rc, f))
        .sum();
    let lambda = lambda_for(&QuantizerParams::neutral(base_q_idx, bit_depth));
    let score_plain = score256(d_plain, lambda, (plain_bytes as u64) * 8 * 256);
    let shift = u32::from(bit_depth - 8);
    let mut best: Option<(T, Vec<GopFrameReconYuv>, u64)> = None;
    for fg_base in &cand_params {
        let cand = encode(&denoised, fg_base)?;
        let (cand_bytes, cand_recon) = view(&cand);
        // The published output planes: the §7.18.3 synthesis through
        // the decoder's own driver, per-frame seeds from the shared
        // schedule.
        let grained: Vec<GopFrameReconYuv> = cand_recon
            .iter()
            .enumerate()
            .map(|(k, rc)| {
                let mut fg = fg_base.clone();
                fg.grain_seed = fge::grain_seed_for(k as u32);
                let (gy, gu, gv) = fge::apply_grain_to_recon(
                    &fg, &rc.y, &rc.u, &rc.v, width, height, bit_depth, ssx, ssy, num_planes, mc,
                );
                GopFrameReconYuv {
                    y: gy,
                    u: gu,
                    v: gv,
                }
            })
            .collect();
        let mut d_grain: u64 = cand_recon
            .iter()
            .zip(&denoised)
            .map(|(rc, f)| sse_pair(rc, f))
            .sum();
        for k in 0..frames.len() {
            // Luma + chroma amplitude terms: (σ16 difference)² / 256
            // = σ² in 8-bit sample² units; scale back to the
            // stream's raw sample² scale.
            type PlaneRefs<'p> = (&'p [u16], &'p [u16], &'p [u16], &'p [u16], usize);
            let planes: [PlaneRefs<'_>; 3] = [
                (
                    &frames[k].y,
                    &denoised[k].y,
                    &grained[k].y,
                    &cand_recon[k].y,
                    frames[k].y.len(),
                ),
                (
                    &frames[k].u,
                    &denoised[k].u,
                    &grained[k].u,
                    &cand_recon[k].u,
                    frames[k].u.len(),
                ),
                (
                    &frames[k].v,
                    &denoised[k].v,
                    &grained[k].v,
                    &cand_recon[k].v,
                    frames[k].v.len(),
                ),
            ];
            for (src, den, syn, pre, samples) in planes {
                if samples == 0 {
                    continue;
                }
                let sig_src = fge::plane_sigma16(src, den, bit_depth);
                let sig_syn = fge::plane_sigma16(syn, pre, bit_depth);
                let diff = sig_src.abs_diff(sig_syn);
                d_grain += (samples as u64) * diff * diff * (1u64 << (2 * shift)) / 256;
            }
            // Correlation-match term (luma): unmodelled spatial
            // structure counts as noise energy times the squared
            // correlation gap — r456: summed over lags 1..=3 (white
            // and lag-1 content leave the deeper gaps at ~0, so the
            // r444 settlement is unchanged there; distance-3
            // structure now reaches the score).
            let w = width as usize;
            let h = height as usize;
            let sig_src = fge::plane_sigma16(&frames[k].y, &denoised[k].y, bit_depth);
            let mut gap2 = 0.0f64;
            for lag in 1..=3usize {
                let rho_src = fge::lag_h_rho(&frames[k].y, &denoised[k].y, w, h, lag);
                let rho_syn = fge::lag_h_rho(&grained[k].y, &cand_recon[k].y, w, h, lag);
                let gap = rho_src - rho_syn;
                gap2 += gap * gap;
            }
            let term = (frames[k].y.len() as f64) * gap2 * ((sig_src * sig_src) as f64) / 256.0
                * f64::from(1u32 << (2 * shift));
            d_grain += term.round() as u64;
        }
        let score = score256(d_grain, lambda, (cand_bytes as u64) * 8 * 256);
        if std::env::var_os("OXIDEAV_AV1_FG_DEBUG").is_some() {
            eprintln!(
                "fg-elect cand: lag {} cb {} cr {} csfl {} bytes {} d_grain {} score {} | plain bytes {} d {} score {}",
                fg_base.ar_coeff_lag,
                fg_base.num_cb_points,
                fg_base.num_cr_points,
                fg_base.chroma_scaling_from_luma,
                cand_bytes,
                d_grain,
                score,
                plain_bytes,
                d_plain,
                score_plain
            );
        }
        // The tool's mandate is RATE at perceptually-neutral quality:
        // a candidate that scores better only through the
        // structure-side distortion asymmetry but realizes MORE bytes
        // than the plain arm is not a win — eligibility demands
        // strictly fewer bytes PER CANDIDATE (r444: a deeper
        // parameter set may outscore the white one on the neutrality
        // terms yet forfeit the rate mandate; the white candidate
        // stays eligible on its own bytes).
        if cand_bytes < plain_bytes && best.as_ref().map(|(_, _, s)| score < *s).unwrap_or(true) {
            best = Some((cand, grained, score));
        }
    }
    match best {
        Some((cand, grained, score_grain)) if score_grain < score_plain => {
            Ok(Some((cand, grained)))
        }
        _ => Ok(None),
    }
}

/// The GOP core behind [`encode_gop_yuv_seg_extras_tuned_layout`]:
/// one complete KEY + P encode, with an optional armed §5.9.30
/// film-grain parameter set riding every frame header (per-frame
/// seeds from [`crate::encoder::film_grain_elect::grain_seed_for`];
/// reconstructions stay PRE-grain).
#[allow(clippy::too_many_arguments)]
fn encode_gop_yuv_core_fg(
    frames: &[YuvFrame],
    base_q_idx: u8,
    alt_q: &[i16],
    regions: &[LosslessRegion],
    auto_detect: bool,
    extras: Option<&SegExtras>,
    tuning: GopTuning,
    explicit_tiles: Option<(&[u32], &[u32])>,
    film_grain: Option<&FilmGrainParams>,
    limits: InterLimits,
) -> Result<TunedGopYuv, Error> {
    if let Some(x) = extras {
        let ll = seg_lossless_array(base_q_idx, alt_q);
        if alt_q.is_empty()
            || x.ref_frame[0].is_some()
            || x.skip[0]
            || x.globalmv[0]
            || x.ref_frame.iter().flatten().any(|rf| !(1..=7).contains(rf))
            || (0..crate::uncompressed_header_tail::MAX_SEGMENTS).any(|s| x.skip[s] && ll[s])
        {
            return Err(Error::PartitionWalkOutOfRange);
        }
    }
    let model = tuning.model;
    let global_motion = tuning.global_motion;
    if frames.is_empty() || frames.len() > GOP_MAX_FRAMES {
        return Err(Error::PartitionWalkOutOfRange);
    }
    if !alt_q.is_empty() {
        if alt_q.len() == 1
            || alt_q.len() > crate::uncompressed_header_tail::MAX_SEGMENTS
            || alt_q[0] != 0
            || base_q_idx == 0
        {
            return Err(Error::PartitionWalkOutOfRange);
        }
        for &d in alt_q {
            // §5.9.14 su(1+8) representability; §7.12.2 clamps the
            // derived qindex at 0 (the r426 per-segment lossless
            // election) but over-255 sums are rejected as dead weight.
            if !(-255..=255).contains(&d) || i32::from(base_q_idx) + i32::from(d) > 255 {
                return Err(Error::PartitionWalkOutOfRange);
            }
        }
    }
    let (width, height) = (frames[0].width, frames[0].height);
    let (bit_depth, format) = (frames[0].bit_depth, frames[0].format);
    if frames.iter().any(|f| {
        f.width != width || f.height != height || f.bit_depth != bit_depth || f.format != format
    }) {
        return Err(Error::PartitionWalkOutOfRange);
    }

    // Frame 0: the r410 conformance-grade KEY-frame encoder (which
    // also validates the dimension rules). r423: also take the KEY
    // frame's §7.20 slot payload — its `allFrames` refresh seeds
    // every slot of the carry store below. r426: with demand
    // rectangles the KEY frame is SEGMENTED too (same delta table,
    // §5.11.8 per-block segment ids) so the demanded region is
    // pixel-exact from frame 0, not just on the P-frames.
    let key_mask: Option<Vec<bool>> = (!regions.is_empty()).then(|| {
        // §5.9.5: dimensions are validated multiples of 8, so
        // `MiCols = width / 4` / `MiRows = height / 4` exactly (the
        // same grid the fh builder below derives).
        build_exact_mask(regions, width, height, height / 4, width / 4)
    });
    // r436 — arm the §6.8.14 donor election: multi-tile layouts
    // with a primary-reference chain (single-tile frames have no
    // `context_update_tile_id` field; without a primary chain
    // nobody consumes the donation).
    let donor_armed = tuning.ctx_update_elect
        && tuning.primary_ref
        && (tuning.tiles != (0, 0) || explicit_tiles.is_some());
    // r441 — the KEY's per-frame §5.9.30 seed rides the shared
    // schedule at display position 0.
    let key_fg: Option<FilmGrainParams> = film_grain.map(|base| {
        let mut f = base.clone();
        f.grain_seed = crate::encoder::film_grain_elect::grain_seed_for(0);
        f
    });
    // r456 — the mid-GOP §5.9.8 INTER superres election arms under the
    // KEY arm's own regime (quantiser window, extent, the horizontal
    // smoothness probe on at least one P-frame's source) on plain
    // GOPs — no segmentation table (the §5.11.19 map inherits across
    // an mi-grid mismatch), no exactness demand, twin pricing; an
    // explicit tile layout remaps its column widths per candidate.
    // Arming opens the sequence gate for the WHOLE GOP
    // (every frame header then carries its `use_superres` bit, the
    // KEY included); content failing the probe on every frame stays
    // bit-identical to the pre-r456 shape.
    let sr_inter_armed = tuning.superres
        && base_q_idx > 0
        && alt_q.is_empty()
        && regions.is_empty()
        && !auto_detect
        && model == RateModel::Twin
        && crate::encoder::superres_elect::superres_arm_allowed(
            base_q_idx,
            width as usize,
            height as usize,
        )
        && frames
            .iter()
            .skip(1)
            .any(crate::encoder::superres_elect::superres_probe);
    let (key, key_carry) = crate::encoder::key_frame::encode_key_frame_yuv_full(
        &frames[0],
        base_q_idx,
        model,
        if key_mask.is_some() { alt_q } else { &[] },
        key_mask.as_deref(),
        // r436 — CDEF is armed on segmented GOPs too (the r428
        // scope gate is lifted; the KEY of a plain segmented GOP is
        // itself unsegmented — it takes the table only under
        // exactness-demand masks, where the encoder-side
        // `exact_mask` gate closes CDEF anyway).
        tuning.cdef,
        tuning.cdef_units,
        // r436 — LR joins CDEF on segmented GOPs (the KEY of a
        // plain segmented GOP is itself unsegmented; under
        // exactness-demand masks the encoder-side gate closes LR).
        tuning.lr,
        &crate::encoder::key_frame::KeyExtras {
            // r431 — the GOP-wide §5.9.15 tile layout (r433: the
            // explicit non-uniform override rides beside it), r433 —
            // the GOP-wide §5.11.1 tile-group packaging.
            tiles: tuning.tiles,
            tile_groups: tuning.tile_groups,
            tile_spans: tuning.tile_spans,
            explicit_tiles,
            // r431 — the KEY frame rides the same §5.9.17 delta-q
            // switch as the P-frames; r439 — and the §5.9.12 QM
            // switch.
            delta_q: tuning.delta_q,
            qm: tuning.qm,
            // r441 — §5.9.8 superres on the KEY. r444: segmented
            // GOPs too — the KEY of a plain segmented GOP is itself
            // unsegmented, and the P-frames' §5.11.19 temporal
            // prediction over the KEY's mi-grid-mismatched
            // SavedSegmentIds takes the spec's all-zero
            // `load_previous_segment_ids()` arm, which BOTH the
            // decode driver and the write mirror already derive
            // (extent-checked carry).
            superres_elect: tuning.superres,
            // r441 — the armed §5.9.30 parameter set (opens the
            // sequence gate for the whole GOP).
            film_grain: key_fg.as_ref(),
            // r436 — the KEY donates too: collect its per-tile end
            // CDFs.
            collect_donor_cdfs: donor_armed,
            // r456 — the mid-GOP inter election's sequence gate.
            superres_gate: sr_inter_armed,
            // r489 — §5.5.2 colour signalling of the sequence header.
            full_range: limits.full_range,
            color_description: limits.color_description,
            // r489 — the bounded efforts code the KEY frame on the
            // still-picture production ladders.
            search: {
                let mut search = match limits {
                    l if !l.bounded => crate::encoder::key_frame::SearchLimits::default(),
                    l if l.intra_always => crate::encoder::key_frame::SearchLimits::balanced(),
                    _ => crate::encoder::key_frame::SearchLimits::fast(),
                };
                // The KEY frame's tiles ride the same budget (stitched
                // in tile order — the stream is the serial one's).
                if limits.bounded {
                    search.threads = limits.threads;
                }
                search
            },
            ..crate::encoder::key_frame::KeyExtras::default()
        },
    )?;
    let seq = key.seq.clone();
    // r456 — the KEY-elected §5.9.8 denominator seeds the inter
    // candidate set (see `inter_candidate_denoms`).
    let key_sr_denom: Option<u32> = key
        .fh
        .frame_size
        .as_ref()
        .and_then(|fs| fs.use_superres.then_some(fs.superres_denom));
    let sr_lambda =
        crate::encoder::key_frame::lambda_for(&QuantizerParams::neutral(base_q_idx, bit_depth));
    let mut temporal_units = vec![key.temporal_unit_bytes.clone()];
    let mut recon = vec![GopFrameReconYuv {
        y: key.recon_y,
        u: key.recon_u,
        v: key.recon_v,
    }];

    // r413 — encoder-side §7.20 motion-field store: the KEY frame's
    // `allFrames` refresh fills every slot with an intra payload;
    // each P-frame then refreshes its rotation slot with the §7.19
    // filter of its committed Mvs[] / RefFrames[] grids.
    let key_mi = {
        let fh0 = build_intra_only_yuv420_8bit_fh_with_q(&seq, width, height, base_q_idx);
        let fs0 = fh0.frame_size.expect("KEY builder always sizes");
        (fs0.mi_rows, fs0.mi_cols)
    };
    // r426 — exactness-demand mask + auto-lossless election arming:
    // both require a lossless segment in the table.
    if (!regions.is_empty() || auto_detect)
        && !seg_lossless_array(base_q_idx, alt_q)[..alt_q.len()]
            .iter()
            .any(|&l| l)
    {
        return Err(Error::PartitionWalkOutOfRange);
    }
    let exact_mask: Option<Vec<bool>> =
        (!regions.is_empty()).then(|| build_exact_mask(regions, width, height, key_mi.0, key_mi.1));
    let mut mf_store: [SavedMotionField; 8] =
        core::array::from_fn(|_| SavedMotionField::intra(key_mi.0, key_mi.1));
    // r423 — encoder-side §7.20 cross-frame carry store (CDFs /
    // segment map / gm params per slot). The KEY frame's `allFrames`
    // refresh fills every slot with its payload; each P-frame then
    // refreshes its rotation slot, exactly like `mf_store`.
    let key_carry = std::rc::Rc::new(key_carry);
    let mut carry_store: [std::rc::Rc<RefSlotCarry>; 8] =
        core::array::from_fn(|_| key_carry.clone());
    // r436 — which temporal unit each slot's carried frame lives in
    // (the donor patch rewrites that unit's header field in place).
    let mut carry_tu: [usize; 8] = [0; 8];
    let mut seg_temporal_updates: Vec<bool> = Vec::new();
    let mut p_segment_maps: Vec<Vec<i32>> = Vec::new();
    let mut hp_mv_elections: Vec<bool> = Vec::new();
    let mut delta_q_elections: Vec<bool> = Vec::new();
    let mut qm_elections: Vec<bool> = Vec::new();
    let mut cdef_elections: Vec<bool> = Vec::new();
    let mut lr_elections: Vec<bool> = Vec::new();
    let mut ctx_donor_elections: Vec<Option<u32>> = Vec::new();
    let mut superres_inter_elections: Vec<Option<u32>> = Vec::new();

    // r447 — the all-slot-refresh FLOOR: the most recent frame that
    // overwrote every §7.20 slot (the KEY at 0; each SWITCH frame
    // advances it). Slots outside the two-slot rotation hold the
    // floor frame — its hint, its motion field, its carry.
    let mut floor: u32 = 0;
    for (k, input) in frames[1..].iter().enumerate() {
        let p_index = (k + 1) as u32;
        // r447 — the §5.9.2 SWITCH-frame cadence (see
        // [`GopTuning::s_frame_period`]).
        let is_s = tuning.s_frame_period > 0 && p_index.is_multiple_of(tuning.s_frame_period);
        // r450 — the CODED error-resilient cadence (see
        // [`GopTuning::error_resilient_period`]); an S-frame position
        // keeps the SWITCH shape (the flag is inferred there).
        let is_er = !is_s
            && tuning.error_resilient_period > 0
            && p_index.is_multiple_of(tuning.error_resilient_period);
        let prev = recon.last().expect("at least the KEY recon");
        // GOLDEN's slot holds frame `max(floor, p_index - 2)` (the
        // rotation refresher, unless the floor frame overwrote every
        // slot more recently).
        let prevprev = &recon[p_index.saturating_sub(2).max(floor) as usize];
        // r423 — the primary reference is LAST (ordinal 0): slot
        // `p_index & 1`, holding frame `p_index - 1`. r447 — a
        // SWITCH frame is error-resilient: PRIMARY_REF_NONE by
        // §5.9.2 inference, so no carry is consumed.
        let primary = if tuning.primary_ref && !is_s && !is_er {
            Some(carry_store[(p_index & 1) as usize].clone())
        } else {
            None
        };
        // r441 — the P-frame's per-frame §5.9.30 seed rides the
        // shared schedule at its display position.
        let p_fg: Option<FilmGrainParams> = film_grain.map(|base| {
            let mut f = base.clone();
            f.grain_seed = crate::encoder::film_grain_elect::grain_seed_for(p_index);
            f
        });
        let encode_arm = |arm_input: &YuvFrame, superres: Option<(u32, u32)>| {
            encode_p_frame_yuv(
                arm_input,
                prev,
                prevprev,
                &seq,
                base_q_idx,
                p_index,
                alt_q,
                &mf_store,
                model,
                global_motion,
                primary.as_deref(),
                tuning.temporal_seg,
                exact_mask.as_deref(),
                auto_detect,
                extras,
                tuning.high_precision_mv,
                tuning.delta_q,
                tuning.qm,
                tuning.cdef,
                tuning.cdef_units,
                tuning.lr,
                tuning.tiles,
                tuning.tile_groups,
                tuning.tile_spans,
                explicit_tiles,
                donor_armed,
                p_fg.as_ref(),
                floor,
                &recon[floor as usize],
                is_s,
                is_er,
                tuning.short_ref_signaling,
                superres,
                superres.is_some().then_some(input),
                limits,
            )
        };
        let mut best = encode_arm(input, None)?;
        let mut sr_elected: Option<u32> = None;
        // r456 — the mid-GOP §5.9.8 INTER election: on probe-passing
        // P-frames each bounded candidate denominator codes the
        // DOWNSCALED source against the upscaled-extent references
        // (the §7.11.3.3 scaled path), the reconstruction comes back
        // §7.16-upscaled, and the joint objective over ORIGINAL-extent
        // SSE + exact realized temporal-unit bytes keeps the winner —
        // the same settlement the KEY arm uses. SWITCH / coded
        // error-resilient positions keep the flat shape.
        if sr_inter_armed
            && !is_s
            && !is_er
            && crate::encoder::superres_elect::superres_probe(input)
        {
            let sr_score = |tu: &[u8], rc: &GopFrameReconYuv| -> u64 {
                let mut d = 0u64;
                for (a, b) in
                    rc.y.iter()
                        .zip(&input.y)
                        .chain(rc.u.iter().zip(&input.u))
                        .chain(rc.v.iter().zip(&input.v))
                {
                    let diff = i64::from(*a) - i64::from(*b);
                    d += (diff * diff) as u64;
                }
                score256(d, sr_lambda, (tu.len() as u64) * 8 * 256)
            };
            let mut best_score = sr_score(&best.0, &best.1);
            for denom in crate::encoder::superres_elect::inter_candidate_denoms(
                width,
                height,
                tuning.tiles,
                explicit_tiles,
                key_sr_denom,
            ) {
                let wd = crate::encoder::superres_elect::superres_coded_width(width, denom);
                let down = crate::encoder::superres_elect::downscale_width(input, wd);
                let cand = encode_arm(&down, Some((width, denom)))?;
                let sc = sr_score(&cand.0, &cand.1);
                if sc < best_score {
                    best_score = sc;
                    best = cand;
                    sr_elected = Some(denom);
                }
            }
        }
        superres_inter_elections.push(sr_elected);
        let (tu, rc, saved_mf, carry, aux) = best;
        temporal_units.push(tu);
        recon.push(rc);
        // r436 — a §6.8.14 donor win: patch the PRIMARY frame's
        // already-emitted `context_update_tile_id` to the elected
        // tile and fix every slot holding that frame's carry so its
        // `cdfs` is the elected donation (the donor set is cleared —
        // the election is committed once; §7.20 slots sharing the
        // same frame all point at the same fixed carry).
        if let Some(t) = aux.donor_elected {
            let src_slot = (p_index & 1) as usize;
            let elected_from = carry_store[src_slot].clone();
            let span = elected_from
                .ctx_update_span
                .expect("donor election only fires on multi-tile primaries");
            patch_ctx_update_in_tu(&mut temporal_units[carry_tu[src_slot]], span, t);
            let fixed = std::rc::Rc::new(RefSlotCarry {
                cdfs: elected_from.donor_cdfs[t as usize].clone(),
                segment_ids: elected_from.segment_ids.clone(),
                mi_rows: elected_from.mi_rows,
                mi_cols: elected_from.mi_cols,
                gm_params: elected_from.gm_params,
                donor_cdfs: Vec::new(),
                ctx_update_span: None,
            });
            for slot in carry_store.iter_mut() {
                if std::rc::Rc::ptr_eq(slot, &elected_from) {
                    *slot = fixed.clone();
                }
            }
        }
        seg_temporal_updates.push(aux.seg_temporal);
        hp_mv_elections.push(aux.hp_mv);
        delta_q_elections.push(aux.delta_q);
        qm_elections.push(aux.qm);
        cdef_elections.push(aux.cdef);
        lr_elections.push(aux.lr);
        ctx_donor_elections.push(aux.donor_elected);
        if !alt_q.is_empty() {
            p_segment_maps.push(carry.segment_ids.clone());
        }
        // §7.20: a plain P-frame refreshed slot `(p_index - 1) & 1`;
        // r447 — a SWITCH frame refreshed EVERY slot
        // (`refresh_frame_flags = allFrames`): its motion field,
        // carry and temporal-unit ordinal land in all eight, and the
        // floor advances to it.
        if is_s {
            floor = p_index;
            let carry_rc = std::rc::Rc::new(carry);
            for slot in 0..8usize {
                mf_store[slot] = saved_mf.clone();
                carry_store[slot] = carry_rc.clone();
                carry_tu[slot] = p_index as usize;
            }
        } else {
            mf_store[((p_index - 1) & 1) as usize] = saved_mf;
            carry_store[((p_index - 1) & 1) as usize] = std::rc::Rc::new(carry);
            carry_tu[((p_index - 1) & 1) as usize] = p_index as usize;
        }
    }

    // IVF v0 wrap.
    let mut ivf_bytes: Vec<u8> = Vec::new();
    {
        let cursor = std::io::Cursor::new(&mut ivf_bytes);
        let mut iw = IvfWriter::new(cursor, FOURCC_AV01, width as u16, height as u16, 25, 1)
            .map_err(|_| Error::PartitionWalkOutOfRange)?;
        for (idx, tu) in temporal_units.iter().enumerate() {
            iw.write_frame(tu, idx as u64)
                .map_err(|_| Error::PartitionWalkOutOfRange)?;
        }
        iw.patch_frame_count()
            .map_err(|_| Error::PartitionWalkOutOfRange)?;
    }

    Ok(TunedGopYuv {
        gop: EncodedGopYuv {
            ivf_bytes,
            temporal_units,
            recon,
            seq,
        },
        seg_temporal_updates,
        p_segment_maps,
        hp_mv_elections,
        delta_q_elections,
        qm_elections,
        cdef_elections,
        lr_elections,
        ctx_donor_elections,
        film_grain_elected: false,
        superres_inter_elections,
    })
}

#[cfg(feature = "decoder")]
/// §5.9.2 INTER P-frame header for the r412 GOP configuration —
/// derived from the KEY builder with the inter-path fields set (see
/// the module docs for the exact configuration).
///
/// r412 two-slot reference rotation (`p_index` is the 1-based
/// P-frame index): frame `k` refreshes slot `(k - 1) & 1`, reads
/// LAST (and every other reference except GOLDEN) from slot `k & 1`
/// — the slot holding frame `k - 1` — and GOLDEN from slot
/// `(k - 1) & 1`, which still holds frame `k - 2` when the header is
/// read (§7.20 updates the store AFTER decoding; for `k <= 2` both
/// slots reach back to the KEY frame, which every slot holds after
/// the KEY's `allFrames` refresh).
/// Output order hints of the two rotated references at P-frame
/// `p_index = k` (1-based): LAST holds frame `k - 1`, GOLDEN frame
/// `k - 2`, clamped at the KEY frame (hint 0).
#[cfg(test)]
fn gop_ref_hints(p_index: u32) -> (u32, u32) {
    gop_ref_hints_floor(p_index, 0)
}

/// r447 — [`gop_ref_hints`] under an all-slot-refresh FLOOR: the
/// most recent frame that overwrote every §7.20 slot (the KEY at 0,
/// or the latest SWITCH frame). LAST always holds frame
/// `p_index - 1`; GOLDEN's slot was last refreshed by the rotation
/// at `p_index - 2` OR by the floor frame, whichever came later.
fn gop_ref_hints_floor(p_index: u32, floor: u32) -> (u32, u32) {
    (p_index - 1, p_index.saturating_sub(2).max(floor))
}

#[cfg(feature = "decoder")]
/// §5.9.2-derived [`FrameInterOrderHints`] for P-frame `p_index` —
/// `OrderHints[ ref ]` per raw `RefFrame` value (`LAST_FRAME..=
/// ALTREF_FRAME` read the LAST slot except `GOLDEN_FRAME`).
#[cfg(test)]
fn gop_order_hints(p_index: u32, order_hint_bits: u8) -> crate::cdf::FrameInterOrderHints {
    let (last_hint, golden_hint) = gop_ref_hints(p_index);
    let mut by_ref = [0i32; crate::uncompressed_header_tail::ALTREF_FRAME + 1];
    for (r, hint) in by_ref.iter_mut().enumerate().skip(1) {
        // GOLDEN_FRAME = 4; every other reference maps to the LAST slot.
        *hint = if r == 4 {
            golden_hint as i32
        } else {
            last_hint as i32
        };
    }
    crate::cdf::FrameInterOrderHints {
        order_hint_bits: u32::from(order_hint_bits),
        current_order_hint: p_index as i32,
        order_hints_by_ref: by_ref,
    }
}

/// r415 — one INTER frame's reference/role configuration for the
/// generic frame encoder ([`encode_inter_frame_generic`]): the §5.9.2
/// header fields that vary per pyramid role, the §7.20 slot state,
/// and the RD ladder.
#[derive(Clone)]
pub(crate) struct InterFrameConfig<'a> {
    /// §5.9.2 `order_hint` — the frame's DISPLAY position.
    pub order_hint: u32,
    /// §5.9.2 `show_frame` (`false` = decoded-not-shown; a later
    /// `show_existing_frame` header displays it).
    pub show_frame: bool,
    /// §5.9.2 `refresh_frame_flags`.
    pub refresh_frame_flags: u8,
    /// §5.9.2 `ref_frame_idx[ 0..7 ]` — per-reference §7.20 slot.
    pub ref_frame_idx: [u8; 7],
    /// r452 — code the header with `frame_refs_short_signaling = 1`
    /// (§5.9.2): `ref_frame_idx` above must already BE the §7.8
    /// `set_frame_refs()` derivation for this frame's
    /// `last_frame_idx = ref_frame_idx[ 0 ]` / `gold_frame_idx =
    /// ref_frame_idx[ 3 ]` over `slot_hints` (the caller adopts the
    /// derivation — see [`GopTuning::short_ref_signaling`]).
    pub short_ref_signaling: bool,
    /// The TRUE per-slot stored `RefOrderHint[ i ]` state at this
    /// frame's header (drives the §5.9.22 twin + §7.8 sign bias).
    pub slot_hints: [u32; 8],
    /// RD ladder — see [`PSearchCtx::single_refs`] /
    /// [`PSearchCtx::compound_pairs`].
    pub single_refs: Vec<i8>,
    pub compound_pairs: Vec<[i8; 2]>,
    /// The distinct reference reconstructions + the §7.20 slot map
    /// onto them — see [`PSearchCtx::slot_to_plane`].
    pub refs: Vec<&'a GopFrameReconYuv>,
    pub slot_to_plane: [usize; 8],
    /// r423 — §5.9.2 `primary_ref_frame`: the ordinal into
    /// `ref_frame_idx[]` whose slot's saved state (CDFs, segment map,
    /// gm params) this frame inherits, or [`PRIMARY_REF_NONE`] for
    /// per-frame default state.
    pub primary_ref_frame: u8,
    /// r423 — the §7.20 stored state of
    /// `ref_frame_idx[ primary_ref_frame ]`. MUST be `Some` whenever
    /// `primary_ref_frame != PRIMARY_REF_NONE`.
    pub primary_carry: Option<&'a RefSlotCarry>,
    /// r423 — allow the §5.9.14 `temporal_update` election on this
    /// frame (see [`GopTuning::temporal_seg`]). Only consulted on
    /// segmented frames with a primary reference.
    pub allow_temporal_seg: bool,
    /// r424 — alternative §5.9.2 `primary_ref_frame` candidates for
    /// the exact-bytes election: after the main pass (searched and
    /// written under `primary_ref_frame` / `primary_carry` above),
    /// the committed trees are replayed bit-exactly from each
    /// candidate's §8.3.1 frame-start CDF state and the smallest
    /// total frame (header + tile) wins. `(PRIMARY_REF_NONE, None)`
    /// is the per-frame-defaults candidate. All candidates decode to
    /// the identical reconstruction (the trees carry every mode /
    /// coefficient value; only the adaptive-coding bits and the
    /// §5.9.24 gm recentering differ), so the election is purely
    /// rate. Incompatible with the segmented temporal-update election
    /// (caller bug — the pyramid drivers that use this never
    /// segment).
    pub alt_primaries: Vec<(u8, Option<&'a RefSlotCarry>)>,
    /// r426 — exactness-demand mask (row-major `mi_rows × mi_cols`
    /// cells; `None` = no demand). Requires a lossless segment in the
    /// frame's `alt_q` table. Leaves overlapping demanded cells are
    /// forced onto the lossless segment on every arm, making the
    /// demanded region reconstruct pixel-exact.
    pub exact_mask: Option<&'a [bool]>,
    /// r426 — content-driven per-segment-lossless election for
    /// leaves OUTSIDE the demand mask (see
    /// [`GopTuning`]-level docs on the twin-priced trial).
    pub auto_lossless: bool,
    /// r426 — the three §5.9.14 inter-override features (ladder item
    /// 8): SEG_LVL_REF_FRAME / SEG_LVL_SKIP / SEG_LVL_GLOBALMV per
    /// segment. `Some` requires a non-empty `alt_q` table (the
    /// segmentation-enabled carrier) and flips `SegIdPreSkip` to 1.
    pub seg_extras: Option<&'a SegExtras>,
    /// r428 — §5.9.2 `allow_high_precision_mv` arm: `true` searches
    /// and writes under eighth-pel MV precision (the sub-pel
    /// refinement adds a ±1-in-1/8-units pass and every §5.11.32 MV
    /// difference codes the `mv_hp` cascade), then the per-frame
    /// exact-bytes election below may still flip the header flag to
    /// the quarter-pel arm when the identical committed trees replay
    /// smaller. `false` keeps the pre-r428 quarter-pel search + wire
    /// shape unconditionally (the A/B baseline).
    pub high_precision_mv: bool,
    /// r428 — §5.9.17 per-superblock delta-q arm: when the complexity
    /// probe finds real activity spread on an UNSEGMENTED lossy
    /// frame, a second full search runs under a per-superblock
    /// `CurrentQIndex` plan (§5.11.13 deltas on the wire) and the
    /// frame-level exact-realized-bytes election keeps whichever arm
    /// scores better under `D + λ·R`. `false` keeps the pre-r428
    /// single-quantiser shape unconditionally (the A/B baseline).
    pub delta_q: bool,
    /// r439 — §5.9.12 quantizer-matrix arm: on an UNSEGMENTED lossy
    /// frame whose luma carries real high-frequency energy (the
    /// [`qm_probe`] gate), a second full search runs under
    /// `using_qmatrix = 1` with the §9.5.3 level from
    /// [`qm_level_for_q`] on all three planes (the §7.12.3 QM-scaled
    /// `q2` on every quantise/dequantise step), and a frame-level
    /// joint-objective election over exact realized (header + tile)
    /// bytes keeps the better arm. `false` keeps the flat-quantiser
    /// shape unconditionally (the A/B baseline).
    pub qm: bool,
    /// r428 — frame-level §5.9.19/§7.15 CDEF arm: after the tile is
    /// committed the reconstruction is filtered through the decoder's
    /// own §7.15 driver over the write mirror's grids, a bounded
    /// strength search scores candidates against the SOURCE, and the
    /// winner (when it beats the unfiltered frame) lands in the
    /// header and in the reference-store reconstruction. ZERO tile
    /// bits at `cdef_bits = 0` — the election is pure distortion.
    /// `false` keeps the all-zero-strength header shape (the A/B
    /// baseline).
    pub cdef: bool,
    /// r429 — allow `cdef_bits > 0` (per-64×64 §5.11.56 strength
    /// ids; tile re-emitted with the exact literals). `false` caps
    /// the election at the frame-level arm. Inert while
    /// [`Self::cdef`] is off.
    pub cdef_units: bool,
    /// r429 — §5.9.20/§7.17 loop-restoration election (see
    /// [`GopTuning::lr`]).
    pub lr: bool,
    /// r430 — freeze the CDF state: code the frame with
    /// `disable_cdf_update = 1` AND `disable_frame_end_update_cdf =
    /// 1` (the §7.3 large-scale-tile camera-frame shape — every
    /// symbol prices against the frame-start CDFs and the frame
    /// donates no adapted state). `false` keeps the adaptive shape
    /// every other driver uses.
    pub freeze_cdfs: bool,
    /// r431 — the §5.9.15 uniform tile layout: `(TileColsLog2,
    /// TileRowsLog2)`. `(0, 0)` is the single-tile shape every
    /// pre-r431 driver codes (bit-identical). A multi-tile layout
    /// walks/searches/emits per tile (fresh §8.2 partition + §8.3.1
    /// frame-start CDFs per tile) and every post-tile replay election
    /// re-emits ALL tiles; the layout must sit inside the §5.9.15
    /// legal window for the frame size (see
    /// [`crate::tile_info::TileInfo::uniform_layout`]).
    pub tiles: (u32, u32),
    /// r433 — §5.11.1 tile-group packaging: split the frame's tiles
    /// across this many `OBU_TILE_GROUP` OBUs (standalone
    /// `OBU_FRAME_HEADER` + contiguous `tg_start ..= tg_end` slices)
    /// instead of the single §5.10 `OBU_FRAME`. `0` / `1` keep the
    /// historical one-OBU shape; clamps to the realized tile count.
    /// The per-tile entropy payloads are byte-identical either way.
    pub tile_groups: u32,
    /// r436 — collect every tile's frame-end adapted CDF state into
    /// the returned carry ([`RefSlotCarry::donor_cdfs`]) so a LATER
    /// frame chaining its §8.3.1 primary reference off this frame's
    /// slot can run the §6.8.14 donor election. Inert on single-tile
    /// layouts.
    pub collect_donor_cdfs: bool,
    /// r436 — §6.8.14 `context_update_tile_id` ELECTION: when the
    /// primary carry offers donor candidates
    /// ([`RefSlotCarry::donor_cdfs`]) and the main primary reference
    /// survives the r424 ordinal election, replay the committed trees
    /// from EACH candidate tile's frame-end CDF state and keep the
    /// start state realizing the smallest assembled tile body (the
    /// header is donor-invariant — the election is exact realized
    /// bytes, and every candidate decodes to the identical
    /// reconstruction). A win is reported via
    /// [`InterFrameAux::donor_elected`]; the caller patches the
    /// primary frame's `context_update_tile_id` on the wire.
    pub elect_donor: bool,
    /// r433 — §5.9.15 NON-UNIFORM (explicit) tile layout: per-column
    /// widths and per-row heights in superblock units
    /// (`uniform_tile_spacing_flag = 0`). Overrides
    /// [`InterFrameConfig::tiles`] when `Some`; must satisfy the
    /// §5.9.15 legal window (see
    /// [`crate::tile_info::TileInfo::explicit_layout`]).
    pub explicit_tiles: Option<(&'a [u32], &'a [u32])>,
    /// r441 — the armed §5.9.30 film-grain parameter set for THIS
    /// frame (`apply_grain = 1`, full parameters, `update_grain = 1`,
    /// per-frame `grain_seed`). OUTPUT-ONLY: the reconstruction /
    /// §7.20 reference payload stays pre-grain; the GOP-level
    /// election applies the §7.18.3 synthesis to the published
    /// output planes. `None` keeps the pre-r441 header shape (the
    /// sequence gate is closed unless the KEY armed it).
    pub film_grain: Option<&'a FilmGrainParams>,
    /// r447 — code this frame as a §5.9.2 SWITCH_FRAME: the header
    /// rides the four inferred (bit-free) fields —
    /// `error_resilient_mode = 1`, `frame_size_override_flag = 1`
    /// (the frame size codes EXPLICITLY on the §5.9.5 arm; the
    /// `frame_size_with_refs` branch is bypassed under error
    /// resilience), `refresh_frame_flags = allFrames` and
    /// `primary_ref_frame = PRIMARY_REF_NONE` — plus the derived
    /// `use_ref_frame_mvs = 0` (no §7.9 projection on either twin)
    /// and the coded §5.9.2 `ref_order_hint[]` block over the TRUE
    /// [`Self::slot_hints`]. Requires `refresh_frame_flags = 0xff`,
    /// `primary_ref_frame = PRIMARY_REF_NONE`, no `primary_carry`
    /// and no `alt_primaries` (caller bug otherwise).
    pub s_frame: bool,
    /// r450 — code this frame as a regular INTER frame with the
    /// §5.9.2 `error_resilient_mode` f(1) CODED as 1 (unlike a
    /// SWITCH frame, where the flag is inferred bit-free): the
    /// parse-side inferences follow — `primary_ref_frame =
    /// PRIMARY_REF_NONE` (the f(3) is not coded; per-frame default
    /// CDFs + `setup_past_independence`), `use_ref_frame_mvs = 0`
    /// and `allow_warped_motion = 0` (neither f(1) coded), the
    /// §5.9.2 `ref_order_hint[]` block fires over the TRUE
    /// [`Self::slot_hints`], and the writer's `frame_size_with_refs`
    /// branch is bypassed. Everything else keeps the plain INTER
    /// shape: `frame_type = INTER`, the ordinary
    /// `refresh_frame_flags`, the reference SAMPLES still predicting
    /// across the boundary, and every frame-level election (hp-mv /
    /// delta-q / QM / CDEF / LR, tiles, film grain) still riding.
    /// Implied by [`Self::s_frame`]. Requires `primary_ref_frame =
    /// PRIMARY_REF_NONE`, no `primary_carry` and no `alt_primaries`
    /// (caller bug otherwise).
    pub error_resilient: bool,
    /// r450 — see [`GopTuning::tile_spans`]: single-group multi-tile
    /// frames code `tile_start_and_end_present_flag = 1` under the
    /// split (`OBU_FRAME_HEADER` + `OBU_TILE_GROUP`) framing.
    pub tile_spans: bool,
    /// r456 — §5.9.8 SUPERRES on an INTER frame: `Some((UpscaledWidth,
    /// SuperresDenom))` codes `input` (the DOWNSCALED frame, exactly
    /// `superres_coded_width(UpscaledWidth, SuperresDenom)` wide)
    /// against references held at the UPSCALED extent — every
    /// reference is `is_scaled()` per §5.11.27 (the §7.11.3.3 scaled
    /// sampling path on both sides), LOCALWARP / global warps fall
    /// silent, the reconstruction is §7.16-upscaled between the CDEF
    /// and LR stages, and the returned reconstruction (the §7.20
    /// payload) lives at the upscaled extent. `None` keeps the flat
    /// shape.
    pub superres: Option<(u32, u32)>,
    /// r456 — the ORIGINAL (upscaled-extent) source frame on a
    /// [`Self::superres`] arm: the §7.17 election fits and scores
    /// against it. `None` unless `superres` is set.
    pub superres_source: Option<&'a YuvFrame>,
    /// r456 — per-[`Self::refs`] LUMA extents `(RefUpscaledWidth,
    /// RefFrameHeight)` for references whose size differs from the
    /// coded frame's (spatial-SVC INTER-LAYER prediction: a lower
    /// layer's reconstruction predicting an enhancement frame through
    /// the §7.11.3.3 scaled path in BOTH axes). Empty = every
    /// reference at the frame's extent (or the superres upscaled
    /// extent). Each reference must satisfy the §6.8.2 bounds.
    pub ref_dims: Vec<(u32, u32)>,
    /// r487 — the CODED picture extent when `input` (and every
    /// reference plane) is the §5.9.5 mi-grid-padded copy of a
    /// picture whose extent is not a multiple of 8: the §5.9.5
    /// `frame_size`, the §7.11.3.3 scale factors, the §6.8.2
    /// reference bounds and the §7.17 restoration geometry carry THIS
    /// extent while every plane buffer / RD walk runs at the padded
    /// one. Set by [`encode_inter_frame_generic_gm`]; callers leave
    /// it `None`.
    pub coded_size: Option<(u32, u32)>,
    /// r489 — search-effort limits on the inter RD ladders (the
    /// exhaustive shape reproduces the pre-r489 search bit for bit).
    pub limits: InterLimits,
}

/// r415 generic §5.9.2 INTER frame header — every pyramid role
/// (P / ALT / MID / B) shares this shape: non-error-resilient,
/// `PRIMARY_REF_NONE` (per-frame default CDFs), identity global
/// motion, SWITCHABLE frame filter, quarter-pel MVs,
/// `use_ref_frame_mvs = 1`, order hints on, and the §5.9.22
/// `skip_mode_present` derived from the true slot state via the
/// write twin.
fn build_inter_frame_fh(
    seq: &SequenceHeader,
    width: u32,
    height: u32,
    base_q_idx: u8,
    cfg: &InterFrameConfig<'_>,
    alt_q: &[i16],
) -> FrameHeader {
    let mut fh = build_intra_only_yuv420_8bit_fh_with_q(seq, width, height, base_q_idx);
    fh.frame_type = FrameType::Inter;
    fh.frame_is_intra = false;
    // r431 — §5.9.5: under a shared (layered-stream) sequence header
    // a smaller frame codes its dimensions explicitly; the §5.9.7
    // write arm then emits the no-found-ref fallback (7 zero
    // `found_ref` bits + the explicit size). Frames at the sequence
    // maximum keep the implicit arm — bit-identical to pre-r431.
    fh.frame_size_override_flag =
        width != seq.max_frame_width_minus_1 + 1 || height != seq.max_frame_height_minus_1 + 1;
    // §5.9.2: `showable_frame = frame_type != KEY_FRAME` on the
    // `show_frame == 1` arm (derived, no bit); on the `show_frame == 0`
    // arm it is CODED — a not-shown pyramid frame must be showable for
    // its later `show_existing_frame` display.
    fh.show_frame = cfg.show_frame;
    fh.showable_frame = true;
    // r413: error resilience OFF — §5.9.2 codes primary_ref_frame and
    // opens the use_ref_frame_mvs f(1). r423: the config elects the
    // primary reference (forward CDF inheritance via §6.8.21
    // `load_cdfs` + the §7.21 `load_previous()` /
    // `load_previous_segment_ids()` state) — PRIMARY_REF_NONE keeps
    // the per-frame default state.
    fh.error_resilient_mode = false;
    fh.force_integer_mv = false;
    // r430 — the §7.3 camera-frame shape freezes both CDF flags; every
    // other driver keeps the adaptive defaults (false / false).
    fh.disable_cdf_update = cfg.freeze_cdfs;
    fh.disable_frame_end_update_cdf = cfg.freeze_cdfs;
    fh.primary_ref_frame = cfg.primary_ref_frame;
    fh.refresh_frame_flags = cfg.refresh_frame_flags;
    // §5.9.2 `order_hint` — the DISPLAY order (KEY = 0), `<
    // GOP_MAX_FRAMES = 64` so the 7-bit modulus never wraps in-GOP.
    fh.order_hint = cfg.order_hint & ((1 << u32::from(seq.order_hint_bits)) - 1);
    // The true stored per-slot hints — with error resilience off the
    // §5.9.2 ref_order_hint block is not coded, but the writer needs
    // them as session state for the §5.9.22 skipModeAllowed twin.
    fh.ref_order_hints = Some(cfg.slot_hints);
    // r441 — the armed §5.9.30 film-grain block for this frame (see
    // [`InterFrameConfig::film_grain`]); the sequence gate must have
    // been opened by the KEY's arm.
    if let Some(fg) = cfg.film_grain {
        fh.film_grain_params = Some(fg.clone());
    }
    // §5.9.21: ONLY_4X4 rides the CodedLossless arm; the lossy arm
    // codes TX_MODE_SELECT — intra leaves carry the §5.11.15
    // `tx_depth` choice and inter leaves the §5.11.17 `txfm_split`
    // recursion.
    fh.tx_mode = Some(if base_q_idx == 0 {
        TxMode::Only4x4
    } else {
        TxMode::TxModeSelect
    });
    // §5.9.23: per-block single/compound choice whenever the ladder
    // carries a compound pair.
    let reference_select = !cfg.compound_pairs.is_empty();
    fh.reference_select = Some(reference_select);
    // §5.9.22 `skip_mode_present = 1` whenever skipModeAllowed (the
    // full forward/backward derivation twin over the true slot state;
    // `reference_select` and `enable_order_hint` gate the read).
    let (skip_allowed, _) = crate::encoder::frame_obu::skip_mode_params_twin(
        &cfg.slot_hints,
        &cfg.ref_frame_idx,
        fh.order_hint,
        seq.order_hint_bits,
    );
    // r489 — a bounded search that never trials the skip-mode leaf
    // codes `skip_mode_present = 0` (no per-block §5.11.10 symbol).
    fh.skip_mode_present = Some(
        skip_allowed
            && reference_select
            && seq.enable_order_hint
            && !(cfg.limits.bounded && !cfg.limits.skip_mode_trial),
    );
    // r419: `allow_warped_motion = 1` whenever the sequence gate is
    // open (the f(1) is coded under `!error_resilient_mode &&
    // enable_warped_motion`) — §5.11.27 arm B becomes reachable and
    // the RD ladder may commit WARPED_CAUSAL leaves.
    fh.allow_warped_motion = Some(seq.enable_warped_motion);
    fh.inter_refs = Some(InterFrameRefs {
        // r452 — the §7.8 short-signaling twin: the config's
        // `ref_frame_idx` IS the `set_frame_refs()` derivation over
        // the two explicit indices (see
        // [`InterFrameConfig::short_ref_signaling`]), so the wire
        // carries only `last_frame_idx` / `gold_frame_idx`.
        frame_refs_short_signaling: cfg.short_ref_signaling,
        last_frame_idx: cfg.short_ref_signaling.then_some(cfg.ref_frame_idx[0]),
        gold_frame_idx: cfg
            .short_ref_signaling
            .then_some(cfg.ref_frame_idx[GOLDEN_FRAME - LAST_FRAME]),
        ref_frame_idx: cfg.ref_frame_idx,
        // r428 — the eighth-pel arm (§5.9.2; force_integer_mv is 0 on
        // every header this builder emits, so the f(1) is always
        // coded). The per-frame exact-bytes election may flip this
        // back to 0 after the tile is priced.
        allow_high_precision_mv: cfg.high_precision_mv,
        // r489 — a bounded search without filter trials codes the
        // frame filter (`EIGHTTAP`, no per-block §5.11.26 symbols).
        interpolation_filter: if cfg.limits.bounded && !cfg.limits.filter_trials {
            InterpolationFilter::Eighttap
        } else {
            InterpolationFilter::Switchable
        },
        // r419: §5.9.2 `is_motion_mode_switchable = 1` — every
        // §5.11.27-eligible leaf codes the `use_obmc` /
        // `motion_mode` S(), and the RD ladder may commit OBMC /
        // WARPED_CAUSAL winners. r489 — the bounded search commits
        // SIMPLE on every leaf, so its frames code the flag as 0 (no
        // per-block §5.11.27 symbol).
        is_motion_mode_switchable: !cfg.limits.bounded,
        // r413: §7.9 temporal MV prediction on every inter frame (the
        // first P-frame's projections are empty — every slot still
        // holds the intra KEY — which both sides derive identically).
        // r430: derived from the sequence gates — an order-hint-free
        // sequence (the §7.3 camera-frame shape) infers 0 on the
        // parse side, so the writer twin must agree.
        // r447: §5.9.2 forces `use_ref_frame_mvs = 0` under error
        // resilience (the f(1) is not even coded) — the SWITCH-frame
        // arm below flips `error_resilient_mode` on, so mirror the
        // parse-side inference here.
        use_ref_frame_mvs: seq.enable_order_hint
            && seq.enable_ref_frame_mvs
            && !cfg.error_resilient,
    });
    // r450 — the CODED error-resilient arm (see
    // [`InterFrameConfig::error_resilient`]): the §5.9.2 f(1) goes on
    // the wire as 1 and the parse-side inferences mirror —
    // `primary_ref_frame = PRIMARY_REF_NONE` (f(3) not coded) and
    // `allow_warped_motion = 0` (f(1) not coded). The frame stays a
    // plain INTER frame otherwise (type, refresh, explicit-size
    // handling untouched — the SWITCH arm below adds its own shape).
    if cfg.error_resilient {
        fh.error_resilient_mode = true;
        fh.primary_ref_frame = PRIMARY_REF_NONE;
        fh.allow_warped_motion = Some(false);
    }
    // r447 — the §5.9.2 SWITCH_FRAME shape: the four inferred fields
    // plus the error-resilient derivations (see
    // [`InterFrameConfig::s_frame`]). `frame_size_override_flag = 1`
    // makes the §5.9.5 frame size EXPLICIT on the wire (the writer's
    // `frame_size_with_refs` bypass takes the plain arm under error
    // resilience), and the §5.9.2 `ref_order_hint[]` block fires —
    // `fh.ref_order_hints` already carries the true slot state.
    if cfg.s_frame {
        fh.frame_type = FrameType::Switch;
        fh.error_resilient_mode = true;
        fh.frame_size_override_flag = true;
        fh.refresh_frame_flags = ALL_FRAMES_PUB;
        fh.primary_ref_frame = PRIMARY_REF_NONE;
        // §5.9.2: `allow_warped_motion = 0` under error resilience
        // (the f(1) is not coded) — the search ladder must not offer
        // the WARPED_CAUSAL arm and every eligible leaf's §5.11.27
        // `motion_mode` collapses to the two-way `use_obmc` S().
        fh.allow_warped_motion = Some(false);
    }
    // r413: §5.9.14 SEG_LVL_ALT_Q segmentation — under
    // `PRIMARY_REF_NONE` the parser forces `update_map = 1`,
    // `temporal_update = 0`, `update_data = 1` (no bits for the three
    // flags); under a primary reference (r423) the three flags are
    // CODED and this builder emits the same configuration explicitly
    // (`update_map = 1`, `update_data = 1` — the feature table is
    // re-coded every frame; `temporal_update` starts at 0, the
    // per-frame election may flip it after the tile is priced). The
    // feature table codes one active ALT_Q slot per segment
    // (`su(1+8)` each). `SegIdPreSkip = 0` (no feature at `j >=
    // SEG_LVL_REF_FRAME`); `LastActiveSegId = alt_q.len() - 1`.
    if !alt_q.is_empty() {
        fh.segmentation_params = Some(match cfg.seg_extras {
            Some(x) => segmentation_params_for_plan(alt_q, x),
            None => segmentation_params_for(alt_q),
        });
    }
    fh
}

/// The §5.9.14 feature table this encoder codes for a SEG_LVL_ALT_Q
/// delta ladder: one active ALT_Q slot per segment (`su(1+8)` each),
/// `update_map = update_data = 1`, `temporal_update` starting at 0
/// (the r423 per-frame election may flip it after the tile is
/// priced), `SegIdPreSkip = 0`, `LastActiveSegId = alt_q.len() - 1`.
pub(crate) fn segmentation_params_for(
    alt_q: &[i16],
) -> crate::uncompressed_header_tail::SegmentationParams {
    segmentation_params_for_plan(alt_q, &SegExtras::default())
}

/// r426 — the three §5.9.14 inter-override features per segment
/// (ladder item 8): `ref_frame[ s ] = Some(data)` activates
/// SEG_LVL_REF_FRAME with `FeatureData = data` (a raw `RefFrame`
/// ordinal, `LAST_FRAME = 1 ..= ALTREF_FRAME = 7`); `skip[ s ]` /
/// `globalmv[ s ]` activate SEG_LVL_SKIP / SEG_LVL_GLOBALMV
/// (bits = 0 features — no data). Any active slot flips the §5.9.14
/// `SegIdPreSkip` derivation to 1 (segment ids code BEFORE skip on
/// every block).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SegExtras {
    pub ref_frame: [Option<i8>; crate::uncompressed_header_tail::MAX_SEGMENTS],
    pub skip: [bool; crate::uncompressed_header_tail::MAX_SEGMENTS],
    pub globalmv: [bool; crate::uncompressed_header_tail::MAX_SEGMENTS],
}

impl SegExtras {
    /// Any feature slot active (⇒ §5.9.14 `SegIdPreSkip = 1`).
    pub(crate) fn any(&self) -> bool {
        self.ref_frame.iter().any(|r| r.is_some())
            || self.skip.iter().any(|&b| b)
            || self.globalmv.iter().any(|&b| b)
    }

    /// Highest segment index carrying any feature slot.
    pub(crate) fn top_segment(&self) -> usize {
        (0..crate::uncompressed_header_tail::MAX_SEGMENTS)
            .rev()
            .find(|&s| self.ref_frame[s].is_some() || self.skip[s] || self.globalmv[s])
            .unwrap_or(0)
    }
}

/// [`segmentation_params_for`] plus the r426 inter-override features:
/// SEG_LVL_REF_FRAME data is the §5.9.14 3-bit unsigned field,
/// SEG_LVL_SKIP / SEG_LVL_GLOBALMV are `bits = 0` active flags. The
/// §5.9.14 `SegIdPreSkip` / `LastActiveSegId` derivations follow the
/// combined table.
pub(crate) fn segmentation_params_for_plan(
    alt_q: &[i16],
    extras: &SegExtras,
) -> crate::uncompressed_header_tail::SegmentationParams {
    use crate::uncompressed_header_tail::{
        SEG_LVL_ALT_Q, SEG_LVL_GLOBALMV, SEG_LVL_REF_FRAME, SEG_LVL_SKIP, SegmentationParams,
    };
    let mut sp = SegmentationParams::disabled();
    sp.enabled = true;
    sp.update_map = true;
    sp.temporal_update = false;
    sp.update_data = true;
    for (seg, &d) in alt_q.iter().enumerate() {
        sp.segment_feature_active[seg][SEG_LVL_ALT_Q] = true;
        sp.segment_feature_data[seg][SEG_LVL_ALT_Q] = d;
    }
    for (seg, rf) in extras.ref_frame.iter().enumerate() {
        if let Some(data) = rf {
            sp.segment_feature_active[seg][SEG_LVL_REF_FRAME] = true;
            sp.segment_feature_data[seg][SEG_LVL_REF_FRAME] = i16::from(*data);
        }
    }
    for (seg, &on) in extras.skip.iter().enumerate() {
        sp.segment_feature_active[seg][SEG_LVL_SKIP] = on;
    }
    for (seg, &on) in extras.globalmv.iter().enumerate() {
        sp.segment_feature_active[seg][SEG_LVL_GLOBALMV] = on;
    }
    // §5.9.14 derivations over the combined table.
    sp.seg_id_pre_skip = extras.any();
    sp.last_active_seg_id = alt_q.len().saturating_sub(1).max(if extras.any() {
        extras.top_segment()
    } else {
        0
    }) as u8;
    sp
}

/// r426 — the §5.9.2 `LosslessArray[]` this encoder's headers derive:
/// `LosslessArray[ s ] = get_qindex( 1, s ) == 0` (every `DeltaQ??`
/// side value is zero on every header this encoder emits, so the
/// §5.9.2 conjunction collapses to the qindex test). Segments at or
/// past `alt_q.len()` carry no active `SEG_LVL_ALT_Q` feature —
/// §7.12.2 returns `base_q_idx` for them.
pub(crate) fn seg_lossless_array(
    base_q_idx: u8,
    alt_q: &[i16],
) -> [bool; crate::uncompressed_header_tail::MAX_SEGMENTS] {
    core::array::from_fn(|s| {
        let q = match alt_q.get(s) {
            Some(&d) => (i32::from(base_q_idx) + i32::from(d)).clamp(0, 255),
            None => i32::from(base_q_idx),
        };
        q == 0
    })
}

/// r453 — the EXACT §7.12.2 delta-q ceiling over a SEG_LVL_ALT_Q
/// table: the largest upward plan unit (in `1 << DELTA_Q_RES` steps
/// above `base_q_idx`) such that every LOSSLESS segment's block still
/// dequantizes at `get_qindex( 0, segmentId ) = Clip3( 0, 255,
/// CurrentQIndex + data ) == 0`, i.e. `CurrentQIndex <= -data`.
/// `2` (the probe's full span) when the table carries no lossless
/// segment or every lossless `data` sits far enough below
/// `-base_q_idx` (the spec note's `-255` always does); `0` when a
/// lossless `data` sits exactly at `-base_q_idx` (only the downward,
/// refining swings survive). Never negative: lossless means
/// `base_q_idx + data <= 0`.
#[must_use]
pub(crate) fn delta_q_lossless_up_cap(base_q_idx: u8, alt_q: &[i16]) -> i32 {
    let ll = seg_lossless_array(base_q_idx, alt_q);
    let step = 1i32 << DELTA_Q_RES;
    alt_q
        .iter()
        .enumerate()
        .filter(|&(sid, _)| ll[sid])
        .map(|(_, &d)| ((-i32::from(d)) - i32::from(base_q_idx)) / step)
        .min()
        .unwrap_or(2)
        .clamp(0, 2)
}

/// The r412/r413 two-slot P-frame [`InterFrameConfig`] for P-frame
/// `p_index` (see [`gop_ref_hints`] for the rotation).
#[cfg(test)]
fn p_frame_config<'a>(
    prev: &'a GopFrameReconYuv,
    prevprev: &'a GopFrameReconYuv,
    p_index: u32,
) -> InterFrameConfig<'a> {
    p_frame_config_primary(prev, prevprev, p_index, None, 0, false)
}

/// r423 — [`p_frame_config`] with the primary-reference election:
/// `primary_carry = Some` elects `primary_ref_frame = 0` (LAST — the
/// ordinal reading slot `p_index & 1`, which holds frame
/// `p_index - 1`, the §7.20 slot the caller's carry store tracks);
/// `None` keeps `PRIMARY_REF_NONE` (the pre-r423 shape, and the A/B
/// baseline).
fn p_frame_config_primary<'a>(
    prev: &'a GopFrameReconYuv,
    prevprev: &'a GopFrameReconYuv,
    p_index: u32,
    primary_carry: Option<&'a RefSlotCarry>,
    floor: u32,
    s_frame: bool,
) -> InterFrameConfig<'a> {
    let last_slot = (p_index & 1) as usize;
    let golden_slot = ((p_index - 1) & 1) as usize;
    let (last_hint, golden_hint) = gop_ref_hints_floor(p_index, floor);
    // r447 — the TRUE per-slot §7.20 hint state: every slot outside
    // the two-slot rotation still holds the last all-refresh frame
    // (the KEY, hint 0, or the latest SWITCH frame — the floor). A
    // SWITCH frame codes this whole array on the wire (§5.9.2
    // `ref_order_hint[ i ]` must equal the decoder's stored
    // `RefOrderHint[ i ]`, else the slot is marked invalid).
    let mut slot_hints = [floor; 8];
    slot_hints[last_slot] = last_hint;
    slot_hints[golden_slot] = golden_hint;
    let mut ref_frame_idx = [last_slot as u8; REFS_PER_FRAME];
    // GOLDEN_FRAME = 4 → ref_frame_idx[ GOLDEN_FRAME - LAST_FRAME = 3 ].
    ref_frame_idx[3] = golden_slot as u8;
    let mut slot_to_plane = [0usize; 8];
    slot_to_plane[golden_slot] = 1;
    InterFrameConfig {
        order_hint: p_index,
        show_frame: true,
        refresh_frame_flags: if s_frame {
            ALL_FRAMES_PUB
        } else {
            1 << ((p_index - 1) & 1)
        },
        ref_frame_idx,
        short_ref_signaling: false,
        slot_hints,
        single_refs: vec![1, 4],
        compound_pairs: vec![[1, 4]],
        refs: vec![prev, prevprev],
        slot_to_plane,
        primary_ref_frame: if primary_carry.is_some() && !s_frame {
            0 // LAST_FRAME ordinal — ref_frame_idx[ 0 ] = last_slot.
        } else {
            PRIMARY_REF_NONE
        },
        primary_carry: if s_frame { None } else { primary_carry },
        allow_temporal_seg: true,
        alt_primaries: Vec::new(),
        exact_mask: None,
        auto_lossless: false,
        seg_extras: None,
        film_grain: None,
        high_precision_mv: true,
        delta_q: true,
        qm: true,
        cdef: true,
        cdef_units: true,
        lr: true,
        freeze_cdfs: false,
        tiles: (0, 0),
        tile_groups: 1,
        collect_donor_cdfs: false,
        elect_donor: false,
        explicit_tiles: None,
        s_frame,
        error_resilient: s_frame,
        tile_spans: false,
        superres: None,
        superres_source: None,
        ref_dims: Vec::new(),
        coded_size: None,
        limits: InterLimits::exhaustive(),
    }
}

#[cfg(test)]
fn build_p_frame_yuv420_8bit_fh_with_q(
    seq: &SequenceHeader,
    width: u32,
    height: u32,
    base_q_idx: u8,
    p_index: u32,
    alt_q: &[i16],
) -> FrameHeader {
    // The refs are irrelevant to the header — reuse a dummy pair.
    let dummy = GopFrameReconYuv {
        y: Vec::new(),
        u: Vec::new(),
        v: Vec::new(),
    };
    let cfg = p_frame_config(&dummy, &dummy, p_index);
    build_inter_frame_fh(seq, width, height, base_q_idx, &cfg, alt_q)
}

/// Encode one INTER P-frame against `prev` (the previous frame's
/// reconstruction, LAST_FRAME) and `prevprev` (the frame before it,
/// GOLDEN_FRAME — the KEY recon again for the first two P-frames).
/// Returns the §7.5 temporal unit (TD + `OBU_FRAME`) and this frame's
/// reconstruction.
/// r436 — patch an already-emitted §7.5 temporal unit's frame-header
/// `context_update_tile_id` field in place: locate the unit's first
/// frame-carrying OBU (`OBU_FRAME`, or the standalone
/// `OBU_FRAME_HEADER` on the split packaging — the header bits start
/// at payload offset 0 in both), then overwrite the fixed-width
/// `f(n)` field at `span = (bit offset, n)` with `id`. Nothing else
/// moves: the field is fixed-width and no later syntax element
/// depends on its value (§5.9.15), so tile payloads, OBU sizes and
/// every other header bit are untouched.
pub(crate) fn patch_ctx_update_in_tu(tu: &mut [u8], span: (u32, u32), id: u32) {
    patch_ctx_update_in_tu_frame(tu, 0, span, id);
}

/// r439 — multi-frame-unit sibling of [`patch_ctx_update_in_tu`]:
/// the out-of-order (pyramid) and layered (SVC) drivers pack SEVERAL
/// frames into one §7.5 temporal unit, so the patch target is the
/// `frame_ord`-th frame-carrying OBU (`OBU_FRAME` /
/// `OBU_FRAME_HEADER`) of the unit, counting in emission order
/// (`show_existing_frame` short headers ride `OBU_FRAME_HEADER` too
/// but always FOLLOW the coded frames of their unit, so coded-frame
/// ordinals are stable). Extension-carrying OBU headers (§5.3.3) walk
/// through the ordinary `ObuIter`, so layered units patch the same
/// way.
pub(crate) fn patch_ctx_update_in_tu_frame(
    tu: &mut [u8],
    frame_ord: usize,
    span: (u32, u32),
    id: u32,
) {
    let payload_off = {
        let base = tu.as_ptr() as usize;
        let mut found: Option<usize> = None;
        let mut seen = 0usize;
        for desc in crate::obu::ObuIter::new(tu) {
            let desc = desc.expect("own temporal unit walks");
            if matches!(
                desc.obu_type,
                crate::obu::ObuType::Frame | crate::obu::ObuType::FrameHeader
            ) {
                if seen == frame_ord {
                    found = Some(desc.payload.as_ptr() as usize - base);
                    break;
                }
                seen += 1;
            }
        }
        found.expect("temporal unit carries the addressed frame OBU")
    };
    patch_bits_at(tu, payload_off, span, id);
}

/// r439 — overwrite the fixed-width `f(n)` field at `span = (bit
/// offset from `payload_off * 8`, n)` with `id`. Shared by the
/// temporal-unit patchers above and the pyramid driver's
/// pending-OBU patch (where the frame-header payload IS the buffer,
/// `payload_off = 0`).
pub(crate) fn patch_bits_at(buf: &mut [u8], payload_off: usize, span: (u32, u32), id: u32) {
    let (start, n) = span;
    for i in 0..n {
        let bitpos = payload_off * 8 + (start + i) as usize;
        let byte = bitpos / 8;
        let mask = 1u8 << (7 - (bitpos % 8));
        if (id >> (n - 1 - i)) & 1 == 1 {
            buf[byte] |= mask;
        } else {
            buf[byte] &= !mask;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_p_frame_yuv(
    input: &YuvFrame,
    prev: &GopFrameReconYuv,
    prevprev: &GopFrameReconYuv,
    seq: &SequenceHeader,
    base_q_idx: u8,
    p_index: u32,
    alt_q: &[i16],
    mf_store: &[SavedMotionField; 8],
    model: RateModel,
    global_motion: bool,
    primary_carry: Option<&RefSlotCarry>,
    allow_temporal_seg: bool,
    exact_mask: Option<&[bool]>,
    auto_lossless: bool,
    seg_extras: Option<&SegExtras>,
    high_precision_mv: bool,
    delta_q: bool,
    qm: bool,
    cdef: bool,
    cdef_units: bool,
    lr: bool,
    tiles: (u32, u32),
    tile_groups: u32,
    tile_spans: bool,
    explicit_tiles: Option<(&[u32], &[u32])>,
    donor_armed: bool,
    film_grain: Option<&FilmGrainParams>,
    floor: u32,
    floor_recon: &GopFrameReconYuv,
    s_frame: bool,
    error_resilient: bool,
    short_ref_signaling: bool,
    superres: Option<(u32, u32)>,
    superres_source: Option<&YuvFrame>,
    limits: InterLimits,
) -> Result<
    (
        Vec<u8>,
        GopFrameReconYuv,
        SavedMotionField,
        RefSlotCarry,
        InterFrameAux,
    ),
    Error,
> {
    // r447 — a SWITCH frame starts from per-frame default state
    // (§5.9.2 infers PRIMARY_REF_NONE under error resilience);
    // r450 — so does a CODED error-resilient INTER frame.
    let error_resilient = error_resilient || s_frame;
    let primary_carry = if error_resilient { None } else { primary_carry };
    let mut cfg = p_frame_config_primary(prev, prevprev, p_index, primary_carry, floor, s_frame);
    cfg.error_resilient = error_resilient;
    // r452 — §5.9.2 `frame_refs_short_signaling` (see
    // [`GopTuning::short_ref_signaling`]): on a plain INTER frame the
    // encoder adopts the §7.8 `set_frame_refs()` derivation over the
    // LAST / GOLDEN slots and the TRUE stored hints as its reference
    // map, so the decoder's derivation reproduces it in lockstep.
    // The f(1) is only coded under `enable_order_hint` (§5.9.2).
    if short_ref_signaling && !error_resilient && seq.enable_order_hint {
        cfg.ref_frame_idx = crate::frame_header::set_frame_refs(
            cfg.ref_frame_idx[0],
            cfg.ref_frame_idx[GOLDEN_FRAME - LAST_FRAME],
            cfg.order_hint,
            seq.order_hint_bits,
            seq.enable_order_hint,
            &cfg.slot_hints,
        );
        cfg.short_ref_signaling = true;
        // The derived map may name slots OUTSIDE the two-slot
        // rotation (every one holds the all-refresh FLOOR frame — the
        // KEY or the latest SWITCH frame), and the §5.9.22 skip-mode
        // twin resolves its second forward reference by ORDINAL order
        // over equal hints, so such a slot can be predicted from:
        // give it the floor reconstruction, exactly what the decoder's
        // §7.20 store holds there.
        cfg.refs.push(floor_recon);
        let floor_plane = cfg.refs.len() - 1;
        let last_slot = cfg.ref_frame_idx[0] as usize;
        let gold_slot = cfg.ref_frame_idx[GOLDEN_FRAME - LAST_FRAME] as usize;
        for (slot, plane) in cfg.slot_to_plane.iter_mut().enumerate() {
            if slot != last_slot && slot != gold_slot {
                *plane = floor_plane;
            }
        }
    }
    // r441 — the armed §5.9.30 film-grain block for this frame.
    cfg.film_grain = film_grain;
    cfg.allow_temporal_seg = allow_temporal_seg;
    cfg.exact_mask = exact_mask;
    cfg.auto_lossless = auto_lossless;
    cfg.seg_extras = seg_extras;
    cfg.high_precision_mv = high_precision_mv;
    cfg.delta_q = delta_q;
    cfg.qm = qm;
    cfg.cdef = cdef;
    cfg.cdef_units = cdef_units;
    cfg.lr = lr;
    cfg.tiles = tiles;
    cfg.tile_groups = tile_groups;
    cfg.tile_spans = tile_spans;
    cfg.explicit_tiles = explicit_tiles;
    // r436 — the §6.8.14 donor election arms both directions: this
    // frame ELECTS over its primary's donor set, and COLLECTS its
    // own per-tile end CDFs for the next frame's election. r447 — a
    // SWITCH frame has no primary to elect over (it still collects:
    // the frames chaining off its slots elect on ITS donor set).
    cfg.collect_donor_cdfs = donor_armed;
    // A SWITCH or coded error-resilient frame has no primary to
    // elect over (it still collects: the frames chaining off its
    // slots elect on ITS donor set).
    cfg.elect_donor = donor_armed && !error_resilient;
    cfg.superres = superres;
    cfg.superres_source = superres_source;
    cfg.limits = limits;
    let (obus, recon, saved, carry, aux) = encode_inter_frame_generic_gm(
        input,
        seq,
        base_q_idx,
        &cfg,
        alt_q,
        mf_store,
        model,
        global_motion,
    )?;
    // §7.5 temporal unit: TD + the frame's OBUs (one `OBU_FRAME`, or
    // r433's `OBU_FRAME_HEADER` + tile groups; the SH rode the KEY
    // frame's unit — §7.5 requires it once per coded video sequence).
    // Every P-frame is shown, so the unit satisfies the "exactly one
    // shown frame per temporal unit" bitstream conformance rule.
    Ok((build_temporal_unit(None, &obus), recon, saved, carry, aux))
}

/// r415 — the shared INTER frame encoder every pyramid role (P / ALT /
/// MID / B) runs: builds the §5.9.2 header from an
/// [`InterFrameConfig`], derives order hints / §7.8 sign bias /
/// §5.9.22 skip mode / §7.9 temporal MVs from the config's true slot
/// state, runs the r411-r413 RD search over the config's reference
/// ladder, and writes the §5.10 `OBU_FRAME`. Returns
/// `(frame OBU, reconstruction, §7.19 motion-field payload)` — the
/// caller packs OBUs into §7.5 temporal units (each unit must carry
/// exactly ONE shown frame, so pyramid drivers bundle
/// decoded-not-shown frames with the next shown one).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_inter_frame_generic(
    input: &YuvFrame,
    seq: &SequenceHeader,
    base_q_idx: u8,
    cfg: &InterFrameConfig<'_>,
    alt_q: &[i16],
    mf_store: &[SavedMotionField; 8],
    model: RateModel,
) -> Result<
    (
        Vec<ObuFrame>,
        GopFrameReconYuv,
        SavedMotionField,
        RefSlotCarry,
        InterFrameAux,
    ),
    Error,
> {
    encode_inter_frame_generic_gm(input, seq, base_q_idx, cfg, alt_q, mf_store, model, true)
}

/// r422 — [`encode_inter_frame_generic`] with the global-motion
/// election switch (`false` = identity-only headers, the pre-r422
/// baseline the measurement harness A/Bs against).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_inter_frame_generic_gm(
    input: &YuvFrame,
    seq: &SequenceHeader,
    base_q_idx: u8,
    cfg: &InterFrameConfig<'_>,
    alt_q: &[i16],
    mf_store: &[SavedMotionField; 8],
    model: RateModel,
    global_motion: bool,
) -> Result<
    (
        Vec<ObuFrame>,
        GopFrameReconYuv,
        SavedMotionField,
        RefSlotCarry,
        InterFrameAux,
    ),
    Error,
> {
    let off_grid = |w: u32, h: u32| !w.is_multiple_of(8) || !h.is_multiple_of(8);
    if cfg.coded_size.is_some()
        || (!off_grid(input.width, input.height)
            && !cfg.ref_dims.iter().any(|&(w, h)| off_grid(w, h)))
    {
        return encode_inter_frame_aligned(
            input,
            seq,
            base_q_idx,
            cfg,
            alt_q,
            mf_store,
            model,
            global_motion,
        );
    }
    // r487 — ANY extent. §5.9.5 codes the true `FrameWidth` /
    // `FrameHeight` and derives the mi grid by rounding up to 8
    // samples; the decoder reconstructs every mi block in full, and
    // §7.11.3.3 clamps every reference fetch to the reference's TRUE
    // last column / row. So: the source is replicated out to the mi
    // grid, every reference plane is replicated out from its true
    // extent (replication IS that clamp, for any reader that clamps
    // at the padded edge instead), the frame is coded under the true
    // extent ([`InterFrameConfig::coded_size`]) and the returned
    // reconstruction is cropped back. The §5.9.8 superres and
    // exactness-demand arms keep the aligned contract.
    input.validate_any_extent()?;
    if cfg.superres.is_some() || cfg.superres_source.is_some() || cfg.exact_mask.is_some() {
        return Err(Error::PartitionWalkOutOfRange);
    }
    let ref_dims: Vec<(u32, u32)> = if cfg.ref_dims.is_empty() {
        vec![(input.width, input.height); cfg.refs.len()]
    } else {
        cfg.ref_dims.clone()
    };
    if ref_dims.len() != cfg.refs.len() {
        return Err(Error::PartitionWalkOutOfRange);
    }
    let mut padded_refs: Vec<GopFrameReconYuv> = Vec::with_capacity(cfg.refs.len());
    for (r, &(rw, rh)) in cfg.refs.iter().zip(&ref_dims) {
        let view = YuvFrame {
            width: rw,
            height: rh,
            bit_depth: input.bit_depth,
            format: input.format,
            y: r.y.clone(),
            u: r.u.clone(),
            v: r.v.clone(),
        };
        view.validate_any_extent()?;
        let p = view.padded_to_mi_grid();
        padded_refs.push(GopFrameReconYuv {
            y: p.y,
            u: p.u,
            v: p.v,
        });
    }
    let padded = input.padded_to_mi_grid();
    let mut pcfg = cfg.clone();
    pcfg.refs = padded_refs.iter().collect();
    pcfg.ref_dims = ref_dims;
    pcfg.coded_size = Some((input.width, input.height));
    let (obus, mut rc, mf, carry, aux) = encode_inter_frame_aligned(
        &padded,
        seq,
        base_q_idx,
        &pcfg,
        alt_q,
        mf_store,
        model,
        global_motion,
    )?;
    let crop = |src: &[u16], sw: u32, w: u32, h: u32| -> Vec<u16> {
        let (sw, w, h) = (sw as usize, w as usize, h as usize);
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            out.extend_from_slice(&src[y * sw..y * sw + w]);
        }
        out
    };
    rc.y = crop(&rc.y, padded.width, input.width, input.height);
    if input.format != crate::encoder::yuv_frame::ChromaFormat::Monochrome {
        let (cw, ch) = (input.chroma_width(), input.chroma_height());
        rc.u = crop(&rc.u, padded.chroma_width(), cw, ch);
        rc.v = crop(&rc.v, padded.chroma_width(), cw, ch);
    }
    Ok((obus, rc, mf, carry, aux))
}

/// The mi-grid-aligned core behind [`encode_inter_frame_generic_gm`]:
/// `input` and every reference plane sit at a multiple of 8 per axis
/// (padded copies under [`InterFrameConfig::coded_size`]).
#[allow(clippy::too_many_arguments)]
fn encode_inter_frame_aligned(
    input: &YuvFrame,
    seq: &SequenceHeader,
    base_q_idx: u8,
    cfg: &InterFrameConfig<'_>,
    alt_q: &[i16],
    mf_store: &[SavedMotionField; 8],
    model: RateModel,
    global_motion: bool,
) -> Result<
    (
        Vec<ObuFrame>,
        GopFrameReconYuv,
        SavedMotionField,
        RefSlotCarry,
        InterFrameAux,
    ),
    Error,
> {
    input.validate()?;
    // r487 — the coded (true) extent vs the padded plane extent.
    let (coded_w, coded_h) = cfg.coded_size.unwrap_or((input.width, input.height));
    // r423 — a primary-reference election requires the §7.20 carry of
    // the elected slot and a valid ordinal (`0..7`).
    if cfg.primary_ref_frame != PRIMARY_REF_NONE
        && (usize::from(cfg.primary_ref_frame) >= REFS_PER_FRAME || cfg.primary_carry.is_none())
    {
        return Err(Error::PartitionWalkOutOfRange);
    }
    // r447 — a SWITCH frame is error-resilient by §5.9.2 inference:
    // it must refresh every slot, start from per-frame default state
    // (no primary carry — the ordinal is not even coded) and offer no
    // replay candidates (the §5.9.24 recentering baseline is the
    // setup_past_independence default, unique).
    if cfg.s_frame && (cfg.refresh_frame_flags != ALL_FRAMES_PUB || !cfg.error_resilient) {
        return Err(Error::PartitionWalkOutOfRange);
    }
    // r450 — every error-resilient frame (SWITCH or coded) starts
    // from per-frame default state: §5.9.2 infers PRIMARY_REF_NONE
    // (the ordinal is not even coded) and no replay candidate can
    // exist (the §5.9.24 recentering baseline is the
    // setup_past_independence default, unique).
    if cfg.error_resilient
        && (cfg.primary_ref_frame != PRIMARY_REF_NONE
            || cfg.primary_carry.is_some()
            || !cfg.alt_primaries.is_empty())
    {
        return Err(Error::PartitionWalkOutOfRange);
    }
    let bit_depth = input.bit_depth;
    let (ssx, ssy) = input.format.subsampling();
    let mono = input.format == crate::encoder::yuv_frame::ChromaFormat::Monochrome;
    let num_planes = input.format.num_planes();
    let width = input.width as usize;
    let height = input.height as usize;
    let chroma_w = input.chroma_width() as usize;
    let chroma_h = input.chroma_height() as usize;
    // r456 — the §5.9.8 inter arm: `input` is the DOWNSCALED frame,
    // every reference sits at the UPSCALED extent (`ref_w`), and the
    // pair must satisfy the §5.9.8 width derivation, the sequence
    // gate, the sequence budget and the §6.8.2 reference-size bounds
    // (`2 * FrameWidth >= RefUpscaledWidth` — the ladder's strongest
    // ratio lands exactly on it).
    let ref_w: usize = match cfg.superres {
        Some((up_w, denom)) => {
            if !(crate::frame_header::SUPERRES_DENOM_MIN..=16).contains(&denom)
                || crate::encoder::superres_elect::superres_coded_width(up_w, denom) != input.width
                || up_w <= input.width
                || !seq.enable_superres
                || up_w > seq.max_frame_width_minus_1 + 1
                || 2 * input.width < up_w
                || cfg.exact_mask.is_some()
                || cfg.auto_lossless
            {
                return Err(Error::PartitionWalkOutOfRange);
            }
            match cfg.superres_source {
                Some(src)
                    if src.width == up_w
                        && src.height == input.height
                        && src.bit_depth == bit_depth
                        && src.format == input.format => {}
                _ => return Err(Error::PartitionWalkOutOfRange),
            }
            up_w as usize
        }
        None => width,
    };
    // r456 — per-reference LUMA extents: the caller's `ref_dims`
    // (inter-layer prediction) or the shared extent; every reference
    // plane must match its extent and satisfy the §6.8.2 bounds
    // (`2 * FrameWidth >= RefUpscaledWidth`, `2 * FrameHeight >=
    // RefFrameHeight`, `FrameWidth <= 16 * RefUpscaledWidth`,
    // `FrameHeight <= 16 * RefFrameHeight`).
    let ref_dims: Vec<(u32, u32)> = if cfg.ref_dims.is_empty() {
        vec![(ref_w as u32, height as u32); cfg.refs.len()]
    } else {
        cfg.ref_dims.clone()
    };
    if ref_dims.len() != cfg.refs.len() {
        return Err(Error::PartitionWalkOutOfRange);
    }
    for (reference, &(rw, rh)) in cfg.refs.iter().zip(&ref_dims) {
        let (rw, rh) = (rw as usize, rh as usize);
        // r487 — the plane buffers span the reference's mi grid (its
        // extent rounded up to 8 samples).
        let (pw, ph) = ((rw + 7) & !7, (rh + 7) & !7);
        // Monochrome references carry EMPTY chroma planes (the frame's
        // own `chroma_width()` / `chroma_height()` are 0 there).
        let (rcw, rch) = if mono {
            (0, 0)
        } else {
            (
                (pw + usize::from(ssx)) >> ssx,
                (ph + usize::from(ssy)) >> ssy,
            )
        };
        let (cw, ch) = (coded_w as usize, coded_h as usize);
        if rw == 0
            || rh == 0
            || reference.y.len() != pw * ph
            || reference.u.len() != rcw * rch
            || reference.v.len() != rcw * rch
            || 2 * cw < rw
            || 2 * ch < rh
            || cw > 16 * rw
            || ch > 16 * rh
        {
            return Err(Error::PartitionWalkOutOfRange);
        }
    }
    // §5.11.27 `is_scaled( refFrame )` per reference ordinal (through
    // the slot map to the reference's extent).
    let mut scaled_per_ref = [false; 7];
    for (r, flag) in scaled_per_ref.iter_mut().enumerate() {
        let (rw, rh) = ref_dims[cfg.slot_to_plane[cfg.ref_frame_idx[r] as usize]];
        *flag = crate::encoder::superres_elect::is_scaled(rw, rh, coded_w, coded_h);
    }
    let any_scaled = scaled_per_ref.iter().any(|&f| f);

    let mut fh = build_inter_frame_fh(seq, coded_w, coded_h, base_q_idx, cfg, alt_q);
    // r427 — the §5.11.46 palette election inside inter frames stays
    // 8-bit-4:2:0-scoped, like the KEY driver.
    fh.allow_screen_content_tools = fh.allow_screen_content_tools
        && bit_depth == 8
        && input.format == crate::encoder::yuv_frame::ChromaFormat::Yuv420;
    // r456 — patch the §5.9.8 fields: the wire codes the UPSCALED
    // width (through the sequence maximum on the implicit arm, or the
    // §5.9.5 override fields) plus `use_superres = 1` / `coded_denom`;
    // `FrameWidth` and the mi grid stay at the coded (downscaled)
    // extent the builder derived from `input`. The §5.9.5 override
    // decision compares the DISPLAY width (a SWITCH frame keeps its
    // forced explicit shape).
    if let Some((up_w, denom)) = cfg.superres {
        let fs = fh
            .frame_size
            .as_mut()
            .ok_or(Error::PartitionWalkOutOfRange)?;
        fs.upscaled_width = up_w;
        fs.render_width = up_w;
        fs.use_superres = true;
        fs.superres_denom = denom;
        fs.coded_denom = (denom - crate::frame_header::SUPERRES_DENOM_MIN) as u8;
        if !cfg.s_frame {
            fh.frame_size_override_flag = up_w != seq.max_frame_width_minus_1 + 1
                || input.height != seq.max_frame_height_minus_1 + 1;
        }
    }
    let fs = fh
        .frame_size
        .as_ref()
        .ok_or(Error::PartitionWalkOutOfRange)?;
    let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
    // r431 — the §5.9.15 uniform tile layout (single-tile unless the
    // config asked for columns/rows). The whole driver — search arms,
    // every post-tile replay election, the §5.11.1 assembly — walks
    // the same tile plan.
    // r456 — on the superres inter arm an explicit column layout is
    // remapped onto the downscaled superblock grid (column count
    // preserved — the primary frame's per-tile donor CDFs keep
    // lining up; Annex A superres tile-width rule enforced).
    let remapped_widths: Option<Vec<u32>> = match (cfg.superres, cfg.explicit_tiles) {
        (Some((up_w, denom)), Some((ws, hs))) => Some(
            crate::encoder::superres_elect::denom_explicit_ok(up_w, input.height, denom, ws, hs)
                .ok_or(Error::PartitionWalkOutOfRange)?,
        ),
        _ => None,
    };
    let explicit_tiles: Option<(&[u32], &[u32])> =
        match (remapped_widths.as_deref(), cfg.explicit_tiles) {
            (Some(r), Some((_, hs))) => Some((r, hs)),
            _ => cfg.explicit_tiles,
        };
    let mut ti = match explicit_tiles {
        // r433 — §5.9.15 non-uniform (explicit) layout.
        Some((widths_sb, heights_sb)) => crate::tile_info::TileInfo::explicit_layout(
            mi_cols,
            mi_rows,
            seq.use_128x128_superblock,
            widths_sb,
            heights_sb,
        ),
        None => crate::tile_info::TileInfo::uniform_layout(
            mi_cols,
            mi_rows,
            seq.use_128x128_superblock,
            cfg.tiles.0,
            cfg.tiles.1,
        ),
    }
    .ok_or(Error::PartitionWalkOutOfRange)?;
    fh.tile_info = Some(ti.clone());
    let num_tiles = ti.tile_cols * ti.tile_rows;
    let tile_plan: Vec<(TileGeometry, Vec<(u32, u32)>)> = (0..num_tiles)
        .map(|t| {
            let g = ti.tile_geometry(t).expect("tile_num < NumTiles");
            let mut origins: Vec<(u32, u32)> = Vec::new();
            let mut r = g.mi_row_start;
            while r < g.mi_row_end {
                let mut c = g.mi_col_start;
                while c < g.mi_col_end {
                    origins.push((r, c));
                    c += 16;
                }
                r += 16;
            }
            (g, origins)
        })
        .collect();
    // The superblock origins in TILE-SCAN order — the order every
    // arm's `trees` vector rides (equals the frame raster on the
    // single-tile layout).
    let flat_sb: Vec<(u32, u32)> = tile_plan
        .iter()
        .flat_map(|(_, o)| o.iter().copied())
        .collect();
    let (layout_cols_log2, layout_rows_log2, ctx_update_id) = (
        ti.tile_cols_log2,
        ti.tile_rows_log2,
        ti.context_update_tile_id,
    );
    // §5.11.1 assembled tile-group body (single tile: the payload
    // itself, byte for byte).
    let assemble = move |payloads: &[Vec<u8>]| -> Result<Vec<u8>, Error> {
        let tsb = crate::encoder::key_frame::min_tile_size_bytes(payloads);
        write_tile_group_obu(&TileGroupObu::whole_frame(
            num_tiles,
            layout_cols_log2,
            layout_rows_log2,
            tsb,
            payloads.iter().cloned().map(TilePayload::new).collect(),
        ))
    };
    let lossless = base_q_idx == 0;
    let mut qp = QuantizerParams::neutral(base_q_idx, bit_depth);
    if !alt_q.is_empty() {
        // §7.12.2 get_qindex inputs — the write-side §5.11.47 guard
        // and the §5.11.39 quantiser chain both key off these.
        qp.segmentation_enabled = true;
        for (seg, &d) in alt_q.iter().enumerate() {
            qp.seg_alt_q_active[seg] = true;
            qp.seg_alt_q_data[seg] = d;
        }
    }

    // ONE §5.9 inter-frame parameter bundle shared verbatim by the
    // driver-side §7.10.2 mirror and the write pass — the two
    // `find_mv_stack` runs at each leaf must see identical inputs.
    let mut ip = SyntaxInterFrameParams::single_ref_baseline(
        mi_rows, mi_cols, /* force_integer_mv = */ false,
    );
    // r428 — §5.9.2 `allow_high_precision_mv`: the search mirror, the
    // §7.10.2 stack derivations (`lower_mv_precision` becomes a
    // no-op) and the §5.11.32 `mv_hp` write cascade all key off this.
    ip.allow_high_precision_mv = cfg.high_precision_mv;
    // r456 — §5.11.27 `is_scaled( refFrame )` per reference: on the
    // §5.9.8 inter arm the scale test fires for all seven (the
    // `motion_mode` read collapses to the `use_obmc` arm; the syntax
    // twin prices exactly that cascade).
    ip.is_scaled_per_ref = scaled_per_ref;
    // r412: SWITCHABLE frame filter — each inter leaf RD-selects its
    // own §5.11.x interp_filter (the header writer emits
    // `is_filter_switchable = 1`).
    ip.interpolation_filter = if cfg.limits.bounded && !cfg.limits.filter_trials {
        EIGHTTAP
    } else {
        SWITCHABLE
    };
    // r412: per-block single/compound reference choice (§5.9.23) —
    // open exactly when the ladder carries a compound pair (matches
    // the header).
    ip.reference_select = !cfg.compound_pairs.is_empty();
    // r415: §5.5.2 masked compound — compound leaves code the
    // §5.11.29 comp_group_idx cascade and may commit COMPOUND_WEDGE /
    // COMPOUND_DIFFWTD (the RD ladder trials both against the
    // AVERAGE baseline).
    ip.enable_masked_compound = seq.enable_masked_compound;
    // r417: §5.5.2 inter-intra compound — single-reference 8x8..32x32
    // leaves code the §5.11.28 cascade and may commit smooth / wedge
    // inter-intra blends (the RD ladder trials all four II modes and
    // the 16 wedge masks against the plain leaf).
    ip.enable_interintra_compound = seq.enable_interintra_compound;
    // r416: §5.5.2 jnt-comp — compound leaves code the §5.11.29
    // `compound_idx` S() and may commit COMPOUND_DISTANCE (the RD
    // ladder trials the §7.11.3.15 distance-weighted blend against
    // the AVERAGE baseline).
    ip.enable_jnt_comp = seq.enable_jnt_comp;
    // r419: §5.9.2 motion-mode switchability + warped motion — the
    // write pass codes §5.11.27 `motion_mode` on eligible leaves and
    // the RD ladder trials OBMC (and, with the warp gates open,
    // WARPED_CAUSAL) against SIMPLE. `allow_warped_motion` mirrors
    // the header derivation: coded only when the sequence gate is
    // open (the header writer emits the f(1) under the same gate).
    ip.is_motion_mode_switchable = !cfg.limits.bounded;
    // r447: §5.9.2 infers `allow_warped_motion = 0` under error
    // resilience (the SWITCH-frame shape) — mirror the parse-side
    // derivation exactly as the header writer's bit gate does.
    ip.allow_warped_motion = seq.enable_warped_motion && !fh.error_resilient_mode;
    // §5.9.2 order hints — `OrderHints[ ref ]` =
    // `RefOrderHint[ ref_frame_idx[ ref - LAST_FRAME ] ]` over the
    // config's slot state.
    ip.order_hints = crate::cdf::FrameInterOrderHints {
        order_hint_bits: u32::from(seq.order_hint_bits),
        current_order_hint: fh.order_hint as i32,
        order_hints_by_ref: {
            let mut by_ref = [0i32; crate::uncompressed_header_tail::ALTREF_FRAME + 1];
            for (i, hint) in by_ref.iter_mut().enumerate().skip(1) {
                *hint = cfg.slot_hints[cfg.ref_frame_idx[i - 1] as usize] as i32;
            }
            by_ref
        },
    };
    // §7.8 `RefFrameSignBias[ ref ]` = `get_relative_dist(
    // OrderHints[ ref ], OrderHint ) > 0` — backward references (the
    // pyramid's BWDREF/ALTREF roles) flip the bias.
    for r in 1..=7usize {
        ip.ref_frame_sign_bias[r] = i32::from(
            crate::inter_pred::get_relative_dist(
                ip.order_hints.order_hints_by_ref[r],
                fh.order_hint as i32,
                u32::from(seq.order_hint_bits),
            ) > 0,
        );
    }
    // §5.9.22 skip mode — the SAME write-twin derivation the header
    // builder ran (presence AND the `SkipModeFrame[]` pair).
    {
        let (allowed, pair) = crate::encoder::frame_obu::skip_mode_params_twin(
            &cfg.slot_hints,
            &cfg.ref_frame_idx,
            fh.order_hint,
            seq.order_hint_bits,
        );
        ip.skip_mode_present = fh.skip_mode_present == Some(true) && allowed;
        ip.skip_mode_frame = pair;
    }
    // r413: segmentation map update (spatial coding; the r423
    // frame-level election may flip the temporal arm on after the
    // tile is priced). r423: `load_previous_segment_ids()` — with a
    // primary reference whose stored extent matches, `PrevSegmentIds`
    // is that slot's §7.20 `SavedSegmentIds`; otherwise all-zero
    // (also the setup_past_independence state for PRIMARY_REF_NONE),
    // exactly mirroring the decode driver's derivation.
    if !alt_q.is_empty() {
        ip.segmentation_update_map = true;
        // r423 — the main pass always searches and emits under the
        // SPATIAL arm: the search (and therefore the committed trees)
        // is bit-identical to the temporal-disabled baseline, and the
        // exact-bits election below replays those trees under the
        // §5.11.19 temporal arm — so the elected stream can only be
        // smaller-or-equal, PER FRAME, than the spatial-only encode
        // of the same input. (An early variant searched under the
        // temporal arm and elected the spatial replay as fallback;
        // measurement showed the temporal-biased trees sometimes lose
        // to a spatial-native search outright, which the flipped
        // election excludes by construction.)
        ip.segmentation_temporal_update = false;
        let cells = (mi_rows as usize) * (mi_cols as usize);
        let prev_ids = match cfg.primary_carry {
            Some(c)
                if cfg.primary_ref_frame != PRIMARY_REF_NONE
                    && c.mi_rows == mi_rows
                    && c.mi_cols == mi_cols
                    && c.segment_ids.len() == cells =>
            {
                c.segment_ids.clone()
            }
            _ => vec![0i32; cells],
        };
        ip.prev_segment_ids = Some(std::sync::Arc::new(prev_ids));
    }
    // r413: §7.9 motion-field estimation over the encoder-side §7.20
    // store — the SAME shared core the decode driver runs, so the
    // §7.10.2.5 temporal scan sees identical `MotionFieldMvs` at
    // search time, at write time and at decode time.
    // r430: mirrors the header derivation — an order-hint-free
    // sequence codes (and infers) `use_ref_frame_mvs = 0`, so the
    // §7.9 projection must not run (the walker keeps the invalid
    // motion-field default on both sides). r447: the §5.9.2
    // error-resilient inference (`use_ref_frame_mvs = 0`, no bit) is
    // mirrored too — the SWITCH-frame arm rides it.
    ip.use_ref_frame_mvs =
        seq.enable_order_hint && seq.enable_ref_frame_mvs && !fh.error_resilient_mode;
    if ip.use_ref_frame_mvs {
        use crate::inter_pred::{MotionFieldSlot, motion_field_estimation_core};
        let ref_frame_idx = cfg.ref_frame_idx;
        let mut order_hints = [0i32; 8];
        order_hints.copy_from_slice(&ip.order_hints.order_hints_by_ref);
        let mut slots: [Option<MotionFieldSlot<'_>>; 8] = [None; 8];
        for (i, slot) in mf_store.iter().enumerate() {
            slots[i] = Some(MotionFieldSlot {
                mf_mvs: &slot.mf_mvs,
                mf_ref_frames: &slot.mf_ref_frames,
                saved_order_hints: slot.saved_order_hints,
                mi_rows: slot.mi_rows,
                mi_cols: slot.mi_cols,
                frame_is_intra: slot.frame_is_intra,
            });
        }
        ip.motion_field_mvs = motion_field_estimation_core(
            &slots,
            &ref_frame_idx,
            &order_hints,
            fh.order_hint as i32,
            u32::from(seq.order_hint_bits),
            mi_rows,
            mi_cols,
        );
    }

    // r422 — frame-level global-motion election (§5.9.24): one coarse
    // motion pre-pass per DISTINCT reference reconstruction, then the
    // least-squares model fits + §5.9.25 grid quantization +
    // §7.11.3.6 validation of [`crate::encoder::global_motion`]. The
    // elected `(GmType, gm_params)` pairs are stamped into the shared
    // inter bundle (feeding the §7.10.2.1 `GlobalMvs` derivation and
    // the §7.11.3 global-warp arm of BOTH the search mirror and the
    // write pass) and into the frame header (feeding the §5.9.24
    // write arm) — one source of truth on every side, so the stream
    // and the search can never disagree about the model.
    // r456 — §7.11.3.1 step 7 never selects a global warp against a
    // scaled reference (`is_scaled( refFrame ) == 0` is required) and
    // the estimator's sample collection assumes equal extents: the
    // superres inter arm keeps identity models.
    if global_motion && !any_scaled {
        let hp = fh
            .inter_refs
            .as_ref()
            .map(|ir| ir.allow_high_precision_mv)
            .unwrap_or(false);
        // Estimate once per distinct reference plane, then fan the
        // result out to every RefFrame ordinal mapped onto it.
        let mut per_plane: Vec<Option<(crate::uncompressed_header_tail::WarpModelType, [i32; 6])>> =
            vec![None; cfg.refs.len()];
        for &rf in &cfg.single_refs {
            let plane = cfg.slot_to_plane[cfg.ref_frame_idx[(rf - 1) as usize] as usize];
            let (t, p) = match per_plane[plane] {
                Some(tp) => tp,
                None => {
                    let samples = crate::encoder::global_motion::collect_motion_samples(
                        &input.y,
                        &cfg.refs[plane].y,
                        width,
                        height,
                    );
                    let tp = crate::encoder::global_motion::estimate_global_motion(&samples, hp);
                    per_plane[plane] = Some(tp);
                    tp
                }
            };
            ip.gm_type[rf as usize] = i32::from(t.as_u8());
            ip.gm_params[rf as usize] = p;
        }
        // Header twin of the elected models.
        let mut gmp = crate::uncompressed_header_tail::GlobalMotionParams::identity();
        gmp.short_circuited = false;
        for r in 1..=7usize {
            gmp.gm_type[r] = match ip.gm_type[r] {
                1 => crate::uncompressed_header_tail::WarpModelType::Translation,
                2 => crate::uncompressed_header_tail::WarpModelType::RotZoom,
                3 => crate::uncompressed_header_tail::WarpModelType::Affine,
                _ => crate::uncompressed_header_tail::WarpModelType::Identity,
            };
            gmp.gm_params[r] = ip.gm_params[r];
        }
        fh.global_motion_params = Some(gmp);
    }

    // r426 — the §5.9.14 inter-override feature tables + derivations
    // (SegIdPreSkip / LastActiveSegId over the combined table).
    let x = cfg.seg_extras.copied().unwrap_or_default();
    let seg_id_pre_skip = x.any();
    let last_active_seg_id =
        alt_q
            .len()
            .saturating_sub(1)
            .max(if x.any() { x.top_segment() } else { 0 }) as u8;
    let mut params = SyntaxFrameParams {
        subsampling_x: ssx,
        subsampling_y: ssy,
        num_planes,
        seg_id_pre_skip,
        segmentation_enabled: !alt_q.is_empty(),
        seg_ref_frame: x.ref_frame,
        seg_skip: x.skip,
        seg_globalmv: x.globalmv,
        last_active_seg_id,
        // r426 — per-segment §5.9.2 `LosslessArray[]`: a segment whose
        // §7.12.2 qindex clamps to 0 flips the full lossless leaf
        // semantics for its blocks while the frame stays lossy.
        lossless_array: seg_lossless_array(base_q_idx, alt_q),
        coded_lossless: lossless,
        enable_cdef: seq.enable_cdef,
        allow_intrabc: false,
        cdef_bits: 0,
        read_deltas: false,
        use_128x128_superblock: seq.use_128x128_superblock,
        delta_q_res: 0,
        delta_lf_present: false,
        delta_lf_multi: false,
        mono_chrome: mono,
        delta_lf_res: 0,
        allow_screen_content_tools: fh.allow_screen_content_tools,
        enable_filter_intra: seq.enable_filter_intra,
        bit_depth,
        tx_mode_select: !lossless,
        quant: qp,
        reduced_tx_set: fh.reduced_tx_set.unwrap_or(false),
        inter: Some(ip.clone()),
    };

    // §8.3.1 frame-start CDF state (mirroring the decode driver):
    // with a primary reference, §6.8.21 `load_cdfs( ref_frame_idx[
    // primary_ref_frame ] )` — the slot's §7.20-saved frame-end state
    // (coefficient CDFs included) with the per-row symbol counts
    // zeroed; otherwise `init_non_coeff_cdfs()` (the §9.4 defaults)
    // plus the q-context-selected `init_coeff_cdfs( base_q_idx )`.
    let frame_start_cdfs: Box<TileCdfContext> = match cfg.primary_carry {
        Some(carry) if cfg.primary_ref_frame != PRIMARY_REF_NONE => {
            let mut loaded = carry.cdfs.clone();
            loaded.zero_counts();
            loaded
        }
        _ => TileCdfContext::boxed_for_q(base_q_idx),
    };

    // r428 — §5.9.17 delta-q plan: on an UNSEGMENTED lossy frame with
    // the config arm open, the complexity probe maps per-superblock
    // source-luma activity to reduced §5.11.13 delta units (`None`
    // when the spread is flat — the single-quantiser arm is then the
    // only arm searched).
    // r436 — §5.9.17 × §5.9.14: the delta-q arm runs on SEGMENTED
    // frames too. §7.12.2 `get_qindex` composes the segment's
    // SEG_LVL_ALT_Q data on top of the running §5.11.13
    // `CurrentQIndex` (both the search twin and the decoder ride the
    // same shared derivation), so the plan and the segment map are
    // orthogonal on the wire.
    // r453 — the lossless-segment guard is EXACT per §7.12.2 (it
    // replaced the conservative r436 "any lossless segment ⇒ single
    // quantiser" rule): `LosslessArray[]` is derived with
    // `ignoreDeltaQ = 1` (`base_q_idx + data`) while a block
    // dequantizes at `get_qindex( 0, segmentId ) = Clip3( 0, 255,
    // CurrentQIndex + data )`, so a lossless segment stays lossless
    // under delta-q exactly when EVERY realized `CurrentQIndex`
    // satisfies `CurrentQIndex + data <= 0` (the spec's note reaches
    // the same place with `data = -255`). The plan is absolute
    // (`base_q_idx + units << delta_q_res`), so its UPWARD units are
    // capped by [`delta_q_lossless_up_cap`] and the arm keeps the
    // refining swings (`CodedLossless` frames stay excluded by
    // `!lossless` and the §5.9.17 `base_q_idx > 0` read gate).
    let ll_up_cap = delta_q_lossless_up_cap(base_q_idx, alt_q);
    let delta_plan: Option<Vec<i32>> = if cfg.delta_q && !lossless {
        delta_q_plan_units(input, mi_rows, mi_cols).and_then(|mut units| {
            if ll_up_cap < 2 {
                for u in units.iter_mut() {
                    *u = (*u).min(ll_up_cap);
                }
            }
            units.iter().any(|&u| u != 0).then_some(units)
        })
    } else {
        None
    };

    /// One frame-search arm's complete artifact set (everything the
    /// OBU assembly + the post-tile exact-bytes elections consume).
    struct FrameArm {
        /// Per-tile §8.2 payloads in tile-scan order (r431).
        payloads: Vec<Vec<u8>>,
        /// The assembled §5.11.1 tile-group body (equals the lone
        /// payload on the single-tile layout) — what the elections
        /// price.
        tile: Vec<u8>,
        // Boxed: `TileCdfContext` (and the search context) are far
        // too large for by-value moves through closure returns on a
        // 2 MiB test-thread stack (debug builds memcpy every move).
        // r436 — EVERY tile's frame-end adapted state, in tile order
        // (`all_cdfs[ context_update_tile_id ]` is the §8.4
        // donation; the donor election needs the full set).
        all_cdfs: Vec<Box<TileCdfContext>>,
        state: PartitionSyntaxWriter,
        trees: Vec<SyntaxNode>,
        recon: Box<ReconState>,
        ictx: Box<PSearchCtx>,
        /// r489 — the tiles this arm searched, in search order (every
        /// tile, unless the arm is one worker's share of a
        /// tile-threaded search).
        tiles_done: Vec<usize>,
    }

    // One full search + tile write under `arm_params` (and, when
    // `plan` is set, the per-superblock §5.11.13 `CurrentQIndex`
    // walk). Each arm builds its own reconstruction / search context
    // / writer state from the shared frame-start snapshot, so arms
    // are exactly comparable and the winner's artifacts flow into the
    // unchanged post-tile pipeline.
    // r439 — the two header fields the arm runner reads, captured by
    // VALUE so the closure does not borrow `fh` (the QM election
    // assigns `fh` between two `run_arm` calls; both fields are
    // arm-invariant).
    let fh_sct = fh.allow_screen_content_tools;
    let fh_disable_cdf_update = fh.disable_cdf_update;
    // r489 — `share = Some((worker, workers))` searches only the tiles
    // `t` with `t % workers == worker` (one worker's share of a
    // tile-threaded search; the shares are stitched below).
    let run_arm = |arm_params: &SyntaxFrameParams,
                   plan: Option<&[i32]>,
                   share: Option<(usize, usize)>|
     -> Result<FrameArm, Error> {
        {
            let mut recon = Box::new(ReconState {
                y: vec![0u16; width * height],
                u: vec![0u16; chroma_w * chroma_h],
                v: vec![0u16; chroma_w * chroma_h],
                width,
                height,
                chroma_w,
                chroma_h,
                bit_depth,
                subsampling_x: ssx,
                subsampling_y: ssy,
                num_planes,
                mi_rows,
                mi_cols,
                lossless,
                allow_screen_content_tools: fh_sct,
                // §5.9.20: intra-block-copy is intra-frame-only.
                allow_intrabc: false,
                qp: arm_params.quant,
                // r489 — the bounded search rides the intra arm's
                // production ladders (the still-picture `Fast` shape)
                // for its intra candidates.
                search: if cfg.limits.bounded {
                    crate::encoder::key_frame::SearchLimits::fast()
                } else {
                    crate::encoder::key_frame::SearchLimits::default()
                },
                bd: BlockDecodedMirror::new(ssx, ssy, num_planes),
                dv_hash: Default::default(),
            });
            let mut ictx = Box::new(PSearchCtx::with_refs(
                &cfg.refs,
                cfg.slot_to_plane,
                cfg.ref_frame_idx,
                cfg.single_refs.clone(),
                cfg.compound_pairs.clone(),
                mi_rows,
                mi_cols,
                width,
                height,
                (coded_w, coded_h),
                &ref_dims,
                ip.clone(),
                base_q_idx,
                alt_q,
                bit_depth,
                ssx,
                ssy,
                num_planes,
            )?);
            ictx.limits = cfg.limits;
            // r426 — arm the §5.9.14 inter-override features (ladder item
            // 8): requires the segmentation carrier (non-empty alt_q), raw
            // RefFrame data within the ladder, and flips SegIdPreSkip.
            if let Some(x) = cfg.seg_extras {
                if alt_q.is_empty()
                    || x.ref_frame
                        .iter()
                        .flatten()
                        .any(|rf| !cfg.single_refs.contains(rf))
                {
                    return Err(Error::PartitionWalkOutOfRange);
                }
                ictx.extras = Some(*x);
                ictx.seg_id_pre_skip = x.any();
            }
            // r426 — arm the exactness-demand / auto-lossless election.
            // Both require a lossless segment in the table, and the mask
            // must cover the mi grid exactly.
            if cfg.exact_mask.is_some() || cfg.auto_lossless {
                if ictx.lossless_seg.is_none() {
                    return Err(Error::PartitionWalkOutOfRange);
                }
                if let Some(mask) = cfg.exact_mask {
                    if mask.len() != (mi_rows as usize) * (mi_cols as usize) {
                        return Err(Error::PartitionWalkOutOfRange);
                    }
                    ictx.exact_mask = Some(mask.to_vec());
                }
                ictx.auto_lossless = cfg.auto_lossless;
            }

            let mut state = PartitionSyntaxWriter::new(
                mi_rows,
                mi_cols,
                TileGeometry {
                    mi_row_start: 0,
                    mi_row_end: mi_rows,
                    mi_col_start: 0,
                    mi_col_end: mi_cols,
                },
            )
            .ok_or(Error::PartitionWalkOutOfRange)?;

            // r423 — the committed per-superblock syntax trees are
            // retained: the post-tile elections replay them bit-exactly
            // under alternative header arms. r431: tile-scan order (the
            // frame raster on the single-tile layout).
            let mut trees: Vec<SyntaxNode> = Vec::new();
            let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(num_tiles as usize);
            let mut all_cdfs: Vec<Box<TileCdfContext>> = Vec::with_capacity(num_tiles as usize);
            let sb_cols_frame = mi_cols.div_ceil(16);
            let mut tiles_done: Vec<usize> = Vec::new();
            for (tile_num, (geo, origins)) in tile_plan.iter().enumerate() {
                if share.is_some_and(|(worker, workers)| tile_num % workers != worker) {
                    continue;
                }
                tiles_done.push(tile_num);
                // §5.11.2 per-tile re-scope on BOTH mirrors (the write
                // driver and the search context — §7.10.2 walker plus its
                // precomputed availability grids), plus the pixel path's
                // tile registry.
                if !state.begin_tile(*geo) {
                    return Err(Error::PartitionWalkOutOfRange);
                }
                ictx.begin_tile(*geo);
                recon.bd.set_tile(*geo);
                let mut writer = SymbolWriter::new(fh_disable_cdf_update);
                // §8.3.1: every tile starts from the frame-start CDF
                // state (§6.8.21 `load_cdfs` under a primary reference,
                // the q-selected defaults otherwise).
                let mut cdfs: Box<TileCdfContext> = frame_start_cdfs.clone();
                // §5.11.1 per-tile prologue: `CurrentQIndex = base_q_idx`
                // at every tile entry.
                recon.qp.current_q_index = base_q_idx;
                let mut tile_twin: Option<RateTwin> = None;
                for &(sb_r, sb_c) in origins {
                    recon.bd.clear_for_sb(sb_r, sb_c, mi_rows, mi_cols);
                    // r428 — §5.11.13 `CurrentQIndex` walk: apply the plan
                    // step BEFORE the superblock's search so every trial
                    // quantises (and the twin prices the first block's
                    // delta symbol) at the target index.
                    let prev_q = recon.qp.current_q_index;
                    if let Some(p) = plan {
                        // The plan is ABSOLUTE (offset from `base_q_idx`,
                        // FRAME-raster indexed); the §5.11.13 symbol codes
                        // the RELATIVE step from the running index. Units
                        // are computed so the §7.12.2 `Clip3( 1, 255, _ )`
                        // never truncates — encoder and decoder land on
                        // the identical index.
                        let k = ((sb_r / 16) * sb_cols_frame + (sb_c / 16)) as usize;
                        let step = 1i32 << arm_params.delta_q_res;
                        let want = (i32::from(base_q_idx) + p[k] * step).clamp(1, 255);
                        let units = (want - i32::from(prev_q)) / step;
                        recon.qp.current_q_index = (i32::from(prev_q) + units * step) as u8;
                        ictx.delta_q_units = units;
                    }
                    // r421 — arm the §5.11.2 delta lifecycle on the live
                    // state AND the rate twin's fork, so both enter the
                    // superblock identically.
                    state.arm_read_deltas();
                    // r489 — the bounded search keeps ONE twin per tile:
                    // its syntax mirror is committed to exactly the
                    // trees the writer emits, so after each superblock
                    // it equals the live state (asserted below) and
                    // only the coder side is re-seated. A per-superblock
                    // snapshot clones the whole-frame mirror once per
                    // superblock — quadratic in the picture area.
                    let mut fresh_twin: Option<RateTwin> = None;
                    let twin: &mut RateTwin = match tile_twin.as_mut() {
                        Some(t) if cfg.limits.bounded => {
                            t.resync_coder(&cdfs, &writer);
                            t
                        }
                        _ if cfg.limits.bounded => {
                            tile_twin.insert(RateTwin::snapshot(&cdfs, &state, &writer))
                        }
                        _ => fresh_twin.insert(RateTwin::snapshot(&cdfs, &state, &writer)),
                    };
                    twin.arm_read_deltas();
                    let (tree, _cost) = if cfg.limits.bounded {
                        build_p_bounded_tree(
                            sb_r,
                            sb_c,
                            BLOCK_64X64,
                            input,
                            &mut recon,
                            &mut ictx,
                            twin,
                            arm_params,
                        )?
                    } else {
                        build_p_search_tree(
                            sb_r,
                            sb_c,
                            BLOCK_64X64,
                            input,
                            &mut recon,
                            &mut ictx,
                            twin,
                            arm_params,
                            model,
                        )?
                    };
                    write_partition_tree_syntax(
                        &mut writer,
                        &mut cdfs,
                        &mut state,
                        &tree,
                        sb_r,
                        sb_c,
                        BLOCK_64X64,
                        arm_params,
                    )?;
                    // r421 anti-desync invariant: the search committed
                    // EXACTLY the symbols the writer just emitted.
                    debug_assert!(
                        twin.matches(&cdfs, &writer),
                        "rate twin desynced from the writer after superblock ({sb_r},{sb_c})"
                    );
                    // r489 — the per-tile twin's syntax mirror must
                    // equal the live state too (it is carried into the
                    // next superblock).
                    debug_assert!(
                        !cfg.limits.bounded || twin.matches_state(&cdfs, &state, &writer),
                        "tile twin desynced from the write state after superblock ({sb_r},{sb_c}): {:?}",
                        twin.differing_state_fields(&state)
                    );
                    // r428 — realized `CurrentQIndex`: a full-superblock
                    // skip leaf takes the §5.11.13 short-circuit arm (no
                    // delta on the wire), so the decoder's running index
                    // never moves — mirror that for the next superblock's
                    // step.
                    if plan.is_some()
                        && let SyntaxNode::Leaf(b) = &tree
                        && b.skip == 1
                    {
                        recon.qp.current_q_index = prev_q;
                    }
                    trees.push(tree);
                }
                payloads.push(writer.finish());
                all_cdfs.push(cdfs);
            }
            // A share's tile body is assembled once the shares are
            // stitched.
            let body = if share.is_some() {
                Vec::new()
            } else {
                assemble(&payloads)?
            };
            Ok(FrameArm {
                payloads,
                tile: body,
                all_cdfs,
                state,
                trees,
                recon,
                ictx,
                tiles_done,
            })
        }
    };

    // r428 — §5.9.17 delta-q election by EXACT realized bytes +
    // masking-weighted distortion: both arms are complete frame
    // encodes (their trees decode to different reconstructions —
    // replays cannot compare them), so the election runs the
    // encoder's frame-level adaptive-quantisation objective
    // `Dw·256 + λ·R_bits256` over realized (header + tile) bytes.
    // `Dw` weights each superblock's squared error by `2^-units`
    // from the SAME probe plan on both arms (a flat superblock's
    // error counts up to 4×: banding shows first where nothing masks
    // it; a textured superblock's counts down to ¼: masking hides
    // it). Under UNWEIGHTED SSE a per-superblock quantiser deviation
    // can essentially never win at fixed λ (convexity of the R(D)
    // curve — the frame quantiser IS the λ-matched point), so the
    // weighted objective is what makes delta-q a real tool; the A/B
    // harness reports the resulting plain-PSNR/bytes trade honestly.
    // r489 — the bounded search runs the tiles of a multi-tile frame
    // on the granted workers: each searches its share of the tiles on
    // its own search state (a tile reads nothing another tile of the
    // frame writes — §5.11.2 scopes every context and availability to
    // the tile, and the references are earlier frames), then the
    // shares are stitched: reconstruction and motion-vector mirror by
    // tile rectangle, trees in tile order, and the write state rebuilt
    // by one write pass over the stitched trees — the same pass that
    // produces the frame's bytes, so the stream is the serial one's.
    let tile_workers = if cfg.limits.bounded {
        cfg.limits.threads.min(num_tiles as usize)
    } else {
        1
    };
    let mut arm = if tile_workers > 1 {
        let shares: Vec<Result<FrameArm, Error>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..tile_workers)
                .map(|worker| {
                    let (run_arm, params) = (&run_arm, &params);
                    scope.spawn(move || run_arm(params, None, Some((worker, tile_workers))))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                .collect()
        });
        let mut shares: Vec<FrameArm> = shares.into_iter().collect::<Result<_, _>>()?;
        let mut main = shares.remove(0);
        let mut tile_trees: Vec<Vec<SyntaxNode>> = (0..num_tiles).map(|_| Vec::new()).collect();
        let mut take = |part: &mut FrameArm| {
            let mut trees = std::mem::take(&mut part.trees).into_iter();
            for &t in &part.tiles_done {
                tile_trees[t] = trees.by_ref().take(tile_plan[t].1.len()).collect();
            }
        };
        take(&mut main);
        for part in shares.iter_mut() {
            take(part);
            for &t in &part.tiles_done {
                let (geo, origins) = &tile_plan[t];
                for &(sb_r, sb_c) in origins {
                    let snap = save_region(&part.recon, sb_r, sb_c, 16);
                    restore_region(&mut main.recon, sb_r, sb_c, &snap);
                }
                let stamps = part.ictx.mirror.snapshot_encoder_stamp_rect_wh(
                    geo.mi_row_start,
                    geo.mi_col_start,
                    geo.mi_col_end - geo.mi_col_start,
                    geo.mi_row_end - geo.mi_row_start,
                );
                main.ictx.mirror.restore_encoder_stamp_rect(&stamps);
            }
        }
        drop(shares);
        let mut state = PartitionSyntaxWriter::new(
            mi_rows,
            mi_cols,
            TileGeometry {
                mi_row_start: 0,
                mi_row_end: mi_rows,
                mi_col_start: 0,
                mi_col_end: mi_cols,
            },
        )
        .ok_or(Error::PartitionWalkOutOfRange)?;
        let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(num_tiles as usize);
        let mut all_cdfs: Vec<Box<TileCdfContext>> = Vec::with_capacity(num_tiles as usize);
        let mut trees: Vec<SyntaxNode> = Vec::new();
        for ((geo, origins), tile) in tile_plan.iter().zip(tile_trees) {
            if !state.begin_tile(*geo) || tile.len() != origins.len() {
                return Err(Error::PartitionWalkOutOfRange);
            }
            let mut writer = SymbolWriter::new(fh_disable_cdf_update);
            let mut cdfs: Box<TileCdfContext> = frame_start_cdfs.clone();
            for (tree, &(sb_r, sb_c)) in tile.iter().zip(origins) {
                state.arm_read_deltas();
                write_partition_tree_syntax(
                    &mut writer,
                    &mut cdfs,
                    &mut state,
                    tree,
                    sb_r,
                    sb_c,
                    BLOCK_64X64,
                    &params,
                )?;
            }
            payloads.push(writer.finish());
            all_cdfs.push(cdfs);
            trees.extend(tile);
        }
        main.tile = assemble(&payloads)?;
        main.payloads = payloads;
        main.all_cdfs = all_cdfs;
        main.state = state;
        main.trees = trees;
        main.tiles_done = (0..num_tiles as usize).collect();
        main
    } else {
        run_arm(&params, None, None)?
    };

    // r439 — §5.9.12 quantizer-matrix election by EXACT realized
    // bytes + distortion: on a lossy frame with real high-frequency
    // luma energy (the `qm_probe` gate — the arm cannot win on
    // smooth content, and skipping it keeps those streams
    // bit-identical), a second full search runs under
    // `using_qmatrix = 1` at the `qm_level_for_q` §9.5.3 level on
    // all three planes: every quantise/dequantise step rides the
    // §7.12.3 `q2 = Round2( q * Quantizer_Matrix[ .. ], 5 )` scaling
    // through the SAME `SegQMLevel[ plane ][ segment_id ]` row the
    // decoder derives per §5.9.2. Both arms are complete frame
    // encodes with different reconstructions, so the election runs
    // the plain joint objective `D·256 + λ·R_bits256` over realized
    // (header + tile) bytes — the QM arm typically trades a small
    // SSE increase in the high frequencies for an outsized rate
    // saving on textured content; the winner's params flow into the
    // delta-q election below (the arms compose — a delta-q plan
    // quantises at the running index with the SAME QM scaling on
    // both sides).
    //
    // r441 — the SEGMENTED-frame gate is lifted: the arm's per-
    // segment `SegQMLevel` rows follow the §5.9.2 derivation (a
    // lossless segment takes the no-QM sentinel 15, every other
    // segment the coded level), the per-segment quantiser bundle
    // (`seg_qp`) carries each block's own row through the residual
    // chain, and the SEG_LVL feature trials price their QM-quantised
    // chains through the same bundles.
    let qm_arm_levels: Vec<u8> = if cfg.qm
        && !lossless
        && cfg.exact_mask.is_none()
        && !cfg.auto_lossless
        && qm_arm_allowed(base_q_idx, width, height)
        && qm_probe(input)
    {
        // r441 — the multi-level ladder (see [`qm_ladder_for_q`]).
        qm_ladder_for_q(base_q_idx)
    } else {
        Vec::new()
    };
    let mut qm_elected = false;
    if !qm_arm_levels.is_empty() {
        let seg_ll = seg_lossless_array(base_q_idx, alt_q);
        let lambda = lambda_for(&qp);
        let prev_gm_score: Option<[[i32; 6]; TOTAL_REFS_PER_FRAME]> =
            if fh.primary_ref_frame != PRIMARY_REF_NONE {
                cfg.primary_carry.map(|c| c.gm_params)
            } else {
                None
            };
        let header_len = |fh_arm: &FrameHeader| -> usize {
            let mut bw = crate::encoder::bitwriter::BitWriter::new();
            crate::encoder::frame_obu::encode_uncompressed_header_with_prev_gm(
                &mut bw,
                fh_arm,
                seq,
                prev_gm_score.as_ref(),
            );
            bw.byte_align();
            bw.finish().len()
        };
        let plain_sse = |rc: &ReconState| -> u64 {
            let mut d = 0u64;
            for (a, b) in rc.y.iter().zip(&input.y) {
                let diff = i64::from(*a) - i64::from(*b);
                d += (diff * diff) as u64;
            }
            if num_planes > 1 {
                for (a, b) in rc.u.iter().zip(&input.u).chain(rc.v.iter().zip(&input.v)) {
                    let diff = i64::from(*a) - i64::from(*b);
                    d += (diff * diff) as u64;
                }
            }
            d
        };
        let mut best_score = score256(
            plain_sse(&arm.recon),
            lambda,
            ((header_len(&fh) + arm.tile.len()) as u64) * 8 * 256,
        );
        for &lvl in &qm_arm_levels {
            let mut qp_m = qp;
            qp_m.using_qmatrix = true;
            for plane_levels in qp_m.seg_qm_level.iter_mut() {
                for (level, &ll) in plane_levels.iter_mut().zip(seg_ll.iter()) {
                    // §5.9.2: a lossless segment's `SegQMLevel` is the
                    // no-QM sentinel 15; every other segment carries
                    // the coded `qm_y` / `qm_u` / `qm_v`.
                    *level = if ll { 15 } else { lvl };
                }
            }
            let mut params_m = params.clone();
            params_m.quant = qp_m;
            let cand = run_arm(&params_m, None, None)?;
            let mut fh_m = fh.clone();
            if let Some(q) = fh_m.quantization_params.as_mut() {
                q.using_qmatrix = true;
                q.qm_y = lvl;
                q.qm_u = lvl;
                q.qm_v = lvl;
            }
            let score_qm = score256(
                plain_sse(&cand.recon),
                lambda,
                ((header_len(&fh_m) + cand.tile.len()) as u64) * 8 * 256,
            );
            if std::env::var_os("OXIDEAV_AV1_QM_DEBUG").is_some() {
                eprintln!(
                    "qm-frame oh={} lvl={} qm: tile {} B sse {} score {} | best so far {}",
                    cfg.order_hint,
                    lvl,
                    cand.tile.len(),
                    plain_sse(&cand.recon),
                    score_qm,
                    best_score,
                );
            }
            if score_qm < best_score {
                best_score = score_qm;
                qm_elected = true;
                arm = cand;
                fh = fh_m;
                params = params_m;
                qp = qp_m;
            }
            // Refinement discipline: only a winning keyed level earns
            // the neighbour's extra full search.
            if QM_LADDER_REFINES_ONLY && !qm_elected {
                break;
            }
        }
    }

    let mut delta_q_elected = false;
    if let Some(plan) = &delta_plan {
        let mut qp_d = qp;
        qp_d.delta_q_present = true;
        qp_d.current_q_index = base_q_idx;
        let mut params_d = params.clone();
        params_d.read_deltas = true;
        params_d.delta_q_res = DELTA_Q_RES;
        params_d.quant = qp_d;
        let cand = run_arm(&params_d, Some(plan), None)?;
        let mut fh_d = fh.clone();
        fh_d.delta_q_params = Some(crate::uncompressed_header_tail::DeltaQParams {
            delta_q_present: true,
            delta_q_res: DELTA_Q_RES,
        });
        let lambda = lambda_for(&qp);
        let prev_gm_score: Option<[[i32; 6]; TOTAL_REFS_PER_FRAME]> =
            if fh.primary_ref_frame != PRIMARY_REF_NONE {
                cfg.primary_carry.map(|c| c.gm_params)
            } else {
                None
            };
        let header_len = |fh_arm: &FrameHeader| -> usize {
            let mut bw = crate::encoder::bitwriter::BitWriter::new();
            crate::encoder::frame_obu::encode_uncompressed_header_with_prev_gm(
                &mut bw,
                fh_arm,
                seq,
                prev_gm_score.as_ref(),
            );
            bw.byte_align();
            bw.finish().len()
        };
        // Plan-derived masking weights, applied identically to both
        // arms: per superblock, `sse << -units` (flat, `units < 0`)
        // or `sse >> units` (textured, `units > 0`).
        let weighted_sse = |rc: &ReconState| -> u64 {
            let mut d = 0u64;
            for (sb_index, &(sb_r, sb_c)) in sb_grid_origins(mi_rows, mi_cols).iter().enumerate() {
                let units = plan[sb_index];
                let y0 = (sb_r as usize) * 4;
                let x0 = (sb_c as usize) * 4;
                let y1 = (y0 + 64).min(height);
                let x1 = (x0 + 64).min(width);
                let mut sse = 0u64;
                for r in y0..y1 {
                    for c in x0..x1 {
                        let diff =
                            i64::from(rc.y[r * width + c]) - i64::from(input.y[r * width + c]);
                        sse += (diff * diff) as u64;
                    }
                }
                if num_planes > 1 {
                    let (cy0, cx0) = (y0 >> ssy, x0 >> ssx);
                    let (cy1, cx1) = (
                        (y1 + usize::from(ssy)) >> ssy,
                        (x1 + usize::from(ssx)) >> ssx,
                    );
                    for r in cy0..cy1.min(chroma_h) {
                        for c in cx0..cx1.min(chroma_w) {
                            let du = i64::from(rc.u[r * chroma_w + c])
                                - i64::from(input.u[r * chroma_w + c]);
                            let dv = i64::from(rc.v[r * chroma_w + c])
                                - i64::from(input.v[r * chroma_w + c]);
                            sse += (du * du + dv * dv) as u64;
                        }
                    }
                }
                // Variance-normalising weight `~ ref_activity /
                // activity == 2^(-2·units)` (units ≈ ½·log2 of the
                // activity ratio): each superblock's error counts
                // relative to what its own content masks — the
                // classic adaptive-quantisation objective.
                d += if units >= 0 {
                    sse >> (2 * units)
                } else {
                    sse << (-2 * units)
                };
            }
            d
        };
        let score_base = score256(
            weighted_sse(&arm.recon),
            lambda,
            ((header_len(&fh) + arm.tile.len()) as u64) * 8 * 256,
        );
        let score_delta = score256(
            weighted_sse(&cand.recon),
            lambda,
            ((header_len(&fh_d) + cand.tile.len()) as u64) * 8 * 256,
        );
        if std::env::var_os("OXIDEAV_AV1_DQ_DEBUG").is_some() {
            eprintln!(
                "dq-frame oh={} plan={:?} base: tile {} B Dw {} score {} | delta: tile {} B Dw {} score {}",
                cfg.order_hint,
                plan,
                arm.tile.len(),
                weighted_sse(&arm.recon),
                score_base,
                cand.tile.len(),
                weighted_sse(&cand.recon),
                score_delta,
            );
        }
        if score_delta < score_base {
            delta_q_elected = true;
            arm = cand;
            fh = fh_d;
            params = params_d;
        }
    }
    let FrameArm {
        payloads: mut tile_payloads,
        tile: mut tile_bytes,
        mut all_cdfs,
        mut state,
        mut trees,
        mut recon,
        ictx,
        tiles_done: _,
    } = arm;

    // r431 — replay the committed trees across the tile plan under
    // `emit_params`: per tile a fresh §8.2 writer, the frame-start
    // CDF state from `start_cdfs()` (per-candidate for the
    // primary-ref election), the optional §5.11.57 `write_lr`
    // interleave, on a fresh frame-scope driver re-scoped tile by
    // tile. `Err` when any tile cannot reproduce a committed leaf
    // (the hp election's self-validation arm) or an LR window
    // rejects. Every post-tile election below re-emits ALL tiles and
    // prices the ASSEMBLED §5.11.1 body.
    let disable_cdf_update = fh.disable_cdf_update;
    type EmitOut = (
        Vec<Vec<u8>>,
        Vec<Box<TileCdfContext>>,
        PartitionSyntaxWriter,
    );
    let emit_tiles = |trees: &[SyntaxNode],
                      emit_params: &SyntaxFrameParams,
                      start_cdfs: &dyn Fn() -> Box<TileCdfContext>,
                      lr_plan: Option<&crate::encoder::lr_elect::LrPlan>|
     -> Result<EmitOut, Error> {
        let mut re_state = PartitionSyntaxWriter::new(
            mi_rows,
            mi_cols,
            TileGeometry {
                mi_row_start: 0,
                mi_row_end: mi_rows,
                mi_col_start: 0,
                mi_col_end: mi_cols,
            },
        )
        .ok_or(Error::PartitionWalkOutOfRange)?;
        let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(num_tiles as usize);
        let mut all: Vec<Box<TileCdfContext>> = Vec::with_capacity(num_tiles as usize);
        let mut tree_idx = 0usize;
        for (geo, origins) in tile_plan.iter() {
            if !re_state.begin_tile(*geo) {
                return Err(Error::PartitionWalkOutOfRange);
            }
            let mut re_writer = SymbolWriter::new(disable_cdf_update);
            let mut re_cdfs: Box<TileCdfContext> = start_cdfs();
            let mut lr_write_state = crate::encoder::loop_restoration_write::LrWriteState::new();
            for &(sb_r, sb_c) in origins {
                re_state.arm_read_deltas();
                if let Some(plan) = lr_plan {
                    crate::encoder::loop_restoration_write::write_lr(
                        &mut re_writer,
                        &mut re_cdfs,
                        &mut lr_write_state,
                        sb_r,
                        sb_c,
                        BLOCK_64X64,
                        &plan.write_params,
                        &plan.units,
                    )?;
                }
                write_partition_tree_syntax(
                    &mut re_writer,
                    &mut re_cdfs,
                    &mut re_state,
                    &trees[tree_idx],
                    sb_r,
                    sb_c,
                    BLOCK_64X64,
                    emit_params,
                )?;
                tree_idx += 1;
            }
            payloads.push(re_writer.finish());
            all.push(re_cdfs);
        }
        Ok((payloads, all, re_state))
    };

    // r428 — §5.9.2 `allow_high_precision_mv` election by EXACT
    // realized bits: the main pass searched and wrote under the
    // eighth-pel arm; replay the identical committed trees under the
    // quarter-pel arm from the same §8.3.1 frame-start CDF state and
    // keep whichever tile is smaller. The replay self-validates: the
    // write pass re-derives every §7.10.2 stack under the coarser
    // arm's §7.10.2.10 `lower_mv_precision`, and any committed leaf
    // the quarter-pel arm cannot reproduce bit-exactly (an odd
    // component in a §5.11.32 difference, a NEAREST/NEAR/GLOBAL
    // derivation that rounds away from the committed vector) errors
    // the replay writer out — the frame then keeps the eighth-pel
    // arm. A successful replay decodes to the SAME reconstruction
    // (the trees carry every mode / vector / coefficient), so the
    // election is purely rate; the header cost is arm-invariant (one
    // f(1) either way). Frames carrying a non-IDENTITY §5.9.24 model
    // skip the replay: a TRANSLATION model's §5.9.24 grid
    // quantization is precision-dependent (the coarser header could
    // not code the elected parameters verbatim), and the
    // ROTZOOM/AFFINE §7.10.2.1 GlobalMvs derivation rounds
    // differently across the arms — the elected models were fitted
    // and validated on the eighth-pel arm.
    let mut hp_elected = cfg.high_precision_mv;
    let gm_all_identity = params
        .inter
        .as_ref()
        .is_some_and(|i| (1..=7).all(|r| i.gm_type[r] == 0));
    if cfg.high_precision_mv && gm_all_identity {
        let mut alt_ip = params.inter.clone().ok_or(Error::PartitionWalkOutOfRange)?;
        alt_ip.allow_high_precision_mv = false;
        let mut alt_params = params.clone();
        alt_params.inter = Some(alt_ip);
        let replay = emit_tiles(&trees, &alt_params, &|| frame_start_cdfs.clone(), None)
            .and_then(|(p, c, s)| Ok((assemble(&p)?, p, c, s)));
        if let Ok((alt_body, alt_payloads, alt_cdfs, alt_state)) = replay {
            // `<=`: on an exact byte tie (no `mv_hp` cascade was ever
            // coded and every derivation matched) prefer the
            // quarter-pel arm — the conservative wire shape, and the
            // bit-identical-to-baseline outcome the A/B control
            // expects.
            if alt_body.len() <= tile_bytes.len() {
                hp_elected = false;
                tile_payloads = alt_payloads;
                tile_bytes = alt_body;
                all_cdfs = alt_cdfs;
                state = alt_state;
                // The later elections (temporal segment arm, primary
                // reference) replay under the ELECTED precision arm,
                // and the header codes it.
                params.inter = alt_params.inter;
                if let Some(ir) = fh.inter_refs.as_mut() {
                    ir.allow_high_precision_mv = false;
                }
            }
        }
    }

    // r423 — §5.9.14 `segmentation_temporal_update` election by EXACT
    // realized bits: the main pass searched and wrote under the
    // spatial arm; when the frame can code the temporal arm (a
    // primary reference exists and the config allows it), replay the
    // identical committed trees under the §5.11.19 temporal arm from
    // the same §8.3.1 frame-start CDF state and keep whichever tile
    // is smaller. Both arms decode to the same reconstruction (the
    // segment ids, modes and coefficients are the trees'; only the
    // §5.11.19 id-coding bits differ), so the election is purely
    // rate. Header cost is arm-invariant (each §5.9.14 flag is one
    // f(1) either way).
    let main_ip = params
        .inter
        .as_ref()
        .ok_or(Error::PartitionWalkOutOfRange)?;
    let mut seg_temporal_elected = false;
    let temporal_codable =
        !alt_q.is_empty() && cfg.primary_ref_frame != PRIMARY_REF_NONE && cfg.allow_temporal_seg;
    if temporal_codable {
        let mut alt_ip = main_ip.clone();
        alt_ip.segmentation_temporal_update = true;
        let mut alt_params = params.clone();
        alt_params.inter = Some(alt_ip);
        let (alt_payloads, alt_cdfs, alt_state) =
            emit_tiles(&trees, &alt_params, &|| frame_start_cdfs.clone(), None)?;
        let alt_body = assemble(&alt_payloads)?;
        if alt_body.len() < tile_bytes.len() {
            seg_temporal_elected = true;
            tile_payloads = alt_payloads;
            tile_bytes = alt_body;
            all_cdfs = alt_cdfs;
            state = alt_state;
        }
    }
    // The header codes the elected arm (`update_map`/`update_data`
    // are already 1 on every segmented frame).
    if let Some(sp) = fh.segmentation_params.as_mut() {
        sp.temporal_update = seg_temporal_elected;
    }

    // r424 — §5.9.2 `primary_ref_frame` election by EXACT realized
    // bytes: the main pass searched and wrote under the config's
    // primary reference; each alternative candidate replays the
    // identical committed trees from its own §8.3.1 frame-start CDF
    // state (§6.8.21 `load_cdfs` of the candidate's carried slot, or
    // the per-frame defaults for the `PRIMARY_REF_NONE` candidate)
    // and re-prices the header (the 3-bit ordinal is constant; the
    // §5.9.24 subexp recentering against the candidate's
    // `PrevGmParams` is not). Every candidate decodes to the SAME
    // reconstruction — the trees carry all modes and coefficients —
    // so the election is purely rate, and the smallest header + tile
    // total wins.
    let mut prev_gm_for_header: Option<[[i32; 6]; TOTAL_REFS_PER_FRAME]> =
        if fh.primary_ref_frame != PRIMARY_REF_NONE {
            cfg.primary_carry.map(|c| c.gm_params)
        } else {
            None
        };
    if !cfg.alt_primaries.is_empty() {
        // The segmented temporal-update election above and this
        // election both swap the tile — combining them would need a
        // per-candidate seg replay matrix nobody codes yet (the
        // pyramid drivers that offer alternatives never segment).
        if temporal_codable {
            return Err(Error::PartitionWalkOutOfRange);
        }
        let header_len = |ord: u8, prev: Option<&[[i32; 6]; TOTAL_REFS_PER_FRAME]>| -> usize {
            let mut fh_c = fh.clone();
            fh_c.primary_ref_frame = ord;
            let mut bw = crate::encoder::bitwriter::BitWriter::new();
            crate::encoder::frame_obu::encode_uncompressed_header_with_prev_gm(
                &mut bw, &fh_c, seq, prev,
            );
            bw.byte_align();
            bw.finish().len()
        };
        let mut best_total =
            header_len(fh.primary_ref_frame, prev_gm_for_header.as_ref()) + tile_bytes.len();
        #[allow(clippy::type_complexity)]
        let mut best: Option<(
            u8,
            Vec<Vec<u8>>,
            Vec<u8>,
            Vec<Box<TileCdfContext>>,
            PartitionSyntaxWriter,
            Option<[[i32; 6]; TOTAL_REFS_PER_FRAME]>,
        )> = None;
        for (ord, carry_opt) in &cfg.alt_primaries {
            if *ord != PRIMARY_REF_NONE
                && (usize::from(*ord) >= REFS_PER_FRAME || carry_opt.is_none())
            {
                return Err(Error::PartitionWalkOutOfRange);
            }
            let cand_start = || -> Box<TileCdfContext> {
                match carry_opt {
                    Some(carry) if *ord != PRIMARY_REF_NONE => {
                        let mut loaded = carry.cdfs.clone();
                        loaded.zero_counts();
                        loaded
                    }
                    _ => TileCdfContext::boxed_for_q(base_q_idx),
                }
            };
            let (cand_payloads, cand_cdfs, cand_state) =
                emit_tiles(&trees, &params, &cand_start, None)?;
            let cand_body = assemble(&cand_payloads)?;
            let cand_prev = if *ord != PRIMARY_REF_NONE {
                carry_opt.map(|c| c.gm_params)
            } else {
                None
            };
            let total = header_len(*ord, cand_prev.as_ref()) + cand_body.len();
            if total < best_total {
                best_total = total;
                best = Some((
                    *ord,
                    cand_payloads,
                    cand_body,
                    cand_cdfs,
                    cand_state,
                    cand_prev,
                ));
            }
        }
        if let Some((ord, e_payloads, e_body, e_cdfs, e_state, e_prev)) = best {
            fh.primary_ref_frame = ord;
            tile_payloads = e_payloads;
            tile_bytes = e_body;
            all_cdfs = e_cdfs;
            state = e_state;
            prev_gm_for_header = e_prev;
        }
    }

    // r436 — §6.8.14 `context_update_tile_id` DONOR election by
    // EXACT realized bytes: the PRIMARY frame's header names which of
    // its tiles donates the §8.4 frame-end CDF state this frame's
    // §8.3.1 chain loads (§6.8.21 `load_cdfs`). The main pass
    // searched and wrote under the committed tile-0 donation
    // (`primary_carry.cdfs`); when the carry offers the full donor
    // set and the main primary reference survived the r424 ordinal
    // election, replay the identical committed trees from EACH other
    // tile's frame-end state and keep the start state realizing the
    // smallest assembled §5.11.1 body. THIS frame's header is
    // donor-invariant (the field lives in the PRIMARY frame's
    // header, fixed-width `f(n)` — even its byte length cannot
    // move), and every candidate decodes to the identical
    // reconstruction, so the election is purely rate; the caller
    // patches the primary frame's already-emitted field to the
    // elected id and fixes the stored carry.
    // r439 — the donor election follows the ELECTED primary: when the
    // r424 ordinal election committed an ALT candidate (the pyramid's
    // nearest-backward anchor), that carry's donor set is the one
    // this frame's §8.3.1 chain loads from, so the replay candidates
    // come from IT (the caller patches THAT frame's field). The
    // GOP / ladder / SVC drivers only ever offer `PRIMARY_REF_NONE`
    // as the alternative, so their arm is unchanged.
    let donor_src: Option<&RefSlotCarry> = if fh.primary_ref_frame == PRIMARY_REF_NONE {
        None
    } else if fh.primary_ref_frame == cfg.primary_ref_frame {
        cfg.primary_carry
    } else {
        cfg.alt_primaries
            .iter()
            .find(|(o, _)| *o == fh.primary_ref_frame)
            .and_then(|(_, c)| *c)
    };
    let mut donor_elected: Option<u32> = None;
    if cfg.elect_donor
        && let Some(pc) = donor_src
        && pc.donor_cdfs.len() > 1
    {
        // Replay under the ELECTED params (hp updated
        // `params.inter` in place; the temporal-seg arm
        // swapped the tile without touching `params`, so
        // mirror its flag here — same doctrine as the CDEF
        // re-emission below).
        let mut d_params = params.clone();
        if let Some(ip) = d_params.inter.as_mut() {
            ip.segmentation_temporal_update = seg_temporal_elected;
        }
        for (tid, cand) in pc.donor_cdfs.iter().enumerate().skip(1) {
            let cand_start = || -> Box<TileCdfContext> {
                let mut loaded = cand.clone();
                loaded.zero_counts();
                loaded
            };
            let (cand_payloads, cand_all, cand_state) =
                emit_tiles(&trees, &d_params, &cand_start, None)?;
            let cand_body = assemble(&cand_payloads)?;
            if cand_body.len() < tile_bytes.len() {
                donor_elected = Some(tid as u32);
                tile_payloads = cand_payloads;
                tile_bytes = cand_body;
                all_cdfs = cand_all;
                state = cand_state;
            }
        }
    }

    // r428/r429 — §5.9.19/§7.15 CDEF election: the committed
    // reconstruction (deblock levels are 0 on every header this
    // encoder emits, so it IS the §7.15 input) is filtered through
    // the decoder's own driver over the write mirror's committed
    // `cdef_idx[]` / `Skips[]` grids, a bounded strength search
    // scores each candidate against the SOURCE, and a winner that
    // beats the unfiltered frame under `D + λ·R` lands in the header
    // and in the reconstruction — the §7.20 reference store the
    // decoder will hold.
    // r429 extends the r428 frame-level arm (`cdef_bits = 0`, zero
    // tile bits) to per-64×64 strength ids: when the per-unit arm
    // wins, the tile is RE-EMITTED from the committed trees with the
    // §5.11.56 `L(cdef_bits)` literals stamped — from the ELECTED
    // frame-start CDF state (hp / temporal-seg / primary-ref
    // elections above all replay from it) and the ELECTED params, so
    // only the equiprobable literals move the coder.
    // HARD gate on exactness-demand / auto-lossless frames: §7.15
    // filters every non-skip 8×8 block regardless of its segment, so
    // an elected strength would break the demanded regions'
    // pixel-exactness contract even when the frame-total SSD improves.
    // r436 — SEGMENTED frames join the arm (the r428 scope gate is
    // lifted): §7.15 is segment-agnostic apart from the Skips grid,
    // the r423 temporal segment-map election replays the committed
    // trees (segment ids are carried state, not pixels — a filtered
    // reference cannot desync it), and the whole pairing is pinned
    // bit-exact against independent decoders.
    // r429 — the elected frame-start CDF state, rebuilt on demand for
    // the CDEF / LR tile re-emissions: the primary-ref election may
    // have swapped the ordinal — reproduce its §8.3.1 start state
    // exactly as the candidate loop did (§6.8.21 `load_cdfs` of the
    // carried slot, or the per-frame defaults).
    let start_cdfs_for = |ord: u8| -> Box<TileCdfContext> {
        // r436 — a donor election supersedes the main start state
        // (r439: it fires on the ELECTED primary's carry — main or
        // alt — so the donation is read from `donor_src`).
        if let (Some(t), Some(pc)) = (donor_elected, donor_src) {
            let mut loaded = pc.donor_cdfs[t as usize].clone();
            loaded.zero_counts();
            return loaded;
        }
        if ord == cfg.primary_ref_frame {
            frame_start_cdfs.clone()
        } else {
            match cfg
                .alt_primaries
                .iter()
                .find(|(o, _)| *o == ord)
                .and_then(|(_, c)| *c)
            {
                Some(carry) => {
                    let mut loaded = carry.cdfs.clone();
                    loaded.zero_counts();
                    loaded
                }
                None => TileCdfContext::boxed_for_q(base_q_idx),
            }
        }
    };
    // r429 — loop restoration needs the PRE-CDEF reconstruction
    // (§7.17 reads `CurrFrame` at stripe boundaries): snapshot before
    // the CDEF election below overwrites it.
    // r436 — SEGMENTED frames join this arm too (the last in-loop
    // pairing): §7.17 is segment-agnostic, the unit fits run on the
    // committed reconstruction, and the tile re-emission replays the
    // committed trees (segment ids included) with the §5.11.57
    // interleave — the pairing is pinned bit-exact against
    // independent decoders alongside the CDEF one.
    let lr_armed = cfg.lr
        && !lossless
        && seq.enable_restoration
        && cfg.exact_mask.is_none()
        && !cfg.auto_lossless;
    let pre_cdef: Option<(Vec<u16>, Vec<u16>, Vec<u16>)> =
        lr_armed.then(|| (recon.y.clone(), recon.u.clone(), recon.v.clone()));
    let mut committed_cdef_bits: u32 = 0;
    let mut cdef_elected = false;
    if cfg.cdef
        && !lossless
        && seq.enable_cdef
        && cfg.exact_mask.is_none()
        && !cfg.auto_lossless
        && let Some(election) =
            crate::encoder::cdef_elect::elect_cdef(&crate::encoder::cdef_elect::CdefElectInput {
                mirror: state.mirror(),
                input,
                recon_y: &recon.y,
                recon_u: &recon.u,
                recon_v: &recon.v,
                width,
                height,
                chroma_w,
                chroma_h,
                bit_depth,
                subsampling_x: ssx,
                subsampling_y: ssy,
                num_planes,
                lambda: crate::encoder::key_frame::lambda_for(&recon.qp),
                max_bits: if cfg.cdef_units { 3 } else { 0 },
                fast: if cfg.limits.bounded && cfg.limits.cdef == Some(true) {
                    Some((0, 3))
                } else {
                    None
                },
                threads: if cfg.limits.bounded {
                    cfg.limits.threads
                } else {
                    1
                },
            })
    {
        let lambda = crate::encoder::key_frame::lambda_for(&recon.qp);
        let cdef_header_len = |cdef_params: &crate::uncompressed_header_tail::CdefParams| {
            let mut fh_c = fh.clone();
            fh_c.cdef_params = Some(*cdef_params);
            let mut bw = crate::encoder::bitwriter::BitWriter::new();
            crate::encoder::frame_obu::encode_uncompressed_header_with_prev_gm(
                &mut bw,
                &fh_c,
                seq,
                prev_gm_for_header.as_ref(),
            );
            bw.byte_align();
            bw.finish().len()
        };
        let adopted: Option<crate::encoder::cdef_elect::CdefPlan>;
        if election.best.params.cdef_bits > 0 {
            let plan = &election.best;
            let elected_ord = fh.primary_ref_frame;
            // The elected params: hp updated `params.inter` in
            // place; the temporal-seg arm swapped the tile without
            // touching `params`, so mirror its flag here.
            let mut re_params = params.clone();
            if let Some(ip) = re_params.inter.as_mut() {
                ip.segmentation_temporal_update = seg_temporal_elected;
            }
            re_params.cdef_bits = u32::from(plan.params.cdef_bits);
            // r431 — `plan.unit_idx` is frame-raster per 64×64
            // unit; the trees ride tile-scan order — map through
            // each tree's superblock origin.
            let sb_cols_frame = mi_cols.div_ceil(16);
            for (tree, &(sb_r, sb_c)) in trees.iter_mut().zip(flat_sb.iter()) {
                let k = ((sb_r / 16) * sb_cols_frame + (sb_c / 16)) as usize;
                tree.stamp_cdef_idx(plan.unit_idx[k].max(0));
            }
            let (re_payloads, re_cdfs, re_state) =
                emit_tiles(&trees, &re_params, &|| start_cdfs_for(elected_ord), None)?;
            let re_body = assemble(&re_payloads)?;
            // Exact-bytes settlement: per-unit vs the fallback arm
            // (frame-level when it beats unfiltered, else the
            // unfiltered default header) on the SAME `D + λ·R`
            // scale the leaf ladders use.
            let unit_score = plan.d * 256
                + lambda * 8 * 256 * ((cdef_header_len(&plan.params) + re_body.len()) as u64);
            let (fb_d, fb_hdr) = match &election.frame_level {
                Some(p) => (p.d, cdef_header_len(&p.params)),
                None => (
                    election.base_d,
                    cdef_header_len(
                        fh.cdef_params
                            .as_ref()
                            .expect("lossy inter header carries cdef params"),
                    ),
                ),
            };
            let fb_score = fb_d * 256 + lambda * 8 * 256 * ((fb_hdr + tile_bytes.len()) as u64);
            if unit_score < fb_score {
                tile_payloads = re_payloads;
                tile_bytes = re_body;
                all_cdfs = re_cdfs;
                state = re_state;
                committed_cdef_bits = u32::from(plan.params.cdef_bits);
                debug_assert!(
                    {
                        let grid = state.mirror().cdef_idx();
                        let sb_cols_dbg = mi_cols.div_ceil(16);
                        plan.unit_idx.iter().enumerate().all(|(k, &idx)| {
                            let (ur, uc) = (k as u32 / sb_cols_dbg, k as u32 % sb_cols_dbg);
                            grid[((ur * 16) * mi_cols + uc * 16) as usize] == idx
                        })
                    },
                    "re-emitted cdef_idx grid diverged from the elected plan"
                );
                adopted = Some(election.best);
            } else {
                // The per-unit arm lost the settlement: the
                // original tile stands. Re-stamp the trees to id
                // 0 — a later re-emission (the LR election)
                // replays them at `cdef_bits = 0`, whose §5.11.56
                // range check rejects any stamped id > 0.
                for tree in trees.iter_mut() {
                    tree.stamp_cdef_idx(0);
                }
                adopted = election.frame_level;
            }
        } else {
            adopted = Some(election.best);
        }
        if let Some(plan) = adopted {
            crate::encoder::cdef_elect::apply_cdef_plan(
                state.mirror(),
                &plan,
                input,
                &mut recon.y,
                &mut recon.u,
                &mut recon.v,
                width,
                height,
                chroma_w,
                chroma_h,
                bit_depth,
                ssx,
                ssy,
                num_planes,
                1,
            );
            fh.cdef_params = Some(plan.params);
            cdef_elected = true;
        }
    }

    // r429 — §5.9.20/§5.11.57/§7.17 loop-restoration election: the
    // LAST in-loop stage runs on the post-CDEF reconstruction. The
    // election fits per-64×64-unit Wiener / self-guided candidates
    // through the decoder's own §7.17 kernels, then the tile is
    // RE-EMITTED with the §5.11.57 `write_lr` interleave (one window
    // per superblock, under the ELECTED frame-start CDF state, params
    // and §5.11.56 CDEF literals of the committed tile) and LR-on vs
    // LR-off settles on EXACT realized bytes. On adoption the plan is
    // applied through the §7.17 frame driver — the §7.20 reference
    // store the following frames predict from is the RESTORED frame,
    // exactly like the decoder's.
    // r456 — §7.4 steps 3-4 / §7.16 on the superres inter arm: upscale
    // the post-CDEF reconstruction (and the pre-CDEF snapshot §7.17
    // reads across stripe boundaries) to the upscaled extent through
    // the decoder's OWN driver, BETWEEN the CDEF and LR elections —
    // exactly the KEY arm's order. From here on the recon planes (the
    // §7.20 reference payload) live at the upscaled extent.
    let mut pre_cdef = pre_cdef;
    let (lr_w, lr_chroma_w, lr_src): (usize, usize, &YuvFrame) =
        if let Some((up_w, _)) = cfg.superres {
            let np = usize::from(num_planes);
            let upscale = |y: &[u16], u: &[u16], v: &[u16]| {
                crate::encoder::superres_elect::upscale_recon(
                    [y, u, v],
                    width as u32,
                    height as u32,
                    up_w,
                    mi_cols,
                    bit_depth,
                    ssx,
                    ssy,
                    np,
                )
            };
            let (uy, uu, uv) = upscale(&recon.y, &recon.u, &recon.v)?;
            recon.y = uy;
            recon.u = uu;
            recon.v = uv;
            if let Some(pc) = pre_cdef.as_mut() {
                let (py, pu, pv) = upscale(&pc.0, &pc.1, &pc.2)?;
                *pc = (py, pu, pv);
            }
            let src = cfg.superres_source.ok_or(Error::PartitionWalkOutOfRange)?;
            (
                up_w as usize,
                ((up_w + u32::from(ssx)) >> ssx) as usize,
                src,
            )
        } else {
            (width, chroma_w, input)
        };
    // r487 — the §7.17 geometry runs on the coded extent (the
    // upscaled one on the superres arm, which is always on the grid).
    let lr_frame_w = if cfg.superres.is_some() {
        lr_w
    } else {
        coded_w as usize
    };
    let mut lr_elected = false;
    if let Some((pcy, pcu, pcv)) = pre_cdef.as_ref() {
        let price_cdfs = start_cdfs_for(fh.primary_ref_frame);
        let lambda = crate::encoder::key_frame::lambda_for(&recon.qp);
        let lr_header_len = |lrp: &crate::uncompressed_header_tail::LrParams| {
            let mut fh_c = fh.clone();
            fh_c.lr_params = Some(*lrp);
            let mut bw = crate::encoder::bitwriter::BitWriter::new();
            crate::encoder::frame_obu::encode_uncompressed_header_with_prev_gm(
                &mut bw,
                &fh_c,
                seq,
                prev_gm_for_header.as_ref(),
            );
            bw.byte_align();
            bw.finish().len()
        };
        let off_hdr = lr_header_len(
            fh.lr_params
                .as_ref()
                .expect("lossy inter header carries lr_params"),
        );
        // r460 — the §5.9.20 unit-size ladder (64 / 128 / 256-sample
        // units; see the KEY driver): every rung a complete election
        // + re-emission, the frame keeping the best exact score
        // against the unfiltered arm.
        type LrCand = (
            crate::encoder::lr_elect::LrPlan,
            Vec<Vec<u8>>,
            Vec<u8>,
            Vec<Box<TileCdfContext>>,
            PartitionSyntaxWriter,
            u64,
        );
        let mut best_lr: Option<LrCand> = None;
        let mut off_score: Option<u64> = None;
        let min_shift: u8 = if seq.use_128x128_superblock { 1 } else { 0 };
        for unit_shift in min_shift..=2u8 {
            let Some(plan) =
                crate::encoder::lr_elect::elect_lr(&crate::encoder::lr_elect::LrElectInput {
                    input: lr_src,
                    curr_y: crate::encoder::lr_elect::LrCurr::Full(pcy),
                    curr_u: crate::encoder::lr_elect::LrCurr::Full(pcu),
                    curr_v: crate::encoder::lr_elect::LrCurr::Full(pcv),
                    cdef_y: &recon.y,
                    cdef_u: &recon.u,
                    cdef_v: &recon.v,
                    width: lr_w,
                    height,
                    chroma_w: lr_chroma_w,
                    chroma_h,
                    bit_depth,
                    subsampling_x: ssx,
                    subsampling_y: ssy,
                    num_planes,
                    mi_rows,
                    mi_cols,
                    lambda,
                    price_cdfs: &price_cdfs,
                    disable_cdf_update: fh.disable_cdf_update,
                    frame_width: lr_frame_w,
                    frame_height: coded_h as usize,
                    sgr_step: 1,
                    unit_shift,
                    use_superres: cfg.superres.is_some(),
                    superres_denom: cfg
                        .superres
                        .map_or(crate::frame_header::SUPERRES_NUM, |(_, d)| d),
                    threads: 1,
                    wiener_rounds: 2,
                })
            else {
                continue;
            };
            let mut re_params = params.clone();
            if let Some(ip) = re_params.inter.as_mut() {
                ip.segmentation_temporal_update = seg_temporal_elected;
            }
            re_params.cdef_bits = committed_cdef_bits;
            let elected_ord = fh.primary_ref_frame;
            let re_out = emit_tiles(
                &trees,
                &re_params,
                &|| start_cdfs_for(elected_ord),
                Some(&plan),
            );
            let Ok((re_payloads, re_cdfs, re_state)) = re_out else {
                continue;
            };
            let re_body = assemble(&re_payloads)?;
            let on_score = plan.d * 256
                + lambda * 8 * 256 * ((lr_header_len(&plan.header) + re_body.len()) as u64);
            let off = *off_score.get_or_insert(
                plan.d_pre * 256 + lambda * 8 * 256 * ((off_hdr + tile_bytes.len()) as u64),
            );
            if on_score < off && best_lr.as_ref().is_none_or(|b| on_score < b.5) {
                best_lr = Some((plan, re_payloads, re_body, re_cdfs, re_state, on_score));
            }
        }
        if let Some((plan, re_payloads, re_body, re_cdfs, re_state, _)) = best_lr {
            tile_payloads = re_payloads;
            tile_bytes = re_body;
            all_cdfs = re_cdfs;
            state = re_state;
            let applied_d = crate::encoder::lr_elect::apply_lr_plan(
                &plan,
                lr_src,
                crate::encoder::lr_elect::LrCurr::Full(pcy),
                crate::encoder::lr_elect::LrCurr::Full(pcu),
                crate::encoder::lr_elect::LrCurr::Full(pcv),
                &mut recon.y,
                &mut recon.u,
                &mut recon.v,
                lr_w,
                height,
                lr_chroma_w,
                chroma_h,
                bit_depth,
                ssx,
                ssy,
                num_planes,
                mi_rows,
                mi_cols,
                lr_frame_w,
                coded_h as usize,
            );
            debug_assert_eq!(
                applied_d, plan.d,
                "applied §7.17 SSD diverged from the elected plan"
            );
            fh.lr_params = Some(plan.header);
            lr_elected = true;
        }
    }

    // §5.11.1 tile-group body — the winning arms' assembly
    // (`tile_bytes`); stamp the REALIZED §6.8.14 `TileSizeBytes` into
    // the header descriptor so the coded `tile_size_bytes_minus_1`
    // matches (the header BIT LENGTH is invariant — a fixed `f(2)` —
    // so the election prices above stay exact).
    ti.tile_size_bytes = crate::encoder::key_frame::min_tile_size_bytes(&tile_payloads) as u8;
    fh.tile_info = Some(ti.clone());
    let tile_group_body = tile_bytes;

    // r436 — locate the §5.9.15 `context_update_tile_id` field on
    // the wire for the caller's deferred donor patch: write the
    // header twice (field = 0 vs 1 — legal on every multi-tile
    // layout) and the single differing bit is the field's LSB (the
    // field is fixed-width `f(n)` and no later syntax element
    // depends on its value, so the two writes differ in exactly
    // that bit).
    let ctx_update_span: Option<(u32, u32)> = if ti.tile_cols_log2 + ti.tile_rows_log2 > 0 {
        let write_with = |ctx: u32| -> Vec<u8> {
            let mut fh_c = fh.clone();
            if let Some(t) = fh_c.tile_info.as_mut() {
                t.context_update_tile_id = ctx;
            }
            let mut bw = crate::encoder::bitwriter::BitWriter::new();
            crate::encoder::frame_obu::encode_uncompressed_header_with_prev_gm(
                &mut bw,
                &fh_c,
                seq,
                prev_gm_for_header.as_ref(),
            );
            bw.byte_align();
            bw.finish()
        };
        let a = write_with(0);
        let b = write_with(1);
        debug_assert_eq!(a.len(), b.len(), "f(n) field cannot move the header length");
        let n = ti.tile_cols_log2 + ti.tile_rows_log2;
        let mut lsb: Option<u32> = None;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let d = x ^ y;
            if d != 0 {
                debug_assert!(
                    d.count_ones() == 1 && lsb.is_none(),
                    "exactly one bit distinguishes ctx ids 0 and 1"
                );
                lsb = Some((i as u32) * 8 + (7 - d.trailing_zeros()));
            }
        }
        let lsb = lsb.ok_or(Error::PartitionWalkOutOfRange)?;
        Some((lsb + 1 - n, n))
    } else {
        None
    };

    // Frame packaging. r423: with a primary reference the §5.9.24
    // subexp recentering codes against the carried `SavedGmParams`
    // (§7.21 `load_previous()`), not the setup_past_independence
    // defaults. r433 — two packagings of the SAME header bits + tile
    // payloads: the §5.10 `OBU_FRAME` (header + `byte_alignment()` +
    // tile group), or — when `cfg.tile_groups > 1` — a standalone
    // `OBU_FRAME_HEADER` (§5.3.4 trailing_bits) followed by that many
    // `OBU_TILE_GROUP` OBUs re-framing the whole-frame body into
    // contiguous `tg_start ..= tg_end` slices (§6.10.1).
    let write_fh_bits = |bw: &mut crate::encoder::bitwriter::BitWriter| {
        crate::encoder::frame_obu::encode_uncompressed_header_with_prev_gm(
            bw,
            &fh,
            seq,
            prev_gm_for_header.as_ref(),
        );
    };
    let effective_groups = cfg.tile_groups.clamp(1, num_tiles);
    // r450 — `cfg.tile_spans` forces the split framing on a
    // single-group multi-tile frame so the group can CODE its span
    // (`tile_start_and_end_present_flag = 1`; the §5.10 `OBU_FRAME`
    // packing requires the flag to be 0).
    let spans_split = cfg.tile_spans && effective_groups == 1 && num_tiles > 1;
    let frame_obus: Vec<ObuFrame> = if effective_groups > 1 || spans_split {
        let fh_payload = {
            let mut bw = crate::encoder::bitwriter::BitWriter::new();
            write_fh_bits(&mut bw);
            bw.trailing_bits_to_alignment();
            bw.finish()
        };
        let tg_bodies = if spans_split {
            vec![crate::encoder::tile_group_obu::single_group_with_spans(
                &tile_group_body,
                num_tiles,
                ti.tile_cols_log2,
                ti.tile_rows_log2,
                u32::from(ti.tile_size_bytes),
            )?]
        } else {
            crate::encoder::tile_group_obu::split_whole_frame_body(
                &tile_group_body,
                num_tiles,
                ti.tile_cols_log2,
                ti.tile_rows_log2,
                u32::from(ti.tile_size_bytes),
                effective_groups,
            )?
        };
        let mut obus = vec![ObuFrame::new(ObuType::FrameHeader, fh_payload)];
        obus.extend(
            tg_bodies
                .into_iter()
                .map(|b| ObuFrame::new(ObuType::TileGroup, b)),
        );
        obus
    } else {
        let frame_body = {
            let mut bw = crate::encoder::bitwriter::BitWriter::new();
            write_fh_bits(&mut bw);
            bw.byte_align();
            let mut body = bw.finish();
            body.extend_from_slice(&tile_group_body);
            body
        };
        vec![ObuFrame::new(ObuType::Frame, frame_body)]
    };

    // r413 — §7.19 motion field motion vector storage: filter the
    // committed Mvs[] / RefFrames[] mirror grids down to the §7.20
    // per-slot payload (per cell, the LAST candidate list whose
    // reference lies in the past and whose components sit within
    // REFMVS_LIMIT), exactly like the decode driver does after
    // decoding this frame.
    const REFMVS_LIMIT: i16 = (1 << 12) - 1;
    let cells = (mi_rows as usize) * (mi_cols as usize);
    let mut mf_ref_frames: Vec<i8> = vec![-1; cells];
    let mut mf_mvs: Vec<i16> = vec![0; cells * 2];
    {
        let raw_refs = ictx.mirror.ref_frames();
        let raw_mvs = ictx.mirror.mvs();
        let hint_bits = u32::from(seq.order_hint_bits);
        let by_ref = ictx.ip.order_hints.order_hints_by_ref;
        for cell in 0..cells {
            for list in 0..2usize {
                let r = raw_refs[cell * 2 + list];
                if r > 0 {
                    let dist = crate::inter_pred::get_relative_dist(
                        by_ref[r as usize],
                        fh.order_hint as i32,
                        hint_bits,
                    );
                    if dist < 0 {
                        let mv_row = raw_mvs[(cell * 2 + list) * 2];
                        let mv_col = raw_mvs[(cell * 2 + list) * 2 + 1];
                        if mv_row.abs() <= REFMVS_LIMIT && mv_col.abs() <= REFMVS_LIMIT {
                            mf_ref_frames[cell] = r;
                            mf_mvs[cell * 2] = mv_row;
                            mf_mvs[cell * 2 + 1] = mv_col;
                        }
                    }
                }
            }
        }
    }
    let saved_mf = SavedMotionField {
        mf_mvs,
        mf_ref_frames,
        saved_order_hints: ictx.ip.order_hints.order_hints_by_ref,
        mi_rows,
        mi_cols,
        frame_is_intra: false,
    };

    // r423 — this frame's own §7.20 slot payload for the caller's
    // carry store: the tile's adapted frame-end CDFs (§8.4
    // `save_cdfs` — single tile, `context_update_tile_id = 0`,
    // `disable_frame_end_update_cdf = 0`), the committed
    // `SavedSegmentIds` grid (the write mirror's stamps — identical
    // to the decode walker's by the lockstep argument), and
    // `SavedGmParams` (this frame's decoded GmParams table; identity
    // rows where no model was coded).
    // r436 — the donation is `all_cdfs[ context_update_tile_id ]`
    // (id 0 as emitted; a LATER consumer's donor election may patch
    // the field, in which case the caller swaps `cdfs` for the
    // elected entry of `donor_cdfs`).
    let (cdfs, donor_cdfs) = if cfg.collect_donor_cdfs && all_cdfs.len() > 1 {
        (all_cdfs[ctx_update_id as usize].clone(), all_cdfs)
    } else {
        (all_cdfs.swap_remove(ctx_update_id as usize), Vec::new())
    };
    let carry = RefSlotCarry {
        cdfs,
        segment_ids: state.mirror().segment_ids().to_vec(),
        mi_rows,
        mi_cols,
        gm_params: fh
            .global_motion_params
            .as_ref()
            .map(|g| g.gm_params)
            .unwrap_or_else(crate::uncompressed_header_tail::prev_gm_params_default),
        donor_cdfs,
        ctx_update_span,
    };

    Ok((
        frame_obus,
        GopFrameReconYuv {
            y: recon.y,
            u: recon.u,
            v: recon.v,
        },
        saved_mf,
        carry,
        InterFrameAux {
            seg_temporal: seg_temporal_elected,
            primary_ref: fh.primary_ref_frame,
            hp_mv: hp_elected,
            delta_q: delta_q_elected,
            qm: qm_elected,
            cdef: cdef_elected,
            lr: lr_elected,
            donor_elected,
        },
    ))
}

// ---------------------------------------------------------------------
// §7.11.3 encoder-side prediction context.
// ---------------------------------------------------------------------

/// Driver-side §5.11.5 grid state + reference pixels: the exact inputs
/// [`reconstruct_inter_leaf_at`] (the decode walker's own §5.11.33
/// leaf driver) consumes, so the encoder's prediction is
/// bit-identical to the decoder's by construction.
///
/// Only the current leaf's own footprint is ever read back on the
/// r411 configuration (no OBMC / warp / compound neighbour reads and
/// no sub-8×8 inter leaves), so trial rollbacks need not restore the
/// grids — the winning candidate re-stamps its footprint before
/// predicting.
///
/// r412 adds [`PSearchCtx::mirror`]: a full [`PartitionWalker`] the
/// RD search stamps with each COMMITTED leaf (via
/// [`PSearchCtx::stamp_leaf`], the same
/// `stamp_encoder_block_syntax` values the write pass stamps) so the
/// §7.10.2 `find_mv_stack` scan can run at SEARCH time with exactly
/// the state the write-pass mirror will hold at that leaf — the
/// NEARESTMV / NEARMV / drl mode selection depends on it. Trials are
/// rolled back with the rect snapshot pair
/// ([`PartitionWalker::snapshot_encoder_stamp_rect`] /
/// [`PartitionWalker::restore_encoder_stamp_rect`]), mirroring the
/// pixel-plane `save_region` / `restore_region` discipline.
struct PSearchCtx {
    mi_rows: u32,
    mi_cols: u32,
    luma_w: u32,
    /// r487 — the §5.9.5 coded `FrameWidth` / `FrameHeight` (equal to
    /// the plane extent unless the picture is off the 8-sample grid).
    coded_w: u32,
    coded_h: u32,
    /// r456 — per-[`Self::ref_planes`] LUMA extents
    /// (`RefUpscaledWidth` / `RefFrameHeight` per §7.11.3.3); equal to
    /// `(luma_w, luma_h)` off the scaled arms (superres inter frames,
    /// spatial-SVC inter-layer prediction).
    ref_dims: Vec<(u32, u32)>,
    /// r456 — integer-pel SEARCH planes at the CODED extent for
    /// scaled references (`Some` per reference whose extent differs
    /// from the frame's: its luma resampled to the frame's extent):
    /// the coarse SSD walk reads them where it reads
    /// `ref_planes[..][0]` on flat references. A selection aid only —
    /// every candidate that matters is scored through the decoder's
    /// own §7.11.3.3 / §7.11.3.4 kernels.
    search_planes: Vec<Option<Vec<u16>>>,
    /// r427 — stream §5.5.2 `BitDepth` (threads the §7.11.2 /
    /// §7.11.3 clip + rounding parameters of the decoder kernels the
    /// search predicts through).
    bit_depth: u8,
    /// §5.5.2 `subsampling_x` (0 or 1).
    subsampling_x: u8,
    /// §5.5.2 `subsampling_y`.
    subsampling_y: u8,
    /// §5.5.2 `NumPlanes` (1 or 3).
    num_planes: u8,
    /// r415 — the DISTINCT reference reconstructions this frame reads,
    /// widened to the §7.11.3.4 sample type (one entry per distinct
    /// coded frame; [`Self::slot_to_plane`] maps §7.20 slots onto
    /// them).
    ref_planes: Vec<[Vec<u16>; 3]>,
    /// r415 — §7.20 slot → [`Self::ref_planes`] index. Slots never
    /// resolved through `ref_frame_idx` may point anywhere (their
    /// content is immaterial but must be sized like a real plane).
    slot_to_plane: [usize; 8],
    /// §5.9.2 `ref_frame_idx[ 0..7 ]` — the header's slot map, fed
    /// verbatim to the decoder's leaf driver.
    ref_frame_idx: [u8; 7],
    /// r415 — the single-reference ladder: each entry is a raw
    /// `RefFrame` ordinal (`LAST_FRAME = 1 ..= ALTREF_FRAME = 7`) the
    /// per-leaf §5.11.24 search trials with its own motion search.
    single_refs: Vec<i8>,
    /// r415 — the compound ladder: `[ fwd, bwd-or-second ]` pairs the
    /// §5.11.25 cascade can code (slot 0 must be the §6.10.24 lower
    /// ordinal); both members must appear in [`Self::single_refs`]
    /// (NEW_NEWMV reuses their searched vectors).
    compound_pairs: Vec<[i8; 2]>,
    // §5.11.5 grids (per mi cell).
    mi_sizes: Vec<usize>,
    is_inters: Vec<u8>,
    ref_frames: Vec<i8>,
    mvs: Vec<i16>,
    interp_filters: Vec<u8>,
    motion_modes: Vec<u8>,
    y_modes: Vec<u8>,
    /// r419 — §5.11.18 per-cell `AvailU` / `AvailL` grids for the
    /// §7.11.3.9 OBMC pass gates and every search-side neighbour
    /// scalar. r431: tile-scoped (`is_inside` of the CURRENT tile
    /// geometry) — rebuilt by [`Self::begin_tile`]; the whole-frame
    /// construction values (`AvailU = MiRow > 0`, `AvailL = MiCol >
    /// 0`) are the single-tile layout's.
    avail_us: Vec<u8>,
    avail_ls: Vec<u8>,
    /// r415 — the §5.11.5 `CompoundTypes[ .. ]` grid (COMPOUND_AVERAGE
    /// initial fill; [`Self::predict_leaf`] stamps each trial's
    /// committed §5.11.29 selection over its footprint); read at
    /// compound leaf origins by the decoder's leaf driver.
    compound_types: Vec<u8>,
    /// r415 — the §5.11.5 wedge / diffwtd side-data grids
    /// (`wedge_index` / `wedge_sign` / `mask_type`), stamped alongside
    /// [`Self::compound_types`].
    wedge_indices: Vec<u8>,
    wedge_signs: Vec<u8>,
    mask_types: Vec<u8>,
    /// r417 — the §5.11.28 inter-intra side-data grids the decoder's
    /// leaf driver reads at an inter-intra origin (`RefFrames[.. ][1]
    /// == INTRA_FRAME`): decoded-twin `InterIntraModes[]` /
    /// `WedgeInterIntras[]` / interintra `WedgeIndices[]` (all-zero
    /// pre-fill; [`Self::predict_leaf`] stamps each trial's committed
    /// selection over its footprint).
    interintra_modes: Vec<u8>,
    wedge_interintras: Vec<u8>,
    interintra_wedge_indices: Vec<u8>,
    /// §7.11.3.8 per-cell `LocalWarpParams[ 0..6 ]` slice
    /// ([`crate::GridWarpContext`] contract; r419 —
    /// [`Self::predict_leaf`] stamps a `Warp` trial's fit at the leaf
    /// origin, the only cell the leaf driver reads).
    local_warp: Vec<i32>,
    /// r419 — §7.11.3.8 `LocalValid` bit per cell (twin of the decode
    /// walker's grid; stamped alongside [`Self::local_warp`]).
    local_warp_valid: Vec<u8>,
    /// Full-plane prediction scratch (`reconstruct_inter_leaf_at`
    /// writes at absolute plane coordinates).
    scratch: [Vec<u16>; 3],
    gm_types: [u8; 8],
    gm_flat: [i32; 48],
    /// r413 — `OrderHints[ ref ]` per raw `RefFrame` value (feeds the
    /// §7.11.3.15 order-hint context of the decoder's leaf driver;
    /// only the DISTANCE compound arm reads it, but the values track
    /// the real frame hints so the mirror stays derivation-exact).
    ref_hints: [i32; 8],
    /// r413 — `OrderHintBits` / current-frame `OrderHint` twins of
    /// [`Self::ref_hints`] for the leaf driver's order-hint context.
    hint_bits: u32,
    current_hint: i32,
    no_scaled: [bool; 8],
    /// r413 — §5.9.14 SEG_LVL_ALT_Q deltas per segment (empty =
    /// segmentation disabled). Drives the per-leaf segment policy,
    /// the per-segment residual quantiser, and the §5.11.20 `pred`
    /// inheritance on skip leaves.
    seg_alt_q: Vec<i16>,
    /// §5.9.12 `base_q_idx` (the segment-0 quantiser).
    base_q_idx: u8,
    /// r426 — the exactness-demand mask (row-major mi-cell grid;
    /// `None` = no demand). A leaf overlapping a demanded cell is
    /// FORCED onto the lossless segment ([`Self::lossless_seg`]) on
    /// every arm — inter residual, intra fallback, and the skip-mode
    /// admissibility guard — so the demanded region reconstructs
    /// pixel-exact by the WHT chain's bit-exactness.
    exact_mask: Option<Vec<bool>>,
    /// r426 — content-driven election: when `true`, synthetic leaves
    /// OUTSIDE the demand mask additionally trial the lossless
    /// segment against the lossy depth ladder on twin bits +
    /// distortion.
    auto_lossless: bool,
    /// r426 — the lowest segment whose §7.12.2 qindex clamps to 0
    /// (`None` when the table has no lossless segment; the mask and
    /// auto arms are inert then).
    lossless_seg: Option<u8>,
    /// r426 — the three §5.9.14 inter-override features (ladder item
    /// 8); `None` = no feature segments (the pre-r426 shape).
    extras: Option<SegExtras>,
    /// r426 — §5.9.14 `SegIdPreSkip` (1 whenever any override feature
    /// is active): segment ids code BEFORE skip, so skip leaves keep
    /// their own committed segment instead of the §5.11.9 pred.
    seg_id_pre_skip: bool,
    /// r412 — driver-side write-mirror twin for §7.10.2 MV prediction
    /// (see the struct docs). Boxed: the context is built and
    /// returned by value.
    mirror: Box<PartitionWalker>,
    /// The §5.9 inter bundle shared with the write pass — the
    /// `find_mv_stack` argument set.
    ip: SyntaxInterFrameParams,
    /// r428 — the CURRENT superblock's §5.11.13 delta-q plan value in
    /// reduced units (`0` = delta-q off or a no-delta superblock).
    /// Every committed leaf carries it in `reduced_delta_q_index`
    /// (the §5.11.2 lifecycle codes only the FIRST block's value;
    /// full-superblock skip leaves carry 0 — the §5.11.13
    /// short-circuit arm never codes a delta).
    delta_q_units: i32,
    /// r489 — search-effort limits (see [`InterLimits`]).
    limits: InterLimits,
    /// r489 — per reference plane, per mi cell: the integer-pel
    /// vector (`[dy, dx]`, luma samples) the bounded motion search
    /// last settled on for a block covering the cell. Seeds later
    /// searches (a child block starts from its parent's vector, a
    /// neighbour from the block beside it). A search aid only.
    mv_hint: Vec<Vec<[i16; 2]>>,
    /// r489 — luma SSD of the bare prediction the bounded leaf search
    /// committed (before the residual): the partition walk's
    /// intra-trial gate.
    last_pred_ssd: u64,
}

impl PSearchCtx {
    /// r412 two-slot P-frame configuration: LAST = `prev`, GOLDEN =
    /// `prevprev`, ladder `{ LAST, GOLDEN }` singles + the one
    /// unidirectional compound pair.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn new(
        prev: &GopFrameReconYuv,
        prevprev: &GopFrameReconYuv,
        mi_rows: u32,
        mi_cols: u32,
        width: usize,
        height: usize,
        ip: SyntaxInterFrameParams,
        p_index: u32,
        base_q_idx: u8,
        seg_alt_q: &[i16],
    ) -> Result<Self, Error> {
        let last_slot = (p_index & 1) as usize;
        let golden_slot = ((p_index - 1) & 1) as usize;
        let mut slot_to_plane = [0usize; 8];
        slot_to_plane[golden_slot] = 1;
        let mut ref_frame_idx = [last_slot as u8; 7];
        ref_frame_idx[3] = golden_slot as u8;
        Self::with_refs(
            &[prev, prevprev],
            slot_to_plane,
            ref_frame_idx,
            vec![1, 4],
            vec![[1, 4]],
            mi_rows,
            mi_cols,
            width,
            height,
            (width as u32, height as u32),
            &[(width as u32, height as u32); 2],
            ip,
            base_q_idx,
            seg_alt_q,
            8,
            1,
            1,
            3,
        )
    }

    /// r415 — the general reference configuration: `refs` are the
    /// distinct reference reconstructions, `slot_to_plane` the §7.20
    /// slot map onto them, `ref_frame_idx` the §5.9.2 header slot map,
    /// and `single_refs` / `compound_pairs` the RD ladder (see the
    /// field docs).
    #[allow(clippy::too_many_arguments)]
    fn with_refs(
        refs: &[&GopFrameReconYuv],
        slot_to_plane: [usize; 8],
        ref_frame_idx: [u8; 7],
        single_refs: Vec<i8>,
        compound_pairs: Vec<[i8; 2]>,
        mi_rows: u32,
        mi_cols: u32,
        width: usize,
        height: usize,
        coded: (u32, u32),
        ref_dims: &[(u32, u32)],
        ip: SyntaxInterFrameParams,
        base_q_idx: u8,
        seg_alt_q: &[i16],
        bit_depth: u8,
        subsampling_x: u8,
        subsampling_y: u8,
        num_planes: u8,
    ) -> Result<Self, Error> {
        if refs.is_empty()
            || slot_to_plane.iter().any(|&p| p >= refs.len())
            || single_refs.iter().any(|&r| !(1..=7).contains(&r))
            || compound_pairs.iter().any(|pr| {
                !single_refs.contains(&pr[0]) || !single_refs.contains(&pr[1]) || pr[0] >= pr[1]
            })
        {
            return Err(Error::PartitionWalkOutOfRange);
        }
        let cells = (mi_rows as usize) * (mi_cols as usize);
        // r422 — the §5.9.24 model state comes from the shared inter
        // bundle (identity unless the frame-level election committed
        // a model), so the §7.11.3 warp context of `predict_leaf`
        // sees EXACTLY what the write pass and the decoder see.
        let mut gm_flat = [0i32; 48];
        let mut gm_types_u8 = [GM_TYPE_IDENTITY as u8; 8];
        for r in 0..8 {
            gm_flat[r * 6..r * 6 + 6].copy_from_slice(&ip.gm_params[r]);
            gm_types_u8[r] = ip.gm_type[r] as u8;
        }
        let mut ref_frames = vec![0i8; cells * 2];
        for cell in 0..cells {
            ref_frames[cell * 2] = 0; // INTRA_FRAME pre-fill
            ref_frames[cell * 2 + 1] = -1; // NONE
        }
        let mirror = Box::new(
            PartitionWalker::new(
                mi_rows,
                mi_cols,
                TileGeometry {
                    mi_row_start: 0,
                    mi_row_end: mi_rows,
                    mi_col_start: 0,
                    mi_col_end: mi_cols,
                },
            )
            .ok_or(Error::PartitionWalkOutOfRange)?,
        );
        if ref_dims.len() != refs.len() {
            return Err(Error::PartitionWalkOutOfRange);
        }
        let scaled_of = |plane: usize| -> bool {
            let (rw, rh) = ref_dims[plane];
            crate::encoder::superres_elect::is_scaled(rw, rh, coded.0, coded.1)
        };
        let search_planes: Vec<Option<Vec<u16>>> = refs
            .iter()
            .enumerate()
            .map(|(plane, r)| {
                scaled_of(plane).then(|| {
                    let (rw, rh) = ref_dims[plane];
                    let (rw, rh) = (rw as usize, rh as usize);
                    let (cw, ch) = (coded.0 as usize, coded.1 as usize);
                    let stride = (rw + 7) & !7;
                    if stride == rw && cw == width && ch == height {
                        return crate::encoder::superres_elect::resample_plane_bilinear(
                            &r.y, rw, rh, width, height,
                        );
                    }
                    // r487 — off-grid extents: resample the TRUE
                    // reference extent onto the TRUE coded extent,
                    // then replicate out to the padded search plane.
                    let mut tight = Vec::with_capacity(rw * rh);
                    for y in 0..rh {
                        tight.extend_from_slice(&r.y[y * stride..y * stride + rw]);
                    }
                    let rs = crate::encoder::superres_elect::resample_plane_bilinear(
                        &tight, rw, rh, cw, ch,
                    );
                    let mut out = vec![0u16; width * height];
                    for y in 0..height {
                        let sy = y.min(ch - 1);
                        for x in 0..width {
                            out[y * width + x] = rs[sy * cw + x.min(cw - 1)];
                        }
                    }
                    out
                })
            })
            .collect();
        let mut no_scaled = [false; 8];
        for (slot, flag) in no_scaled.iter_mut().enumerate() {
            *flag = scaled_of(slot_to_plane[slot]);
        }
        Ok(PSearchCtx {
            mi_rows,
            mi_cols,
            luma_w: width as u32,
            coded_w: coded.0,
            coded_h: coded.1,
            ref_dims: ref_dims.to_vec(),
            search_planes,
            bit_depth,
            subsampling_x,
            subsampling_y,
            num_planes,
            ref_planes: refs
                .iter()
                .map(|r| [r.y.clone(), r.u.clone(), r.v.clone()])
                .collect(),
            slot_to_plane,
            ref_frame_idx,
            single_refs,
            compound_pairs,
            mi_sizes: vec![BLOCK_4X4; cells],
            is_inters: vec![0u8; cells],
            ref_frames,
            mvs: vec![0i16; cells * 4],
            interp_filters: vec![EIGHTTAP; cells * 2],
            motion_modes: vec![MOTION_MODE_SIMPLE; cells],
            y_modes: vec![0u8; cells],
            avail_us: {
                let mut v = vec![1u8; cells];
                v[..mi_cols as usize].fill(0);
                v
            },
            avail_ls: {
                let mut v = vec![1u8; cells];
                for r in 0..mi_rows as usize {
                    v[r * mi_cols as usize] = 0;
                }
                v
            },
            compound_types: vec![crate::cdf::COMPOUND_AVERAGE; cells],
            wedge_indices: vec![0u8; cells],
            wedge_signs: vec![0u8; cells],
            mask_types: vec![0u8; cells],
            interintra_modes: vec![0u8; cells],
            wedge_interintras: vec![0u8; cells],
            interintra_wedge_indices: vec![0u8; cells],
            local_warp: vec![0i32; cells * 6],
            local_warp_valid: vec![0u8; cells],
            scratch: {
                let (cw, ch) = if num_planes > 1 {
                    (width >> subsampling_x, height >> subsampling_y)
                } else {
                    (0, 0)
                };
                [
                    vec![0u16; width * height],
                    vec![0u16; cw * ch],
                    vec![0u16; cw * ch],
                ]
            },
            gm_types: gm_types_u8,
            gm_flat,
            ref_hints: {
                let mut h = [0i32; 8];
                h.copy_from_slice(&ip.order_hints.order_hints_by_ref);
                h
            },
            hint_bits: ip.order_hints.order_hint_bits,
            current_hint: ip.order_hints.current_order_hint,
            seg_alt_q: seg_alt_q.to_vec(),
            base_q_idx,
            exact_mask: None,
            auto_lossless: false,
            extras: None,
            seg_id_pre_skip: false,
            lossless_seg: {
                let ll = seg_lossless_array(base_q_idx, seg_alt_q);
                (0..seg_alt_q.len()).find(|&s| ll[s]).map(|s| s as u8)
            },
            no_scaled,
            mirror,
            ip,
            delta_q_units: 0,
            limits: InterLimits::exhaustive(),
            mv_hint: vec![vec![[0i16; 2]; (mi_rows as usize) * (mi_cols as usize)]; refs.len()],
            last_pred_ssd: 0,
        })
    }

    /// r413 — per-leaf segment policy: map the input block's luma
    /// mean-absolute-deviation to a segment index (flat blocks take
    /// segment 0, increasingly textured blocks the higher segments).
    /// Any deterministic rule is conformant — the map is simply what
    /// the encoder codes; this one makes every segment reachable on
    /// textured content.
    fn segment_for_block(&self, input: &YuvFrame, mi_row: u32, mi_col: u32, b_size: usize) -> u8 {
        if self.seg_alt_q.is_empty() {
            return 0;
        }
        // r426 — exactness-demand override: a leaf overlapping the
        // demand mask is FORCED onto the lossless segment (the
        // caller validated the table carries one).
        if let Some(ll) = self.lossless_seg {
            if self.demands_exact(mi_row, mi_col, b_size) {
                return ll;
            }
            if self.exact_mask.is_some() || self.auto_lossless {
                // Region/auto configuration: the activity policy maps
                // non-demanded leaves onto the LOSSY prefix only —
                // lossless coding outside the demand is the r426
                // twin-priced election's call, never the policy's.
                let cap = u64::from(ll.saturating_sub(1));
                let act = self.block_activity(input, mi_row, mi_col, b_size);
                return (act / 6).min(cap) as u8;
            }
        }
        let act = self.block_activity(input, mi_row, mi_col, b_size);
        let mut top = (self.seg_alt_q.len() - 1) as u64;
        // r426 — inter-override feature segments (ladder item 8) are
        // TRIAL-elected, never activity-assigned: their blocks carry
        // forced §5.11.10/§5.11.11/§5.11.23/§5.11.25 derivations the
        // plain residual ladder does not honour. The activity policy
        // maps onto the feature-free prefix only.
        if let Some(x) = self.extras.as_ref() {
            let first_feature = (0..self.seg_alt_q.len())
                .find(|&s| x.ref_frame[s].is_some() || x.skip[s] || x.globalmv[s])
                .unwrap_or(self.seg_alt_q.len());
            top = top.min(first_feature.saturating_sub(1) as u64);
        }
        (act / 6).min(top) as u8
    }

    /// r413 — the activity metric behind [`Self::segment_for_block`]:
    /// the input block's luma mean-absolute-deviation.
    fn block_activity(&self, input: &YuvFrame, mi_row: u32, mi_col: u32, b_size: usize) -> u64 {
        let (bw, bh) = (
            NUM_4X4_BLOCKS_WIDE[b_size] * 4,
            NUM_4X4_BLOCKS_HIGH[b_size] * 4,
        );
        let (row0, col0) = ((mi_row as usize) * 4, (mi_col as usize) * 4);
        let w = input.width as usize;
        let mut sum = 0u64;
        for i in 0..bh {
            for j in 0..bw {
                sum += u64::from(input.y[(row0 + i) * w + (col0 + j)]);
            }
        }
        let n = (bw * bh) as u64;
        let mean = sum / n;
        let mut mad = 0u64;
        for i in 0..bh {
            for j in 0..bw {
                let v = u64::from(input.y[(row0 + i) * w + (col0 + j)]);
                mad += v.abs_diff(mean);
            }
        }
        mad / n
    }

    /// r413 — the quantiser bundle for one segment: §7.12.2
    /// `get_qindex( seg ) = Clip3( 0, 255, base_q_idx + alt_q[ seg ] )`
    /// with the frame's zero per-plane deltas (the encode-side
    /// residual chain quantises at exactly the q-index the §5.11.39
    /// reader will dequantise with).
    ///
    /// r429 BUG FIX — the bundle carries the FRAME's §6.4.1
    /// `BitDepth`, not a hardcoded 8: the §7.12.2 `dc_q` / `ac_q`
    /// lookups, the residual chain's `(1 << BitDepth) - 1` clip and
    /// the [`lambda_for`] `4^(BitDepth-8)` distortion scale are all
    /// depth-keyed, so an 8-bit bundle mis-quantised every non-zero
    /// segment of a 10/12-bit GOP (encoder recon diverged from the
    /// decoder's §7.12.3 dequantisation of the very coefficients it
    /// wrote).
    /// r436 — §5.9.17 pairing: on a delta-q-armed frame the §7.12.2
    /// step-3 branch composes the segment's data on top of the
    /// RUNNING `CurrentQIndex` (the §5.11.13 walk), not `base_q_idx`
    /// — the caller's `frame_qp` carries the superblock's live index,
    /// and the decoder's `get_qindex( 0, segment_id )` will resolve
    /// to exactly this value (baking `base_q_idx + data` here
    /// mis-quantised every non-zero segment of a delta-stepped
    /// superblock: encoder recon diverged from the §7.12.3
    /// dequantisation of the very coefficients it wrote).
    /// r441 — §5.9.12 pairing: the bundle carries the frame's
    /// `using_qmatrix` and THIS segment's §5.9.2 `SegQMLevel[ plane ][
    /// segment_id ]` row (the residual chain reads the bundle's slot
    /// 0, so the segment's own triple is installed uniformly). A
    /// neutral bundle dropped the QM state, so on a QM-elected
    /// segmented frame every non-zero segment quantised through the
    /// flat lattice while the decoder dequantised through the §9.5.3
    /// matrix.
    fn seg_qp(&self, frame_qp: &QuantizerParams, segment_id: u8) -> QuantizerParams {
        if self.seg_alt_q.is_empty() || segment_id == 0 {
            return *frame_qp;
        }
        let base = if frame_qp.delta_q_present {
            i32::from(frame_qp.current_q_index)
        } else {
            i32::from(self.base_q_idx)
        };
        let q = (base + i32::from(self.seg_alt_q[segment_id as usize])).clamp(0, 255) as u8;
        let mut qp = QuantizerParams::neutral(q, frame_qp.bit_depth);
        if frame_qp.using_qmatrix {
            qp.using_qmatrix = true;
            let row = frame_qp.seg_qm_level_for(segment_id);
            for (plane, &lvl) in row.iter().enumerate() {
                qp.seg_qm_level[plane] = [lvl; crate::uncompressed_header_tail::MAX_SEGMENTS];
            }
        }
        qp
    }

    /// r426 — `LosslessArray[ segment_id ]` for this GOP's frames
    /// (see [`seg_lossless_array`]): `true` exactly when the block's
    /// §7.12.2 qindex clamps to 0, flipping the §5.11.15 `TX_4X4` /
    /// §7.13.2.10 WHT leaf semantics for that block.
    fn seg_lossless(&self, segment_id: u8) -> bool {
        let s = segment_id as usize;
        let q = if self.seg_alt_q.is_empty() || s >= self.seg_alt_q.len() {
            i32::from(self.base_q_idx)
        } else {
            (i32::from(self.base_q_idx) + i32::from(self.seg_alt_q[s])).clamp(0, 255)
        };
        q == 0
    }

    /// r426 — synthetic-content detector for the auto-lossless
    /// election: `true` when the input block's luma alphabet is small
    /// (`<= 16` distinct values — flat fills, text glyphs, UI edges,
    /// lightly antialiased text). The bound deliberately exceeds the
    /// §5.11.46 `PALETTE_COLORS = 8` ceiling: at `<= 8` the
    /// screen-content palette already codes the block exactly, so the
    /// lossless segment's unique territory starts where the palette
    /// alphabet ends. Pure gate: it only bounds which leaves PAY for
    /// the extra lossless trial; the election itself is twin bits +
    /// distortion.
    fn synthetic_leaf(&self, input: &YuvFrame, mi_row: u32, mi_col: u32, b_size: usize) -> bool {
        let (bw, bh) = (
            NUM_4X4_BLOCKS_WIDE[b_size] * 4,
            NUM_4X4_BLOCKS_HIGH[b_size] * 4,
        );
        let (row0, col0) = ((mi_row as usize) * 4, (mi_col as usize) * 4);
        let w = input.width as usize;
        let mut seen = [false; 256];
        let mut distinct = 0usize;
        for i in 0..bh {
            for j in 0..bw {
                let v = input.y[(row0 + i) * w + (col0 + j)] as usize;
                if !seen[v] {
                    seen[v] = true;
                    distinct += 1;
                    if distinct > 16 {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// r426 — `true` iff the leaf at `(mi_row, mi_col, b_size)`
    /// overlaps a demanded cell of the exactness mask. Demanded
    /// leaves are forced onto the lossless segment on every arm.
    fn demands_exact(&self, mi_row: u32, mi_col: u32, b_size: usize) -> bool {
        let Some(mask) = self.exact_mask.as_ref() else {
            return false;
        };
        let bh4 = NUM_4X4_BLOCKS_HIGH[b_size] as u32;
        let bw4 = NUM_4X4_BLOCKS_WIDE[b_size] as u32;
        let r1 = (mi_row + bh4).min(self.mi_rows);
        let c1 = (mi_col + bw4).min(self.mi_cols);
        (mi_row..r1).any(|r| (mi_col..c1).any(|c| mask[(r * self.mi_cols + c) as usize]))
    }

    /// r431 — §5.11.2 per-tile re-scope of the WHOLE search context:
    /// the §7.10.2 driver mirror (its own `begin_tile` clears the
    /// above contexts and rebuilds the walk-availability grids) plus
    /// this context's precomputed `AvailU` / `AvailL` grids. Must run
    /// at every tile entry, in lockstep with the write driver's
    /// [`PartitionSyntaxWriter::begin_tile`].
    fn begin_tile(&mut self, geometry: TileGeometry) {
        self.mirror.begin_tile(geometry);
        // r489 — the search hints are tile-local, like every context
        // the tile reads: a tile searched on its own worker starts
        // from the same (empty) hints as in the serial walk.
        for plane in self.mv_hint.iter_mut() {
            plane.fill([0, 0]);
        }
        for r in 0..self.mi_rows {
            for c in 0..self.mi_cols {
                let i = (r * self.mi_cols + c) as usize;
                self.avail_us[i] = u8::from(geometry.is_inside(r as i32 - 1, c as i32));
                self.avail_ls[i] = u8::from(geometry.is_inside(r as i32, c as i32 - 1));
            }
        }
    }

    /// r413 — the §5.11.20 `pred` cascade over the mirror's
    /// `SegmentIds[]` (the value a `skip == 1` leaf inherits with no
    /// bits; must be derived at SEARCH time from exactly the state
    /// the write pass will hold). r431: `AvailU` / `AvailL` are
    /// tile-scoped, like the write side's
    /// [`PartitionSyntaxWriter::segment_pred_ctx`].
    fn segment_pred(&self, mi_row: u32, mi_col: u32) -> u8 {
        let at = |r: i64, c: i64| -> i32 {
            if r < 0 || c < 0 || r >= i64::from(self.mi_rows) || c >= i64::from(self.mi_cols) {
                return -1;
            }
            self.mirror.segment_ids()[(r as u32 * self.mi_cols + c as u32) as usize]
        };
        let cell = (mi_row * self.mi_cols + mi_col) as usize;
        let (avail_u, avail_l) = (self.avail_us[cell] != 0, self.avail_ls[cell] != 0);
        let (r, c) = (i64::from(mi_row), i64::from(mi_col));
        let prev_ul = if avail_u && avail_l {
            at(r - 1, c - 1)
        } else {
            -1
        };
        let prev_u = if avail_u { at(r - 1, c) } else { -1 };
        let prev_l = if avail_l { at(r, c - 1) } else { -1 };
        #[allow(clippy::if_same_then_else)]
        let pred: i32 = if prev_u == -1 {
            if prev_l == -1 { 0 } else { prev_l }
        } else if prev_l == -1 {
            prev_u
        } else if prev_ul == prev_u {
            prev_u
        } else {
            prev_l
        };
        pred as u8
    }

    /// r415 — resolve a raw `RefFrame` ordinal to its
    /// [`Self::ref_planes`] index through the header slot map.
    /// r456 — the luma plane the integer-pel SSD walk reads for
    /// reference plane `plane`: the reference itself on flat frames,
    /// its coded-extent resample on the superres inter arm.
    fn search_luma(&self, plane: usize) -> &[u16] {
        self.search_planes[plane]
            .as_deref()
            .unwrap_or(&self.ref_planes[plane][0])
    }

    fn plane_of_ref(&self, rf: i8) -> usize {
        self.slot_to_plane[self.ref_frame_idx[(rf - 1) as usize] as usize]
    }

    /// §7.10.2 `find_mv_stack( 0 )` against the driver mirror for the
    /// single-reference LAST_FRAME leaf at `(mi_row, mi_col)` — the
    /// argument set is character-for-character the write arm's
    /// (`write_block_syntax_inter_frame` threads the same
    /// [`SyntaxInterFrameParams`] fields), so both scans agree by
    /// construction whenever the two mirrors hold the same grids.
    fn find_stack(
        &self,
        mi_row: u32,
        mi_col: u32,
        b_size: usize,
        ref_frame: [i8; 2],
    ) -> Result<FindMvStackResult, Error> {
        self.mirror.find_mv_stack(
            mi_row,
            mi_col,
            b_size,
            [i32::from(ref_frame[0]), i32::from(ref_frame[1])],
            /* is_compound = */ ref_frame[1] > 0,
            self.ip.use_ref_frame_mvs,
            self.ip.gm_type,
            self.ip.gm_params,
            self.ip.ref_frame_sign_bias,
            self.ip.allow_high_precision_mv,
            self.ip.force_integer_mv,
            &self.ip.motion_field_mvs,
        )
    }

    /// r419 — rect snapshot of every §5.11.5 driver grid (the slices
    /// [`Self::predict_leaf`] / [`Self::stamp_intra_leaf_grids`]
    /// stamp and the decoder's leaf driver reads). The r419 OBMC
    /// neighbour scan reads committed ABOVE/LEFT cells through these
    /// grids, so — like the mirror — losing trials must roll back:
    /// [`build_p_search_tree`] pairs every mirror snapshot/restore
    /// with a driver-grid one.
    fn snapshot_grids_rect(&self, mi_row: u32, mi_col: u32, n4: u32) -> DriverGridSnapshot {
        let r1 = (mi_row + n4).min(self.mi_rows);
        let c1 = (mi_col + n4).min(self.mi_cols);
        let mut cells = Vec::with_capacity(((r1 - mi_row) * (c1 - mi_col)) as usize);
        for rr in mi_row..r1 {
            for cc in mi_col..c1 {
                let cell = (rr * self.mi_cols + cc) as usize;
                cells.push(DriverGridCell {
                    mi_size: self.mi_sizes[cell],
                    is_inter: self.is_inters[cell],
                    ref_frames: [self.ref_frames[cell * 2], self.ref_frames[cell * 2 + 1]],
                    mvs: [
                        self.mvs[cell * 4],
                        self.mvs[cell * 4 + 1],
                        self.mvs[cell * 4 + 2],
                        self.mvs[cell * 4 + 3],
                    ],
                    interp_filters: [
                        self.interp_filters[cell * 2],
                        self.interp_filters[cell * 2 + 1],
                    ],
                    motion_mode: self.motion_modes[cell],
                    y_mode: self.y_modes[cell],
                    compound_type: self.compound_types[cell],
                    wedge_index: self.wedge_indices[cell],
                    wedge_sign: self.wedge_signs[cell],
                    mask_type: self.mask_types[cell],
                    interintra_mode: self.interintra_modes[cell],
                    wedge_interintra: self.wedge_interintras[cell],
                    interintra_wedge_index: self.interintra_wedge_indices[cell],
                    local_warp: {
                        let mut w = [0i32; 6];
                        w.copy_from_slice(&self.local_warp[cell * 6..cell * 6 + 6]);
                        w
                    },
                    local_warp_valid: self.local_warp_valid[cell],
                });
            }
        }
        DriverGridSnapshot {
            mi_row,
            mi_col,
            r1,
            c1,
            cells,
        }
    }

    /// Restore a [`Self::snapshot_grids_rect`] snapshot.
    fn restore_grids_rect(&mut self, snap: &DriverGridSnapshot) {
        let mut it = snap.cells.iter();
        for rr in snap.mi_row..snap.r1 {
            for cc in snap.mi_col..snap.c1 {
                let cell = (rr * self.mi_cols + cc) as usize;
                let s = it.next().expect("snapshot covers the rect");
                self.mi_sizes[cell] = s.mi_size;
                self.is_inters[cell] = s.is_inter;
                self.ref_frames[cell * 2] = s.ref_frames[0];
                self.ref_frames[cell * 2 + 1] = s.ref_frames[1];
                self.mvs[cell * 4..cell * 4 + 4].copy_from_slice(&s.mvs);
                self.interp_filters[cell * 2] = s.interp_filters[0];
                self.interp_filters[cell * 2 + 1] = s.interp_filters[1];
                self.motion_modes[cell] = s.motion_mode;
                self.y_modes[cell] = s.y_mode;
                self.compound_types[cell] = s.compound_type;
                self.wedge_indices[cell] = s.wedge_index;
                self.wedge_signs[cell] = s.wedge_sign;
                self.mask_types[cell] = s.mask_type;
                self.interintra_modes[cell] = s.interintra_mode;
                self.wedge_interintras[cell] = s.wedge_interintra;
                self.interintra_wedge_indices[cell] = s.interintra_wedge_index;
                self.local_warp[cell * 6..cell * 6 + 6].copy_from_slice(&s.local_warp);
                self.local_warp_valid[cell] = s.local_warp_valid;
            }
        }
    }

    /// r419 — the §5.11.27 WARPED_CAUSAL fit for one leaf: the
    /// §7.10.4 `find_warp_samples` scan against the driver mirror
    /// (the identical scan the write pass validates `NumSamples`
    /// with and the decode walker re-runs at its in-walk
    /// `compute_prediction( )` position), the §7.11.3.8
    /// `warp_estimation` least squares, and the §7.11.3.6
    /// `setup_shear` validity check. `Some(params)` iff the scan
    /// found samples AND the fit is shear-valid — the only
    /// configuration where committing `WARPED_CAUSAL` changes the
    /// §7.11.3.1 step-7 prediction.
    fn warp_fit(
        &self,
        mi_row: u32,
        mi_col: u32,
        b_size: usize,
        ref0: i8,
        mv: [[i32; 2]; 2],
    ) -> Option<[i32; 6]> {
        let mut cands: Vec<crate::inter_pred::WarpSampleCand> = Vec::new();
        let ns = self.mirror.find_warp_samples_list(
            mi_row,
            mi_col,
            b_size,
            i32::from(ref0),
            mv,
            &mut cands,
        );
        if ns == 0 {
            return None;
        }
        let lw = crate::inter_pred::warp_estimation(
            &cands,
            mi_row as i32,
            mi_col as i32,
            NUM_4X4_BLOCKS_WIDE[b_size] as i32,
            NUM_4X4_BLOCKS_HIGH[b_size] as i32,
            [mv[0][0] as i16, mv[0][1] as i16],
        );
        if !lw.local_valid {
            return None;
        }
        match crate::inter_pred::setup_shear(lw.local_warp_params) {
            Some(s) if s.warp_valid => Some(lw.local_warp_params),
            _ => None,
        }
    }

    /// r421 — `NumSamples` from the same §7.10.4 `find_warp_samples`
    /// scan [`Self::warp_fit`] runs, without the fit: the §5.11.27
    /// arm-A/arm-B dispatch operand (`num_samples == 0` selects the
    /// `use_obmc` arm even when warp is enabled), needed to price the
    /// motion-mode symbol through the writer's own arm derivation.
    fn warp_num_samples(
        &self,
        mi_row: u32,
        mi_col: u32,
        b_size: usize,
        ref0: i8,
        mv: [[i32; 2]; 2],
    ) -> u32 {
        let mut cands: Vec<crate::inter_pred::WarpSampleCand> = Vec::new();
        self.mirror
            .find_warp_samples_list(mi_row, mi_col, b_size, i32::from(ref0), mv, &mut cands)
    }

    /// Stamp a COMMITTED leaf into the driver mirror with the same
    /// `stamp_encoder_block_syntax` values the write pass stamps for
    /// this leaf (`cdef: None` per the
    /// [`PartitionWalker::snapshot_encoder_stamp_rect`] contract —
    /// the §5.11.56 anchor can land outside the trial rect, and no
    /// §7.10.2 / §8.3.2 read the search performs consults it).
    fn stamp_leaf(
        &mut self,
        block: &SyntaxBlock,
        mi_row: u32,
        mi_col: u32,
        b_size: usize,
        lossless: bool,
    ) {
        use crate::cdf::EncoderBlockSyntaxStamp;
        let tx_pre = if lossless {
            TX_4X4 as u8
        } else {
            MAX_TX_SIZE_RECT[b_size] as u8
        };
        let stamp = match block.inter.as_ref() {
            Some(ib) => EncoderBlockSyntaxStamp {
                mi_row,
                mi_col,
                sub_size: b_size,
                skip: block.skip,
                skip_mode: ib.skip_mode,
                segment_id: block.segment_id,
                is_inter: 1,
                y_mode: ib.y_mode,
                // r417 — the §5.11.28 imperative override the decode
                // walker (and the write pass) stamp: `RefFrame[ 1 ] =
                // INTRA_FRAME` on the `interintra == 1` arm.
                ref_frame: if ib.interintra_mode.is_some() {
                    [
                        ib.ref_frame[0],
                        crate::uncompressed_header_tail::INTRA_FRAME as i8,
                    ]
                } else {
                    ib.ref_frame
                },
                mv: ib.mv[0],
                mv2: ib.mv[1],
                interp_filter: ib.interp_filter,
                // r419 — the committed §5.11.27 ordinal (the write
                // pass stamps the identical value).
                motion_mode: ib.motion_mode,
                palette_size_y: 0,
                palette_colors_y: &[],
                palette_size_uv: 0,
                palette_colors_u: &[],
                palette_colors_v: &[],
                cdef: None,
                tx_size: tx_pre,
                // r415 — the SAME §5.11.29 stamp values the write
                // pass commits for this leaf (search mirror and write
                // mirror must observe identical neighbour grids).
                // r416: only the MASKED ordinals set
                // `comp_group_idx = 1`; COMPOUND_DISTANCE stays on
                // the `comp_group_idx = 0` arm with `compound_idx = 0`.
                comp_group_idx: u8::from(
                    ib.ref_frame[1] > 0
                        && ib.skip_mode == 0
                        && matches!(
                            ib.compound_type,
                            crate::inter_pred::COMPOUND_WEDGE | crate::inter_pred::COMPOUND_DIFFWTD
                        ),
                ),
                compound_idx: u8::from(
                    !(ib.ref_frame[1] > 0
                        && ib.skip_mode == 0
                        && ib.compound_type == crate::inter_pred::COMPOUND_DISTANCE),
                ),
                compound_type: if ib.interintra_mode.is_some()
                    || (ib.ref_frame[1] > 0 && ib.skip_mode == 0)
                {
                    // r417 — inter-intra leaves carry the §5.11.29
                    // bit-silent derivation in `ib.compound_type`
                    // (the write pass validates the exact value).
                    ib.compound_type
                } else {
                    crate::inter_pred::COMPOUND_AVERAGE
                },
                wedge_index: ib.wedge_index,
                wedge_sign: ib.wedge_sign,
                mask_type: ib.mask_type,
                // r417 — §5.11.28 side-data stamps (decode-walker
                // grid-fill twins).
                interintra_mode: ib.interintra_mode.unwrap_or(0),
                wedge_interintra: u8::from(
                    ib.interintra_mode.is_some() && ib.wedge_interintra == 1,
                ),
                interintra_wedge_index: ib.interintra_wedge_index,
            },
            None => EncoderBlockSyntaxStamp {
                mi_row,
                mi_col,
                sub_size: b_size,
                skip: block.skip,
                skip_mode: 0,
                segment_id: block.segment_id,
                is_inter: 0,
                y_mode: block.y_mode,
                ref_frame: [0, -1],
                mv: [0, 0],
                mv2: [0, 0],
                interp_filter: [0, 0],
                motion_mode: MOTION_MODE_SIMPLE,
                palette_size_y: block.palette.size_y,
                palette_colors_y: &block.palette.colors_y,
                palette_size_uv: block.palette.size_uv,
                palette_colors_u: &block.palette.colors_u,
                palette_colors_v: &block.palette.colors_v,
                cdef: None,
                tx_size: tx_pre,
                // r415 §5.11.29 compound defaults (AVERAGE, pre-set
                // comp_group_idx/compound_idx, no side data).
                comp_group_idx: 0,
                compound_idx: 1,
                compound_type: crate::inter_pred::COMPOUND_AVERAGE,
                wedge_index: 0,
                wedge_sign: 0,
                mask_type: 0,
                interintra_mode: 0,
                wedge_interintra: 0,
                interintra_wedge_index: 0,
            },
        };
        self.mirror.stamp_encoder_block_syntax(&stamp);
    }

    /// r417 — driver-grid stamps for a committed §5.11.22 INTRA leaf
    /// (the decode walker's intra grid-fill twins). `predict_leaf`
    /// stamps only inter trials, so an intra winner must overwrite
    /// the losing trial's stamps: the §5.11.33 `someUseIntra` scan
    /// reads `RefFrames[ .. ][ 0 ] == INTRA_FRAME` at the
    /// neighbouring 2×2-group cells through THESE grids when a later
    /// sub-8 inter leaf predicts its group chroma.
    fn stamp_intra_leaf_grids(&mut self, mi_row: u32, mi_col: u32, b_size: usize, y_mode: u8) {
        let bw4 = NUM_4X4_BLOCKS_WIDE[b_size] as u32;
        let bh4 = NUM_4X4_BLOCKS_HIGH[b_size] as u32;
        for dr in 0..bh4 {
            let rr = mi_row + dr;
            if rr >= self.mi_rows {
                break;
            }
            for dc in 0..bw4 {
                let cc = mi_col + dc;
                if cc >= self.mi_cols {
                    break;
                }
                let cell = (rr * self.mi_cols + cc) as usize;
                self.mi_sizes[cell] = b_size;
                self.is_inters[cell] = 0;
                // §5.11.22: `RefFrame[ 0 ] = INTRA_FRAME`,
                // `RefFrame[ 1 ] = NONE`.
                self.ref_frames[cell * 2] = 0;
                self.ref_frames[cell * 2 + 1] = -1;
                self.mvs[cell * 4] = 0;
                self.mvs[cell * 4 + 1] = 0;
                self.mvs[cell * 4 + 2] = 0;
                self.mvs[cell * 4 + 3] = 0;
                self.interp_filters[cell * 2] = EIGHTTAP;
                self.interp_filters[cell * 2 + 1] = EIGHTTAP;
                self.motion_modes[cell] = MOTION_MODE_SIMPLE;
                self.y_modes[cell] = y_mode;
                self.compound_types[cell] = crate::inter_pred::COMPOUND_AVERAGE;
                self.wedge_indices[cell] = 0;
                self.wedge_signs[cell] = 0;
                self.mask_types[cell] = 0;
                self.interintra_modes[cell] = 0;
                self.wedge_interintras[cell] = 0;
                self.interintra_wedge_indices[cell] = 0;
            }
        }
    }

    /// Stamp the leaf's §5.11.5 grid footprint (the same values the
    /// write mirror / decode walker stamp), then run the decoder's
    /// §5.11.33 leaf driver into the scratch planes.
    ///
    /// r417 — `ii: Some(_)` selects the §5.11.28 inter-intra arm: the
    /// stamps mirror the decode walker's §5.11.28 imperative override
    /// (`RefFrame[ 1 ] = INTRA_FRAME`, the §5.11.29 bit-silent
    /// `compound_type` derivation, the inter-intra side-data grids),
    /// the §7.11.5-translated intra half is predicted into the
    /// scratch planes FIRST (the §5.11.33 order: `predict_intra`
    /// before `predict_inter`), and the leaf driver's §7.11.3.14
    /// blend consumes it in place. `ref_frame[ 1 ]` must be `-1`
    /// (the §5.11.28 gate requires a single-reference leaf).
    #[allow(clippy::too_many_arguments)]
    fn predict_leaf(
        &mut self,
        mi_row: u32,
        mi_col: u32,
        b_size: usize,
        ref_frame: [i8; 2],
        y_mode: u8,
        mv: [[i32; 2]; 2],
        filter: u8,
        comp: CompoundSel,
        ii: Option<InterIntraTrial<'_>>,
        motion: MotionSel,
    ) -> Result<(), Error> {
        self.predict_leaf_planes(
            mi_row,
            mi_col,
            b_size,
            ref_frame,
            y_mode,
            mv,
            filter,
            comp,
            ii,
            motion,
            usize::MAX,
        )
    }

    /// r489 — [`Self::predict_leaf`] over the first `plane_limit`
    /// planes only (`1` = a luma-only trial: the bounded search scores
    /// its candidates on luma and predicts chroma once, for the
    /// winner). The grid stamps are identical either way.
    #[allow(clippy::too_many_arguments)]
    fn predict_leaf_planes(
        &mut self,
        mi_row: u32,
        mi_col: u32,
        b_size: usize,
        ref_frame: [i8; 2],
        y_mode: u8,
        mv: [[i32; 2]; 2],
        filter: u8,
        comp: CompoundSel,
        ii: Option<InterIntraTrial<'_>>,
        motion: MotionSel,
        plane_limit: usize,
    ) -> Result<(), Error> {
        if ii.is_some() && ref_frame[1] != -1 {
            return Err(Error::PartitionWalkOutOfRange);
        }
        // r419 — §5.11.27: a non-SIMPLE motion mode exists only on a
        // single-reference non-inter-intra leaf.
        if motion != MotionSel::Simple && (ref_frame[1] != -1 || ii.is_some()) {
            return Err(Error::PartitionWalkOutOfRange);
        }
        let bw4 = NUM_4X4_BLOCKS_WIDE[b_size] as u32;
        let bh4 = NUM_4X4_BLOCKS_HIGH[b_size] as u32;
        // §5.11.28 imperative overrides the decode walker stamps on
        // the `interintra == 1` arm: `RefFrame[ 1 ] = INTRA_FRAME`
        // plus the §5.11.29 bit-silent `compound_type` derivation
        // (`wedge_interintra ? COMPOUND_WEDGE : COMPOUND_INTRA`).
        let stamp_rf1: i8 = if ii.is_some() {
            crate::uncompressed_header_tail::INTRA_FRAME as i8
        } else {
            ref_frame[1]
        };
        let stamp_ctype: u8 = match &ii {
            Some(t) if t.wedge.is_some() => crate::inter_pred::COMPOUND_WEDGE,
            Some(_) => crate::inter_pred::COMPOUND_INTRA,
            None => comp.ctype,
        };
        for dr in 0..bh4 {
            let rr = mi_row + dr;
            if rr >= self.mi_rows {
                break;
            }
            for dc in 0..bw4 {
                let cc = mi_col + dc;
                if cc >= self.mi_cols {
                    break;
                }
                let cell = (rr * self.mi_cols + cc) as usize;
                self.mi_sizes[cell] = b_size;
                self.is_inters[cell] = 1;
                self.ref_frames[cell * 2] = ref_frame[0];
                self.ref_frames[cell * 2 + 1] = stamp_rf1;
                self.mvs[cell * 4] = mv[0][0] as i16;
                self.mvs[cell * 4 + 1] = mv[0][1] as i16;
                self.mvs[cell * 4 + 2] = mv[1][0] as i16;
                self.mvs[cell * 4 + 3] = mv[1][1] as i16;
                self.interp_filters[cell * 2] = filter;
                self.interp_filters[cell * 2 + 1] = filter;
                // r419 — the committed §5.11.27 ordinal over the
                // footprint (the decode walker's grid-fill twin).
                self.motion_modes[cell] = motion.ordinal();
                self.y_modes[cell] = y_mode;
                // r415 — §5.11.29 side-data stamps (the decoder's leaf
                // driver dispatches WEDGE / DIFFWTD masks from these).
                self.compound_types[cell] = stamp_ctype;
                self.wedge_indices[cell] = comp.wedge_index;
                self.wedge_signs[cell] = comp.wedge_sign;
                self.mask_types[cell] = comp.mask_type;
                // r417 — §5.11.28 inter-intra side-data stamps (the
                // decode-walker grid-fill twins; all-zero outside the
                // inter-intra arm).
                self.interintra_modes[cell] = ii.as_ref().map_or(0, |t| t.mode);
                self.wedge_interintras[cell] =
                    u8::from(ii.as_ref().is_some_and(|t| t.wedge.is_some()));
                self.interintra_wedge_indices[cell] =
                    ii.as_ref().and_then(|t| t.wedge).unwrap_or(0);
            }
        }

        // r419 — §7.11.3.8 per-cell warp-fit stamps at the leaf
        // origin (the only cell the leaf driver's warp context
        // reads), mirroring the decode walker's in-walk
        // `compute_prediction( )` stamp.
        {
            let origin = (mi_row * self.mi_cols + mi_col) as usize;
            if let MotionSel::Warp(p) = motion {
                self.local_warp[origin * 6..origin * 6 + 6].copy_from_slice(&p);
                self.local_warp_valid[origin] = 1;
            } else {
                self.local_warp[origin * 6..origin * 6 + 6].fill(0);
                self.local_warp_valid[origin] = 0;
            }
        }

        // r417 — §5.11.33 `IsInterIntra` arm, intra half FIRST: run
        // the §7.11.5-translated `predict_intra` into the scratch
        // planes over the whole per-plane block region (av1-spec
        // §5.11.33 line 5146: one call at `(baseX, baseY, log2W,
        // log2H)`), reading reconstructed neighbours from the
        // committed recon — the decode walker's `CurrFrame[ plane ]`
        // twin. The §7.11.3.14 blend below reads it back as `pred1`.
        if let Some(t) = &ii {
            // §5.11.33 `interintra_mode → mode` translation
            // (av1-spec p.82 lines 5142-5145).
            let mode = match t.mode {
                crate::cdf::II_V_PRED => crate::cdf::V_PRED,
                crate::cdf::II_H_PRED => crate::cdf::H_PRED,
                crate::cdf::II_DC_PRED => crate::cdf::DC_PRED,
                _ => crate::cdf::SMOOTH_PRED,
            };
            // §5.11.5 availability (r431: tile-scoped through the
            // precomputed grids); the chroma pair equals the luma
            // pair on every §5.11.28-eligible block (`bw4 >= 2 &&
            // bh4 >= 2` skips the §5.11.5 sub-8 chroma fix-ups).
            let cell = (mi_row * self.mi_cols + mi_col) as usize;
            let avail_u = self.avail_us[cell] != 0;
            let avail_l = self.avail_ls[cell] != 0;
            for plane in 0..usize::from(self.num_planes) {
                let (sub_x, sub_y): (u8, u8) = if plane > 0 {
                    (self.subsampling_x, self.subsampling_y)
                } else {
                    (0, 0)
                };
                let plane_sz =
                    crate::cdf::get_plane_residual_size(b_size, plane as u8, sub_x, sub_y)
                        .ok_or(Error::PartitionWalkOutOfRange)?;
                let w = NUM_4X4_BLOCKS_WIDE[plane_sz] * 4;
                let h = NUM_4X4_BLOCKS_HIGH[plane_sz] * 4;
                let tx_sz = crate::cdf::find_tx_size(w, h).ok_or(Error::PartitionWalkOutOfRange)?;
                let base_x = ((mi_col >> sub_x) * 4) as usize;
                let base_y = ((mi_row >> sub_y) * 4) as usize;
                // §5.11.33 `BlockDecoded[ ]` above-right / below-left
                // reads against the encoder's own §5.11.3 mirror.
                // Provably inert for the four §6.10.27 II modes (DC /
                // V@0 / H@0 / SMOOTH never read the extended
                // neighbour segments), threaded for §7.11.2 fidelity.
                let (have_ar, have_bl) =
                    super::key_frame::tu_corner_avail(&t.neigh.bd, plane, base_x, base_y, w, h);
                let (buf, pw, ph) = t.neigh.plane(plane);
                let read = |yy: u32, xx: u32| -> u16 { buf[(yy as usize) * pw + (xx as usize)] };
                let out = &mut self.scratch[plane];
                // §7.11.2.4 step-4 pre-pass inputs: inert on the II
                // mode set (no directional D-mode reachable — V/H ride
                // the exact-90°/180° copies at `angle_delta == 0`), so
                // the neutral pair matches the decode walker's output
                // sample-for-sample regardless of the sequence's
                // `enable_intra_edge_filter`.
                PartitionWalker::predict_intra_into_u16_plane(
                    &read,
                    out,
                    pw,
                    (pw - 1) as u32,
                    (ph - 1) as u32,
                    base_x as u32,
                    base_y as u32,
                    tx_sz,
                    mode,
                    /* angle_delta = */ 0,
                    self.bit_depth,
                    avail_u,
                    avail_l,
                    have_ar,
                    have_bl,
                    /* enable_intra_edge_filter = */ false,
                    /* filter_type = */ 0,
                    /* filter_intra_mode = */ None,
                );
            }
        }

        // Field-split borrows: the grid views borrow the mode-info
        // vectors immutably while the plane contexts borrow the
        // scratch planes mutably.
        let luma_w = self.luma_w;
        let (coded_w, coded_h) = (self.coded_w, self.coded_h);
        let (mi_rows, mi_cols) = (self.mi_rows, self.mi_cols);
        let slot_to_plane = self.slot_to_plane;
        let ref_frame_idx = self.ref_frame_idx;
        // r427 — format scalars (copied out before the field split).
        let bit_depth = self.bit_depth;
        let (ssx, ssy) = (self.subsampling_x, self.subsampling_y);
        let num_planes = usize::from(self.num_planes).min(plane_limit.max(1));
        let PSearchCtx {
            ref_planes,
            compound_types,
            wedge_indices,
            wedge_signs,
            mask_types,
            interintra_modes,
            wedge_interintras,
            interintra_wedge_indices,
            mi_sizes,
            is_inters,
            ref_frames,
            mvs,
            interp_filters,
            motion_modes,
            y_modes,
            avail_us,
            avail_ls,
            local_warp,
            local_warp_valid,
            scratch,
            gm_types,
            gm_flat,
            ref_hints,
            hint_bits,
            current_hint,
            no_scaled,
            ref_dims,
            ..
        } = &mut *self;

        // §7.20 `FrameStore` views — r415: each slot resolves through
        // `slot_to_plane` to its distinct reference reconstruction
        // (slots outside the mapped roles point at plane 0, never
        // resolved through `ref_frame_idx`). Dimensions are LUMA
        // extents per the r405 contract; strides are plane samples.
        // r456 — the store carries the REFERENCE extents (§7.11.3.3
        // `RefUpscaledWidth` / `RefFrameHeight`); strides are the
        // reference's own plane widths. Off the superres inter arm
        // they coincide with the frame's.
        let store_y = make_store(ref_planes, ref_dims, &slot_to_plane, 0, 0);
        let store_u = make_store(ref_planes, ref_dims, &slot_to_plane, 1, ssx);
        let store_v = make_store(ref_planes, ref_dims, &slot_to_plane, 2, ssx);

        let grid = InterModeInfoGrid {
            mi_sizes,
            is_inters,
            ref_frames,
            mvs,
            interp_filters,
            compound_types,
            wedge_indices,
            wedge_signs,
            mask_types,
            interintra_modes,
            wedge_interintras,
            interintra_wedge_indices,
            order_hint_bits: *hint_bits,
            current_order_hint: *current_hint,
            order_hints_by_ref: ref_hints,
            mi_rows,
            mi_cols,
            bit_depth,
            // §7.11.3.1 step-7 warp context — identity global motion;
            // r419: a `WARPED_CAUSAL` trial carries its §7.11.3.8 fit
            // in the per-cell slices stamped above (SIMPLE / OBMC
            // leaves keep `useWarp = 0`).
            warp: Some(crate::GridWarpContext {
                motion_modes,
                local_warp_params: local_warp,
                local_warp_valid,
                y_modes,
                gm_types,
                gm_params: gm_flat,
                force_integer_mv: false,
                is_scaled: no_scaled,
            }),
            // r419 — §7.11.3.9 OBMC context: an `OBMC` trial routes
            // through the decoder's own neighbour-scan dispatch over
            // the committed grids (the decode frame walk threads the
            // identical trio).
            obmc: Some(crate::GridObmcContext {
                motion_modes,
                avail_u: avail_us,
                avail_l: avail_ls,
            }),
        };
        let [s0, s1, s2] = scratch;
        let mut planes = [
            PlaneReconContext {
                plane: 0,
                subsampling_x: 0,
                subsampling_y: 0,
                frame_store: &store_y,
                frame_width: coded_w,
                frame_height: coded_h,
                curr: s0,
                curr_stride: luma_w as usize,
            },
            PlaneReconContext {
                plane: 1,
                subsampling_x: ssx,
                subsampling_y: ssy,
                frame_store: &store_u,
                frame_width: coded_w,
                frame_height: coded_h,
                curr: s1,
                curr_stride: (luma_w as usize) >> ssx,
            },
            PlaneReconContext {
                plane: 2,
                subsampling_x: ssx,
                subsampling_y: ssy,
                frame_store: &store_v,
                frame_width: coded_w,
                frame_height: coded_h,
                curr: s2,
                curr_stride: (luma_w as usize) >> ssx,
            },
        ];
        reconstruct_inter_leaf_at(
            &grid,
            &ref_frame_idx,
            &mut planes[..num_planes],
            mi_row as usize,
            mi_col as usize,
        )
    }
}

/// One plane's §7.20 `FrameStore` view (r415 general form): slot `s`
/// resolves to `ref_planes[ slot_to_plane[ s ] ][ plane ]` (extents in
/// LUMA samples per the r405 contract, stride in this plane's own
/// samples). Slots outside the frame's mapped roles are never resolved
/// through `ref_frame_idx`, so their content is immaterial.
fn make_store<'a>(
    ref_planes: &'a [[Vec<u16>; 3]],
    ref_dims: &[(u32, u32)],
    slot_to_plane: &[usize; 8],
    plane: usize,
    ssx: u8,
) -> [RefFrameStoreEntry<'a>; 8] {
    core::array::from_fn(|slot| {
        let idx = slot_to_plane[slot];
        let (rw, rh) = ref_dims[idx];
        RefFrameStoreEntry {
            plane: RefSamples::U16(&ref_planes[idx][plane]),
            // r456 — the reference's OWN plane stride and extents
            // (§7.11.3.3 `RefUpscaledWidth` / `RefFrameHeight`).
            // r487 — plane buffers span the reference's mi grid.
            stride: ((((rw + 7) & !7) + u32::from(ssx)) >> ssx) as usize,
            upscaled_width: rw,
            width: rw,
            height: rh,
        }
    })
}

// ---------------------------------------------------------------------
// Motion search + inter leaf encoder.
// ---------------------------------------------------------------------

/// Integer-pel luma motion search: coarse step-4 grid over
/// `±SEARCH_RANGE` then a full `±3` refinement, SSD against the
/// edge-clamped reference (exactly the §7.11.3.4 phase-0 sample
/// fetch), with a small magnitude bias so near-zero vectors win ties.
/// Returns the best vector in 1/8-luma units (a multiple of 8).
/// `bw × bh` are the (possibly rectangular) luma block dimensions.
#[allow(clippy::too_many_arguments)]
fn motion_search_luma(
    input: &YuvFrame,
    ref_y: &[u16],
    width: usize,
    height: usize,
    row0: usize,
    col0: usize,
    bw: usize,
    bh: usize,
) -> [i32; 2] {
    let n = bw.max(bh) as u64;
    let cost_at = |dy: i32, dx: i32| -> u64 {
        let mut ssd = 0u64;
        for i in 0..bh {
            let sy = ((row0 + i) as i32 + dy).clamp(0, height as i32 - 1) as usize;
            for j in 0..bw {
                let sx = ((col0 + j) as i32 + dx).clamp(0, width as i32 - 1) as usize;
                let d = i64::from(input.y[(row0 + i) * width + col0 + j])
                    - i64::from(ref_y[sy * width + sx]);
                ssd += (d * d) as u64;
            }
        }
        ssd + (dy.unsigned_abs() as u64 + dx.unsigned_abs() as u64) * n
    };
    let mut best = (cost_at(0, 0), [0i32, 0]);
    let mut dy = -SEARCH_RANGE;
    while dy <= SEARCH_RANGE {
        let mut dx = -SEARCH_RANGE;
        while dx <= SEARCH_RANGE {
            if !(dy == 0 && dx == 0) {
                let c = cost_at(dy, dx);
                if c < best.0 {
                    best = (c, [dy, dx]);
                }
            }
            dx += 4;
        }
        dy += 4;
    }
    let center = best.1;
    for dy in center[0] - 3..=center[0] + 3 {
        for dx in center[1] - 3..=center[1] + 3 {
            if dy == center[0] && dx == center[1] {
                continue;
            }
            let c = cost_at(dy, dx);
            if c < best.0 {
                best = (c, [dy, dx]);
            }
        }
    }
    [best.1[0] * 8, best.1[1] * 8]
}

/// Sub-pel MV refinement through the decoder's §7.11.3 leaf driver:
/// a half-pel pass (±4 in 1/8 units) then a quarter-pel pass (±2)
/// around the running best — plus, on the r428
/// `allow_high_precision_mv` arm, an eighth-pel pass (±1) — scoring
/// each candidate by luma SSD over the kernel's actual prediction
/// plus a small magnitude bias.
#[allow(clippy::too_many_arguments)]
fn refine_mv_subpel(
    input: &YuvFrame,
    ictx: &mut PSearchCtx,
    mi_r: u32,
    mi_c: u32,
    b_size: usize,
    ref_frame: i8,
    row0: usize,
    col0: usize,
    bw: usize,
    bh: usize,
    width: usize,
    mv_int: [i32; 2],
) -> Result<[i32; 2], Error> {
    let score = |ictx: &mut PSearchCtx, mv: [i32; 2]| -> Result<u64, Error> {
        ictx.predict_leaf(
            mi_r,
            mi_c,
            b_size,
            [ref_frame, -1],
            MODE_NEWMV,
            [mv, [0, 0]],
            EIGHTTAP,
            CompoundSel::AVERAGE,
            None,
            MotionSel::Simple,
        )?;
        let mut ssd = 0u64;
        for i in 0..bh {
            for j in 0..bw {
                let d = i64::from(input.y[(row0 + i) * width + col0 + j])
                    - i64::from(ictx.scratch[0][(row0 + i) * width + col0 + j]);
                ssd += (d * d) as u64;
            }
        }
        Ok(ssd + ((mv[0].unsigned_abs() + mv[1].unsigned_abs()) as u64) * (bw.max(bh) as u64) / 8)
    };
    let mut best = (score(ictx, mv_int)?, mv_int);
    // §5.9.2: quarter-pel components are multiples of 2 in 1/8-luma
    // units; the eighth-pel pass is reachable only under
    // `allow_high_precision_mv = 1`.
    let steps: &[i32] = if ictx.ip.allow_high_precision_mv {
        &[4, 2, 1]
    } else {
        &[4, 2]
    };
    for &step in steps {
        let center = best.1;
        for dy in [-step, 0, step] {
            for dx in [-step, 0, step] {
                if dy == 0 && dx == 0 {
                    continue;
                }
                let cand = [center[0] + dy, center[1] + dx];
                let c = score(ictx, cand)?;
                if c < best.0 {
                    best = (c, cand);
                }
            }
        }
    }
    Ok(best.1)
}

/// Encode one in-frame INTER leaf at `b_size` (`BLOCK_8X8` …
/// `BLOCK_64X64`, plus the r412 rectangular HORZ/VERT halves —
/// `BLOCK_16X8` and larger): motion search, §7.11.3 prediction
/// through the decoder's leaf driver, residual per TU (one
/// `Max_Tx_Size_Rect` luma TU on the lossy arm / the `TX_4X4` grid on
/// the lossless arm; chroma at the §5.11.38 size), `skip = 1` when
/// every TU quantises to zero.
#[allow(clippy::too_many_arguments)]
fn encode_inter_leaf(
    mi_r: u32,
    mi_c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    // r421 — `Some((twin, params))` prices the leaf-level elections
    // (tx-depth ladder, §5.11.10 skip-mode trial) with exact twin
    // bits; `None` keeps the pre-r421 heuristics.
    pricing: Option<(&RateTwin, &SyntaxFrameParams)>,
) -> Result<SyntaxBlock, Error> {
    let leaf = encode_inter_leaf_base(mi_r, mi_c, b_size, input, recon, ictx, pricing)?;
    // r426 — ladder item 8: the §5.9.14 inter-override feature-segment
    // trials (SEG_LVL_SKIP / SEG_LVL_GLOBALMV / SEG_LVL_REF_FRAME)
    // against the fully-searched winner, on >= 8x8 leaves.
    let mut leaf = if ictx.extras.is_some()
        && crate::cdf::block_width(b_size) >= 8
        && crate::cdf::block_height(b_size) >= 8
    {
        seg_extras_trials(mi_r, mi_c, b_size, input, recon, ictx, pricing, leaf)?
    } else {
        leaf
    };
    stamp_delta_q(&mut leaf, b_size, ictx, pricing);
    Ok(leaf)
}

/// r428 — stamp the current superblock's §5.11.13 delta-q plan value
/// into a committed leaf. Only the block the §5.11.2 lifecycle still
/// has PENDING codes the value (the twin fork the leaf is built
/// against carries the authoritative bit — the same fork the block
/// is committed into, so build-time state == write-time state), and
/// a full-superblock skip leaf takes the §5.11.13 short-circuit arm
/// (zero bits — the writer validates the field is 0 there).
fn stamp_delta_q(
    leaf: &mut SyntaxBlock,
    b_size: usize,
    ictx: &PSearchCtx,
    pricing: Option<(&RateTwin, &SyntaxFrameParams)>,
) {
    if ictx.delta_q_units == 0 {
        return;
    }
    let pending = pricing.is_some_and(|(twin, _)| twin.deltas_pending());
    leaf.reduced_delta_q_index = if pending && !(b_size == BLOCK_64X64 && leaf.skip == 1) {
        ictx.delta_q_units
    } else {
        0
    };
}

/// The pre-r426 [`encode_inter_leaf`] body: the fully-searched leaf
/// plus the §5.11.10 skip-mode trial.
#[allow(clippy::too_many_arguments)]
fn encode_inter_leaf_base(
    mi_r: u32,
    mi_c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    pricing: Option<(&RateTwin, &SyntaxFrameParams)>,
) -> Result<SyntaxBlock, Error> {
    let leaf = if ictx.limits.bounded {
        encode_inter_leaf_bounded(mi_r, mi_c, b_size, input, recon, ictx, pricing)?
    } else {
        encode_inter_leaf_modes(mi_r, mi_c, b_size, input, recon, ictx, pricing)?
    };

    // r413 — §5.11.10 skip-mode trial: on a skip-mode frame, every
    // >= 8×8 leaf additionally trials the pure-derivation skip-mode
    // block (COMPOUND_AVERAGE over SkipModeFrame[] = { LAST, GOLDEN }
    // at the compound-stack NEARESTMV pair, EIGHTTAP, `skip = 1`, no
    // residual — ONE §5.11.10 S() total) against the fully-searched
    // leaf. The comparison is exact on both sides: the normal leaf's
    // residual-coded reconstruction vs the skip-mode leaf's bare
    // prediction, each scored `D + λ·R` over all three planes.
    if !ictx.ip.skip_mode_present
        || (ictx.limits.bounded && !ictx.limits.skip_mode_trial)
        || crate::cdf::block_width(b_size) < 8
        || crate::cdf::block_height(b_size) < 8
    {
        return Ok(leaf);
    }
    let sm_ref: [i8; 2] = ictx.ip.skip_mode_frame;
    let stack = ictx.find_stack(mi_r, mi_c, b_size, sm_ref)?;
    let sm_mv = [stack.ref_stack_mv[0][0], stack.ref_stack_mv[0][1]];
    if sm_mv
        .iter()
        .any(|m| m[0].unsigned_abs() >= (1 << 14) || m[1].unsigned_abs() >= (1 << 14))
    {
        return Ok(leaf);
    }
    let bw4 = NUM_4X4_BLOCKS_WIDE[b_size];
    let bh4 = NUM_4X4_BLOCKS_HIGH[b_size];
    let lambda = lambda_for(&recon.qp);
    // r421 — twin-priced or heuristic, one scale per call (heuristic
    // rates scaled by 256 so both run the same comparison with
    // decisions identical to the pre-r421 integer scores).
    let rate_of = |blk: &SyntaxBlock| -> Result<u64, Error> {
        match pricing {
            Some((twin, params)) => twin.price_block(blk, mi_r, mi_c, b_size, params),
            None => Ok(p_leaf_rate(blk) * 256),
        }
    };
    let d_normal = region_distortion_wh(
        recon,
        &crate::encoder::key_frame::SourceView::whole(input),
        mi_r,
        mi_c,
        bw4,
        bh4,
    );
    let score_normal = score256(d_normal, lambda, rate_of(&leaf)?);
    let after_normal = save_region_wh(recon, mi_r, mi_c, bw4, bh4);

    // Predict the skip-mode leaf (re-stamps the grid footprint) and
    // stitch the bare prediction into the recon.
    ictx.predict_leaf(
        mi_r,
        mi_c,
        b_size,
        sm_ref,
        MODE_NEAREST_NEARESTMV,
        sm_mv,
        EIGHTTAP,
        CompoundSel::AVERAGE,
        None,
        MotionSel::Simple,
    )?;
    let (bw, bh) = (bw4 * 4, bh4 * 4);
    let (row0, col0) = ((mi_r as usize) * 4, (mi_c as usize) * 4);
    // r427 — subsampling-derived chroma stitch footprint (empty on
    // the monochrome arm).
    let (crow0, ccol0) = recon.chroma_origin(mi_r, mi_c);
    let (cbw, cbh) = if recon.num_planes > 1 {
        (bw >> recon.subsampling_x, bh >> recon.subsampling_y)
    } else {
        (0, 0)
    };
    let width = recon.width;
    let cw = recon.chroma_w;
    for i in 0..bh {
        for j in 0..bw {
            recon.y[(row0 + i) * width + (col0 + j)] =
                ictx.scratch[0][(row0 + i) * width + (col0 + j)];
        }
    }
    for i in 0..cbh {
        for j in 0..cbw {
            recon.u[(crow0 + i) * cw + (ccol0 + j)] =
                ictx.scratch[1][(crow0 + i) * cw + (ccol0 + j)];
            recon.v[(crow0 + i) * cw + (ccol0 + j)] =
                ictx.scratch[2][(crow0 + i) * cw + (ccol0 + j)];
        }
    }
    tu_bd_stamp(&mut recon.bd, 0, col0, row0, bw, bh);
    if recon.num_planes > 1 {
        tu_bd_stamp(&mut recon.bd, 1, ccol0, crow0, cbw, cbh);
        tu_bd_stamp(&mut recon.bd, 2, ccol0, crow0, cbw, cbh);
    }

    let mut sm_leaf = SyntaxBlock::skip_leaf(0, None);
    // §5.11.19/§5.11.20: skip leaves inherit the segment pred cascade
    // (r426: except under SegIdPreSkip, where the id codes pre-skip —
    // skip-mode blocks then commit segment 0, whose feature slots are
    // empty by the entry validation, keeping §5.11.10 codable).
    sm_leaf.segment_id = if ictx.seg_id_pre_skip {
        0
    } else {
        ictx.segment_pred(mi_r, mi_c)
    };
    sm_leaf.inter = Some(SyntaxInterBlock {
        ref_frame: sm_ref,
        y_mode: MODE_NEAREST_NEARESTMV,
        mv: sm_mv,
        ref_mv_idx: 0,
        interp_filter: [EIGHTTAP; 2],
        skip_mode: 1,
        compound_type: crate::inter_pred::COMPOUND_AVERAGE,
        wedge_index: 0,
        wedge_sign: 0,
        mask_type: 0,
        interintra_mode: None,
        wedge_interintra: 0,
        interintra_wedge_index: 0,
        // §5.11.27 line 1: skip-mode forces SIMPLE with no bits.
        motion_mode: MOTION_MODE_SIMPLE,
    });
    let d_sm = region_distortion_wh(
        recon,
        &crate::encoder::key_frame::SourceView::whole(input),
        mi_r,
        mi_c,
        bw4,
        bh4,
    );
    let score_sm = score256(d_sm, lambda, rate_of(&sm_leaf)?);
    // On a lossless-segment leaf a skip-mode block (which can never
    // code a residual) is only admissible when its bare prediction is
    // already exact — the q = 0 contract is reconstruction == input.
    // r426: the skip-mode leaf's segment is the §5.11.20 `pred`
    // cascade value, so ITS `LosslessArray[]` slot gates the check
    // (on CodedLossless frames every slot is lossless — the pre-r426
    // frame-wide guard falls out as the uniform case); a leaf
    // overlapping the exactness-demand mask takes the same exactness
    // gate regardless of the pred segment.
    let must_be_exact =
        ictx.seg_lossless(sm_leaf.segment_id) || ictx.demands_exact(mi_r, mi_c, b_size);
    if score_sm < score_normal && (!must_be_exact || d_sm == 0) {
        return Ok(sm_leaf);
    }
    // Skip-mode loses: restore the residual-coded reconstruction and
    // re-stamp the winner's grid footprint (predict_leaf writes only
    // the scratch planes, never the recon).
    restore_region(recon, mi_r, mi_c, &after_normal);
    if let Some(ib) = leaf.inter.as_ref() {
        // r417 — an inter-intra winner re-predicts through the same
        // arm (its committed compound_type is the §5.11.29 bit-silent
        // derivation, not a §5.11.29 side-data selection).
        let ii = ib.interintra_mode.map(|m| InterIntraTrial {
            mode: m,
            wedge: (ib.wedge_interintra == 1).then_some(ib.interintra_wedge_index),
            neigh: &*recon,
        });
        let sel = if ib.interintra_mode.is_some() {
            CompoundSel::AVERAGE
        } else {
            CompoundSel {
                ctype: ib.compound_type,
                wedge_index: ib.wedge_index,
                wedge_sign: ib.wedge_sign,
                mask_type: ib.mask_type,
            }
        };
        // r419 — a WARPED_CAUSAL winner re-predicts through the same
        // arm: the §7.11.3.8 fit is a pure function of the mirror
        // state (unchanged since the trial — `stamp_leaf` runs at the
        // caller), so the recomputation is bit-identical.
        let motion = match ib.motion_mode {
            MOTION_MODE_OBMC => MotionSel::Obmc,
            MOTION_MODE_WARPED_CAUSAL => MotionSel::Warp(
                ictx.warp_fit(mi_r, mi_c, b_size, ib.ref_frame[0], ib.mv)
                    .ok_or(Error::PartitionWalkOutOfRange)?,
            ),
            _ => MotionSel::Simple,
        };
        ictx.predict_leaf(
            mi_r,
            mi_c,
            b_size,
            ib.ref_frame,
            ib.y_mode,
            ib.mv,
            ib.interp_filter[0],
            sel,
            ii,
            motion,
        )?;
    }
    Ok(leaf)
}

/// r426 — re-run the committed leaf's prediction arm so the driver
/// grids (and the prediction scratch) hold the WINNER's stamps — the
/// same re-predict discipline as the skip-mode loser path.
fn repredict_leaf_arm(
    mi_r: u32,
    mi_c: u32,
    b_size: usize,
    recon: &ReconState,
    ictx: &mut PSearchCtx,
    leaf: &SyntaxBlock,
) -> Result<(), Error> {
    let Some(ib) = leaf.inter.as_ref() else {
        return Ok(());
    };
    let ii = ib.interintra_mode.map(|m| InterIntraTrial {
        mode: m,
        wedge: (ib.wedge_interintra == 1).then_some(ib.interintra_wedge_index),
        neigh: recon,
    });
    let sel = if ib.interintra_mode.is_some() {
        CompoundSel::AVERAGE
    } else {
        CompoundSel {
            ctype: ib.compound_type,
            wedge_index: ib.wedge_index,
            wedge_sign: ib.wedge_sign,
            mask_type: ib.mask_type,
        }
    };
    let motion = match ib.motion_mode {
        MOTION_MODE_OBMC => MotionSel::Obmc,
        MOTION_MODE_WARPED_CAUSAL => MotionSel::Warp(
            ictx.warp_fit(mi_r, mi_c, b_size, ib.ref_frame[0], ib.mv)
                .ok_or(Error::PartitionWalkOutOfRange)?,
        ),
        _ => MotionSel::Simple,
    };
    ictx.predict_leaf(
        mi_r,
        mi_c,
        b_size,
        ib.ref_frame,
        ib.y_mode,
        ib.mv,
        ib.interp_filter[0],
        sel,
        ii,
        motion,
    )
}

/// r426 — ladder item 8: the §5.9.14 inter-override feature-segment
/// trials against the fully-searched winner, in three arms:
///
/// * **SEG_LVL_REF_FRAME** re-labelling: a single-reference winner
///   whose `RefFrame[ 0 ]` equals the feature data moves onto the
///   feature segment — identical pixels, the §5.11.25 reference bits
///   and the §5.11.20 `is_inter` S() fall bit-silent (elected by
///   exact twin bits; requires the identical §7.12.2 quantiser).
/// * **SEG_LVL_SKIP**: a pure-derivation block (skip = 1 with NO
///   §5.11.11 bit, mode GLOBALMV, `RefFrame = [ LAST, NONE ]`, no
///   residual) — the §5.9.14 static-region form; scored as bare
///   prediction against the winner like the §5.11.10 skip-mode
///   trial.
/// * **SEG_LVL_GLOBALMV**: mode/ref fall bit-silent, the residual
///   still codes at the segment's quantiser through the normal
///   §5.11.34 chain.
///
/// All trials run on `>= 8x8` leaves only and finish by re-running
/// the winner's prediction arm (grid-invariant discipline).
#[allow(clippy::too_many_arguments)]
fn seg_extras_trials(
    mi_r: u32,
    mi_c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    pricing: Option<(&RateTwin, &SyntaxFrameParams)>,
    mut best: SyntaxBlock,
) -> Result<SyntaxBlock, Error> {
    let x = ictx.extras.expect("caller gated on extras");
    let bw4 = NUM_4X4_BLOCKS_WIDE[b_size];
    let bh4 = NUM_4X4_BLOCKS_HIGH[b_size];
    let lambda = lambda_for(&recon.qp);
    let rate_of = |blk: &SyntaxBlock| -> Result<u64, Error> {
        match pricing {
            Some((twin, params)) => twin.price_block(blk, mi_r, mi_c, b_size, params),
            None => Ok(p_leaf_rate(blk) * 256),
        }
    };
    let d_now = region_distortion_wh(
        recon,
        &crate::encoder::key_frame::SourceView::whole(input),
        mi_r,
        mi_c,
        bw4,
        bh4,
    );
    let mut score_best = score256(d_now, lambda, rate_of(&best)?);

    // Arm 1 — SEG_LVL_REF_FRAME re-labelling (no pixel change).
    for (s, rf) in x.ref_frame.iter().enumerate() {
        let Some(rf) = rf else { continue };
        if x.skip[s] || x.globalmv[s] {
            continue;
        }
        let Some(ib) = best.inter.as_ref() else {
            break;
        };
        if ib.skip_mode != 0
            || ib.ref_frame[0] != *rf
            || ib.ref_frame[1] > 0
            || best.segment_id as usize == s
        {
            continue;
        }
        // The residual was quantised at the winner's segment — the
        // re-label is only valid on an identical §7.12.2 qindex.
        if ictx.seg_qp(&recon.qp, s as u8).base_q_idx
            != ictx.seg_qp(&recon.qp, best.segment_id).base_q_idx
        {
            continue;
        }
        let mut alt = best.clone();
        alt.segment_id = s as u8;
        let sc = score256(d_now, lambda, rate_of(&alt)?);
        if sc < score_best {
            score_best = sc;
            best = alt;
        }
    }

    // Arms 2/3 — SEG_LVL_SKIP / SEG_LVL_GLOBALMV prediction trials.
    let mut after_best = save_region_wh(recon, mi_r, mi_c, bw4, bh4);
    for s in 0..crate::uncompressed_header_tail::MAX_SEGMENTS {
        let (is_skip_seg, is_gmv_seg) = (x.skip[s], x.globalmv[s]);
        if !is_skip_seg && !is_gmv_seg {
            continue;
        }
        // §5.11.25 arm 3: RefFrame = [ LAST_FRAME, NONE ]; §5.11.23
        // arm 2: YMode = GLOBALMV; Mv = GlobalMvs[ 0 ] (§7.10.2.1).
        let stack = ictx.find_stack(mi_r, mi_c, b_size, [1, -1])?;
        let gmv = [stack.global_mvs[0], [0, 0]];
        if gmv[0][0].unsigned_abs() >= (1 << 14) || gmv[0][1].unsigned_abs() >= (1 << 14) {
            continue;
        }
        ictx.predict_leaf(
            mi_r,
            mi_c,
            b_size,
            [1, -1],
            MODE_GLOBALMV,
            gmv,
            EIGHTTAP,
            CompoundSel::AVERAGE,
            None,
            MotionSel::Simple,
        )?;
        let trial: SyntaxBlock = if is_skip_seg {
            // Bare-prediction block (skip = 1, no residual) — stitch
            // the scratch prediction into the recon planes.
            let (bw, bh) = (bw4 * 4, bh4 * 4);
            let (row0, col0) = ((mi_r as usize) * 4, (mi_c as usize) * 4);
            // r427 — subsampling-derived chroma stitch footprint.
            let (crow0, ccol0) = recon.chroma_origin(mi_r, mi_c);
            let (cbw, cbh) = if recon.num_planes > 1 {
                (bw >> recon.subsampling_x, bh >> recon.subsampling_y)
            } else {
                (0, 0)
            };
            let width = recon.width;
            let cw = recon.chroma_w;
            for i in 0..bh {
                for j in 0..bw {
                    recon.y[(row0 + i) * width + (col0 + j)] =
                        ictx.scratch[0][(row0 + i) * width + (col0 + j)];
                }
            }
            for i in 0..cbh {
                for j in 0..cbw {
                    recon.u[(crow0 + i) * cw + (ccol0 + j)] =
                        ictx.scratch[1][(crow0 + i) * cw + (ccol0 + j)];
                    recon.v[(crow0 + i) * cw + (ccol0 + j)] =
                        ictx.scratch[2][(crow0 + i) * cw + (ccol0 + j)];
                }
            }
            tu_bd_stamp(&mut recon.bd, 0, col0, row0, bw, bh);
            if recon.num_planes > 1 {
                tu_bd_stamp(&mut recon.bd, 1, ccol0, crow0, cbw, cbh);
                tu_bd_stamp(&mut recon.bd, 2, ccol0, crow0, cbw, cbh);
            }
            let mut l = SyntaxBlock::skip_leaf(0, None);
            l.segment_id = s as u8;
            l.inter = Some(SyntaxInterBlock {
                ref_frame: [1, -1],
                y_mode: MODE_GLOBALMV,
                mv: gmv,
                ref_mv_idx: 0,
                interp_filter: [EIGHTTAP; 2],
                skip_mode: 0,
                compound_type: crate::inter_pred::COMPOUND_AVERAGE,
                wedge_index: 0,
                wedge_sign: 0,
                mask_type: 0,
                interintra_mode: None,
                wedge_interintra: 0,
                interintra_wedge_index: 0,
                motion_mode: MOTION_MODE_SIMPLE,
            });
            l
        } else {
            // SEG_LVL_GLOBALMV — residual-coded at the segment's
            // quantiser, over the SAME §5.11.17 uniform-depth ladder
            // the normal leaf searched (a depth-0-only trial would
            // concede distortion the mode/ref bit savings cannot
            // recoup).
            let seg_qp = ictx.seg_qp(&recon.qp, s as u8);
            let mut max_depth = 0u32;
            let mut t = MAX_TX_SIZE_RECT[b_size];
            while max_depth < MAX_VARTX_DEPTH && t != TX_4X4 {
                t = SPLIT_TX_SIZE[t];
                max_depth += 1;
            }
            let before_trial = save_region_wh(recon, mi_r, mi_c, bw4, bh4);
            let mut inner: Option<(SyntaxBlock, RegionSnapshot, u64)> = None;
            for depth in 0..=max_depth {
                let cand = encode_inter_leaf_residual(
                    mi_r,
                    mi_c,
                    b_size,
                    input,
                    recon,
                    ictx,
                    [1, -1],
                    MODE_GLOBALMV,
                    gmv,
                    0,
                    EIGHTTAP,
                    CompoundSel::AVERAGE,
                    None,
                    MOTION_MODE_SIMPLE,
                    depth,
                    s as u8,
                    &seg_qp,
                    pricing,
                )?;
                let d = region_distortion_wh(
                    recon,
                    &crate::encoder::key_frame::SourceView::whole(input),
                    mi_r,
                    mi_c,
                    bw4,
                    bh4,
                );
                let sc = score256(d, lambda, rate_of(&cand)?);
                if inner.as_ref().map(|(_, _, s0)| sc < *s0).unwrap_or(true) {
                    inner = Some((cand, save_region_wh(recon, mi_r, mi_c, bw4, bh4), sc));
                }
                restore_region(recon, mi_r, mi_c, &before_trial);
            }
            let (cand, after_cand, _) = inner.expect("at least depth 0");
            restore_region(recon, mi_r, mi_c, &after_cand);
            cand
        };
        let d = region_distortion_wh(
            recon,
            &crate::encoder::key_frame::SourceView::whole(input),
            mi_r,
            mi_c,
            bw4,
            bh4,
        );
        let sc = score256(d, lambda, rate_of(&trial)?);
        if sc < score_best {
            score_best = sc;
            best = trial;
            after_best = save_region_wh(recon, mi_r, mi_c, bw4, bh4);
        } else {
            restore_region(recon, mi_r, mi_c, &after_best);
        }
    }
    // Grid-invariant finish: recon holds the winner; re-run its
    // prediction arm so the §5.11.5 driver grids match.
    restore_region(recon, mi_r, mi_c, &after_best);
    repredict_leaf_arm(mi_r, mi_c, b_size, recon, ictx, &best)?;
    Ok(best)
}

/// r411/r412 fully-searched inter leaf (mode + filter + residual RD);
/// the r413 [`encode_inter_leaf`] wrapper adds the skip-mode trial on
/// top.
#[allow(clippy::too_many_arguments)]
fn encode_inter_leaf_modes(
    mi_r: u32,
    mi_c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    pricing: Option<(&RateTwin, &SyntaxFrameParams)>,
) -> Result<SyntaxBlock, Error> {
    let bw4 = NUM_4X4_BLOCKS_WIDE[b_size];
    let bh4 = NUM_4X4_BLOCKS_HIGH[b_size];
    let (bw, bh) = (bw4 * 4, bh4 * 4);
    let row0 = (mi_r as usize) * 4;
    let col0 = (mi_c as usize) * 4;
    let width = recon.width;

    // r412 — §5.11.24 single-pred mode + reference selection over the
    // full candidate set the syntax can express at this leaf. For
    // each codable reference (LAST_FRAME = the previous frame,
    // GOLDEN_FRAME = the frame before it — the r412 two-slot
    // rotation) the §7.10.2 `find_mv_stack` scan runs against the
    // driver mirror (the same scan the write pass will re-derive),
    // then:
    //
    // * `NEWMV` at the searched vector, with the §5.11.23 `drl_mode`
    //   index chosen to minimise the §5.11.32 difference bits against
    //   the reachable `PredMv` slots (`{0}` for `NumMvFound <= 1`,
    //   `{0, 1}` at 2, `{0, 1, 2}` beyond — the reader's loop bounds);
    // * `NEARESTMV` at `RefStackMv[ 0 ][ 0 ]` (no MV bits);
    // * `NEARMV` at every `RefStackMv[ idx ][ 0 ]` the drl loop can
    //   reach (`idx = 1` always — the arm's silent start value — plus
    //   `2` at `NumMvFound >= 3` and `3` at `NumMvFound >= 4`);
    // * `GLOBALMV` at the §7.10.2.1 derivation (identity warp ⇒ the
    //   zero vector on this frame configuration).
    //
    // Each candidate's prediction runs through the decoder's own
    // §7.11.3 leaf driver; the winner minimises luma SSD + λ · a
    // small per-mode rate proxy (mode cascade + drl + MV-difference
    // bits + a one-bit §5.11.25 cascade surcharge on the non-LAST
    // reference), mirroring [`p_leaf_rate`]'s constants.
    struct ModeCand {
        ref_frame: [i8; 2],
        y_mode: u8,
        mv: [[i32; 2]; 2],
        ref_mv_idx: u32,
        rate: u64,
        /// r422 — the EXACT §5.11.23 mode + MV prefix price
        /// (1/256-bit units) through the writer's own emission path
        /// against the twin's current adaptive CDFs; `None` under the
        /// heuristic rate model.
        bits256: Option<u64>,
    }
    let diff_bits = |mv: [i32; 2], pred: [i32; 2]| -> u64 {
        let b = |d: i32| u64::from(34 - d.unsigned_abs().leading_zeros());
        b(mv[0] - pred[0]) + b(mv[1] - pred[1])
    };
    // r422 — exact candidate pricing under the twin model: the
    // §5.11.18 neighbour scalars the §5.11.25 cascade ctx walks read,
    // derived from the search mirror exactly as the write pass
    // derives them from ITS mirror at this leaf (both hold only prior
    // committed blocks here).
    // r431 — tile-scoped availability through the search context's
    // precomputed grids (the write pass derives the same pair from
    // ITS tile geometry).
    let nbr_cell = (mi_r * ictx.mi_cols + mi_c) as usize;
    let (nbr_avail_u, nbr_avail_l) = (ictx.avail_us[nbr_cell] != 0, ictx.avail_ls[nbr_cell] != 0);
    let nbr_ref = |r: u32, c: u32| -> [i32; 2] {
        let cell = ((r * ictx.mi_cols + c) as usize) * 2;
        let rfg = ictx.mirror.ref_frames();
        [i32::from(rfg[cell]), i32::from(rfg[cell + 1])]
    };
    let above_ref_frame = if nbr_avail_u {
        nbr_ref(mi_r - 1, mi_c)
    } else {
        [0, -1]
    };
    let left_ref_frame = if nbr_avail_l {
        nbr_ref(mi_r, mi_c - 1)
    } else {
        [0, -1]
    };
    let (p_reference_select, p_fimv, p_hp) = (
        ictx.ip.reference_select,
        ictx.ip.force_integer_mv,
        ictx.ip.allow_high_precision_mv,
    );
    let price_mode = |cand_ref: [i8; 2],
                      y_mode: u8,
                      mv: [[i32; 2]; 2],
                      ref_mv_idx: u32,
                      stack: &crate::cdf::FindMvStackResult|
     -> Result<Option<u64>, Error> {
        match pricing {
            Some((twin, _)) => Ok(Some(twin.price_inter_mode(
                [i32::from(cand_ref[0]), i32::from(cand_ref[1])],
                y_mode,
                mv,
                ref_mv_idx,
                stack,
                b_size,
                p_reference_select,
                nbr_avail_u,
                nbr_avail_l,
                above_ref_frame,
                left_ref_frame,
                p_fimv,
                p_hp,
            )?)),
            None => Ok(None),
        }
    };
    let mut cands: Vec<ModeCand> = Vec::with_capacity(18);
    // r415 — per-reference searched vectors, keyed by the raw
    // `RefFrame` ordinal (NEW_NEWMV compound candidates reuse them).
    let mut searched_mv: [[i32; 2]; 8] = [[0, 0]; 8];
    let single_refs = ictx.single_refs.clone();
    // r416 — §5.11.25 `Min( bw4, bh4 ) >= 2`: sub-8×8 blocks cannot
    // code `comp_mode` (SINGLE_REFERENCE forced with no bit), so the
    // compound ladder is empty there. r421 — the §5.11.25
    // `reference_select` frame gate joins: with `reference_select ==
    // 0` the reader never codes `comp_mode` (SINGLE_REFERENCE forced),
    // so a compound candidate would be uncodable — the rate twin's
    // write-path validation surfaced configurations offering pairs the
    // header cannot express.
    let compound_pairs = if bw4.min(bh4) >= 2 && ictx.ip.reference_select {
        ictx.compound_pairs.clone()
    } else {
        Vec::new()
    };
    for (ref_ord, &rf) in single_refs.iter().enumerate() {
        let ref_bias = ref_ord as u64;
        let stack = ictx.find_stack(mi_r, mi_c, b_size, [rf, -1])?;
        let ref_plane = ictx.plane_of_ref(rf);
        let mv_int = motion_search_luma(
            input,
            ictx.search_luma(ref_plane),
            width,
            recon.height,
            row0,
            col0,
            bw,
            bh,
        );
        // r411 sub-pel refinement: half-pel then quarter-pel deltas
        // around the integer winner, each candidate evaluated through
        // the REAL §7.11.3.4 kernel (so the search cost IS the coding
        // cost). `allow_high_precision_mv = 0` restricts components
        // to quarter-pel (multiples of 2 in 1/8-luma units).
        let mv_new = refine_mv_subpel(
            input, ictx, mi_r, mi_c, b_size, rf, row0, col0, bw, bh, width, mv_int,
        )?;
        searched_mv[rf as usize] = mv_new;
        let nfound = stack.num_mv_found;
        {
            // NEWMV: pick the reachable drl slot with the cheapest
            // §5.11.32 difference — exact twin bits when priced
            // (drl_mode + read_mv against the current adaptive CDFs),
            // else each extra slot costs one heuristic drl bit.
            let window: u32 = match nfound {
                0 | 1 => 0,
                2 => 1,
                _ => 2,
            };
            let mut best: Option<(u64, u32, u64, Option<u64>)> = None;
            for idx in 0..=window {
                let pred = assign_mv_pred_mv(&stack, MODE_NEWMV, 0, idx)?;
                let rate = 5 + ref_bias + u64::from(idx) + diff_bits(mv_new, pred);
                let exact = price_mode([rf, -1], MODE_NEWMV, [mv_new, [0, 0]], idx, &stack)?;
                let key = exact.unwrap_or(rate);
                if best.is_none_or(|(k, _, _, _)| key < k) {
                    best = Some((key, idx, rate, exact));
                }
            }
            let (_, idx, rate, bits256) = best.expect("slot 0 is always reachable");
            cands.push(ModeCand {
                ref_frame: [rf, -1],
                y_mode: MODE_NEWMV,
                mv: [mv_new, [0, 0]],
                ref_mv_idx: idx,
                rate,
                bits256,
            });
        }
        let nearest_mv = [stack.ref_stack_mv[0][0], [0, 0]];
        cands.push(ModeCand {
            ref_frame: [rf, -1],
            y_mode: MODE_NEARESTMV,
            mv: nearest_mv,
            ref_mv_idx: 0,
            rate: 3 + ref_bias,
            bits256: price_mode([rf, -1], MODE_NEARESTMV, nearest_mv, 0, &stack)?,
        });
        let near_top: u32 = match nfound {
            0..=2 => 1,
            3 => 2,
            _ => 3,
        };
        for idx in 1..=near_top {
            let near_mv = [stack.ref_stack_mv[idx as usize][0], [0, 0]];
            cands.push(ModeCand {
                ref_frame: [rf, -1],
                y_mode: MODE_NEARMV,
                mv: near_mv,
                ref_mv_idx: idx,
                rate: 4 + ref_bias + u64::from(idx - 1),
                bits256: price_mode([rf, -1], MODE_NEARMV, near_mv, idx, &stack)?,
            });
        }
        let global_mv = [stack.global_mvs[0], [0, 0]];
        cands.push(ModeCand {
            ref_frame: [rf, -1],
            y_mode: MODE_GLOBALMV,
            mv: global_mv,
            ref_mv_idx: 0,
            rate: 4 + ref_bias,
            bits256: price_mode([rf, -1], MODE_GLOBALMV, global_mv, 0, &stack)?,
        });
    }

    // r412 — COMPOUND_AVERAGE candidates over each ladder pair
    // (§5.11.25 unidirectional or bidirectional compound; the
    // §5.11.29 tail is bit-silent on this configuration and derives
    // COMPOUND_AVERAGE): NEAREST_NEARESTMV / NEAR_NEARMV from the
    // compound §7.10.2 stack, GLOBAL_GLOBALMV at the identity
    // derivation, and NEW_NEWMV re-using the two per-reference
    // searched vectors.
    for &crf in &compound_pairs {
        let stack = ictx.find_stack(mi_r, mi_c, b_size, crf)?;
        let nfound = stack.num_mv_found;
        let nn_mv = [stack.ref_stack_mv[0][0], stack.ref_stack_mv[0][1]];
        cands.push(ModeCand {
            ref_frame: crf,
            y_mode: MODE_NEAREST_NEARESTMV,
            mv: nn_mv,
            ref_mv_idx: 0,
            rate: 6,
            bits256: price_mode(crf, MODE_NEAREST_NEARESTMV, nn_mv, 0, &stack)?,
        });
        let near_top: u32 = match nfound {
            0..=2 => 1,
            3 => 2,
            _ => 3,
        };
        for idx in 1..=near_top {
            let nn_mv = [
                stack.ref_stack_mv[idx as usize][0],
                stack.ref_stack_mv[idx as usize][1],
            ];
            cands.push(ModeCand {
                ref_frame: crf,
                y_mode: MODE_NEAR_NEARMV,
                mv: nn_mv,
                ref_mv_idx: idx,
                rate: 7 + u64::from(idx - 1),
                bits256: price_mode(crf, MODE_NEAR_NEARMV, nn_mv, idx, &stack)?,
            });
        }
        let gg_mv = [stack.global_mvs[0], stack.global_mvs[1]];
        cands.push(ModeCand {
            ref_frame: crf,
            y_mode: MODE_GLOBAL_GLOBALMV,
            mv: gg_mv,
            ref_mv_idx: 0,
            rate: 7,
            bits256: price_mode(crf, MODE_GLOBAL_GLOBALMV, gg_mv, 0, &stack)?,
        });
        {
            let window: u32 = match nfound {
                0 | 1 => 0,
                2 => 1,
                _ => 2,
            };
            let pair_mv = [searched_mv[crf[0] as usize], searched_mv[crf[1] as usize]];
            let mut best: Option<(u64, u32, u64, Option<u64>)> = None;
            for idx in 0..=window {
                let pred0 = assign_mv_pred_mv(&stack, MODE_NEW_NEWMV, 0, idx)?;
                let pred1 = assign_mv_pred_mv(&stack, MODE_NEW_NEWMV, 1, idx)?;
                let rate = 8
                    + u64::from(idx)
                    + diff_bits(pair_mv[0], pred0)
                    + diff_bits(pair_mv[1], pred1);
                let exact = price_mode(crf, MODE_NEW_NEWMV, pair_mv, idx, &stack)?;
                let key = exact.unwrap_or(rate);
                if best.is_none_or(|(k, _, _, _)| key < k) {
                    best = Some((key, idx, rate, exact));
                }
            }
            let (_, idx, rate, bits256) = best.expect("slot 0 is always reachable");
            cands.push(ModeCand {
                ref_frame: crf,
                y_mode: MODE_NEW_NEWMV,
                mv: pair_mv,
                ref_mv_idx: idx,
                rate,
                bits256,
            });
        }
    }
    // §6.10.27 conformance bound — the writers reject any leaf beyond
    // it, so a (pathological) out-of-bound stack candidate is simply
    // not offered.
    cands.retain(|c| {
        c.mv.iter()
            .all(|m| m[0].unsigned_abs() < (1 << 14) && m[1].unsigned_abs() < (1 << 14))
    });

    let lambda = lambda_for(&recon.qp);
    let mut best: Option<(u64, usize)> = None;
    let mut best_compound: Option<(u64, usize)> = None;
    // r417 — the best SINGLE-reference candidate (the §5.11.28
    // inter-intra trials blend on top of it).
    let mut best_single: Option<(u64, usize)> = None;
    for (ci, cand) in cands.iter().enumerate() {
        ictx.predict_leaf(
            mi_r,
            mi_c,
            b_size,
            cand.ref_frame,
            cand.y_mode,
            cand.mv,
            EIGHTTAP,
            CompoundSel::AVERAGE,
            None,
            MotionSel::Simple,
        )?;
        let mut ssd = 0u64;
        for i in 0..bh {
            for j in 0..bw {
                let d = i64::from(input.y[(row0 + i) * width + col0 + j])
                    - i64::from(ictx.scratch[0][(row0 + i) * width + col0 + j]);
                ssd += (d * d) as u64;
            }
        }
        // r422 — twin model: `D·256 + λ·bits256` with the exact
        // §5.11.23 mode-prefix price; heuristic model keeps the
        // pre-r422 proxy scale. All candidates of one election carry
        // the same scale, so the comparison is well-formed.
        let score = match cand.bits256 {
            Some(b) => score256(ssd, lambda, b),
            None => ssd + lambda * cand.rate,
        };
        if best.is_none_or(|(s, _)| score < s) {
            best = Some((score, ci));
        }
        if cand.ref_frame[1] > 0 && best_compound.is_none_or(|(s, _)| score < s) {
            best_compound = Some((score, ci));
        }
        if cand.ref_frame[1] < 0 && best_single.is_none_or(|(s, _)| score < s) {
            best_single = Some((score, ci));
        }
    }
    let (mut best_score, mut best_ci) = best.ok_or(Error::PartitionWalkOutOfRange)?;

    // r415 — §5.11.29 MASKED-compound trials on the best compound
    // candidate: every WEDGE (index, sign) pair where
    // `Wedge_Bits[ MiSize ] > 0` plus both DIFFWTD mask types, each
    // predicted through the decoder's own §7.11.3.11/§7.11.3.12 mask
    // blend and scored `D + λ·(rate + side-data bits)` against the
    // running best (which keeps COMPOUND_AVERAGE when the masks lose).
    let mut comp = CompoundSel::AVERAGE;
    if ictx.ip.enable_masked_compound
        && let Some((_, cci)) = best_compound
    {
        let (c_ref, c_mode, c_mv, c_rate, c_bits256) = {
            let c = &cands[cci];
            (c.ref_frame, c.y_mode, c.mv, c.rate, c.bits256)
        };
        let mut trials: Vec<(CompoundSel, u64)> = Vec::new();
        if crate::cdf::wedge_bits(b_size) > 0 {
            for wi in 0..16u8 {
                for ws in 0..=1u8 {
                    trials.push((
                        CompoundSel {
                            ctype: crate::inter_pred::COMPOUND_WEDGE,
                            wedge_index: wi,
                            wedge_sign: ws,
                            mask_type: 0,
                        },
                        /* comp_group_idx + wedge_index S() + sign L(1) */ 6,
                    ));
                }
            }
        }
        for mt in 0..=1u8 {
            trials.push((
                CompoundSel {
                    ctype: crate::inter_pred::COMPOUND_DIFFWTD,
                    wedge_index: 0,
                    wedge_sign: 0,
                    mask_type: mt,
                },
                /* comp_group_idx (+ compound_type S()) + mask L(1) */ 3,
            ));
        }
        for (sel, extra) in trials {
            ictx.predict_leaf(
                mi_r,
                mi_c,
                b_size,
                c_ref,
                c_mode,
                c_mv,
                EIGHTTAP,
                sel,
                None,
                MotionSel::Simple,
            )?;
            let mut ssd = 0u64;
            for i in 0..bh {
                for j in 0..bw {
                    let d = i64::from(input.y[(row0 + i) * width + col0 + j])
                        - i64::from(ictx.scratch[0][(row0 + i) * width + col0 + j]);
                    ssd += (d * d) as u64;
                }
            }
            // r422 — twin scale: the exact mode-prefix bits plus
            // the side-symbol proxy promoted to 1/256 units.
            let score = match c_bits256 {
                Some(b) => score256(ssd, lambda, b + extra * 256),
                None => ssd + lambda * (c_rate + extra),
            };
            if score < best_score {
                best_score = score;
                best_ci = cci;
                comp = sel;
            }
        }
    }

    // r416 — §5.11.29 jnt-comp trial on the best compound candidate:
    // the COMPOUND_DISTANCE leaf (`comp_group_idx = 0`,
    // `compound_idx = 0`) predicted through the decoder's own
    // §7.11.3.15 distance-weighted blend. Rate-neutral against the
    // coded AVERAGE arm (both code the same two §5.11.29 symbols), so
    // luma distortion alone decides; ties keep the running best.
    if ictx.ip.enable_jnt_comp
        && let Some((_, cci)) = best_compound
    {
        let (c_ref, c_mode, c_mv, c_rate, c_bits256) = {
            let c = &cands[cci];
            (c.ref_frame, c.y_mode, c.mv, c.rate, c.bits256)
        };
        let sel = CompoundSel {
            ctype: crate::inter_pred::COMPOUND_DISTANCE,
            wedge_index: 0,
            wedge_sign: 0,
            mask_type: 0,
        };
        ictx.predict_leaf(
            mi_r,
            mi_c,
            b_size,
            c_ref,
            c_mode,
            c_mv,
            EIGHTTAP,
            sel,
            None,
            MotionSel::Simple,
        )?;
        let mut ssd = 0u64;
        for i in 0..bh {
            for j in 0..bw {
                let d = i64::from(input.y[(row0 + i) * width + col0 + j])
                    - i64::from(ictx.scratch[0][(row0 + i) * width + col0 + j]);
                ssd += (d * d) as u64;
            }
        }
        let score = match c_bits256 {
            Some(b) => score256(ssd, lambda, b),
            None => ssd + lambda * c_rate,
        };
        if score < best_score {
            best_score = score;
            best_ci = cci;
            comp = sel;
        }
    }

    // r417 — §5.11.28 inter-intra trials on the best single-reference
    // candidate: each of the four §6.10.27 II modes through the
    // §7.11.3.13 smooth intra-variant mask (the intra half predicted
    // from the committed recon's neighbours), then — where
    // `Wedge_Bits[ MiSize ] > 0` — the 16 §7.11.3.11 wedge masks at
    // the best smooth mode, every trial through the decoder's own
    // §7.11.3.14 blend driver and scored `D + λ·(rate + §5.11.28
    // bits)` against the running best (which keeps the plain leaf
    // when the blends lose).
    let mut ii_sel: Option<(u8, Option<u8>)> = None;
    if ictx.ip.enable_interintra_compound
        && (crate::cdf::BLOCK_8X8..=crate::cdf::BLOCK_32X32).contains(&b_size)
        && let Some((_, sci)) = best_single
    {
        let (s_ref, s_mode, s_mv, s_rate, s_bits256) = {
            let c = &cands[sci];
            (c.ref_frame, c.y_mode, c.mv, c.rate, c.bits256)
        };
        let leaf_ssd = |ictx: &PSearchCtx| -> u64 {
            let mut ssd = 0u64;
            for i in 0..bh {
                for j in 0..bw {
                    let d = i64::from(input.y[(row0 + i) * width + col0 + j])
                        - i64::from(ictx.scratch[0][(row0 + i) * width + col0 + j]);
                    ssd += (d * d) as u64;
                }
            }
            ssd
        };
        // Stage 1 — the four smooth-mask II modes
        // (`interintra` S() + `interintra_mode` S() +
        // `wedge_interintra` S() ≈ 4 rate-proxy bits).
        let mut stage: Option<(u64, u8)> = None;
        for m in 0..crate::cdf::INTERINTRA_MODES as u8 {
            ictx.predict_leaf(
                mi_r,
                mi_c,
                b_size,
                s_ref,
                s_mode,
                s_mv,
                EIGHTTAP,
                CompoundSel::AVERAGE,
                Some(InterIntraTrial {
                    mode: m,
                    wedge: None,
                    neigh: &*recon,
                }),
                MotionSel::Simple,
            )?;
            let ssd = leaf_ssd(ictx);
            if stage.is_none_or(|(s, _)| ssd < s) {
                stage = Some((ssd, m));
            }
            let score = match s_bits256 {
                Some(b) => score256(ssd, lambda, b + 4 * 256),
                None => ssd + lambda * (s_rate + 4),
            };
            if score < best_score {
                best_score = score;
                best_ci = sci;
                comp = CompoundSel::AVERAGE;
                ii_sel = Some((m, None));
            }
        }
        // Stage 2 — the 16 wedge masks at the stage-1 distortion
        // winner (+ `wedge_index` S() ≈ 4 more bits).
        if crate::cdf::wedge_bits(b_size) > 0 {
            let (_, base_mode) = stage.expect("stage 1 ran");
            for wi in 0..16u8 {
                ictx.predict_leaf(
                    mi_r,
                    mi_c,
                    b_size,
                    s_ref,
                    s_mode,
                    s_mv,
                    EIGHTTAP,
                    CompoundSel::AVERAGE,
                    Some(InterIntraTrial {
                        mode: base_mode,
                        wedge: Some(wi),
                        neigh: &*recon,
                    }),
                    MotionSel::Simple,
                )?;
                let score = match s_bits256 {
                    Some(b) => score256(leaf_ssd(ictx), lambda, b + 8 * 256),
                    None => leaf_ssd(ictx) + lambda * (s_rate + 8),
                };
                if score < best_score {
                    best_score = score;
                    best_ci = sci;
                    comp = CompoundSel::AVERAGE;
                    ii_sel = Some((base_mode, Some(wi)));
                }
            }
        }
    }
    let _ = best_score;
    let ModeCand {
        ref_frame,
        y_mode,
        mv,
        ref_mv_idx,
        ..
    } = cands[best_ci];

    // r412 — §5.11.x SWITCHABLE interpolation-filter RD selection on
    // the winning (mode, MV): trial the three codable filters
    // (`EIGHTTAP` / `EIGHTTAP_SMOOTH` / `EIGHTTAP_SHARP`) through the
    // decoder's own §7.11.3.4 kernel and keep the lowest luma SSD
    // (the S() costs one ~equal-rate symbol whichever value is coded,
    // so distortion decides; ties keep EIGHTTAP). GLOBALMV /
    // GLOBAL_GLOBALMV leaves are `needs_interp_filter( ) == 0` on the
    // identity-warp frame configuration — the reader derives EIGHTTAP
    // with no bits, so no search happens and the committed pair must
    // be EIGHTTAP.
    let leaf_luma_ssd = |ictx: &PSearchCtx| -> u64 {
        let mut ssd = 0u64;
        for i in 0..bh {
            for j in 0..bw {
                let d = i64::from(input.y[(row0 + i) * width + col0 + j])
                    - i64::from(ictx.scratch[0][(row0 + i) * width + col0 + j]);
                ssd += (d * d) as u64;
            }
        }
        ssd
    };
    let (mut filter, simple_ssd) = if ictx.ip.interpolation_filter != SWITCHABLE {
        // §5.11.26 else-arm: a non-SWITCHABLE frame filter is read
        // with no bits — every leaf must carry exactly it (r421: the
        // rate twin's write-path validation surfaced searches trialling
        // filters the header cannot express).
        let f = ictx.ip.interpolation_filter;
        ictx.predict_leaf(
            mi_r,
            mi_c,
            b_size,
            ref_frame,
            y_mode,
            mv,
            f,
            comp,
            None,
            MotionSel::Simple,
        )?;
        (f, leaf_luma_ssd(ictx))
    } else if y_mode == MODE_GLOBALMV || y_mode == MODE_GLOBAL_GLOBALMV {
        ictx.predict_leaf(
            mi_r,
            mi_c,
            b_size,
            ref_frame,
            y_mode,
            mv,
            EIGHTTAP,
            comp,
            None,
            MotionSel::Simple,
        )?;
        (EIGHTTAP, leaf_luma_ssd(ictx))
    } else {
        use crate::inter_pred::{EIGHTTAP_SHARP, EIGHTTAP_SMOOTH};
        let mut best_f = (u64::MAX, EIGHTTAP);
        for f in [EIGHTTAP, EIGHTTAP_SMOOTH, EIGHTTAP_SHARP] {
            ictx.predict_leaf(
                mi_r,
                mi_c,
                b_size,
                ref_frame,
                y_mode,
                mv,
                f,
                comp,
                None,
                MotionSel::Simple,
            )?;
            let ssd = leaf_luma_ssd(ictx);
            if ssd < best_f.0 {
                best_f = (ssd, f);
            }
        }
        (best_f.1, best_f.0)
    };

    // r419 — §5.11.27 motion-mode trials on the winning
    // single-reference (mode, MV): OBMC (the §7.11.3.9-10 overlap
    // blend, trialled per codable filter) and — where the §5.11.27
    // arm-B gates open — WARPED_CAUSAL (the §7.10.4 sample scan +
    // §7.11.3.8 least-squares fit + §7.11.3.5 warp, filter-silent
    // `EIGHTTAP` per `needs_interp_filter( )`). Every arm codes one
    // roughly-equal-rate S() whichever value it selects, so luma
    // distortion decides; ties keep the earlier arm (SIMPLE, then
    // OBMC). The eligibility derivation tracks the §5.11.27 reader's
    // short-circuit cascade exactly — an ineligible leaf never trials
    // (and the write pass re-derives the same cascade and would
    // reject an uncodable commitment).
    let mut motion = MotionSel::Simple;
    if ictx.ip.is_motion_mode_switchable
        && ii_sel.is_none()
        && ref_frame[1] == -1
        && bw.min(bh) >= 8
        && !(!ictx.ip.force_integer_mv
            && y_mode == MODE_GLOBALMV
            && ictx.ip.gm_type[ref_frame[0] as usize] > crate::cdf::GM_TYPE_TRANSLATION)
        && ictx.mirror.has_overlappable_candidates(mi_r, mi_c, b_size)
    {
        // r421 — the §5.11.27 arm is no longer priced as "roughly
        // equal-rate": under the twin model each candidate ordinal is
        // priced through the writer's own arm derivation against the
        // CURRENT adaptive CDFs (`use_obmc` and `motion_mode` rows
        // adapt away from uniform quickly, so SIMPLE vs OBMC vs
        // WARPED_CAUSAL can differ by whole bits), and the election
        // scores `D·256 + λ·bits256`. The heuristic model keeps the
        // pre-r421 pure-distortion pick.
        let num_samples = ictx.warp_num_samples(mi_r, mi_c, b_size, ref_frame[0], mv);
        // Copies of the gating scalars, so the pricing closure holds
        // no borrow of `ictx` across the `predict_leaf` trials.
        let (mm_switchable, mm_warp, mm_fimv, mm_gm_type, mm_scaled) = (
            ictx.ip.is_motion_mode_switchable,
            ictx.ip.allow_warped_motion,
            ictx.ip.force_integer_mv,
            ictx.ip.gm_type,
            ictx.ip.is_scaled_per_ref,
        );
        let mm_bits = move |mm: u8| -> Result<u64, Error> {
            match pricing {
                Some((twin, _)) => twin.price_motion_mode(
                    mm,
                    b_size,
                    false,
                    [i32::from(ref_frame[0]), i32::from(ref_frame[1])],
                    y_mode,
                    num_samples,
                    mm_switchable,
                    mm_warp,
                    mm_fimv,
                    mm_gm_type,
                    mm_scaled,
                    true,
                ),
                None => Ok(0),
            }
        };
        let mut best_score = score256(simple_ssd, lambda, mm_bits(MOTION_MODE_SIMPLE)?);
        // OBMC trial — the leaf's own prediction rides its own
        // §7.11.3.4 filter (GLOBALMV leaves stay filter-silent on
        // EIGHTTAP), the overlap bands the committed neighbours'.
        {
            use crate::inter_pred::{EIGHTTAP_SHARP, EIGHTTAP_SMOOTH};
            let obmc_bits = mm_bits(MOTION_MODE_OBMC)?;
            let fixed = [ictx.ip.interpolation_filter];
            let obmc_filters: &[u8] = if ictx.ip.interpolation_filter != SWITCHABLE {
                // §5.11.26 else-arm: the frame filter is the only
                // codable pair.
                &fixed
            } else if y_mode == MODE_GLOBALMV {
                &[EIGHTTAP]
            } else {
                &[EIGHTTAP, EIGHTTAP_SMOOTH, EIGHTTAP_SHARP]
            };
            for &f in obmc_filters {
                ictx.predict_leaf(
                    mi_r,
                    mi_c,
                    b_size,
                    ref_frame,
                    y_mode,
                    mv,
                    f,
                    comp,
                    None,
                    MotionSel::Obmc,
                )?;
                let score = score256(leaf_luma_ssd(ictx), lambda, obmc_bits);
                if score < best_score {
                    best_score = score;
                    motion = MotionSel::Obmc;
                    filter = f;
                }
            }
        }
        // WARPED_CAUSAL trial — §5.11.27 arm B only (`NumSamples > 0`
        // over the same §7.10.4 scan the write pass and the decoder
        // re-run at this leaf, `allow_warped_motion`, unscaled
        // reference), and only when the §7.11.3.8 fit is
        // `setup_shear`-valid (an invalid fit decodes translationally
        // — never worth the commitment).
        if ictx.ip.allow_warped_motion
            && !ictx.ip.force_integer_mv
            && !ictx.ip.is_scaled_per_ref[(ref_frame[0] - 1) as usize]
            && let Some(params) = ictx.warp_fit(mi_r, mi_c, b_size, ref_frame[0], mv)
        {
            ictx.predict_leaf(
                mi_r,
                mi_c,
                b_size,
                ref_frame,
                y_mode,
                mv,
                EIGHTTAP,
                comp,
                None,
                MotionSel::Warp(params),
            )?;
            let score = score256(
                leaf_luma_ssd(ictx),
                lambda,
                mm_bits(MOTION_MODE_WARPED_CAUSAL)?,
            );
            if score < best_score {
                motion = MotionSel::Warp(params);
                // `needs_interp_filter( ) == 0` on LOCALWARP —
                // the committed pair is the reader's bit-silent
                // derivation: EIGHTTAP on the SWITCHABLE arm, the
                // frame filter otherwise.
                filter = if ictx.ip.interpolation_filter != SWITCHABLE {
                    ictx.ip.interpolation_filter
                } else {
                    EIGHTTAP
                };
            }
        }
    }
    ictx.predict_leaf(
        mi_r,
        mi_c,
        b_size,
        ref_frame,
        y_mode,
        mv,
        filter,
        comp,
        ii_sel.map(|(m, w)| InterIntraTrial {
            mode: m,
            wedge: w,
            neigh: &*recon,
        }),
        motion,
    )?;

    // r413 — per-leaf segment (deterministic activity policy) and its
    // quantiser; a leaf that quantises to all-zero commits `skip = 1`
    // and inherits the §5.11.20 `pred` instead (inside
    // `encode_inter_leaf_residual`).
    let segment_id = ictx.segment_for_block(input, mi_r, mi_c, b_size);
    let seg_qp = ictx.seg_qp(&recon.qp, segment_id);

    // r426 — per-segment §5.9.2 `LosslessArray[]`: a leaf whose
    // segment derives `Lossless = 1` codes the §5.11.34 row-major
    // `TX_4X4` grid through the WHT chain with no §5.11.16 trees and
    // no §5.11.15 depth choice, whether the FRAME is CodedLossless
    // (the pre-r426 arm — every segment lossless) or lossy (the r426
    // mixed configuration — this segment only).
    if ictx.seg_lossless(segment_id) {
        // §5.11.15: Lossless forces TX_4X4, no §5.11.17 trees.
        return encode_inter_leaf_residual(
            mi_r,
            mi_c,
            b_size,
            input,
            recon,
            ictx,
            ref_frame,
            y_mode,
            mv,
            ref_mv_idx,
            filter,
            comp,
            ii_sel,
            motion.ordinal(),
            0,
            segment_id,
            &seg_qp,
            pricing,
        );
    }

    // §5.11.17 uniform-depth RD trial (TX_MODE_SELECT): code the leaf
    // at `Split_Tx_Size^depth[ Max_Tx_Size_Rect ]` for each reachable
    // depth against the same starting state, keep the lower `D + λ·R`.
    let max_tx = MAX_TX_SIZE_RECT[b_size];
    let mut max_depth = 0u32;
    let mut t = max_tx;
    while max_depth < MAX_VARTX_DEPTH && t != TX_4X4 {
        t = SPLIT_TX_SIZE[t];
        max_depth += 1;
    }
    // r416 — sub-8×8 leaves write the GROUP's chroma (the §5.11.34
    // `HasChroma` block covers the full 2×2-cell chroma area), which
    // extends past the leaf's own mi rect: snapshot / restore / score
    // over the group-aligned rect so no trial state leaks between
    // depth candidates.
    let (sr, sc, sw4, sh4) = {
        let (mut sr, mut sc, mut sw4, mut sh4) = (mi_r, mi_c, bw4, bh4);
        if bh4 == 1 {
            sr = mi_r & !1;
            sh4 = 2;
        }
        if bw4 == 1 {
            sc = mi_c & !1;
            sw4 = 2;
        }
        (sr, sc, sw4, sh4)
    };
    let before = save_region_wh(recon, sr, sc, sw4, sh4);
    let mut best: Option<(SyntaxBlock, RegionSnapshot, u64)> = None;
    for depth in 0..=max_depth {
        let leaf = encode_inter_leaf_residual(
            mi_r,
            mi_c,
            b_size,
            input,
            recon,
            ictx,
            ref_frame,
            y_mode,
            mv,
            ref_mv_idx,
            filter,
            comp,
            ii_sel,
            motion.ordinal(),
            depth,
            segment_id,
            &seg_qp,
            pricing,
        )?;
        let d = region_distortion_wh(
            recon,
            &crate::encoder::key_frame::SourceView::whole(input),
            sr,
            sc,
            sw4,
            sh4,
        );
        // r421 — exact twin bits (the §5.11.17 depth symbols are part
        // of the block syntax, so no depth surcharge) or the pre-r421
        // proxy, one scale per call.
        let rate256 = match pricing {
            Some((twin, params)) => twin.price_block(&leaf, mi_r, mi_c, b_size, params)?,
            None => (p_leaf_rate(&leaf) + 2 * u64::from(depth)) * 256,
        };
        let score = score256(d, lambda, rate256);
        let improves = match best.as_ref() {
            Some((_, _, s)) => score < *s,
            None => true,
        };
        if improves {
            best = Some((leaf, save_region_wh(recon, sr, sc, sw4, sh4), score));
        }
        restore_region(recon, sr, sc, &before);
    }
    // r426 — content-driven per-segment-lossless election: synthetic
    // leaves (tiny luma alphabet) additionally trial the lossless
    // segment — same prediction, qindex-0 WHT residual, `D = 0` by
    // bit-exactness — against the lossy depth ladder on the identical
    // `D + λ·R` scale (twin bits when priced). The lossless arm wins
    // exactly when the ladder's distortion outprices the WHT chain's
    // rate premium.
    if ictx.auto_lossless
        && ictx.synthetic_leaf(input, mi_r, mi_c, b_size)
        && let Some(ll_seg) = ictx.lossless_seg
    {
        let ll_qp = ictx.seg_qp(&recon.qp, ll_seg);
        let leaf = encode_inter_leaf_residual(
            mi_r,
            mi_c,
            b_size,
            input,
            recon,
            ictx,
            ref_frame,
            y_mode,
            mv,
            ref_mv_idx,
            filter,
            comp,
            ii_sel,
            motion.ordinal(),
            0,
            ll_seg,
            &ll_qp,
            pricing,
        )?;
        let d = region_distortion_wh(
            recon,
            &crate::encoder::key_frame::SourceView::whole(input),
            sr,
            sc,
            sw4,
            sh4,
        );
        let rate256 = match pricing {
            Some((twin, params)) => twin.price_block(&leaf, mi_r, mi_c, b_size, params)?,
            None => p_leaf_rate(&leaf) * 256,
        };
        let score = score256(d, lambda, rate256);
        let improves = match best.as_ref() {
            Some((_, _, s)) => score < *s,
            None => true,
        };
        if improves {
            best = Some((leaf, save_region_wh(recon, sr, sc, sw4, sh4), score));
        }
        restore_region(recon, sr, sc, &before);
    }
    let (leaf, after, _) = best.expect("at least depth 0");
    restore_region(recon, sr, sc, &after);
    Ok(leaf)
}

/// §5.11.36 / §5.11.17 luma TU visit order for a uniform-depth
/// `read_var_tx_size` recursion rooted at `tx` (r412: rect-aware —
/// each split level visits `(h4 / stepH) * (w4 / stepW)` children of
/// `Split_Tx_Size[ tx ]` in row-major `(i, j)` order, which is 4 for
/// square ordinals and 2 for rectangular ones; the pre-r412 square
/// quadtree order falls out as the square special case).
fn transform_tree_tu_order(
    x: usize,
    y: usize,
    tx: usize,
    depth: u32,
    out: &mut Vec<(usize, usize)>,
) {
    if depth == 0 {
        out.push((x, y));
        return;
    }
    let sub = SPLIT_TX_SIZE[tx];
    let (sw, sh) = (TX_WIDTH[sub], TX_HEIGHT[sub]);
    for i in 0..TX_HEIGHT[tx] / sh {
        for j in 0..TX_WIDTH[tx] / sw {
            transform_tree_tu_order(x + j * sw, y + i * sh, sub, depth - 1, out);
        }
    }
}

/// r411 — §5.11.47 per-TU LUMA transform-type RD search on the INTER
/// arm: trials every `TxType` admissible in the §5.11.48 inter set for
/// `tx_sz` (all 16 at 4×4/8×8, 12 at 16×16, IDTX+DCT at 32×32, DCT
/// alone above), scoring each full quantise→dequantise→inverse chain
/// by `D + λ·R` over the TU, then stitches the winner into the running
/// plane. The returned label is forced to `DCT_DCT` when the winning
/// TU quantises to all-zero (the §5.11.39 `all_zero` arm reads no
/// `inter_tx_type` symbol and the walker stamps `DCT_DCT`).
///
/// r424 — with `fork = Some((tu_fork, tu_ctx))` each candidate's rate
/// is the EXACT §5.11.39 coefficient chain (priced through the
/// writer's own one-TU body against the fork's running CDF /
/// level-context state — see [`TuFork`]) and the winner is COMMITTED
/// into the fork so the leaf's next TU prices against the true
/// post-TU state; `None` keeps the magnitude proxy (the pre-r424
/// heuristic and the `RateModel::Heuristic` baseline).
#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_tx_search_luma_inter(
    src: crate::encoder::key_frame::SrcPlane<'_>,
    recon_plane: &mut [u16],
    pw: usize,
    row0: usize,
    col0: usize,
    tx_sz: usize,
    pred: &[u16],
    qp: &QuantizerParams,
    fork: Option<(&mut TuFork, &TuCtx<'_>)>,
    // r489 — `true` trials `DCT_DCT` only; the AC rounding offset in
    // 1/64 steps (`QUANT_ROUND_HALF` = the pre-r489 rule).
    dct_only: bool,
    round_64: i64,
) -> Result<(Vec<i32>, u8), Error> {
    use crate::cdf::{TX_SIZE_SQR_UP, dequantize_step1, is_tx_type_in_set, tx_size_sqr_index};
    use crate::encoder::forward_quantize::forward_quantize_rounded;
    use crate::encoder::forward_transform_2d::forward_transform_2d;
    use crate::encoder::key_frame::repack_compact;
    use crate::transform::inverse_transform_2d;

    let w = TX_WIDTH[tx_sz];
    let h = TX_HEIGHT[tx_sz];
    let max_val = (1i64 << qp.bit_depth) - 1;
    let mut residual = vec![0i64; w * h];
    for i in 0..h {
        for j in 0..w {
            residual[i * w + j] =
                i64::from(src.at(row0 + i, col0 + j)) - i64::from(pred[i * w + j]);
        }
    }
    let set = inter_tx_type_set(
        tx_size_sqr_index(tx_sz) as u32,
        TX_SIZE_SQR_UP[tx_sz] as u32,
        false,
    );
    let lambda = lambda_for(qp);
    // r424 — the fork prices the TU at its block-relative 4-sample
    // position; the winner is committed after the election.
    let fork_xy = fork.as_ref().map(|(_, ctx)| {
        (
            (col0 as u32 - ctx.base_x) / 4,
            (row0 as u32 - ctx.base_y) / 4,
        )
    });
    let mut best: Option<(Vec<i32>, Vec<i64>, u8, u64)> = None;
    for t in 0..crate::cdf::TX_TYPES {
        let admissible = t == DCT_DCT || (!dct_only && set > 0 && is_tx_type_in_set(true, set, t));
        if !admissible {
            continue;
        }
        let coeffs = forward_transform_2d(&residual, tx_sz, t, false);
        // r439 — luma §5.9.12 QM row (15 = the no-QM §7.12.3
        // short-circuit; the QM election arms it on unsegmented lossy
        // frames — the bundle's segment-0 row is the coded one).
        let qm = qp.seg_qm_level[0][0];
        let quant = repack_compact(
            forward_quantize_rounded(&coeffs, tx_sz, 0, 0, t, qm, qp, round_64),
            w,
            h,
        );
        let all_zero = quant.iter().all(|&q| q == 0);
        let dequant = dequantize_step1(&quant, tx_sz, 0, 0, t, qm, qp);
        let res_back = inverse_transform_2d(&dequant, tx_sz, t, u32::from(qp.bit_depth), false);
        // §7.12.3 step-3 destination remap (FLIPADST family).
        let (flip_ud, flip_lr) = crate::encoder::key_frame::step3_flips(t);
        let mut d = 0u64;
        for i in 0..h {
            let yy = if flip_ud { h - 1 - i } else { i };
            for j in 0..w {
                let xx = if flip_lr { w - 1 - j } else { j };
                let rec = (i64::from(pred[yy * w + xx]) + res_back[i * w + j]).clamp(0, max_val);
                let diff = i64::from(src.at(row0 + yy, col0 + xx)) - rec;
                d += (diff * diff) as u64;
            }
        }
        let label = if all_zero { DCT_DCT as u8 } else { t as u8 };
        // r424 — exact §5.11.39 chain bits through the running fork,
        // or the pre-r424 magnitude proxy. One scale per call.
        let score = match (&fork, fork_xy) {
            (Some((tu_fork, ctx)), Some((fx, fy))) => {
                let bits256 = tu_fork.price_luma_tu(ctx, tx_sz, fx, fy, &quant, label)?;
                crate::encoder::rate_twin::score256(d, lambda, bits256)
            }
            _ => {
                let mut rate = 0u64;
                for &qv in &quant {
                    if qv != 0 {
                        rate += 3 + u64::from(32 - qv.unsigned_abs().leading_zeros());
                    }
                }
                d + lambda * rate
            }
        };
        let improves = match best.as_ref() {
            Some((_, _, _, s)) => score < *s,
            None => true,
        };
        if improves {
            best = Some((quant, res_back, label, score));
        }
        // A below-floor residual at DCT_DCT is pred-exact — skip the
        // remaining trials (they commit the same all-zero shape).
        if t == DCT_DCT && all_zero {
            break;
        }
    }
    let (quant, res_back, label, _) = best.expect("DCT_DCT is always admissible");
    // r424 — commit the elected TU into the fork: the next TU's
    // candidates price against the true post-TU CDF / context state.
    if let (Some((tu_fork, ctx)), Some((fx, fy))) = (fork, fork_xy) {
        tu_fork.commit_luma_tu(ctx, tx_sz, fx, fy, &quant, label)?;
    }
    // NOTE: the winning trial's `label` may be DCT_DCT (all-zero) even
    // though `res_back` came from a FLIPADST trial — but an all-zero
    // TU's residual is identically zero, so the remap is inert there;
    // for coded TUs `label` IS the trial type.
    let (flip_ud, flip_lr) = crate::encoder::key_frame::step3_flips(label as usize);
    for i in 0..h {
        let yy = if flip_ud { h - 1 - i } else { i };
        for j in 0..w {
            let xx = if flip_lr { w - 1 - j } else { j };
            let p = i64::from(pred[yy * w + xx]) + res_back[i * w + j];
            recon_plane[(row0 + yy) * pw + (col0 + xx)] = p.clamp(0, max_val) as u16;
        }
    }
    Ok((quant, label))
}

/// §5.11.17 uniform split-decision tree of the given depth rooted at
/// `tx` (r412: rect-aware — the per-split child count is
/// `(h4 / stepH) * (w4 / stepW)`, 4 for square ordinals and 2 for
/// rectangular ones, matching [`VarTxSyntaxTree::Split`]'s contract).
pub(crate) fn uniform_var_tx_tree(tx: usize, depth: u32) -> VarTxSyntaxTree {
    if depth == 0 {
        VarTxSyntaxTree::Leaf
    } else {
        let sub = SPLIT_TX_SIZE[tx];
        let count = (TX_HEIGHT[tx] / TX_HEIGHT[sub]) * (TX_WIDTH[tx] / TX_WIDTH[sub]);
        VarTxSyntaxTree::Split(
            (0..count)
                .map(|_| uniform_var_tx_tree(sub, depth - 1))
                .collect(),
        )
    }
}

/// Residual-code one inter leaf at uniform §5.11.17 depth `depth`
/// (`0` = one `Max_Tx_Size_Rect` TU; the lossless arm ignores `depth`
/// and codes the `TX_4X4` grid). Consumes the prediction already in
/// `ictx.scratch`.
#[allow(clippy::too_many_arguments)]
fn encode_inter_leaf_residual(
    mi_r: u32,
    mi_c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &PSearchCtx,
    ref_frame: [i8; 2],
    y_mode: u8,
    mv: [[i32; 2]; 2],
    ref_mv_idx: u32,
    filter: u8,
    comp: CompoundSel,
    // r417 — the committed §5.11.28 selection: `Some((mode, wedge))`
    // rides a single-reference leaf whose scratch prediction the
    // caller already ran through the inter-intra arm.
    ii: Option<(u8, Option<u8>)>,
    // r419 — the committed §5.11.27 ordinal (the caller's final
    // `predict_leaf` already ran the matching prediction arm).
    motion_mode: u8,
    depth: u32,
    segment_id: u8,
    seg_qp: &QuantizerParams,
    // r424 — `Some` threads a running per-TU twin fork through the
    // luma residual chain: each §5.11.47 tx-type candidate prices its
    // ACTUAL §5.11.39 coefficient chain (see [`TuFork`]).
    pricing: Option<(&RateTwin, &SyntaxFrameParams)>,
) -> Result<SyntaxBlock, Error> {
    let bw4 = NUM_4X4_BLOCKS_WIDE[b_size];
    let bh4 = NUM_4X4_BLOCKS_HIGH[b_size];
    let (bw, bh) = (bw4 * 4, bh4 * 4);
    let row0 = (mi_r as usize) * 4;
    let col0 = (mi_c as usize) * 4;
    let width = recon.width;
    // r426 — the leaf's OWN §5.9.2 `Lossless = LosslessArray[
    // segment_id ]` (per-segment on mixed frames; uniform on the
    // CodedLossless and plain-lossy configurations).
    let lossless = ictx.seg_lossless(segment_id);
    let qp = *seg_qp;
    // r489 — the bounded search's AC rounding offset (round to nearest
    // on the exhaustive path, bit-identical to the pre-r489 search).
    let round_64 = if ictx.limits.bounded {
        ictx.limits.quant_round_64
    } else {
        crate::encoder::forward_quantize::QUANT_ROUND_HALF
    };
    // r424 — the running per-TU fork (lossy arm only: the lossless
    // §5.11.47 guard never codes a tx-type symbol and the TU chain is
    // not searched).
    let mut tu_fork = match (&pricing, lossless) {
        (Some((twin, _)), false) => Some(twin.tu_fork()),
        _ => None,
    };
    let tu_ctx = pricing.map(|(_, params)| TuCtx {
        params,
        mi_row: mi_r,
        mi_col: mi_c,
        mi_size: b_size,
        base_x: col0 as u32,
        base_y: row0 as u32,
        is_inter: true,
        segment_id,
        y_mode: 0,
        use_filter_intra: false,
        filter_intra_mode: None,
    });

    // --- Luma residual over the §5.11.36 TU walk. ---
    let luma_tx = if lossless {
        TX_4X4
    } else {
        let mut t = MAX_TX_SIZE_RECT[b_size];
        for _ in 0..depth {
            t = SPLIT_TX_SIZE[t];
        }
        t
    };
    let (ltw, lth) = (TX_WIDTH[luma_tx], TX_HEIGHT[luma_tx]);
    let mut tu_order: Vec<(usize, usize)> = Vec::new();
    if lossless {
        // §5.11.34 direct row-major iteration (the `!is_inter ||
        // Lossless` arm).
        let mut ty = 0usize;
        while ty < bh {
            let mut tx = 0usize;
            while tx < bw {
                tu_order.push((tx, ty));
                tx += ltw;
            }
            ty += lth;
        }
    } else {
        // §5.11.36 transform-tree recursion order (`Max_Tx_Size_Rect`
        // covers the whole block, so exactly one tree — its
        // uniform-depth leaves in the §5.11.17 row-major visit).
        transform_tree_tu_order(0, 0, MAX_TX_SIZE_RECT[b_size], depth, &mut tu_order);
    }
    let mut residual_quant: Vec<Vec<i32>> = Vec::new();
    let mut luma_tx_types: Vec<u8> = Vec::new();
    // Block-relative luma-TU-grid map of committed §5.11.47 types —
    // the §5.11.40 chroma-inheritance source (`TxTypes[ y4 ][ x4 ]`).
    let tu_cols = bw / ltw;
    let mut tu_type_grid = vec![DCT_DCT as u8; tu_cols * (bh / lth)];
    for &(tx, ty) in &tu_order {
        let (tr, tc) = (row0 + ty, col0 + tx);
        let mut pred = vec![0u16; ltw * lth];
        for i in 0..lth {
            for j in 0..ltw {
                pred[i * ltw + j] = ictx.scratch[0][(tr + i) * width + (tc + j)];
            }
        }
        let (q, tt) = if lossless {
            (
                residual_tx(
                    crate::encoder::key_frame::SrcPlane::whole(&input.y, width),
                    &mut recon.y,
                    width,
                    tr,
                    tc,
                    luma_tx,
                    &pred,
                    0,
                    lossless,
                    DCT_DCT,
                    &qp,
                ),
                DCT_DCT as u8,
            )
        } else {
            // r411: §5.11.47 per-TU luma transform-type RD search over
            // the §5.11.48 INTER set for this TX size (r424: exact
            // chain pricing through the running fork when priced).
            residual_tx_search_luma_inter(
                crate::encoder::key_frame::SrcPlane::whole(&input.y, width),
                &mut recon.y,
                width,
                tr,
                tc,
                luma_tx,
                &pred,
                &qp,
                match (&mut tu_fork, &tu_ctx) {
                    (Some(f), Some(c)) => Some((f, c)),
                    _ => None,
                },
                ictx.limits.bounded && !ictx.limits.tx_full_set,
                round_64,
            )?
        };
        tu_bd_stamp(&mut recon.bd, 0, tc, tr, ltw, lth);
        residual_quant.push(q);
        luma_tx_types.push(tt);
        tu_type_grid[(ty / lth) * tu_cols + tx / ltw] = tt;
    }

    // --- Chroma (§5.11.34 `HasChroma` gate — r416). ---
    // A sub-8×8 leaf has chroma only on the bottom / right cell of
    // its 2×2 group (`bh4 == 1 && even MiRow` or `bw4 == 1 && even
    // MiCol` ⇒ no chroma planes); the `HasChroma` block's chroma
    // region is the §5.11.38 plane residual size of the block —
    // covering the WHOLE group at the `(MiCol >> subX) * MI_SIZE`
    // lifted origin. §5.11.34: the chroma TU size derives from the
    // block's committed `TxSize` — on the §5.11.16 var-tx arm that is
    // the recursion's last terminal-else `txSz` (the uniform TU size
    // here).
    let has_chroma = recon.num_planes > 1
        && (bh4 != 1 || recon.subsampling_y == 0 || (mi_r & 1) == 1)
        && (bw4 != 1 || recon.subsampling_x == 0 || (mi_c & 1) == 1);
    let (crow0, ccol0) = recon.chroma_origin(mi_r, mi_c);
    let (cbw, cbh) = match crate::cdf::get_plane_residual_size(
        b_size,
        1,
        recon.subsampling_x,
        recon.subsampling_y,
    ) {
        Some(psz) => (NUM_4X4_BLOCKS_WIDE[psz] * 4, NUM_4X4_BLOCKS_HIGH[psz] * 4),
        None => (0, 0),
    };
    let chroma_tx = if lossless {
        TX_4X4
    } else {
        get_tx_size(1, luma_tx, b_size, recon.subsampling_x, recon.subsampling_y).unwrap_or(TX_4X4)
    };
    let (ctw, cth) = (TX_WIDTH[chroma_tx], TX_HEIGHT[chroma_tx]);
    // §5.11.48 inter set at the CHROMA TX size — the §5.11.40
    // inheritance filter.
    let chroma_set = inter_tx_type_set(
        tx_size_sqr_index(chroma_tx) as u32,
        TX_SIZE_SQR_UP[chroma_tx] as u32,
        false,
    );
    let cw = recon.chroma_w;
    let (lift_x_sh, lift_y_sh) = (
        2 + u32::from(recon.subsampling_x),
        2 + u32::from(recon.subsampling_y),
    );
    // `plane` is the spec's plane subscript: it selects the scratch
    // prediction, the reconstruction plane and the coefficient contexts.
    #[allow(clippy::needless_range_loop)]
    for plane in 1..usize::from(recon.num_planes) {
        if !has_chroma {
            break;
        }
        let mut ty = 0usize;
        while ty < cbh {
            let mut tx = 0usize;
            while tx < cbw {
                let (tr, tc) = (crow0 + ty, ccol0 + tx);
                // §5.11.40 inter-chroma `TxType`: the luma cell at the
                // subsampling-lifted position `Max( MiRow/MiCol,
                // blockY/blockX << sub )`, filtered by the chroma-size
                // inter set. For >= 8×8 blocks the lift walks the
                // block's own luma TUs; on a sub-8×8 `HasChroma` leaf
                // the `Max` clip binds to the leaf origin (its own
                // first TU).
                let chroma_tt = if lossless || TX_SIZE_SQR_UP[chroma_tx] > crate::cdf::TX_32X32 {
                    DCT_DCT
                } else {
                    let lifted_x = ((tc >> 2) << lift_x_sh).saturating_sub(col0);
                    let lifted_y = ((tr >> 2) << lift_y_sh).saturating_sub(row0);
                    let luma_tt =
                        tu_type_grid[(lifted_y / lth) * tu_cols + lifted_x / ltw] as usize;
                    if crate::cdf::is_tx_type_in_set(true, chroma_set, luma_tt) {
                        luma_tt
                    } else {
                        DCT_DCT
                    }
                };
                let mut pred = vec![0u16; ctw * cth];
                for i in 0..cth {
                    for j in 0..ctw {
                        pred[i * ctw + j] = ictx.scratch[plane][(tr + i) * cw + (tc + j)];
                    }
                }
                let plane_buf = if plane == 1 {
                    &mut recon.u
                } else {
                    &mut recon.v
                };
                let q = crate::encoder::key_frame::residual_tx_avail(
                    crate::encoder::key_frame::SrcPlane::whole(
                        if plane == 1 { &input.u } else { &input.v },
                        cw,
                    ),
                    plane_buf,
                    cw,
                    tr,
                    tc,
                    chroma_tx,
                    &pred,
                    plane as u8,
                    lossless,
                    chroma_tt,
                    &qp,
                    ctw,
                    cth,
                    round_64,
                );
                tu_bd_stamp(&mut recon.bd, plane, tc, tr, ctw, cth);
                residual_quant.push(q);
                tx += ctw;
            }
            ty += cth;
        }
    }

    // §5.11.11 skip: 1 iff every TU quantised to zero (the recon then
    // equals the bare prediction on every plane). A skip leaf takes
    // the §5.11.16 else arm — no §5.11.17 trees.
    let all_zero = residual_quant.iter().all(|tu| tu.iter().all(|&q| q == 0));
    let skip = u8::from(all_zero);
    if all_zero {
        residual_quant.clear();
        luma_tx_types.clear();
    }
    // An all-DCT_DCT vector is the writer's back-compat default —
    // commit the compact empty form.
    if luma_tx_types.iter().all(|&t| t == DCT_DCT as u8) {
        luma_tx_types.clear();
    }

    let mut block = SyntaxBlock::skip_leaf(0, None);
    block.skip = skip;
    // r413 — §5.11.19/§5.11.20: a `skip == 1` leaf's segment_id is the
    // bit-silent `pred` cascade; a coded leaf commits the segment its
    // residual was quantised at.
    // r426 — under §5.9.14 `SegIdPreSkip = 1` (any inter-override
    // feature active) the segment id codes BEFORE skip, so a skip
    // leaf keeps its own committed segment.
    block.segment_id = if skip == 1 && !ictx.seg_id_pre_skip {
        ictx.segment_pred(mi_r, mi_c)
    } else {
        segment_id
    };
    block.residual_quant = residual_quant.into();
    block.residual_tx_type = luma_tx_types;
    if !lossless && skip == 0 && b_size > crate::cdf::BLOCK_4X4 {
        // §5.11.16 var-tx arm: one uniform tree per max-TU position
        // (`Max_Tx_Size_Rect` covers every block this driver codes).
        // BLOCK_4X4 takes the §5.11.16 else arm (`read_tx_size`) with
        // no trees.
        block.var_tx_trees = vec![uniform_var_tx_tree(MAX_TX_SIZE_RECT[b_size], depth)];
    }
    block.inter = Some(SyntaxInterBlock {
        ref_frame,
        y_mode,
        mv,
        ref_mv_idx,
        interp_filter: [filter; 2],
        skip_mode: 0,
        // r417 — inter-intra leaves commit the §5.11.29 bit-silent
        // derivation (the write pass validates the exact value).
        compound_type: match ii {
            Some((_, Some(_))) => crate::inter_pred::COMPOUND_WEDGE,
            Some(_) => crate::inter_pred::COMPOUND_INTRA,
            None => comp.ctype,
        },
        wedge_index: comp.wedge_index,
        wedge_sign: comp.wedge_sign,
        mask_type: comp.mask_type,
        interintra_mode: ii.map(|(m, _)| m),
        wedge_interintra: u8::from(matches!(ii, Some((_, Some(_))))),
        interintra_wedge_index: ii.and_then(|(_, w)| w).unwrap_or(0),
        motion_mode,
    });
    Ok(block)
}

/// Crude per-leaf rate proxy for the RD decisions — [`leaf_rate`]'s
/// coefficient model plus an MV-magnitude term for NEWMV leaves and a
/// small intra surcharge (intra blocks in inter frames also code
/// `is_inter = 0` against a heavily-inter-biased context).
fn p_leaf_rate(block: &SyntaxBlock) -> u64 {
    // r413 — a skip-mode leaf codes ONE §5.11.10 S() and nothing else
    // (every other value is derived); keep a small constant so the
    // trial can actually win against coded leaves.
    if block.inter.as_ref().is_some_and(|ib| ib.skip_mode != 0) {
        return 2;
    }
    let mut rate = leaf_rate(block);
    match &block.inter {
        Some(ib) => {
            if ib.ref_frame[0] != 1 {
                // §5.11.25 single-ref cascade surcharge on the
                // non-LAST reference.
                rate += 1;
            }
            // r415 — §5.11.29 masked side-data surcharge.
            match ib.compound_type {
                crate::inter_pred::COMPOUND_WEDGE => rate += 6,
                crate::inter_pred::COMPOUND_DIFFWTD => rate += 3,
                _ => {}
            }
            match ib.y_mode {
                MODE_NEWMV => {
                    let bits = |v: i32| u64::from(34 - v.unsigned_abs().leading_zeros());
                    rate += 6 + bits(ib.mv[0][0]) + bits(ib.mv[0][1]);
                }
                MODE_NEARESTMV => rate += 3,
                MODE_NEARMV => rate += 4 + u64::from(ib.ref_mv_idx.saturating_sub(1)),
                MODE_NEAREST_NEARESTMV => rate += 6,
                MODE_NEAR_NEARMV => rate += 7 + u64::from(ib.ref_mv_idx.saturating_sub(1)),
                MODE_NEW_NEWMV => {
                    let bits = |v: i32| u64::from(34 - v.unsigned_abs().leading_zeros());
                    rate += 8
                        + bits(ib.mv[0][0])
                        + bits(ib.mv[0][1])
                        + bits(ib.mv[1][0])
                        + bits(ib.mv[1][1]);
                }
                // GLOBALMV / GLOBAL_GLOBALMV / the remaining compound
                // modes — cascade context bits plus headroom.
                _ => rate += 4 + 3 * u64::from(ib.ref_frame[1] > 0),
            }
        }
        None => rate += 16,
    }
    rate
}

/// Recursive rate proxy over a candidate subtree.
fn p_tree_rate(node: &SyntaxNode) -> u64 {
    match node {
        SyntaxNode::Leaf(b) => p_leaf_rate(b),
        SyntaxNode::Split(children) => 4 + children.iter().map(|c| p_tree_rate(c)).sum::<u64>(),
        SyntaxNode::Horz(_) | SyntaxNode::Vert(_) => {
            4 + node
                .asymmetric_blocks()
                .iter()
                .map(|b| p_leaf_rate(b))
                .sum::<u64>()
        }
        // r413 — the EXT-alphabet shapes carry a slightly larger
        // partition-symbol weight.
        _ => {
            5 + node
                .asymmetric_blocks()
                .iter()
                .map(|b| p_leaf_rate(b))
                .sum::<u64>()
        }
    }
}

/// r426 — the §5.11.22 INTRA fallback candidate with per-segment
/// lossless awareness: a leaf overlapping the exactness-demand mask
/// codes its intra arm ON THE LOSSLESS SEGMENT — the KEY driver runs
/// with the segment's quantiser (`qindex = 0`) and the `Lossless`
/// leaf shape (TX_4X4 / WHT / row-major §5.11.34 walk), and every
/// candidate is priced carrying the committed segment id — while
/// every other leaf keeps the r413 segment-0 shape. Skip leaves take
/// the §5.11.20 bit-silent pred cascade on both arms (a skip leaf in
/// a lossless coding pass has an all-zero qindex-0 residual, i.e. an
/// EXACT bare prediction, so the demand contract holds whatever
/// segment the cascade yields).
#[allow(clippy::too_many_arguments)]
fn encode_intra_candidate(
    r: u32,
    c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &PSearchCtx,
    pricing: Option<(&RateTwin, &SyntaxFrameParams)>,
) -> Result<SyntaxBlock, Error> {
    if !ictx.demands_exact(r, c, b_size) {
        let mut leaf = encode_leaf_sq(
            r,
            c,
            b_size,
            &crate::encoder::key_frame::SourceView::whole(input),
            recon,
            pricing,
        )?;
        // r413 — a skip intra leaf inherits the §5.11.20 `pred`
        // (bit-silent); a coded intra leaf keeps segment 0 (its
        // residual ran at the frame quantiser — `alt_q[ 0 ] == 0`).
        if !ictx.seg_alt_q.is_empty() && leaf.skip == 1 && !ictx.seg_id_pre_skip {
            leaf.segment_id = ictx.segment_pred(r, c);
            // r426 — a lossless pred segment flips §5.11.15 to the
            // bit-silent TX_4X4 default; the skip leaf's lossy tx
            // commitment reverts to `None`.
            if ictx.seg_lossless(leaf.segment_id) {
                leaf.tx_size = None;
            }
        }
        stamp_delta_q(&mut leaf, b_size, ictx, pricing);
        return Ok(leaf);
    }
    let ll_seg = ictx
        .lossless_seg
        .expect("demand mask requires a lossless segment (validated at arm time)");
    // Scoped swap: the KEY driver reads its frame arm from
    // `recon.qp` / `recon.lossless`; the demanded leaf runs on the
    // lossless segment's qindex-0 configuration.
    let saved_qp = recon.qp;
    let saved_lossless = recon.lossless;
    // r429 — keep the frame's real §6.4.1 `BitDepth` on the swapped-in
    // lossless bundle (the WHT chain's clip + the intra fallback's λ
    // are depth-keyed; see the `seg_qp` bug-fix note).
    recon.qp = QuantizerParams::neutral(0, saved_qp.bit_depth);
    recon.lossless = true;
    let out = crate::encoder::key_frame::encode_leaf_sq_seg(
        r,
        c,
        b_size,
        &crate::encoder::key_frame::SourceView::whole(input),
        recon,
        pricing,
        Some(ll_seg),
    );
    recon.qp = saved_qp;
    recon.lossless = saved_lossless;
    let mut leaf = out?;
    // The §5.11.19 skip arm is bit-silent — the override never
    // survives on a skip leaf (already applied inside the ladder for
    // priced candidates; re-derive here for the heuristic path).
    // r426: under SegIdPreSkip the id codes pre-skip and stands.
    if leaf.skip == 1 && !ictx.seg_id_pre_skip {
        leaf.segment_id = ictx.segment_pred(r, c);
    }
    stamp_delta_q(&mut leaf, b_size, ictx, pricing);
    Ok(leaf)
}

/// Recursive §5.11.4 rate-distortion partition search for a P-frame:
/// at every fully-in-frame square node from `BLOCK_64X64` down to
/// `BLOCK_8X8`, trial-encode an INTER leaf and an INTRA leaf against
/// the same starting state, and (above `BLOCK_8X8`) both against a
/// `PARTITION_SPLIT` of four recursively-searched quadrants, keeping
/// the lowest `D + λ·R`. `BLOCK_8X8` is the P-frame leaf floor (see
/// the module docs). Frame-edge nodes take the §5.11.4 forced split.
#[allow(clippy::too_many_arguments)]
fn build_p_search_tree(
    r: u32,
    c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    twin: &mut RateTwin,
    params: &SyntaxFrameParams,
    model: RateModel,
) -> Result<(SyntaxNode, u64), Error> {
    if r >= recon.mi_rows || c >= recon.mi_cols {
        return Ok((SyntaxNode::dummy_oob(), 0));
    }
    // r416 — sub-8×8 floor: a BLOCK_4X4 node (reachable only through
    // PARTITION_SPLIT at BLOCK_8X8, and always fully inside — dims
    // are multiples of 8) is a single leaf. r417 — the r416
    // inter-only policy is lifted: the node RD-trials the §5.11.22
    // INTRA arm against the fully-searched inter leaf (the same
    // A-vs-B comparison the >= 8×8 nodes run). A mixed 2×2 group
    // (`RefFrames[ .. ][ 0 ] == INTRA_FRAME` on any cell) drives the
    // §5.11.33 `someUseIntra` chroma arm on the group's inter
    // `HasChroma` leaf — the search predicts through the decoder's
    // own driver over the live grids, so the split is exact on both
    // sides.
    if b_size == BLOCK_4X4 {
        return p_search_leaf_4x4(r, c, b_size, input, recon, ictx, twin, params, model);
    }
    let n4 = NUM_4X4_BLOCKS_WIDE[b_size] as u32;
    let half = n4 >> 1;
    let sub = crate::cdf::partition_subsize(crate::cdf::PARTITION_SPLIT, b_size)
        .ok_or(Error::PartitionWalkOutOfRange)?;
    let fully_inside = r + n4 <= recon.mi_rows && c + n4 <= recon.mi_cols;

    if !fully_inside {
        // §5.11.4 forced arms (dims are multiples of 8, so BLOCK_8X8
        // nodes are always fully inside and the recursion terminates;
        // the partition arm may still cost bits — the `split_or_*`
        // half-straddle bools).
        let mut cost = twin.commit_partition_symbol(crate::cdf::PARTITION_SPLIT, r, c, b_size)?;
        let (nw, c0) = build_p_search_tree(r, c, sub, input, recon, ictx, twin, params, model)?;
        let (ne, c1) =
            build_p_search_tree(r, c + half, sub, input, recon, ictx, twin, params, model)?;
        let (sw, c2) =
            build_p_search_tree(r + half, c, sub, input, recon, ictx, twin, params, model)?;
        let (se, c3) = build_p_search_tree(
            r + half,
            c + half,
            sub,
            input,
            recon,
            ictx,
            twin,
            params,
            model,
        )?;
        cost += c0 + c1 + c2 + c3;
        let children = [Box::new(nw), Box::new(ne), Box::new(sw), Box::new(se)];
        return Ok((SyntaxNode::Split(children), cost));
    }

    // Candidates A, B, D..K — every non-split shape — run in their own
    // frame; only the winner's record stays alive across the split
    // recursion below.
    let leafish = p_search_leafish(r, c, b_size, input, recon, ictx, twin, params, model)?;
    let lambda = leafish.lambda;
    let score_of = |d: u64, cost256: u64, h_rate: u64| -> u64 {
        match model {
            RateModel::Twin => score256(d, lambda, cost256),
            RateModel::Heuristic => score256(d, lambda, h_rate * 256),
        }
    };

    // Candidate C: PARTITION_SPLIT into four recursively-searched
    // quadrants (NW/NE/SW/SE dispatch order — the mirror currently
    // holds the pre-node state, so each child's §7.10.2 scan sees its
    // earlier siblings' committed stamps exactly as the write pass
    // will; the twin fork enters each child holding the SPLIT arm +
    // earlier siblings' symbols, exactly like the writer).
    let mut twin_split = twin.clone();
    let mut cost_split =
        twin_split.commit_partition_symbol(crate::cdf::PARTITION_SPLIT, r, c, b_size)?;
    let (nw, c0) = build_p_search_tree(
        r,
        c,
        sub,
        input,
        recon,
        ictx,
        &mut twin_split,
        params,
        model,
    )?;
    let (ne, c1) = build_p_search_tree(
        r,
        c + half,
        sub,
        input,
        recon,
        ictx,
        &mut twin_split,
        params,
        model,
    )?;
    let (sw, c2) = build_p_search_tree(
        r + half,
        c,
        sub,
        input,
        recon,
        ictx,
        &mut twin_split,
        params,
        model,
    )?;
    let (se, c3) = build_p_search_tree(
        r + half,
        c + half,
        sub,
        input,
        recon,
        ictx,
        &mut twin_split,
        params,
        model,
    )?;
    cost_split += c0 + c1 + c2 + c3;
    let children = [Box::new(nw), Box::new(ne), Box::new(sw), Box::new(se)];
    let d_split = region_distortion(
        recon,
        &crate::encoder::key_frame::SourceView::whole(input),
        r,
        c,
        n4 as usize,
    );
    let h_rate_split = children.iter().map(|ch| p_tree_rate(ch)).sum::<u64>() + 4;
    let score_split = score_of(d_split, cost_split, h_rate_split);

    if leafish.score <= score_split {
        let leafish = *leafish;
        restore_region(recon, r, c, &leafish.region);
        ictx.mirror.restore_encoder_stamp_rect(&leafish.mirror);
        ictx.restore_grids_rect(&leafish.grids);
        *twin = leafish.twin;
        Ok((leafish.node, leafish.cost))
    } else {
        *twin = twin_split;
        Ok((SyntaxNode::Split(children), cost_split))
    }
}

/// The non-split winner of one [`build_p_search_tree`] node: the
/// best of the single INTER leaf, the single INTRA leaf and every
/// asymmetric §5.11.4 shape, with the reconstruction / mirror / grid
/// state and the twin fork it leaves behind. Held on the heap while
/// the node recurses into its `PARTITION_SPLIT` quadrants, so a
/// recursion level keeps a pointer rather than the candidates'
/// working state on the stack.
struct PLeafish {
    node: SyntaxNode,
    region: RegionSnapshot,
    mirror: crate::cdf::EncoderStampSnapshot,
    grids: DriverGridSnapshot,
    score: u64,
    twin: RateTwin,
    cost: u64,
    /// The node's `λ` (read before any trial ran).
    lambda: u64,
}

/// The `BLOCK_4X4` node of [`build_p_search_tree`] (see there).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn p_search_leaf_4x4(
    r: u32,
    c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    twin: &mut RateTwin,
    params: &SyntaxFrameParams,
    model: RateModel,
) -> Result<(SyntaxNode, u64), Error> {
    let lambda = lambda_for(&recon.qp);
    // Group-aligned snapshot rect: a `HasChroma` 4×4 leaf codes
    // the WHOLE 2×2 group's chroma (§5.11.38 plane residual size
    // at the lifted origin) — trials must not leak between arms.
    let (sr, sc) = (r & !1, c & !1);
    let before = save_region_wh(recon, sr, sc, 2, 2);
    let m_before = ictx.mirror.snapshot_encoder_stamp_rect(r, c, 1);

    // Candidate A: the fully-searched INTER leaf.
    let inter_leaf = encode_inter_leaf(
        r,
        c,
        b_size,
        input,
        recon,
        ictx,
        (model == RateModel::Twin).then_some((&*twin, params)),
    )?;
    ictx.stamp_leaf(
        &inter_leaf,
        r,
        c,
        b_size,
        ictx.seg_lossless(inter_leaf.segment_id),
    );
    let d_inter = region_distortion_wh(
        recon,
        &crate::encoder::key_frame::SourceView::whole(input),
        sr,
        sc,
        2,
        2,
    );
    let h_rate_inter = p_leaf_rate(&inter_leaf);
    let node_inter = SyntaxNode::Leaf(Box::new(inter_leaf));
    let mut twin_inter = twin.clone();
    let cost_inter = twin_inter.commit_subtree(&node_inter, r, c, b_size, params)?;
    let score_inter = match model {
        RateModel::Twin => score256(d_inter, lambda, cost_inter),
        RateModel::Heuristic => score256(d_inter, lambda, h_rate_inter * 256),
    };
    let after_inter = save_region_wh(recon, sr, sc, 2, 2);
    let m_after_inter = ictx.mirror.snapshot_encoder_stamp_rect(r, c, 1);
    restore_region(recon, sr, sc, &before);
    ictx.mirror.restore_encoder_stamp_rect(&m_before);

    // Candidate B: the §5.11.22 INTRA leaf (the KEY driver's 4×4
    // arm — group-chroma coding on the `HasChroma` SE cell).
    let intra_leaf = encode_intra_candidate(
        r,
        c,
        b_size,
        input,
        recon,
        ictx,
        (model == RateModel::Twin).then_some((&*twin, params)),
    )?;
    ictx.stamp_leaf(
        &intra_leaf,
        r,
        c,
        b_size,
        ictx.seg_lossless(intra_leaf.segment_id),
    );
    let d_intra = region_distortion_wh(
        recon,
        &crate::encoder::key_frame::SourceView::whole(input),
        sr,
        sc,
        2,
        2,
    );
    let h_rate_intra = p_leaf_rate(&intra_leaf);
    let node_intra = SyntaxNode::Leaf(Box::new(intra_leaf));
    let mut twin_intra = twin.clone();
    let cost_intra = twin_intra.commit_subtree(&node_intra, r, c, b_size, params)?;
    let score_intra = match model {
        RateModel::Twin => score256(d_intra, lambda, cost_intra),
        RateModel::Heuristic => score256(d_intra, lambda, h_rate_intra * 256),
    };

    if score_inter <= score_intra {
        restore_region(recon, sr, sc, &after_inter);
        ictx.mirror.restore_encoder_stamp_rect(&m_after_inter);
        let SyntaxNode::Leaf(inter_leaf) = &node_inter else {
            unreachable!("candidate A is a leaf");
        };
        // Re-stamp the inter winner's mirror footprint (the intra
        // trial overwrote the mi cell); the driver grids already
        // hold the winner's stamps ([`encode_inter_leaf`]'s
        // final-predict guarantee — candidate B never touches
        // them).
        ictx.stamp_leaf(
            inter_leaf,
            r,
            c,
            b_size,
            ictx.seg_lossless(inter_leaf.segment_id),
        );
        *twin = twin_inter;
        return Ok((node_inter, cost_inter));
    }
    // Driver-grid intra stamps for the committed winner: a later
    // group cell's §5.11.33 `someUseIntra` scan must see
    // `RefFrames[ .. ][ 0 ] == INTRA_FRAME` here.
    let SyntaxNode::Leaf(intra_leaf) = &node_intra else {
        unreachable!("candidate B is a leaf");
    };
    ictx.stamp_intra_leaf_grids(r, c, b_size, intra_leaf.y_mode);
    *twin = twin_intra;
    Ok((node_intra, cost_intra))
}

/// Candidates A, B and D..K of a fully-inside [`build_p_search_tree`]
/// node (everything but `PARTITION_SPLIT`). Leaves the reconstruction,
/// the mirror and the driver grids in their pre-node state and `twin`
/// untouched; the winner's state travels in the returned record.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn p_search_leafish(
    r: u32,
    c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    twin: &RateTwin,
    params: &SyntaxFrameParams,
    model: RateModel,
) -> Result<Box<PLeafish>, Error> {
    let n4 = NUM_4X4_BLOCKS_WIDE[b_size] as u32;
    let half = n4 >> 1;
    let sub = crate::cdf::partition_subsize(crate::cdf::PARTITION_SPLIT, b_size)
        .ok_or(Error::PartitionWalkOutOfRange)?;
    let lambda = lambda_for(&recon.qp);
    let before = save_region(recon, r, c, n4 as usize);
    // r412: the driver mirror follows the same trial / rollback
    // discipline as the pixel planes — every candidate leaves the
    // mirror holding ITS committed stamps, and the loser's stamps are
    // rolled back so subsequent §7.10.2 scans see only the winner.
    // r419: the §5.11.5 driver grids join the discipline — the OBMC
    // neighbour scan reads committed above/left cells through them,
    // so a losing trial's stamps must not survive the node.
    let m_before = ictx.mirror.snapshot_encoder_stamp_rect(r, c, n4);
    let g_before = ictx.snapshot_grids_rect(r, c, n4);

    // Per-candidate scoring: exact twin bits (the candidate node's
    // full symbol sequence committed to a twin fork) under the twin
    // model, the pre-r421 proxies (scaled by 256 — identical
    // decisions) under the heuristic model.
    let score_of = |d: u64, cost256: u64, h_rate: u64| -> u64 {
        match model {
            RateModel::Twin => score256(d, lambda, cost256),
            RateModel::Heuristic => score256(d, lambda, h_rate * 256),
        }
    };

    // Candidate A: one INTER leaf.
    let inter_leaf = encode_inter_leaf(
        r,
        c,
        b_size,
        input,
        recon,
        ictx,
        (model == RateModel::Twin).then_some((twin, params)),
    )?;
    ictx.stamp_leaf(
        &inter_leaf,
        r,
        c,
        b_size,
        ictx.seg_lossless(inter_leaf.segment_id),
    );
    let d_inter = region_distortion(
        recon,
        &crate::encoder::key_frame::SourceView::whole(input),
        r,
        c,
        n4 as usize,
    );
    let h_rate_inter = p_leaf_rate(&inter_leaf);
    let node_inter = SyntaxNode::Leaf(Box::new(inter_leaf));
    let mut twin_inter = twin.clone();
    let cost_inter = twin_inter.commit_subtree(&node_inter, r, c, b_size, params)?;
    let score_inter = score_of(d_inter, cost_inter, h_rate_inter);
    let after_inter = save_region(recon, r, c, n4 as usize);
    let m_after_inter = ictx.mirror.snapshot_encoder_stamp_rect(r, c, n4);
    let g_after_inter = ictx.snapshot_grids_rect(r, c, n4);
    restore_region(recon, r, c, &before);
    ictx.mirror.restore_encoder_stamp_rect(&m_before);
    ictx.restore_grids_rect(&g_before);

    // Candidate B: one INTRA leaf (§5.11.22 arm) with the KEY
    // driver's §5.11.15 tx_depth RD search (TX_MODE_SELECT on the
    // lossy arm; the lossless arm stays on the TX_4X4 grid).
    let intra_leaf = encode_intra_candidate(
        r,
        c,
        b_size,
        input,
        recon,
        ictx,
        (model == RateModel::Twin).then_some((twin, params)),
    )?;
    ictx.stamp_leaf(
        &intra_leaf,
        r,
        c,
        b_size,
        ictx.seg_lossless(intra_leaf.segment_id),
    );
    // r419 — driver-grid intra stamps (the decode walker's grid-fill
    // twins): a later leaf's OBMC neighbour scan must see
    // `RefFrames[ .. ][ 0 ] == INTRA_FRAME` on a committed intra
    // region, exactly as the decoder will.
    ictx.stamp_intra_leaf_grids(r, c, b_size, intra_leaf.y_mode);
    let d_intra = region_distortion(
        recon,
        &crate::encoder::key_frame::SourceView::whole(input),
        r,
        c,
        n4 as usize,
    );
    let h_rate_intra = p_leaf_rate(&intra_leaf);
    let node_intra = SyntaxNode::Leaf(Box::new(intra_leaf));
    let mut twin_intra = twin.clone();
    let cost_intra = twin_intra.commit_subtree(&node_intra, r, c, b_size, params)?;
    let score_intra = score_of(d_intra, cost_intra, h_rate_intra);
    let after_intra = save_region(recon, r, c, n4 as usize);
    let m_after_intra = ictx.mirror.snapshot_encoder_stamp_rect(r, c, n4);
    let g_after_intra = ictx.snapshot_grids_rect(r, c, n4);
    restore_region(recon, r, c, &before);
    ictx.mirror.restore_encoder_stamp_rect(&m_before);
    ictx.restore_grids_rect(&g_before);

    // Running best over the non-split candidates: NONE-leaf first,
    // then the r412 HORZ / VERT rectangular trials. Each entry
    // carries its committed twin fork + exact cost.
    let mut best_node: (
        SyntaxNode,
        RegionSnapshot,
        _,
        DriverGridSnapshot,
        u64,
        RateTwin,
        u64,
    ) = if score_inter <= score_intra {
        (
            node_inter,
            after_inter,
            m_after_inter,
            g_after_inter,
            score_inter,
            twin_inter,
            cost_inter,
        )
    } else {
        (
            node_intra,
            after_intra,
            m_after_intra,
            g_after_intra,
            score_intra,
            twin_intra,
            cost_intra,
        )
    };

    // Candidates D..K: every asymmetric §5.11.4 partition — r412
    // PARTITION_HORZ / PARTITION_VERT (two rectangular INTER halves)
    // plus the r413 EXT-alphabet shapes (HORZ_A / HORZ_B / VERT_A /
    // VERT_B T-shapes with mixed splitSize/subSize leaves, and the
    // HORZ_4 / VERT_4 four-strip shapes at BLOCK_16X16..=BLOCK_64X64).
    // Sub-blocks are encoded in §5.11.4 dispatch order, so each later
    // block's §7.10.2 scan and prediction see the earlier blocks'
    // stamps exactly as the decoder will. Intra sub-blocks stay the
    // NONE-leaf's and SPLIT's territory.
    let quarter = half >> 1;
    let split_sz = sub;
    for part in [
        PARTITION_HORZ,
        PARTITION_VERT,
        crate::cdf::PARTITION_HORZ_A,
        crate::cdf::PARTITION_HORZ_B,
        crate::cdf::PARTITION_VERT_A,
        crate::cdf::PARTITION_VERT_B,
        crate::cdf::PARTITION_HORZ_4,
        crate::cdf::PARTITION_VERT_4,
    ] {
        let psub = match crate::cdf::partition_subsize(part, b_size) {
            Some(sz) => sz,
            None => continue,
        };
        // §5.11.4: the EXT alphabet (T-shapes + HORZ_4 / VERT_4) only
        // exists above BLOCK_8X8 — the 8×8 partition symbol is the
        // 4-value NONE / HORZ / VERT / SPLIT alphabet. (r416: the
        // former sub-8 strip skip is lifted — HORZ / VERT at 8×8 code
        // 8×4 / 4×8 leaves and HORZ_4 / VERT_4 at 16×16 code 16×4 /
        // 4×16 strips.)
        if b_size == BLOCK_8X8 && !matches!(part, PARTITION_HORZ | PARTITION_VERT) {
            continue;
        }
        // r427 — §5.11.38 admissibility: under 4:2:2 the tall shapes
        // (VERT 32×64, VERT_4 4×16 strips, ...) subsample to
        // BLOCK_INVALID chroma and must never be elected (see
        // `key_frame::chroma_partition_ok`).
        if !crate::encoder::key_frame::chroma_partition_ok(recon, psub) {
            continue;
        }
        // §5.11.4 sub-block geometry per partition, in dispatch order.
        let cells: Vec<(u32, u32, usize)> = match part {
            PARTITION_HORZ => vec![(r, c, psub), (r + half, c, psub)],
            PARTITION_VERT => vec![(r, c, psub), (r, c + half, psub)],
            crate::cdf::PARTITION_HORZ_A => vec![
                (r, c, split_sz),
                (r, c + half, split_sz),
                (r + half, c, psub),
            ],
            crate::cdf::PARTITION_HORZ_B => vec![
                (r, c, psub),
                (r + half, c, split_sz),
                (r + half, c + half, split_sz),
            ],
            crate::cdf::PARTITION_VERT_A => vec![
                (r, c, split_sz),
                (r + half, c, split_sz),
                (r, c + half, psub),
            ],
            crate::cdf::PARTITION_VERT_B => vec![
                (r, c, psub),
                (r, c + half, split_sz),
                (r + half, c + half, split_sz),
            ],
            crate::cdf::PARTITION_HORZ_4 => (0..4u32).map(|i| (r + quarter * i, c, psub)).collect(),
            _ => (0..4u32).map(|i| (r, c + quarter * i, psub)).collect(),
        };
        // r421 — a RUNNING twin fork threads the shape's blocks in
        // §5.11.4 dispatch order: each later block's leaf-internal
        // pricing AND the writer's own commitment validation (the
        // §5.11.27 cascade in particular) see the earlier siblings'
        // committed mirror stamps, exactly like the emitting pass.
        let mut twin_shape = twin.clone();
        let mut cost_shape = twin_shape.commit_partition_symbol(part, r, c, b_size)?;
        let mut blocks: Vec<SyntaxBlock> = Vec::with_capacity(cells.len());
        let mut h_rate = if cells.len() == 2 { 4 } else { 5 };
        for &(rr, cc, sz) in &cells {
            let blk = encode_inter_leaf(
                rr,
                cc,
                sz,
                input,
                recon,
                ictx,
                (model == RateModel::Twin).then_some((&twin_shape, params)),
            )?;
            ictx.stamp_leaf(&blk, rr, cc, sz, ictx.seg_lossless(blk.segment_id));
            h_rate += p_leaf_rate(&blk);
            cost_shape += twin_shape.commit_block(&blk, rr, cc, sz, params)?;
            blocks.push(blk);
        }
        let d = region_distortion(
            recon,
            &crate::encoder::key_frame::SourceView::whole(input),
            r,
            c,
            n4 as usize,
        );
        let bx = |b: SyntaxBlock| Box::new(b);
        let node = match part {
            PARTITION_HORZ | PARTITION_VERT => {
                let mut it = blocks.into_iter();
                let pair = [bx(it.next().unwrap()), bx(it.next().unwrap())];
                if part == PARTITION_HORZ {
                    SyntaxNode::Horz(pair)
                } else {
                    SyntaxNode::Vert(pair)
                }
            }
            crate::cdf::PARTITION_HORZ_A
            | crate::cdf::PARTITION_HORZ_B
            | crate::cdf::PARTITION_VERT_A
            | crate::cdf::PARTITION_VERT_B => {
                let mut it = blocks.into_iter();
                let trio = [
                    bx(it.next().unwrap()),
                    bx(it.next().unwrap()),
                    bx(it.next().unwrap()),
                ];
                match part {
                    crate::cdf::PARTITION_HORZ_A => SyntaxNode::HorzA(trio),
                    crate::cdf::PARTITION_HORZ_B => SyntaxNode::HorzB(trio),
                    crate::cdf::PARTITION_VERT_A => SyntaxNode::VertA(trio),
                    _ => SyntaxNode::VertB(trio),
                }
            }
            _ => {
                let mut it = blocks.into_iter();
                let four = [
                    bx(it.next().unwrap()),
                    bx(it.next().unwrap()),
                    bx(it.next().unwrap()),
                    bx(it.next().unwrap()),
                ];
                if part == crate::cdf::PARTITION_HORZ_4 {
                    SyntaxNode::Horz4(four)
                } else {
                    SyntaxNode::Vert4(four)
                }
            }
        };
        let score = score_of(d, cost_shape, h_rate);
        if score < best_node.4 {
            best_node = (
                node,
                save_region(recon, r, c, n4 as usize),
                ictx.mirror.snapshot_encoder_stamp_rect(r, c, n4),
                ictx.snapshot_grids_rect(r, c, n4),
                score,
                twin_shape,
                cost_shape,
            );
        }
        restore_region(recon, r, c, &before);
        ictx.mirror.restore_encoder_stamp_rect(&m_before);
        ictx.restore_grids_rect(&g_before);
    }
    let (node, region, mirror, grids, score, twin, cost) = best_node;
    Ok(Box::new(PLeafish {
        node,
        region,
        mirror,
        grids,
        score,
        twin,
        cost,
        lambda,
    }))
}

// ---------------------------------------------------------------------
// r489 — the bounded inter search (every `GopEffort` below `Best`).
// ---------------------------------------------------------------------

/// Sum of absolute luma differences between the `bw × bh` source block
/// at `(row0, col0)` and the reference displaced by the integer vector
/// `(dy, dx)`, reading the reference with the §7.11.3.3 edge clamp.
/// Gives up (returning a value above `limit`) as soon as the running
/// sum passes `limit`.
#[allow(clippy::too_many_arguments)]
fn block_sad(
    src: &[u16],
    ref_y: &[u16],
    width: usize,
    height: usize,
    row0: usize,
    col0: usize,
    bw: usize,
    bh: usize,
    dy: i32,
    dx: i32,
    limit: u64,
) -> u64 {
    let (ry, rx) = (row0 as i32 + dy, col0 as i32 + dx);
    let mut sad = 0u64;
    if ry >= 0 && rx >= 0 && ry as usize + bh <= height && rx as usize + bw <= width {
        let (ry, rx) = (ry as usize, rx as usize);
        for i in 0..bh {
            let a = &src[(row0 + i) * width + col0..][..bw];
            let b = &ref_y[(ry + i) * width + rx..][..bw];
            sad += a
                .iter()
                .zip(b)
                .map(|(&x, &y)| u64::from(x.abs_diff(y)))
                .sum::<u64>();
            if sad > limit {
                return sad;
            }
        }
        return sad;
    }
    for i in 0..bh {
        let sy = (ry + i as i32).clamp(0, height as i32 - 1) as usize;
        let a = &src[(row0 + i) * width + col0..][..bw];
        for (j, &x) in a.iter().enumerate() {
            let sx = (rx + j as i32).clamp(0, width as i32 - 1) as usize;
            sad += u64::from(x.abs_diff(ref_y[sy * width + sx]));
        }
        if sad > limit {
            return sad;
        }
    }
    sad
}

/// Bit length of a vector-difference component (the growth of the
/// §5.11.32 class + magnitude symbols with the difference).
fn mv_component_bits(d: i32) -> u64 {
    u64::from(34 - d.unsigned_abs().leading_zeros())
}

/// r489 — bounded integer-pel motion search: the best of the `seeds`
/// (integer `[dy, dx]` vectors — the zero vector, the §7.10.2 stack
/// predictors, the neighbouring blocks' settled vectors), then a
/// shrinking four-point pattern (steps 4, 2, 1 — each step walks while
/// it improves, at most `MAX_WALK` moves) and a final eight-point ring.
/// The cost is SAD plus `lambda_sad` times the bit-length of the
/// difference to `seeds[0]`; a start already under `good_sad` is
/// returned as is. Vectors stay inside `±range` per axis. Returns the
/// vector and its SAD.
#[allow(clippy::too_many_arguments)]
fn motion_search_bounded(
    src: &[u16],
    ref_y: &[u16],
    width: usize,
    height: usize,
    row0: usize,
    col0: usize,
    bw: usize,
    bh: usize,
    seeds: &[[i32; 2]],
    range: i32,
    lambda_sad: u64,
    good_sad: u64,
) -> ([i32; 2], u64) {
    const MAX_WALK: usize = 6;
    let pred = seeds.first().copied().unwrap_or([0, 0]);
    let mv_cost = |v: [i32; 2]| -> u64 {
        lambda_sad * (mv_component_bits(v[0] - pred[0]) + mv_component_bits(v[1] - pred[1]))
    };
    let eval = |v: [i32; 2], limit: u64| -> (u64, u64) {
        let mc = mv_cost(v);
        let sad = block_sad(
            src,
            ref_y,
            width,
            height,
            row0,
            col0,
            bw,
            bh,
            v[0],
            v[1],
            limit.saturating_sub(mc),
        );
        (sad + mc, sad)
    };
    let clampv = |v: [i32; 2]| [v[0].clamp(-range, range), v[1].clamp(-range, range)];
    let mut best_v = clampv(pred);
    let (mut best_cost, mut best_sad) = eval(best_v, u64::MAX);
    for (k, &s) in seeds.iter().enumerate().skip(1) {
        let v = clampv(s);
        if v == best_v || seeds[..k].iter().any(|&p| clampv(p) == v) {
            continue;
        }
        let (c, sad) = eval(v, best_cost);
        if c < best_cost {
            (best_cost, best_sad, best_v) = (c, sad, v);
        }
    }
    if best_sad <= good_sad {
        return (best_v, best_sad);
    }
    for step in [4i32, 2, 1] {
        for _ in 0..MAX_WALK {
            let center = best_v;
            for (oy, ox) in [(-step, 0), (step, 0), (0, -step), (0, step)] {
                let v = [center[0] + oy, center[1] + ox];
                if v != clampv(v) {
                    continue;
                }
                let (c, sad) = eval(v, best_cost);
                if c < best_cost {
                    (best_cost, best_sad, best_v) = (c, sad, v);
                }
            }
            if best_v == center {
                break;
            }
        }
    }
    let center = best_v;
    for (oy, ox) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
        let v = [center[0] + oy, center[1] + ox];
        if v != clampv(v) {
            continue;
        }
        let (c, sad) = eval(v, best_cost);
        if c < best_cost {
            (best_cost, best_sad, best_v) = (c, sad, v);
        }
    }
    (best_v, best_sad)
}

/// Luma SSD between the source block and the prediction scratch.
fn scratch_luma_ssd(
    input: &YuvFrame,
    ictx: &PSearchCtx,
    row0: usize,
    col0: usize,
    bw: usize,
    bh: usize,
    width: usize,
) -> u64 {
    let mut ssd = 0u64;
    for i in 0..bh {
        let a = &input.y[(row0 + i) * width + col0..][..bw];
        let b = &ictx.scratch[0][(row0 + i) * width + col0..][..bw];
        ssd += a
            .iter()
            .zip(b)
            .map(|(&x, &y)| {
                let d = u64::from(x.abs_diff(y));
                d * d
            })
            .sum::<u64>();
    }
    ssd
}

/// r489 — the bounded twin of [`encode_inter_leaf_modes`]: one
/// predictor-seeded integer search per reference with sub-pel
/// refinement around its winner, luma-only candidate scoring through
/// the decoder's own §7.11.3 kernel, reference / compound pruning once
/// a candidate predicts the block to within the quantiser's noise, and
/// one residual pass. The committed leaf is predicted over every plane
/// through the same kernel, so the reconstruction is the decoder's by
/// construction.
#[allow(clippy::too_many_arguments)]
fn encode_inter_leaf_bounded(
    mi_r: u32,
    mi_c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    pricing: Option<(&RateTwin, &SyntaxFrameParams)>,
) -> Result<SyntaxBlock, Error> {
    let lim = ictx.limits;
    let bw4 = NUM_4X4_BLOCKS_WIDE[b_size];
    let bh4 = NUM_4X4_BLOCKS_HIGH[b_size];
    let (bw, bh) = (bw4 * 4, bh4 * 4);
    let row0 = (mi_r as usize) * 4;
    let col0 = (mi_c as usize) * 4;
    let width = recon.width;
    let height = recon.height;
    let lambda = lambda_for(&recon.qp);
    let lambda_sad = lambda.isqrt().max(1);
    // Prediction error at which the quantiser's own noise dominates:
    // `step² · k / 65536` per sample (the luma AC step is in 1/8
    // sample units, so `k = 85` is the uniform-quantiser noise power
    // `Δ² / 12`).
    let step = u64::from(crate::cdf::get_ac_quant(&recon.qp, 0, 0).unsigned_abs());
    let samples = (bw * bh) as u64;
    let good_ssd = samples * step * step * u64::from(lim.good_enough_k64) / 65536;
    let good_sad = samples * step * u64::from(lim.good_enough_k64).isqrt() / 256;
    let filter = if ictx.ip.interpolation_filter != SWITCHABLE {
        ictx.ip.interpolation_filter
    } else {
        EIGHTTAP
    };
    let in_bounds =
        |m: [i32; 2]| m[0].unsigned_abs() < (1 << 14) && m[1].unsigned_abs() < (1 << 14);

    #[derive(Clone, Copy)]
    struct Cand {
        ref_frame: [i8; 2],
        y_mode: u8,
        mv: [[i32; 2]; 2],
        ref_mv_idx: u32,
        rate: u64,
    }
    let mut best: Option<(u64, u64, Cand)> = None;
    // Score one candidate on luma; keeps the running best.
    let trial = |ictx: &mut PSearchCtx,
                 best: &mut Option<(u64, u64, Cand)>,
                 cand: Cand|
     -> Result<u64, Error> {
        ictx.predict_leaf_planes(
            mi_r,
            mi_c,
            b_size,
            cand.ref_frame,
            cand.y_mode,
            cand.mv,
            filter,
            CompoundSel::AVERAGE,
            None,
            MotionSel::Simple,
            1,
        )?;
        let ssd = scratch_luma_ssd(input, ictx, row0, col0, bw, bh, width);
        let score = ssd + lambda * cand.rate;
        if best.is_none_or(|(s, _, _)| score < s) {
            *best = Some((score, ssd, cand));
        }
        Ok(ssd)
    };

    let single_refs = ictx.single_refs.clone();
    let mut searched: [Option<[i32; 2]>; 8] = [None; 8];
    for (ref_ord, &rf) in single_refs.iter().enumerate() {
        // Reference pruning: a later reference is only searched while
        // no earlier candidate reaches the noise floor.
        if ref_ord > 0 && (ref_ord >= lim.max_refs || best.is_some_and(|(_, d, _)| d <= good_ssd)) {
            break;
        }
        let ref_bias = ref_ord as u64;
        let stack = ictx.find_stack(mi_r, mi_c, b_size, [rf, -1])?;
        let nfound = stack.num_mv_found;
        let nearest = stack.ref_stack_mv[0][0];
        let mut seen: [[i32; 2]; 4] = [[i32::MAX; 2]; 4];
        let mut n_seen = 0usize;
        if in_bounds(nearest) {
            trial(
                ictx,
                &mut best,
                Cand {
                    ref_frame: [rf, -1],
                    y_mode: MODE_NEARESTMV,
                    mv: [nearest, [0, 0]],
                    ref_mv_idx: 0,
                    rate: 3 + ref_bias,
                },
            )?;
            seen[n_seen] = nearest;
            n_seen += 1;
        }
        let global = stack.global_mvs[0];
        if in_bounds(global) && !seen[..n_seen].contains(&global) {
            trial(
                ictx,
                &mut best,
                Cand {
                    ref_frame: [rf, -1],
                    y_mode: MODE_GLOBALMV,
                    mv: [global, [0, 0]],
                    ref_mv_idx: 0,
                    rate: 4 + ref_bias,
                },
            )?;
            seen[n_seen] = global;
            n_seen += 1;
        }
        if nfound >= 2 {
            let near = stack.ref_stack_mv[1][0];
            if in_bounds(near) && !seen[..n_seen].contains(&near) {
                trial(
                    ictx,
                    &mut best,
                    Cand {
                        ref_frame: [rf, -1],
                        y_mode: MODE_NEARMV,
                        mv: [near, [0, 0]],
                        ref_mv_idx: 1,
                        rate: 4 + ref_bias,
                    },
                )?;
                seen[n_seen] = near;
                n_seen += 1;
            }
        }
        // Early termination: a derived vector already predicts the
        // block to within the quantiser's noise.
        if best.is_some_and(|(_, d, _)| d <= good_ssd) {
            continue;
        }

        // Integer search seeded by the stack predictor and the
        // neighbouring blocks' settled vectors.
        let ref_plane = ictx.plane_of_ref(rf);
        let cell = (mi_r * ictx.mi_cols + mi_c) as usize;
        let to_int = |m: [i32; 2]| [(m[0] + 4) >> 3, (m[1] + 4) >> 3];
        let hint = |c: usize| -> [i32; 2] {
            let h = ictx.mv_hint[ref_plane][c];
            [i32::from(h[0]), i32::from(h[1])]
        };
        let mut seeds: [[i32; 2]; 6] = [[0, 0]; 6];
        let mut n_seeds = 0usize;
        let mut push = |v: [i32; 2]| {
            seeds[n_seeds] = v;
            n_seeds += 1;
        };
        push(to_int(nearest));
        push([0, 0]);
        push(hint(cell));
        if mi_c > 0 {
            push(hint(cell - 1));
        }
        if mi_r > 0 {
            push(hint(cell - ictx.mi_cols as usize));
        }
        if nfound >= 2 {
            push(to_int(stack.ref_stack_mv[1][0]));
        }
        let (mv_int, _) = motion_search_bounded(
            &input.y,
            ictx.search_luma(ref_plane),
            width,
            height,
            row0,
            col0,
            bw,
            bh,
            &seeds[..n_seeds],
            lim.search_range,
            lambda_sad,
            good_sad,
        );
        for dr in 0..bh4 as u32 {
            for dc in 0..bw4 as u32 {
                let (rr, cc) = (mi_r + dr, mi_c + dc);
                if rr < ictx.mi_rows && cc < ictx.mi_cols {
                    ictx.mv_hint[ref_plane][(rr * ictx.mi_cols + cc) as usize] =
                        [mv_int[0] as i16, mv_int[1] as i16];
                }
            }
        }

        // Sub-pel refinement around the integer winner only, each
        // candidate through the real §7.11.3.4 kernel (luma).
        let window: u32 = match nfound {
            0 | 1 => 0,
            2 => 1,
            _ => 2,
        };
        let new_rate = |mv: [i32; 2]| -> Result<(u64, u32), Error> {
            let mut out: Option<(u64, u32)> = None;
            for idx in 0..=window {
                let pred = assign_mv_pred_mv(&stack, MODE_NEWMV, 0, idx)?;
                let rate = 5
                    + ref_bias
                    + u64::from(idx)
                    + mv_component_bits(mv[0] - pred[0])
                    + mv_component_bits(mv[1] - pred[1]);
                if out.is_none_or(|(r, _)| rate < r) {
                    out = Some((rate, idx));
                }
            }
            Ok(out.expect("slot 0 is always reachable"))
        };
        let score_new = |ictx: &mut PSearchCtx, mv: [i32; 2]| -> Result<u64, Error> {
            ictx.predict_leaf_planes(
                mi_r,
                mi_c,
                b_size,
                [rf, -1],
                MODE_NEWMV,
                [mv, [0, 0]],
                filter,
                CompoundSel::AVERAGE,
                None,
                MotionSel::Simple,
                1,
            )?;
            let ssd = scratch_luma_ssd(input, ictx, row0, col0, bw, bh, width);
            Ok(ssd + lambda * new_rate(mv)?.0)
        };
        let mut mv_new = [mv_int[0] * 8, mv_int[1] * 8];
        let mut new_score = score_new(ictx, mv_new)?;
        let steps: &[i32] = if ictx.ip.allow_high_precision_mv && lim.eighth_pel {
            &[4, 2, 1]
        } else {
            &[4, 2]
        };
        for &st in steps {
            let center = mv_new;
            let ring: &[(i32, i32)] = if lim.subpel_ring8 {
                &[
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (-1, 1),
                    (1, -1),
                    (1, 1),
                ]
            } else {
                &[(-1, 0), (1, 0), (0, -1), (0, 1)]
            };
            for &(oy, ox) in ring {
                let cand = [center[0] + oy * st, center[1] + ox * st];
                if !in_bounds(cand) {
                    continue;
                }
                let sc = score_new(ictx, cand)?;
                if sc < new_score {
                    new_score = sc;
                    mv_new = cand;
                }
            }
        }
        searched[rf as usize] = Some(mv_new);
        // A searched vector equal to a derived one is the derived
        // candidate at a higher rate — not offered.
        if in_bounds(mv_new) && !seen[..n_seen].contains(&mv_new) {
            let (rate, idx) = new_rate(mv_new)?;
            trial(
                ictx,
                &mut best,
                Cand {
                    ref_frame: [rf, -1],
                    y_mode: MODE_NEWMV,
                    mv: [mv_new, [0, 0]],
                    ref_mv_idx: idx,
                    rate,
                },
            )?;
        }
    }

    // COMPOUND_AVERAGE trials over the ladder pairs, only while the
    // single-reference winner sits above the noise floor (§5.11.25:
    // `Min( bw4, bh4 ) >= 2` and `reference_select`).
    if lim.compound
        && bw4.min(bh4) >= 2
        && ictx.ip.reference_select
        && best.is_some_and(|(_, d, _)| d > good_ssd)
    {
        for crf in ictx.compound_pairs.clone() {
            let stack = ictx.find_stack(mi_r, mi_c, b_size, crf)?;
            let nn = [stack.ref_stack_mv[0][0], stack.ref_stack_mv[0][1]];
            if in_bounds(nn[0]) && in_bounds(nn[1]) {
                trial(
                    ictx,
                    &mut best,
                    Cand {
                        ref_frame: crf,
                        y_mode: MODE_NEAREST_NEARESTMV,
                        mv: nn,
                        ref_mv_idx: 0,
                        rate: 6,
                    },
                )?;
            }
            if let (Some(a), Some(b)) = (searched[crf[0] as usize], searched[crf[1] as usize])
                && [a, b] != nn
            {
                let window: u32 = match stack.num_mv_found {
                    0 | 1 => 0,
                    2 => 1,
                    _ => 2,
                };
                let mut pick: Option<(u64, u32)> = None;
                for idx in 0..=window {
                    let p0 = assign_mv_pred_mv(&stack, MODE_NEW_NEWMV, 0, idx)?;
                    let p1 = assign_mv_pred_mv(&stack, MODE_NEW_NEWMV, 1, idx)?;
                    let rate = 8
                        + u64::from(idx)
                        + mv_component_bits(a[0] - p0[0])
                        + mv_component_bits(a[1] - p0[1])
                        + mv_component_bits(b[0] - p1[0])
                        + mv_component_bits(b[1] - p1[1]);
                    if pick.is_none_or(|(r, _)| rate < r) {
                        pick = Some((rate, idx));
                    }
                }
                let (rate, idx) = pick.expect("slot 0 is always reachable");
                trial(
                    ictx,
                    &mut best,
                    Cand {
                        ref_frame: crf,
                        y_mode: MODE_NEW_NEWMV,
                        mv: [a, b],
                        ref_mv_idx: idx,
                        rate,
                    },
                )?;
            }
        }
    }

    let (_, mut pred_ssd, cand) = best.ok_or(Error::PartitionWalkOutOfRange)?;
    let Cand {
        ref_frame,
        y_mode,
        mv,
        ref_mv_idx,
        ..
    } = cand;

    // §5.11.26 interpolation-filter trial on the winner (the two other
    // codable filters, luma distortion deciding), where the frame
    // header keeps the filter switchable and the effort asks for it.
    let mut filter = filter;
    if lim.filter_trials
        && ictx.ip.interpolation_filter == SWITCHABLE
        && y_mode != MODE_GLOBALMV
        && y_mode != MODE_GLOBAL_GLOBALMV
    {
        use crate::inter_pred::{EIGHTTAP_SHARP, EIGHTTAP_SMOOTH};
        for f in [EIGHTTAP_SMOOTH, EIGHTTAP_SHARP] {
            ictx.predict_leaf_planes(
                mi_r,
                mi_c,
                b_size,
                ref_frame,
                y_mode,
                mv,
                f,
                CompoundSel::AVERAGE,
                None,
                MotionSel::Simple,
                1,
            )?;
            let ssd = scratch_luma_ssd(input, ictx, row0, col0, bw, bh, width);
            if ssd < pred_ssd {
                pred_ssd = ssd;
                filter = f;
            }
        }
    } else if ictx.ip.interpolation_filter == SWITCHABLE
        && (y_mode == MODE_GLOBALMV || y_mode == MODE_GLOBAL_GLOBALMV)
    {
        // `needs_interp_filter( ) == 0`: the reader derives EIGHTTAP.
        filter = EIGHTTAP;
    }

    // The committed prediction, every plane.
    ictx.predict_leaf(
        mi_r,
        mi_c,
        b_size,
        ref_frame,
        y_mode,
        mv,
        filter,
        CompoundSel::AVERAGE,
        None,
        MotionSel::Simple,
    )?;
    ictx.last_pred_ssd = scratch_luma_ssd(input, ictx, row0, col0, bw, bh, width);

    let segment_id = ictx.segment_for_block(input, mi_r, mi_c, b_size);
    let seg_qp = ictx.seg_qp(&recon.qp, segment_id);
    let lossless = ictx.seg_lossless(segment_id);
    let residual = |recon: &mut ReconState, ictx: &PSearchCtx, depth: u32| {
        encode_inter_leaf_residual(
            mi_r,
            mi_c,
            b_size,
            input,
            recon,
            ictx,
            ref_frame,
            y_mode,
            mv,
            ref_mv_idx,
            filter,
            CompoundSel::AVERAGE,
            None,
            MOTION_MODE_SIMPLE,
            depth,
            segment_id,
            &seg_qp,
            // The per-TU chain keeps the magnitude proxy; the leaf as
            // a whole is priced exactly below.
            None,
        )
    };
    let mut leaf = residual(recon, ictx, 0)?;
    if lossless || leaf.skip == 1 {
        return Ok(leaf);
    }
    let src = crate::encoder::key_frame::SourceView::whole(input);
    let rate_of = |blk: &SyntaxBlock, extra: u64| -> Result<u64, Error> {
        match pricing {
            Some((twin, params)) => twin.price_block(blk, mi_r, mi_c, b_size, params),
            None => Ok((p_leaf_rate(blk) + extra) * 256),
        }
    };
    let score = score256(
        region_distortion_wh(recon, &src, mi_r, mi_c, bw4, bh4),
        lambda,
        rate_of(&leaf, 0)?,
    );
    // One §5.11.17 split level, where the effort asks for it.
    if lim.tx_depth_max > 0 && MAX_TX_SIZE_RECT[b_size] != TX_4X4 {
        let after0 = save_region_wh(recon, mi_r, mi_c, bw4, bh4);
        let leaf1 = residual(recon, ictx, 1)?;
        let s1 = score256(
            region_distortion_wh(recon, &src, mi_r, mi_c, bw4, bh4),
            lambda,
            rate_of(&leaf1, 2)?,
        );
        if s1 < score && leaf1.skip == 0 {
            leaf = leaf1;
        } else {
            restore_region(recon, mi_r, mi_c, &after0);
        }
    }
    Ok(leaf)
}

/// r489 — the bounded twin of [`build_p_search_tree`]: a top-down
/// §5.11.4 walk that codes each fully-inside square node as one inter
/// leaf first and only then decides, by cost, whether anything else is
/// worth trying:
///
/// * a residual-free leaf, or one whose distortion is already at the
///   quantiser's noise floor, ends the descent;
/// * the §5.11.22 intra arm is trialled only where the inter
///   prediction explains less of the block than its own variance;
/// * `PARTITION_SPLIT` recurses with the leaf's score as a budget —
///   the walk abandons the split as soon as the children coded so far
///   cost more than the leaf.
///
/// The rate twin is threaded exactly as the exhaustive walk threads
/// it (every committed shape is priced by its real symbol sequence),
/// so the node-level decisions carry exact bits.
#[allow(clippy::too_many_arguments)]
fn build_p_bounded_tree(
    r: u32,
    c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    twin: &mut RateTwin,
    params: &SyntaxFrameParams,
) -> Result<(SyntaxNode, u64), Error> {
    if r >= recon.mi_rows || c >= recon.mi_cols {
        return Ok((SyntaxNode::dummy_oob(), 0));
    }
    let n4 = NUM_4X4_BLOCKS_WIDE[b_size] as u32;
    let half = n4 >> 1;
    let sub = crate::cdf::partition_subsize(crate::cdf::PARTITION_SPLIT, b_size)
        .ok_or(Error::PartitionWalkOutOfRange)?;
    let fully_inside = r + n4 <= recon.mi_rows && c + n4 <= recon.mi_cols;
    let quads = [(r, c), (r, c + half), (r + half, c), (r + half, c + half)];
    if !fully_inside {
        // §5.11.4 forced split (dims are multiples of 8, so the
        // recursion ends at fully-inside BLOCK_8X8 nodes).
        let mut cost = twin.commit_partition_symbol(crate::cdf::PARTITION_SPLIT, r, c, b_size)?;
        let mut kids: Vec<Box<SyntaxNode>> = Vec::with_capacity(4);
        for (qr, qc) in quads {
            let (node, cq) = build_p_bounded_tree(qr, qc, sub, input, recon, ictx, twin, params)?;
            cost += cq;
            kids.push(Box::new(node));
        }
        let children: [Box<SyntaxNode>; 4] = kids
            .try_into()
            .map_err(|_| Error::PartitionWalkOutOfRange)?;
        return Ok((SyntaxNode::Split(children), cost));
    }

    // The leaf candidates run in their own frame; only the running
    // best's record stays alive across the split recursion.
    let (best, try_split) =
        match p_bounded_leaf_candidates(r, c, b_size, input, recon, ictx, twin, params)? {
            PBoundedNonSplit::Final(node, cost) => return Ok((node, cost)),
            PBoundedNonSplit::Best(best, try_split) => (best, try_split),
        };
    let lambda = best.lambda;
    let src = crate::encoder::key_frame::SourceView::whole(input);

    if try_split {
        // Candidate C: PARTITION_SPLIT, abandoned once the children
        // coded so far already cost more than the best leaf.
        let mut cost_split =
            twin.commit_partition_symbol(crate::cdf::PARTITION_SPLIT, r, c, b_size)?;
        let mut kids: Vec<Box<SyntaxNode>> = Vec::with_capacity(4);
        let mut d_part = 0u64;
        let mut abandoned = false;
        for (qi, (qr, qc)) in quads.into_iter().enumerate() {
            let (node, cq) = build_p_bounded_tree(qr, qc, sub, input, recon, ictx, twin, params)?;
            cost_split += cq;
            kids.push(Box::new(node));
            d_part += region_distortion(recon, &src, qr, qc, half as usize);
            if qi < 3 && score256(d_part, lambda, cost_split) >= best.score {
                abandoned = true;
                break;
            }
        }
        if !abandoned && score256(d_part, lambda, cost_split) < best.score {
            let children: [Box<SyntaxNode>; 4] = kids
                .try_into()
                .map_err(|_| Error::PartitionWalkOutOfRange)?;
            return Ok((SyntaxNode::Split(children), cost_split));
        }
    }
    restore_region(recon, r, c, &best.region);
    ictx.mirror.restore_encoder_stamp_rect(&best.mirror);
    ictx.restore_grids_rect(&best.grids);
    twin.restore(&best.twin);
    Ok((best.node, best.cost))
}

/// The best leaf of one [`build_p_bounded_tree`] node with the
/// reconstruction / mirror / grid / twin state it leaves behind. Held
/// on the heap while the node recurses into its `PARTITION_SPLIT`
/// quadrants (see [`PLeafish`]).
struct PBoundedBest {
    node: SyntaxNode,
    region: RegionSnapshot,
    mirror: crate::cdf::EncoderStampSnapshot,
    grids: DriverGridSnapshot,
    twin: crate::encoder::rate_twin::TwinScope,
    score: u64,
    cost: u64,
    /// The node's `λ` (read before any trial ran).
    lambda: u64,
}

/// Outcome of [`p_bounded_leaf_candidates`].
enum PBoundedNonSplit {
    /// The inter leaf settled the node: the reconstruction, the
    /// mirror, the grids and the twin hold it.
    Final(SyntaxNode, u64),
    /// The best leaf and whether the split is worth trying; every
    /// piece of state is back in the pre-node shape.
    Best(Box<PBoundedBest>, bool),
}

/// The inter leaf and (where its gate opens) the intra leaf of a
/// fully-inside [`build_p_bounded_tree`] node.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn p_bounded_leaf_candidates(
    r: u32,
    c: u32,
    b_size: usize,
    input: &YuvFrame,
    recon: &mut ReconState,
    ictx: &mut PSearchCtx,
    twin: &mut RateTwin,
    params: &SyntaxFrameParams,
) -> Result<PBoundedNonSplit, Error> {
    let n4 = NUM_4X4_BLOCKS_WIDE[b_size] as u32;
    let lim = ictx.limits;
    let lambda = lambda_for(&recon.qp);
    let src = crate::encoder::key_frame::SourceView::whole(input);
    let can_split = b_size > lim.min_leaf;
    // Rollback state is only captured where a second candidate can
    // follow the inter leaf.
    let before = save_region(recon, r, c, n4 as usize);
    let m_before = ictx.mirror.snapshot_encoder_stamp_rect(r, c, n4);
    let g_before = ictx.snapshot_grids_rect(r, c, n4);
    let origin = twin.scope(r, c, b_size, params);

    // Candidate A: one inter leaf.
    let inter_leaf = encode_inter_leaf(r, c, b_size, input, recon, ictx, Some((&*twin, params)))?;
    let pred_ssd = ictx.last_pred_ssd;
    // Only a leaf whose residual QUANTISED to nothing counts as
    // settled; a skip-mode election is a rate decision the finer
    // shapes may still beat.
    let leaf_skip = inter_leaf.skip == 1
        && inter_leaf
            .inter
            .as_ref()
            .is_some_and(|ib| ib.skip_mode == 0);
    ictx.stamp_leaf(
        &inter_leaf,
        r,
        c,
        b_size,
        ictx.seg_lossless(inter_leaf.segment_id),
    );
    let d_inter = region_distortion(recon, &src, r, c, n4 as usize);
    let node_inter = SyntaxNode::Leaf(Box::new(inter_leaf));
    let cost_inter = twin.commit_subtree(&node_inter, r, c, b_size, params)?;
    let score_inter = score256(d_inter, lambda, cost_inter);

    let n = u64::from(n4) * 4;
    let luma_samples = n * n;
    let samples = luma_samples
        + if recon.num_planes > 1 {
            2 * (n >> recon.subsampling_x) * (n >> recon.subsampling_y)
        } else {
            0
        };
    let step = u64::from(crate::cdf::get_ac_quant(&recon.qp, 0, 0).unsigned_abs());
    let floor = samples * step * step * u64::from(lim.split_floor_k64) / 65536;
    let try_split = can_split && !leaf_skip && d_inter > floor;
    // Intra gate: the inter prediction leaves more energy than the
    // block's own deviation from its mean would (a flat intra
    // prediction would do at least as well), and that energy is above
    // the noise floor.
    let try_intra = !leaf_skip
        && d_inter > floor
        && (lim.intra_always || {
            let luma_floor = luma_samples * step * step * u64::from(lim.split_floor_k64) / 65536;
            pred_ssd > luma_floor && {
                let (row0, col0) = ((r as usize) * 4, (c as usize) * 4);
                let nn = n as usize;
                let (mut sum, mut sq) = (0u64, 0u64);
                for i in 0..nn {
                    for &v in &input.y[(row0 + i) * recon.width + col0..][..nn] {
                        sum += u64::from(v);
                        sq += u64::from(v) * u64::from(v);
                    }
                }
                let dev = sq - sum * sum / luma_samples;
                pred_ssd > dev / 2
            }
        });
    if !try_split && !try_intra {
        return Ok(PBoundedNonSplit::Final(node_inter, cost_inter));
    }

    type Kept = (
        SyntaxNode,
        RegionSnapshot,
        crate::cdf::EncoderStampSnapshot,
        DriverGridSnapshot,
        crate::encoder::rate_twin::TwinScope,
        u64,
        u64,
    );
    let mut best: Kept = (
        node_inter,
        save_region(recon, r, c, n4 as usize),
        ictx.mirror.snapshot_encoder_stamp_rect(r, c, n4),
        ictx.snapshot_grids_rect(r, c, n4),
        twin.scope(r, c, b_size, params),
        score_inter,
        cost_inter,
    );
    restore_region(recon, r, c, &before);
    ictx.mirror.restore_encoder_stamp_rect(&m_before);
    ictx.restore_grids_rect(&g_before);
    twin.restore(&origin);

    if try_intra {
        // Candidate B: the §5.11.22 intra leaf.
        let intra_leaf =
            encode_intra_candidate(r, c, b_size, input, recon, ictx, Some((&*twin, params)))?;
        ictx.stamp_leaf(
            &intra_leaf,
            r,
            c,
            b_size,
            ictx.seg_lossless(intra_leaf.segment_id),
        );
        ictx.stamp_intra_leaf_grids(r, c, b_size, intra_leaf.y_mode);
        let d_intra = region_distortion(recon, &src, r, c, n4 as usize);
        let node_intra = SyntaxNode::Leaf(Box::new(intra_leaf));
        let cost_intra = twin.commit_subtree(&node_intra, r, c, b_size, params)?;
        let score_intra = score256(d_intra, lambda, cost_intra);
        if score_intra < best.5 {
            best = (
                node_intra,
                save_region(recon, r, c, n4 as usize),
                ictx.mirror.snapshot_encoder_stamp_rect(r, c, n4),
                ictx.snapshot_grids_rect(r, c, n4),
                twin.scope(r, c, b_size, params),
                score_intra,
                cost_intra,
            );
        }
        restore_region(recon, r, c, &before);
        ictx.mirror.restore_encoder_stamp_rect(&m_before);
        ictx.restore_grids_rect(&g_before);
        twin.restore(&origin);
    }
    let (node, region, mirror, grids, twin_scope, score, cost) = best;
    Ok(PBoundedNonSplit::Best(
        Box::new(PBoundedBest {
            node,
            region,
            mirror,
            grids,
            twin: twin_scope,
            score,
            cost,
            lambda,
        }),
        try_split,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::yuv_frame::ChromaFormat;

    #[cfg(feature = "decoder")]
    /// 8-bit view of a `u16` recon plane for byte-comparisons against
    /// the spec driver's 8-bit output surface.
    fn plane8(p: &[u16]) -> Vec<u8> {
        p.iter().map(|&s| s as u8).collect()
    }

    #[cfg(feature = "decoder")]
    /// Test shims over the r427 general GOP core (the historical
    /// per-surface entry shapes, YuvFrame inputs).
    fn gop_seg_yuv(frames: &[YuvFrame], q: u8, alt_q: &[i16]) -> Result<EncodedGopYuv, Error> {
        encode_gop_yuv_seg_extras_tuned(frames, q, alt_q, &[], false, None, GopTuning::default())
            .map(|t| t.gop)
    }

    /// r421 — persistent per-tile search state for the module tests: a
    /// fresh rate-twin source (§8.3.1 default CDFs at the recon's
    /// quantiser, whole-frame single-tile write state, live emitting
    /// writer) plus the frame-scope parameter bundle from the search
    /// context's own inter params. Multi-superblock tests MUST reuse
    /// one of these across superblocks — the twin's mirror carries the
    /// earlier superblocks' committed stamps exactly like the real
    /// driver's.
    struct TestTileState {
        cdfs: TileCdfContext,
        state: PartitionSyntaxWriter,
        writer: SymbolWriter,
        params: SyntaxFrameParams,
    }

    fn test_tile_state(recon: &ReconState, ictx: &PSearchCtx) -> TestTileState {
        let writer = SymbolWriter::new(false);
        let mut cdfs = TileCdfContext::new_from_defaults();
        cdfs.init_coeff_cdfs(recon.qp.base_q_idx);
        let state = PartitionSyntaxWriter::new(
            recon.mi_rows,
            recon.mi_cols,
            TileGeometry {
                mi_row_start: 0,
                mi_row_end: recon.mi_rows,
                mi_col_start: 0,
                mi_col_end: recon.mi_cols,
            },
        )
        .expect("test geometry is valid");
        let params = SyntaxFrameParams {
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            seg_id_pre_skip: false,
            segmentation_enabled: !ictx.seg_alt_q.is_empty(),
            seg_ref_frame: [None; crate::uncompressed_header_tail::MAX_SEGMENTS],
            seg_skip: [false; crate::uncompressed_header_tail::MAX_SEGMENTS],
            seg_globalmv: [false; crate::uncompressed_header_tail::MAX_SEGMENTS],
            last_active_seg_id: ictx.seg_alt_q.len().saturating_sub(1) as u8,
            lossless_array: seg_lossless_array(recon.qp.base_q_idx, &ictx.seg_alt_q),
            coded_lossless: recon.lossless,
            enable_cdef: false,
            allow_intrabc: false,
            cdef_bits: 0,
            read_deltas: false,
            use_128x128_superblock: false,
            delta_q_res: 0,
            delta_lf_present: false,
            delta_lf_multi: false,
            mono_chrome: false,
            delta_lf_res: 0,
            allow_screen_content_tools: recon.allow_screen_content_tools,
            enable_filter_intra: true,
            bit_depth: 8,
            tx_mode_select: !recon.lossless,
            quant: recon.qp,
            reduced_tx_set: false,
            inter: Some(ictx.ip.clone()),
        };
        TestTileState {
            cdfs,
            state,
            writer,
            params,
        }
    }

    /// Search one superblock under the twin model, then COMMIT it to
    /// the persistent tile state through the real write pass and
    /// assert the anti-desync invariant — the driver loop's exact
    /// shape.
    fn search_and_commit_sb(
        ts: &mut TestTileState,
        r: u32,
        c: u32,
        input: &YuvFrame,
        recon: &mut ReconState,
        ictx: &mut PSearchCtx,
    ) -> Result<SyntaxNode, Error> {
        ts.state.arm_read_deltas();
        let mut twin = RateTwin::snapshot(&ts.cdfs, &ts.state, &ts.writer);
        twin.arm_read_deltas();
        let (node, _) = build_p_search_tree(
            r,
            c,
            BLOCK_64X64,
            input,
            recon,
            ictx,
            &mut twin,
            &ts.params,
            RateModel::Twin,
        )?;
        write_partition_tree_syntax(
            &mut ts.writer,
            &mut ts.cdfs,
            &mut ts.state,
            &node,
            r,
            c,
            BLOCK_64X64,
            &ts.params,
        )?;
        assert!(
            twin.matches(&ts.cdfs, &ts.writer),
            "rate twin desynced from the test tile writer after superblock ({r},{c})"
        );
        Ok(node)
    }

    /// Single-superblock convenience wrapper (the pre-r421 call shape).
    fn build_p_search_tree_for_tests(
        r: u32,
        c: u32,
        b_size: usize,
        input: &YuvFrame,
        recon: &mut ReconState,
        ictx: &mut PSearchCtx,
    ) -> Result<SyntaxNode, Error> {
        assert_eq!(b_size, BLOCK_64X64, "tests search whole superblocks");
        let mut ts = test_tile_state(recon, ictx);
        search_and_commit_sb(&mut ts, r, c, input, recon, ictx)
    }

    /// Deterministic textured frame with translation `(sy, sx)` — the
    /// `gop_inter_conformance.rs` generator, duplicated here so the
    /// module test can drive the search internals directly.
    fn moving_gradient(w: u32, h: u32, shift_y: usize, shift_x: usize, seed: u32) -> YuvFrame {
        let (wu, hu) = (w as usize, h as usize);
        let s = seed as usize;
        let mut f = YuvFrame::filled(w, h, 8, ChromaFormat::Yuv420, 0);
        for i in 0..hu {
            for j in 0..wu {
                let (si, sj) = (i + shift_y, j + shift_x);
                f.y[i * wu + j] = ((si * 5 + sj * 3 + (si / 16) * (sj / 16) + s) % 256) as u16;
            }
        }
        let (cw, ch) = (wu / 2, hu / 2);
        for i in 0..ch {
            for j in 0..cw {
                let (si, sj) = (i + shift_y / 2, j + shift_x / 2);
                f.u[i * cw + j] = ((128 + si * 2 + sj + s) % 256) as u16;
                f.v[i * cw + j] = ((64 + si + sj * 2 + s) % 256) as u16;
            }
        }
        f
    }

    fn count_modes(node: &SyntaxNode, counts: &mut [u32; 4]) {
        match node {
            SyntaxNode::Leaf(b) => {
                if let Some(ib) = b.inter.as_ref() {
                    match ib.y_mode {
                        MODE_NEARESTMV => counts[0] += 1,
                        MODE_NEARMV => counts[1] += 1,
                        MODE_GLOBALMV => counts[2] += 1,
                        MODE_NEWMV => counts[3] += 1,
                        _ => {}
                    }
                }
            }
            SyntaxNode::Split(children) => {
                for ch in children.iter() {
                    count_modes(ch, counts);
                }
            }
            other => {
                let blocks = other.asymmetric_blocks();
                for b in blocks.iter() {
                    if let Some(ib) = b.inter.as_ref() {
                        match ib.y_mode {
                            MODE_NEARESTMV => counts[0] += 1,
                            MODE_NEARMV => counts[1] += 1,
                            MODE_GLOBALMV => counts[2] += 1,
                            MODE_NEWMV => counts[3] += 1,
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    /// r412 — on uniformly translating content the §5.11.24 mode
    /// selection must actually REACH the stack-predicted modes: after
    /// the first leaves code NEWMV, every later leaf's §7.10.2 stack
    /// carries the shared vector, so NEARESTMV / NEARMV (no MV bits)
    /// dominate. The search tree is inspected directly; the emitted
    /// stream's conformance is covered by `gop_inter_conformance.rs`
    /// (the write pass re-derives every stack and rejects any
    /// driver / write mirror divergence).
    #[test]
    fn r412_p_search_selects_stack_predicted_modes_on_uniform_motion() {
        let f0 = moving_gradient(64, 64, 0, 0, 7);
        let f1 = moving_gradient(64, 64, 3, 5, 7);
        let base_q_idx = 60u8;
        let key = crate::encoder::key_frame::encode_key_frame_yuv_with_q(&f0, base_q_idx).unwrap();
        let reference = GopFrameReconYuv {
            y: key.recon_y,
            u: key.recon_u,
            v: key.recon_v,
        };
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&key.seq, 64, 64, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let qp = QuantizerParams::neutral(base_q_idx, 8);
        let mut recon = ReconState {
            y: vec![0u16; 64 * 64],
            u: vec![0u16; 32 * 32],
            v: vec![0u16; 32 * 32],
            width: 64,
            height: 64,
            chroma_w: 32,
            chroma_h: 32,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp,
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        let mut ictx = PSearchCtx::new(
            &reference,
            &reference,
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &f1, &mut recon, &mut ictx).unwrap();
        let mut counts = [0u32; 4];
        count_modes(&tree, &mut counts);
        let total: u32 = counts.iter().sum();
        assert!(total > 0, "uniform motion must produce inter leaves");
        assert!(
            counts[0] + counts[1] > 0,
            "at least one NEARESTMV / NEARMV leaf must be selected on \
             uniformly translating content (got NEAREST={} NEAR={} \
             GLOBAL={} NEW={})",
            counts[0],
            counts[1],
            counts[2],
            counts[3]
        );
        assert!(
            counts[3] > 0,
            "the first block of the shared-motion region still codes NEWMV \
             (its stack is empty); got NEW={}",
            counts[3]
        );
    }

    /// r412 — the SWITCHABLE filter search must actually reach a
    /// non-EIGHTTAP choice when it is the distortion winner: the
    /// target P-frame is constructed as the reference's OWN
    /// EIGHTTAP_SHARP half-pel interpolation (through
    /// [`PSearchCtx::predict_leaf`], the same kernel the search
    /// scores with), so a SHARP-filtered leaf predicts it exactly and
    /// every committed inter leaf must carry EIGHTTAP_SHARP.
    #[test]
    fn r412_p_search_selects_sharp_filter_on_kernel_matched_content() {
        use crate::inter_pred::EIGHTTAP_SHARP;
        let f0 = moving_gradient(64, 64, 0, 0, 77);
        let base_q_idx = 90u8;
        let key = crate::encoder::key_frame::encode_key_frame_yuv_with_q(&f0, base_q_idx).unwrap();
        let reference = GopFrameReconYuv {
            y: key.recon_y,
            u: key.recon_u,
            v: key.recon_v,
        };
        // Target frame = SHARP half-pel interpolation of the reference.
        let mut f1 = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        {
            let ip = SyntaxInterFrameParams::single_ref_baseline(16, 16, false);
            let mut probe = PSearchCtx::new(
                &reference,
                &reference,
                16,
                16,
                64,
                64,
                ip,
                1,
                base_q_idx,
                &[],
            )
            .unwrap();
            probe
                .predict_leaf(
                    0,
                    0,
                    BLOCK_64X64,
                    [1, -1],
                    MODE_NEWMV,
                    [[0, 4], [0, 0]],
                    EIGHTTAP_SHARP,
                    CompoundSel::AVERAGE,
                    None,
                    MotionSel::Simple,
                )
                .unwrap();
            for (dst, &src) in f1.y.iter_mut().zip(probe.scratch[0].iter()) {
                *dst = src;
            }
            for (dst, &src) in f1.u.iter_mut().zip(probe.scratch[1].iter()) {
                *dst = src;
            }
            for (dst, &src) in f1.v.iter_mut().zip(probe.scratch[2].iter()) {
                *dst = src;
            }
        }
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&key.seq, 64, 64, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; 64 * 64],
            u: vec![0u16; 32 * 32],
            v: vec![0u16; 32 * 32],
            width: 64,
            height: 64,
            chroma_w: 32,
            chroma_h: 32,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(base_q_idx, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        let mut ictx = PSearchCtx::new(
            &reference,
            &reference,
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &f1, &mut recon, &mut ictx).unwrap();
        fn count_filters(node: &SyntaxNode, counts: &mut [u32; 3]) {
            match node {
                SyntaxNode::Leaf(b) => {
                    if let Some(ib) = b.inter.as_ref() {
                        counts[usize::from(ib.interp_filter[0].min(2))] += 1;
                    }
                }
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count_filters(ch, counts);
                    }
                }
                other => {
                    let blocks = other.asymmetric_blocks();
                    for b in blocks.iter() {
                        if let Some(ib) = b.inter.as_ref() {
                            counts[usize::from(ib.interp_filter[0].min(2))] += 1;
                        }
                    }
                }
            }
        }
        let mut counts = [0u32; 3];
        count_filters(&tree, &mut counts);
        let sharp = counts[usize::from(EIGHTTAP_SHARP)];
        assert!(
            sharp > 0,
            "kernel-matched half-pel content must commit EIGHTTAP_SHARP \
             leaves (got EIGHTTAP={} SMOOTH={} SHARP={sharp})",
            counts[0],
            counts[1]
        );
    }

    #[cfg(feature = "decoder")]
    /// r412 — the HORZ/VERT rectangular trials must actually be
    /// selected where they beat NONE and SPLIT: content whose motion
    /// boundary bisects a square node horizontally makes the two
    /// 32x16 halves each uniform-motion (two MVs — NONE cannot code
    /// that; SPLIT costs four leaves), so the tree must carry at
    /// least one HORZ node — and the emitted GOP must round-trip
    /// byte-exact through the spec driver.
    #[test]
    fn r412_p_search_selects_horz_partition_on_band_motion() {
        // Frame k: rows [0, 16) shift right by 4k, rows [16, ..)
        // shift left by 4k — the boundary bisects the top 32x32
        // quadrants at their halfway row.
        let band = |k: usize| -> YuvFrame {
            let (w, h) = (64usize, 64usize);
            let mut f = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
            let tex = |x: i64, y: i64| -> u16 {
                let (xu, yu) = ((x + 512) as usize, (y + 512) as usize);
                ((xu * 7 + yu * 3 + (xu / 8) * (yu / 8) * 5) % 256) as u16
            };
            for i in 0..h {
                // The two bands slide in opposite directions over the
                // same infinite texture (no wraparound seam).
                let s: i64 = if i < 16 {
                    4 * k as i64
                } else {
                    -4 * (k as i64)
                };
                for j in 0..w {
                    f.y[i * w + j] = tex(j as i64 - s, i as i64);
                }
            }
            let (cw, ch) = (w / 2, h / 2);
            for i in 0..ch {
                let s: i64 = if i < 8 { 2 * k as i64 } else { -2 * (k as i64) };
                for j in 0..cw {
                    let x = ((j as i64 - s) + 512) as usize;
                    f.u[i * cw + j] = ((128 + x * 2 + i) % 256) as u16;
                    f.v[i * cw + j] = ((64 + x + i * 2) % 256) as u16;
                }
            }
            f
        };
        let frames: Vec<YuvFrame> = (0..3).map(band).collect();
        let base_q_idx = 60u8;

        // Tree inspection on the P-frame search.
        let key =
            crate::encoder::key_frame::encode_key_frame_yuv_with_q(&frames[0], base_q_idx).unwrap();
        let reference = GopFrameReconYuv {
            y: key.recon_y.clone(),
            u: key.recon_u.clone(),
            v: key.recon_v.clone(),
        };
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&key.seq, 64, 64, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; 64 * 64],
            u: vec![0u16; 32 * 32],
            v: vec![0u16; 32 * 32],
            width: 64,
            height: 64,
            chroma_w: 32,
            chroma_h: 32,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(base_q_idx, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        let mut ictx = PSearchCtx::new(
            &reference,
            &reference,
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &frames[1], &mut recon, &mut ictx)
                .unwrap();
        fn count_rect(node: &SyntaxNode, horz: &mut u32, vert: &mut u32) {
            match node {
                SyntaxNode::Leaf(_) => {}
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count_rect(ch, horz, vert);
                    }
                }
                SyntaxNode::Horz(_) => *horz += 1,
                SyntaxNode::Vert(_) => *vert += 1,
                // r413 — the EXT shapes count as neither HORZ nor VERT
                // for this witness.
                _ => {}
            }
        }
        let (mut horz, mut vert) = (0u32, 0u32);
        count_rect(&tree, &mut horz, &mut vert);
        assert!(
            horz > 0,
            "band-split motion must select at least one PARTITION_HORZ node \
             (got HORZ={horz} VERT={vert})"
        );

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&frames, base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), frames.len());
        for (idx, f) in decoded.iter().enumerate() {
            assert_eq!(f.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(f.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(f.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
    }

    #[cfg(feature = "decoder")]
    /// r412 — the per-block reference selection must actually reach
    /// GOLDEN_FRAME where it wins: a flash GOP (frame 2 is unrelated
    /// noise, frame 3 repeats frame 1's content) makes frame 3
    /// predict far better from the frame-before-previous, so its
    /// search tree must carry GOLDEN leaves — and the emitted GOP
    /// must round-trip byte-exact through the spec driver (proving
    /// the §5.9.2 two-slot refresh rotation + `ref_frame_idx` map
    /// against the §7.20 store).
    #[test]
    fn r412_p_search_selects_golden_reference_across_flash() {
        let calm = moving_gradient(64, 64, 0, 0, 5);
        let mut flash = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for v in flash.y.iter_mut() {
            *v = (next() & 0xFF) as u16;
        }
        // frames: KEY(calm), P1(flash), P2(calm again).
        let frames = vec![calm.clone(), flash, calm];
        let base_q_idx = 90u8;

        // Drive the P2 search directly: prev = P1 recon (flash),
        // prevprev = P1's prev = KEY recon (calm).
        let enc = encode_gop_yuv_with_q(&frames, base_q_idx).unwrap();
        let prev = enc.recon[1].clone();
        let prevprev = enc.recon[0].clone();
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&enc.seq, 64, 64, base_q_idx, 2, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; 64 * 64],
            u: vec![0u16; 32 * 32],
            v: vec![0u16; 32 * 32],
            width: 64,
            height: 64,
            chroma_w: 32,
            chroma_h: 32,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(base_q_idx, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        let mut ictx = PSearchCtx::new(
            &prev,
            &prevprev,
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            2,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &frames[2], &mut recon, &mut ictx)
                .unwrap();
        fn count_refs(node: &SyntaxNode, golden: &mut u32, last: &mut u32) {
            let leafs = |b: &SyntaxBlock, golden: &mut u32, last: &mut u32| {
                if let Some(ib) = b.inter.as_ref() {
                    if ib.ref_frame[0] == 4 {
                        *golden += 1;
                    } else {
                        *last += 1;
                    }
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafs(b, golden, last),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count_refs(ch, golden, last);
                    }
                }
                other => {
                    let blocks = other.asymmetric_blocks();
                    for b in blocks.iter() {
                        leafs(b, golden, last);
                    }
                }
            }
        }
        let (mut golden, mut last) = (0u32, 0u32);
        count_refs(&tree, &mut golden, &mut last);
        assert!(
            golden > 0,
            "frame after a flash must select GOLDEN_FRAME leaves \
             (got GOLDEN={golden} LAST={last})"
        );

        // Full-stream conformance through the spec driver.
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), frames.len());
        for (idx, f) in decoded.iter().enumerate() {
            assert_eq!(f.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(f.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(f.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
    }

    #[cfg(feature = "decoder")]
    /// r412 — the COMPOUND_AVERAGE candidates must actually be
    /// selected where the two-reference mean is the distortion
    /// winner: the third frame is constructed as the PIXELWISE
    /// AVERAGE of the first two frames' reconstructions (LAST and
    /// GOLDEN under the two-slot rotation), so a
    /// { LAST, GOLDEN } GLOBAL_GLOBALMV / NEAREST_NEARESTMV leaf
    /// predicts it almost exactly while either single reference
    /// misses by half the inter-frame delta — the search tree must
    /// carry compound leaves, and the emitted GOP must round-trip
    /// byte-exact through the spec driver.
    #[test]
    fn r412_p_search_selects_compound_average_on_blended_content() {
        let f0 = moving_gradient(64, 64, 0, 0, 40);
        let f1 = moving_gradient(64, 64, 0, 0, 140);
        let base_q_idx = 60u8;
        // Two-frame pre-pass to obtain the deterministic recons.
        let pre = encode_gop_yuv_with_q(&[f0.clone(), f1.clone()], base_q_idx).unwrap();
        let mut f2 = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        let avg = |a: &[u16], b: &[u16], out: &mut [u16]| {
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                *o = (u32::from(x) + u32::from(y)).div_ceil(2) as u16;
            }
        };
        avg(&pre.recon[0].y, &pre.recon[1].y, &mut f2.y);
        avg(&pre.recon[0].u, &pre.recon[1].u, &mut f2.u);
        avg(&pre.recon[0].v, &pre.recon[1].v, &mut f2.v);

        // Drive the P2 search directly (prev = f1 recon in LAST,
        // prevprev = KEY recon in GOLDEN).
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 2, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; 64 * 64],
            u: vec![0u16; 32 * 32],
            v: vec![0u16; 32 * 32],
            width: 64,
            height: 64,
            chroma_w: 32,
            chroma_h: 32,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(base_q_idx, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        let mut ictx = PSearchCtx::new(
            &pre.recon[1],
            &pre.recon[0],
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            2,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &f2, &mut recon, &mut ictx).unwrap();
        fn count_compound(node: &SyntaxNode, compound: &mut u32, single: &mut u32) {
            let leafc = |b: &SyntaxBlock, compound: &mut u32, single: &mut u32| {
                if let Some(ib) = b.inter.as_ref() {
                    if ib.ref_frame[1] > 0 {
                        *compound += 1;
                    } else {
                        *single += 1;
                    }
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, compound, single),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count_compound(ch, compound, single);
                    }
                }
                other => {
                    let blocks = other.asymmetric_blocks();
                    for b in blocks.iter() {
                        leafc(b, compound, single);
                    }
                }
            }
        }
        let (mut compound, mut single) = (0u32, 0u32);
        count_compound(&tree, &mut compound, &mut single);
        assert!(
            compound > 0,
            "average-blend content must select COMPOUND_AVERAGE leaves \
             (got COMPOUND={compound} SINGLE={single})"
        );

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&[f0, f2], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        for (idx, f) in decoded.iter().enumerate() {
            assert_eq!(f.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(f.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(f.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
    }

    #[cfg(feature = "decoder")]
    /// r413 — static content on a skip-mode frame must select
    /// §5.11.10 `skip_mode = 1` leaves (the one-symbol pure-derivation
    /// block beats every coded candidate once the two reference
    /// reconstructions have converged), and the resulting stream must
    /// stay byte-exact through the spec driver.
    #[test]
    fn r413_p_search_selects_skip_mode_on_static_content() {
        let f = moving_gradient(64, 64, 2, 3, 21);
        let base_q_idx = 60u8;
        let frames = vec![f.clone(), f.clone(), f.clone(), f.clone()];
        let pre = encode_gop_yuv_with_q(&frames[..3], base_q_idx).unwrap();

        // Drive the P3 search directly (LAST = P2 recon, GOLDEN = P1
        // recon; `p_index = 3` ⇒ skip_mode_present per §5.9.22).
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 3, &[]);
        assert_eq!(fh.skip_mode_present, Some(true), "P3 header presence");
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; 64 * 64],
            u: vec![0u16; 32 * 32],
            v: vec![0u16; 32 * 32],
            width: 64,
            height: 64,
            chroma_w: 32,
            chroma_h: 32,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(base_q_idx, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.order_hints = gop_order_hints(3, pre.seq.order_hint_bits);
        ip.skip_mode_present = true;
        ip.skip_mode_frame = [1, 4];
        let mut ictx = PSearchCtx::new(
            &pre.recon[2],
            &pre.recon[1],
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            3,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &f, &mut recon, &mut ictx).unwrap();
        fn count_skip_mode(node: &SyntaxNode, sm: &mut u32, other: &mut u32) {
            let leafc = |b: &SyntaxBlock, sm: &mut u32, other: &mut u32| {
                if b.inter.as_ref().is_some_and(|ib| ib.skip_mode != 0) {
                    *sm += 1;
                } else {
                    *other += 1;
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, sm, other),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count_skip_mode(ch, sm, other);
                    }
                }
                rest => {
                    for b in rest.asymmetric_blocks().iter() {
                        leafc(b, sm, other);
                    }
                }
            }
        }
        let (mut sm, mut other) = (0u32, 0u32);
        count_skip_mode(&tree, &mut sm, &mut other);
        assert!(
            sm > 0,
            "static content on a skip-mode frame must select skip_mode leaves \
             (got SKIP_MODE={sm} OTHER={other})"
        );

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&frames, base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 4);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
    }

    #[cfg(feature = "decoder")]
    /// r413 — SEG_LVL_ALT_Q P-frames: the activity policy must code
    /// MULTIPLE segments on mixed flat/textured content, coded leaves
    /// must quantise at their segment's q-index (byte-exact spec-driver
    /// decode proves the whole chain), and invalid configurations are
    /// rejected.
    #[test]
    fn r413_segmentation_alt_q_gop_round_trips() {
        // Mixed content: flat left half, textured right half — the
        // MAD policy assigns different segments per leaf.
        let mut frames: Vec<YuvFrame> = Vec::new();
        for k in 0..3u32 {
            let mut f = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 100);
            for i in 0..64usize {
                for j in 32..64usize {
                    f.y[i * 64 + j] = ((i * 17 + j * 31 + (k as usize) * 5) % 256) as u16;
                }
            }
            for v in f.u.iter_mut() {
                *v = 90;
            }
            for v in f.v.iter_mut() {
                *v = 160;
            }
            frames.push(f);
        }
        let base_q_idx = 60u8;
        let alt_q: [i16; 3] = [0, 24, 48];

        let enc = gop_seg_yuv(&frames, base_q_idx, &alt_q).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 3);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }

        // Segment-diversity witness: drive the P1 search directly and
        // count distinct committed segment ids.
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&enc.seq, 64, 64, base_q_idx, 1, &alt_q);
        let sp = fh.segmentation_params.as_ref().unwrap();
        assert!(sp.enabled && sp.update_map && !sp.temporal_update && sp.update_data);
        assert_eq!(sp.last_active_seg_id, 2);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; 64 * 64],
            u: vec![0u16; 32 * 32],
            v: vec![0u16; 32 * 32],
            width: 64,
            height: 64,
            chroma_w: 32,
            chroma_h: 32,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: {
                let mut q = QuantizerParams::neutral(base_q_idx, 8);
                q.segmentation_enabled = true;
                for (seg, &d) in alt_q.iter().enumerate() {
                    q.seg_alt_q_active[seg] = true;
                    q.seg_alt_q_data[seg] = d;
                }
                q
            },
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.order_hints = gop_order_hints(1, enc.seq.order_hint_bits);
        ip.segmentation_update_map = true;
        let mut ictx = PSearchCtx::new(
            &enc.recon[0],
            &enc.recon[0],
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &alt_q,
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &frames[1], &mut recon, &mut ictx)
                .unwrap();
        fn collect_segments(node: &SyntaxNode, seen: &mut [u32; 8]) {
            match node {
                SyntaxNode::Leaf(b) => seen[b.segment_id as usize] += 1,
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        collect_segments(ch, seen);
                    }
                }
                other => {
                    let blocks = other.asymmetric_blocks();
                    for b in blocks.iter() {
                        seen[b.segment_id as usize] += 1;
                    }
                }
            }
        }
        let mut seen = [0u32; 8];
        collect_segments(&tree, &mut seen);
        let distinct = seen.iter().filter(|&&n| n > 0).count();
        assert!(
            distinct >= 2,
            "mixed content must code multiple segments (histogram: {seen:?})"
        );

        // Invalid configurations reject. (r426: a delta clamping the
        // §7.12.2 qindex to 0 is no longer an error — it is the
        // per-segment lossless election, covered by
        // `tests/mixed_lossless.rs` — but unrepresentable su(1+8)
        // deltas, over-255 sums and base-0 segmentation still do.)
        assert!(gop_seg_yuv(&frames, 60, &[1, 2]).is_err());
        assert!(gop_seg_yuv(&frames, 60, &[0]).is_err());
        assert!(gop_seg_yuv(&frames, 60, &[0, -256]).is_err());
        assert!(gop_seg_yuv(&frames, 200, &[0, 100]).is_err());
        assert!(gop_seg_yuv(&frames, 0, &[0, 10]).is_err());
    }

    #[cfg(feature = "decoder")]
    /// r413 — tri-motion content shaped exactly like a §5.11.4
    /// T-shape (one clean half + two clean quarters) must select an
    /// EXT-alphabet partition over HORZ/VERT/SPLIT (3 sub-blocks beat
    /// 4 at equal distortion), and the emitted stream must stay
    /// byte-exact through the spec driver.
    #[test]
    fn r413_p_search_selects_t_shape_partitions() {
        // Frame k: top 64x32 band shifts by (0, 2k); bottom-left
        // 32x32 by (2k, 0); bottom-right 32x32 by (2k, 2k) — the
        // HORZ_B geometry at BLOCK_64X64.
        let r#gen = |k: usize| -> YuvFrame {
            let mut f = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
            let tex = |i: usize, j: usize| ((i * 7 + j * 13 + (i / 8) * (j / 8)) % 256) as u16;
            for i in 0..64usize {
                for j in 0..64usize {
                    let (si, sj) = if i < 32 {
                        (i, j + 2 * k)
                    } else if j < 32 {
                        (i + 2 * k, j)
                    } else {
                        (i + 2 * k, j + 2 * k)
                    };
                    f.y[i * 64 + j] = tex(si, sj);
                }
            }
            for v in f.u.iter_mut() {
                *v = 110;
            }
            for v in f.v.iter_mut() {
                *v = 150;
            }
            f
        };
        let frames: Vec<YuvFrame> = (0..3).map(r#gen).collect();
        let base_q_idx = 60u8;
        let pre = encode_gop_yuv_with_q(&frames[..1], base_q_idx).unwrap();
        let key_recon = GopFrameReconYuv {
            y: pre.recon[0].y.clone(),
            u: pre.recon[0].u.clone(),
            v: pre.recon[0].v.clone(),
        };

        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; 64 * 64],
            u: vec![0u16; 32 * 32],
            v: vec![0u16; 32 * 32],
            width: 64,
            height: 64,
            chroma_w: 32,
            chroma_h: 32,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(base_q_idx, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.order_hints = gop_order_hints(1, pre.seq.order_hint_bits);
        let mut ictx = PSearchCtx::new(
            &key_recon,
            &key_recon,
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &frames[1], &mut recon, &mut ictx)
                .unwrap();
        fn count_ext(node: &SyntaxNode, ext: &mut u32) {
            match node {
                SyntaxNode::HorzA(_)
                | SyntaxNode::HorzB(_)
                | SyntaxNode::VertA(_)
                | SyntaxNode::VertB(_)
                | SyntaxNode::Horz4(_)
                | SyntaxNode::Vert4(_) => *ext += 1,
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count_ext(ch, ext);
                    }
                }
                _ => {}
            }
        }
        let mut ext = 0u32;
        count_ext(&tree, &mut ext);
        assert!(
            ext > 0,
            "tri-motion content must select an EXT-alphabet partition (tree: {tree:?})"
        );

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&frames, base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 3);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
    }

    #[cfg(feature = "decoder")]
    /// r413 — use_ref_frame_mvs groundwork: on a moving GOP the
    /// encoder-side §7.9 projection must produce VALID temporal
    /// candidates from P2 on (P1's store holds only the intra KEY),
    /// and the emitted streams (non-error-resilient headers,
    /// `use_ref_frame_mvs = 1`) must stay byte-exact through the spec
    /// driver — proving search mirror, write mirror and decoder all
    /// derive the same motion field.
    #[test]
    fn r413_motion_field_estimation_projects_from_p2() {
        let frames: Vec<YuvFrame> = (0..4)
            .map(|k| moving_gradient(64, 64, k * 3, k * 2, 9))
            .collect();
        let enc = encode_gop_yuv_with_q(&frames, 60).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 4);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }

        // Recompute P2's projection from a rebuilt store (KEY intra in
        // every slot, then P1's §7.19 payload in slot 0) and assert at
        // least one valid cell — moving content stores real MVs.
        let fh1 = build_p_frame_yuv420_8bit_fh_with_q(&enc.seq, 64, 64, 60, 1, &[]);
        let fs = fh1.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let key_recon = GopFrameReconYuv {
            y: enc.recon[0].y.clone(),
            u: enc.recon[0].u.clone(),
            v: enc.recon[0].v.clone(),
        };
        let mf_store: [SavedMotionField; 8] =
            core::array::from_fn(|_| SavedMotionField::intra(mi_rows, mi_cols));
        let (_, _, saved1, _, _) = encode_p_frame_yuv(
            &frames[1],
            &key_recon,
            &key_recon,
            &enc.seq,
            60,
            1,
            &[],
            &mf_store,
            RateModel::Twin,
            true,
            None,
            true,
            None,
            false,
            None,
            true,
            true,
            true,
            true,
            true,
            true,
            (0, 0),
            1,
            false,
            None,
            false,
            None,
            0,
            &key_recon,
            false,
            false,
            false,
            None,
            None,
            InterLimits::exhaustive(),
        )
        .unwrap();
        assert!(!saved1.frame_is_intra);
        assert!(
            saved1.mf_ref_frames.iter().any(|&r| r > 0),
            "P1 must store §7.19 motion-field candidates on moving content"
        );

        use crate::inter_pred::{MotionFieldSlot, motion_field_estimation_core};
        let mut slots: [Option<MotionFieldSlot<'_>>; 8] = [None; 8];
        let intra = SavedMotionField::intra(mi_rows, mi_cols);
        for (i, s) in slots.iter_mut().enumerate() {
            let src = if i == 0 { &saved1 } else { &intra };
            *s = Some(MotionFieldSlot {
                mf_mvs: &src.mf_mvs,
                mf_ref_frames: &src.mf_ref_frames,
                saved_order_hints: src.saved_order_hints,
                mi_rows: src.mi_rows,
                mi_cols: src.mi_cols,
                frame_is_intra: src.frame_is_intra,
            });
        }
        // P2 reads LAST from slot 0 (p_index = 2), GOLDEN from slot 1.
        let mut ref_frame_idx = [0u8; 7];
        ref_frame_idx[3] = 1;
        let hints2 = gop_order_hints(2, enc.seq.order_hint_bits);
        let mut order_hints = [0i32; 8];
        order_hints.copy_from_slice(&hints2.order_hints_by_ref);
        let mfmvs = motion_field_estimation_core(
            &slots,
            &ref_frame_idx,
            &order_hints,
            2,
            u32::from(enc.seq.order_hint_bits),
            mi_rows,
            mi_cols,
        );
        let mut valid = 0u32;
        for r in 1..=7usize {
            for y8 in 0..mfmvs.h8() {
                for x8 in 0..mfmvs.w8() {
                    if mfmvs.get(r, y8, x8)[0] != crate::cdf::MFMV_INVALID {
                        valid += 1;
                    }
                }
            }
        }
        assert!(
            valid > 0,
            "P2 §7.9 projection must land valid temporal candidates"
        );
    }

    /// r412 — [`PSearchCtx::predict_leaf`] must thread the trial
    /// filter into the §7.11.3.4 kernel: an isolated impulse column
    /// interpolated at a half-pel phase produces distinct samples per
    /// filter family.
    #[test]
    fn r412_predict_leaf_threads_interp_filter() {
        use crate::inter_pred::{EIGHTTAP_SHARP, EIGHTTAP_SMOOTH};
        let mut refr = GopFrameReconYuv {
            y: vec![0u16; 64 * 64],
            u: vec![128u16; 32 * 32],
            v: vec![128u16; 32 * 32],
        };
        for i in 0..64 {
            for j in 0..64 {
                refr.y[i * 64 + j] = if j == 10 { 255 } else { 0 };
            }
        }
        let ip = SyntaxInterFrameParams::single_ref_baseline(16, 16, false);
        let mut ictx = PSearchCtx::new(&refr, &refr, 16, 16, 64, 64, ip, 1, 0, &[]).unwrap();
        let mut outs = Vec::new();
        for f in [EIGHTTAP, EIGHTTAP_SMOOTH, EIGHTTAP_SHARP] {
            ictx.predict_leaf(
                2,
                2,
                BLOCK_8X8,
                [1, -1],
                MODE_NEWMV,
                [[0, 4], [0, 0]],
                f,
                CompoundSel::AVERAGE,
                None,
                MotionSel::Simple,
            )
            .unwrap();
            let mut v = Vec::new();
            for i in 8..16 {
                for j in 8..16 {
                    v.push(ictx.scratch[0][i * 64 + j]);
                }
            }
            outs.push(v);
        }
        assert_ne!(
            outs[0], outs[1],
            "EIGHTTAP vs SMOOTH must differ at half-pel"
        );
        assert_ne!(
            outs[0], outs[2],
            "EIGHTTAP vs SHARP must differ at half-pel"
        );
    }

    /// r417 — `predict_leaf` with an [`InterIntraTrial`] realises the
    /// §5.11.33 `IsInterIntra` arm in the search scratch: the
    /// §7.11.5-translated intra half (predicted from the committed
    /// recon's neighbours through the decode walker's §7.11.2 core)
    /// blends with the inter prediction through the decoder's own
    /// §7.11.3.14 driver, on luma AND chroma, and the §5.11.5 grid
    /// stamps mirror the decode walker's §5.11.28 imperative
    /// overrides (`RefFrame[ 1 ] = INTRA_FRAME`, the bit-silent
    /// §5.11.29 `compound_type` derivation, the inter-intra side-data
    /// grids).
    #[test]
    fn r417_predict_leaf_inter_intra_blends_intra_half() {
        // Reference: flat luma 100, flat chroma 128 ⇒ the zero-MV
        // inter half is flat.
        let refr = GopFrameReconYuv {
            y: vec![100u16; 64 * 64],
            u: vec![128u16; 32 * 32],
            v: vec![128u16; 32 * 32],
        };
        // Committed recon (the §7.11.2 neighbour source): flat luma
        // 200, flat chroma 60 ⇒ the II_V_PRED intra half is flat 200
        // (luma) / 60 (chroma) over the block.
        let mut recon = fresh_recon(64, 64, 60);
        recon.y.fill(200);
        recon.u.fill(60);
        recon.v.fill(60);
        let ip = SyntaxInterFrameParams::single_ref_baseline(16, 16, false);
        let mut ictx = PSearchCtx::new(&refr, &refr, 16, 16, 64, 64, ip, 1, 60, &[]).unwrap();

        // Smooth (non-wedge) inter-intra trial at mi (2, 2), 8x8.
        ictx.predict_leaf(
            2,
            2,
            BLOCK_8X8,
            [1, -1],
            MODE_NEWMV,
            [[0, 0], [0, 0]],
            EIGHTTAP,
            CompoundSel::AVERAGE,
            Some(InterIntraTrial {
                mode: crate::cdf::II_V_PRED,
                wedge: None,
                neigh: &recon,
            }),
            MotionSel::Simple,
        )
        .unwrap();
        let mut smooth_luma = Vec::new();
        for i in 8..16usize {
            for j in 8..16usize {
                let v = ictx.scratch[0][i * 64 + j];
                assert!(
                    (100..=200).contains(&v),
                    "blend out of the [inter, intra] envelope at ({i}, {j}): {v}"
                );
                smooth_luma.push(v);
            }
        }
        assert!(
            smooth_luma.iter().any(|&v| v > 100),
            "intra half must contribute to the luma blend"
        );
        assert_ne!(
            &smooth_luma[0..8],
            &smooth_luma[56..64],
            "the §7.11.3.14 smooth II mask varies down the block"
        );
        // Chroma blends too (inter 128 vs intra 60).
        let cu = ictx.scratch[1][4 * 32 + 4];
        assert!(
            (60..128).contains(&cu),
            "chroma blend must pull toward the intra half: {cu}"
        );
        // §5.11.5 grid stamps at the origin cell.
        let cell = 2 * 16 + 2;
        assert_eq!(
            ictx.ref_frames[cell * 2 + 1],
            0,
            "RefFrame[1] = INTRA_FRAME"
        );
        assert_eq!(ictx.interintra_modes[cell], crate::cdf::II_V_PRED);
        assert_eq!(ictx.wedge_interintras[cell], 0);
        assert_eq!(
            ictx.compound_types[cell],
            crate::inter_pred::COMPOUND_INTRA,
            "§5.11.29 bit-silent derivation on the non-wedge arm"
        );

        // Wedge sub-arm: a different §7.11.3.11 mask ⇒ different blend.
        ictx.predict_leaf(
            2,
            2,
            BLOCK_8X8,
            [1, -1],
            MODE_NEWMV,
            [[0, 0], [0, 0]],
            EIGHTTAP,
            CompoundSel::AVERAGE,
            Some(InterIntraTrial {
                mode: crate::cdf::II_V_PRED,
                wedge: Some(7),
                neigh: &recon,
            }),
            MotionSel::Simple,
        )
        .unwrap();
        let mut wedge_luma = Vec::new();
        for i in 8..16usize {
            for j in 8..16usize {
                wedge_luma.push(ictx.scratch[0][i * 64 + j]);
            }
        }
        assert_ne!(smooth_luma, wedge_luma, "wedge mask differs from smooth");
        assert_eq!(ictx.wedge_interintras[cell], 1);
        assert_eq!(ictx.interintra_wedge_indices[cell], 7);
        assert_eq!(ictx.compound_types[cell], crate::inter_pred::COMPOUND_WEDGE);

        // A subsequent plain trial restores the non-inter-intra stamps.
        ictx.predict_leaf(
            2,
            2,
            BLOCK_8X8,
            [1, -1],
            MODE_NEWMV,
            [[0, 0], [0, 0]],
            EIGHTTAP,
            CompoundSel::AVERAGE,
            None,
            MotionSel::Simple,
        )
        .unwrap();
        assert_eq!(ictx.ref_frames[cell * 2 + 1], -1);
        assert_eq!(ictx.wedge_interintras[cell], 0);
        assert_eq!(ictx.interintra_modes[cell], 0);
        for i in 8..16usize {
            for j in 8..16usize {
                assert_eq!(
                    ictx.scratch[0][i * 64 + j],
                    100,
                    "plain zero-MV inter pred is the flat reference"
                );
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// r412 — the driver mirror must agree with the WRITE mirror leaf
    /// for leaf: a full multi-superblock lossy GOP encode (which
    /// re-runs §7.10.2 per leaf inside `write_partition_tree_syntax`
    /// and hard-errors on any committed non-NEWMV MV that differs
    /// from the write-side derivation) must succeed and self-decode
    /// byte-exact through the spec driver.
    #[test]
    fn r412_gop_with_stack_modes_round_trips_through_spec_driver() {
        let frames: Vec<YuvFrame> = (0..4)
            .map(|k| moving_gradient(96, 80, 2 * k, 4 * k, 31))
            .collect();
        let enc = encode_gop_yuv_with_q(&frames, 80).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), frames.len());
        for (idx, f) in decoded.iter().enumerate() {
            assert_eq!(f.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(f.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(f.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
    }

    /// r415 — a B-frame search context: `refs[ 0 ]` = the forward
    /// anchor (LAST, hint 0), `refs[ 1 ]` = the backward reference
    /// (BWDREF/ALTREF2/ALTREF, hint 2), current hint 1 — §7.8 sign
    /// bias 1 on the backward ordinals.
    fn b_frame_ctx<'a>(
        anchor: &'a GopFrameReconYuv,
        future: &'a GopFrameReconYuv,
        mi_rows: u32,
        mi_cols: u32,
        base_q_idx: u8,
        skip_mode: bool,
    ) -> PSearchCtx {
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.order_hints = crate::cdf::FrameInterOrderHints {
            order_hint_bits: 7,
            current_order_hint: 1,
            order_hints_by_ref: [0, 0, 0, 0, 0, 2, 2, 2],
        };
        ip.ref_frame_sign_bias[5..=7].fill(1);
        ip.skip_mode_present = skip_mode;
        ip.skip_mode_frame = [1, 5];
        let mut slot_to_plane = [0usize; 8];
        slot_to_plane[1] = 1;
        let mut ref_frame_idx = [0u8; 7];
        ref_frame_idx[4] = 1;
        ref_frame_idx[5] = 1;
        ref_frame_idx[6] = 1;
        PSearchCtx::with_refs(
            &[anchor, future],
            slot_to_plane,
            ref_frame_idx,
            vec![1, 5],
            vec![[1, 5]],
            mi_rows,
            mi_cols,
            (mi_cols * 4) as usize,
            (mi_rows * 4) as usize,
            (mi_cols * 4, mi_rows * 4),
            &[(mi_cols * 4, mi_rows * 4); 2],
            ip,
            base_q_idx,
            &[],
            8,
            1,
            1,
            3,
        )
        .unwrap()
    }

    fn fresh_recon(w: usize, h: usize, q: u8) -> ReconState {
        ReconState {
            y: vec![0u16; w * h],
            u: vec![0u16; (w / 2) * (h / 2)],
            v: vec![0u16; (w / 2) * (h / 2)],
            width: w,
            height: h,
            chroma_w: w / 2,
            chroma_h: h / 2,
            mi_rows: (h / 4) as u32,
            mi_cols: (w / 4) as u32,
            lossless: q == 0,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(q, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        }
    }

    /// r415 — bidirectional COMPOUND_AVERAGE must actually be selected
    /// where the forward/backward mean is the distortion winner: the
    /// target frame is the PIXELWISE AVERAGE of the anchor and the
    /// future reference, so a { LAST, BWDREF } compound leaf predicts
    /// it almost exactly while either single side misses by half the
    /// delta.
    #[test]
    fn r415_b_search_selects_bidir_compound_on_blended_content() {
        let f0 = moving_gradient(64, 64, 0, 0, 40);
        let f2 = moving_gradient(64, 64, 0, 0, 140);
        let base_q_idx = 60u8;
        let k0 = crate::encoder::key_frame::encode_key_frame_yuv_with_q(&f0, base_q_idx).unwrap();
        let k2 = crate::encoder::key_frame::encode_key_frame_yuv_with_q(&f2, base_q_idx).unwrap();
        let anchor = GopFrameReconYuv {
            y: k0.recon_y,
            u: k0.recon_u,
            v: k0.recon_v,
        };
        let future = GopFrameReconYuv {
            y: k2.recon_y,
            u: k2.recon_u,
            v: k2.recon_v,
        };
        let mut target = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        let avg = |a: &[u16], b: &[u16], out: &mut [u16]| {
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                *o = (u32::from(x) + u32::from(y)).div_ceil(2) as u16;
            }
        };
        avg(&anchor.y, &future.y, &mut target.y);
        avg(&anchor.u, &future.u, &mut target.u);
        avg(&anchor.v, &future.v, &mut target.v);

        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ictx = b_frame_ctx(&anchor, &future, 16, 16, base_q_idx, false);
        recon.bd.clear_for_sb(0, 0, 16, 16);
        let tree = build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &target, &mut recon, &mut ictx)
            .unwrap();
        fn count(node: &SyntaxNode, compound: &mut u32, single: &mut u32) {
            let leafc = |b: &SyntaxBlock, compound: &mut u32, single: &mut u32| {
                if let Some(ib) = b.inter.as_ref() {
                    if ib.ref_frame == [1, 5] {
                        *compound += 1;
                    } else {
                        *single += 1;
                    }
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, compound, single),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count(ch, compound, single);
                    }
                }
                other => {
                    for b in other.asymmetric_blocks().iter() {
                        leafc(b, compound, single);
                    }
                }
            }
        }
        let (mut compound, mut single) = (0u32, 0u32);
        count(&tree, &mut compound, &mut single);
        assert!(
            compound > 0,
            "average-blend content must select {{ LAST, BWDREF }} bidirectional \
             compound leaves (got COMPOUND={compound} SINGLE={single})"
        );
    }

    /// r415 — the backward single reference must actually be selected
    /// where the future frame matches: the target IS the future
    /// reference's content, so BWDREF single-ref leaves dominate.
    #[test]
    fn r415_b_search_selects_backward_reference_on_future_matching_content() {
        let f0 = moving_gradient(64, 64, 0, 0, 5);
        let f2 = moving_gradient(64, 64, 9, 13, 505);
        let base_q_idx = 60u8;
        let k0 = crate::encoder::key_frame::encode_key_frame_yuv_with_q(&f0, base_q_idx).unwrap();
        let k2 = crate::encoder::key_frame::encode_key_frame_yuv_with_q(&f2, base_q_idx).unwrap();
        let anchor = GopFrameReconYuv {
            y: k0.recon_y,
            u: k0.recon_u,
            v: k0.recon_v,
        };
        let future = GopFrameReconYuv {
            y: k2.recon_y,
            u: k2.recon_u,
            v: k2.recon_v,
        };
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ictx = b_frame_ctx(&anchor, &future, 16, 16, base_q_idx, false);
        recon.bd.clear_for_sb(0, 0, 16, 16);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &f2, &mut recon, &mut ictx).unwrap();
        fn count(node: &SyntaxNode, bwd: &mut u32, other: &mut u32) {
            let leafc = |b: &SyntaxBlock, bwd: &mut u32, other: &mut u32| {
                if let Some(ib) = b.inter.as_ref() {
                    if ib.ref_frame == [5, -1] {
                        *bwd += 1;
                    } else {
                        *other += 1;
                    }
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, bwd, other),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count(ch, bwd, other);
                    }
                }
                rest => {
                    for b in rest.asymmetric_blocks().iter() {
                        leafc(b, bwd, other);
                    }
                }
            }
        }
        let (mut bwd, mut other) = (0u32, 0u32);
        count(&tree, &mut bwd, &mut other);
        assert!(
            bwd > 0,
            "future-matching content must select BWDREF single-reference \
             leaves (got BWD={bwd} OTHER={other})"
        );
    }

    #[cfg(feature = "decoder")]
    /// r415 — §5.11.29 masked compound must actually be selected
    /// where a wedge blend is the distortion winner: each 32x32
    /// quadrant of the target frame is constructed as the decoder's
    /// OWN §7.11.3.11 COMPOUND_WEDGE blend of the two references
    /// (through [`PSearchCtx::predict_leaf`], the same kernel the
    /// search scores with), so a WEDGE leaf predicts it exactly while
    /// COMPOUND_AVERAGE misses along the wedge boundary — the search
    /// tree must commit COMPOUND_WEDGE leaves, and a full GOP over
    /// the same construction must round-trip byte-exact through the
    /// spec driver (proving the coded §5.11.29 cascade end to end).
    #[test]
    fn r415_search_selects_wedge_compound_on_wedge_blend_content() {
        use crate::cdf::BLOCK_32X32;
        use crate::inter_pred::COMPOUND_WEDGE;
        let f0 = moving_gradient(64, 64, 0, 0, 40);
        let f1 = moving_gradient(64, 64, 0, 0, 140);
        let base_q_idx = 60u8;
        let pre = encode_gop_yuv_with_q(&[f0.clone(), f1.clone()], base_q_idx).unwrap();

        // Target: per-quadrant WEDGE blend (index 7, sign 0) of the
        // two reference reconstructions, through the real kernel.
        let mut target = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        {
            let ip = SyntaxInterFrameParams::single_ref_baseline(16, 16, false);
            let mut probe =
                PSearchCtx::new(&pre.recon[1], &pre.recon[0], 16, 16, 64, 64, ip, 2, 0, &[])
                    .unwrap();
            let sel = CompoundSel {
                ctype: COMPOUND_WEDGE,
                wedge_index: 7,
                wedge_sign: 0,
                mask_type: 0,
            };
            for (r, c) in [(0u32, 0u32), (0, 8), (8, 0), (8, 8)] {
                probe
                    .predict_leaf(
                        r,
                        c,
                        BLOCK_32X32,
                        [1, 4],
                        MODE_NEW_NEWMV,
                        [[0, 0], [0, 0]],
                        EIGHTTAP,
                        sel,
                        None,
                        MotionSel::Simple,
                    )
                    .unwrap();
            }
            for (dst, &src) in target.y.iter_mut().zip(probe.scratch[0].iter()) {
                *dst = src;
            }
            for (dst, &src) in target.u.iter_mut().zip(probe.scratch[1].iter()) {
                *dst = src;
            }
            for (dst, &src) in target.v.iter_mut().zip(probe.scratch[2].iter()) {
                *dst = src;
            }
        }

        // Direct search drive (LAST = f1 recon, GOLDEN = f0 recon at
        // p_index = 2), masked compound enabled.
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 2, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.enable_masked_compound = true;
        ip.order_hints = gop_order_hints(2, pre.seq.order_hint_bits);
        let mut ictx = PSearchCtx::new(
            &pre.recon[1],
            &pre.recon[0],
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            2,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree = build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &target, &mut recon, &mut ictx)
            .unwrap();
        fn count(node: &SyntaxNode, wedge: &mut u32, other: &mut u32) {
            let leafc = |b: &SyntaxBlock, wedge: &mut u32, other: &mut u32| {
                if let Some(ib) = b.inter.as_ref() {
                    if ib.compound_type == crate::inter_pred::COMPOUND_WEDGE {
                        *wedge += 1;
                    } else {
                        *other += 1;
                    }
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, wedge, other),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count(ch, wedge, other);
                    }
                }
                rest => {
                    for b in rest.asymmetric_blocks().iter() {
                        leafc(b, wedge, other);
                    }
                }
            }
        }
        let (mut wedge, mut other) = (0u32, 0u32);
        count(&tree, &mut wedge, &mut other);
        assert!(
            wedge > 0,
            "wedge-blend content must commit COMPOUND_WEDGE leaves \
             (got WEDGE={wedge} OTHER={other})"
        );

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&[f0, f1, target], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 3);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
        // Env-gated fixture dump for external black-box validation /
        // corpus pinning (no-op in normal runs).
        if let Ok(dir) = std::env::var("OXIDEAV_AV1_WEDGE_FIXDIR") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                format!("{dir}/self-gop-64x64-q60-wedge.ivf"),
                &enc.ivf_bytes,
            )
            .unwrap();
        }
    }

    #[cfg(feature = "decoder")]
    /// r418 — the §5.11.46 palette arm must reach INTRA leaves inside
    /// INTER frames through the shared leaf encoder: a P-frame whose
    /// centre region is freshly-pasted 4-colour dither (inter
    /// prediction has nothing to track, every §7.11.2 mode misses the
    /// per-pixel pattern) commits `PaletteSizeY > 0` intra leaves in
    /// the P search tree, and the GOP round-trips byte-exact through
    /// the spec driver.
    #[test]
    fn r418_p_search_selects_palette_on_pasted_screen_content() {
        const COLORS: [u16; 4] = [16, 80, 160, 240];
        let f0 = moving_gradient(64, 64, 0, 0, 40);
        let mut f1 = moving_gradient(64, 64, 0, 0, 40);
        // Paste a 32x32 dither block (chroma pair checker) at (16, 16).
        let mut state = 0x0DDB_A115u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for i in 16..48usize {
            for j in 16..48usize {
                f1.y[i * 64 + j] = COLORS[(next() & 3) as usize];
            }
        }
        for i in 8..24usize {
            for j in 8..24usize {
                let par = ((i / 2) + (j / 2)) & 1;
                f1.u[i * 32 + j] = if par == 0 { 96 } else { 168 };
                f1.v[i * 32 + j] = if ((i / 4) & 1) == par { 108 } else { 152 };
            }
        }
        let base_q_idx = 60u8;
        let pre = encode_gop_yuv_with_q(&[f0.clone(), f1.clone()], base_q_idx).unwrap();

        // Direct search drive over the same driver state (LAST = f0
        // recon at p_index = 1).
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.order_hints = gop_order_hints(1, pre.seq.order_hint_bits);
        let mut ictx = PSearchCtx::new(
            &pre.recon[0],
            &pre.recon[0],
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &f1, &mut recon, &mut ictx).unwrap();
        fn count(node: &SyntaxNode, pal: &mut u32, other: &mut u32) {
            let leafc = |b: &SyntaxBlock, pal: &mut u32, other: &mut u32| {
                if b.inter.is_none() && b.palette.size_y > 0 {
                    *pal += 1;
                } else {
                    *other += 1;
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, pal, other),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count(ch, pal, other);
                    }
                }
                rest => {
                    for b in rest.asymmetric_blocks().iter() {
                        leafc(b, pal, other);
                    }
                }
            }
        }
        let (mut pal, mut other) = (0u32, 0u32);
        count(&tree, &mut pal, &mut other);
        assert!(
            pal > 0,
            "pasted dither content must commit PaletteSizeY > 0 intra leaves in the \
             P-frame search (got PALETTE={pal} OTHER={other})"
        );

        // Full-stream conformance through the spec driver.
        let decoded = crate::decoder::decode_av1_spec(&pre.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&pre.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&pre.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&pre.recon[idx].v), "frame {idx} V");
        }
    }

    #[cfg(feature = "decoder")]
    /// r417 — the §5.11.28 WEDGE sub-arm must actually be selected
    /// where a §7.11.3.11 wedge-masked inter-intra blend is the
    /// distortion winner: the target quadrants are constructed
    /// through the real driver with `wedge_interintra = 1` (wedge
    /// index 7) — the same incremental neighbour-state technique as
    /// the smooth witness — so a wedge inter-intra leaf predicts
    /// each quadrant near-exactly while the smooth mask and every
    /// plain arm miss the wedge boundary; the committed tree must
    /// carry `wedge_interintra = 1` leaves and the GOP must
    /// round-trip byte-exact through the spec driver.
    #[test]
    fn r417_search_selects_wedge_inter_intra_on_wedge_blend_content() {
        use crate::cdf::{BLOCK_32X32, II_V_PRED};
        let f0 = moving_gradient(64, 64, 0, 0, 40);
        // r425 — brightness 220 (was 140): the intra half of the
        // first quadrant's blend derives from border-constant
        // neighbours (~128), so the wedge contrast |inter − intra|
        // must dwarf the coding noise of the anchors or the election
        // turns rate-marginal (the r425 KEY rect arms shifted the
        // anchor reconstruction by a hair and flipped it at 140).
        let f1 = moving_gradient(64, 64, 0, 0, 220);
        let base_q_idx = 60u8;
        let pre = encode_gop_yuv_with_q(&[f0.clone(), f1.clone()], base_q_idx).unwrap();

        let mut target = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        {
            let ip = SyntaxInterFrameParams::single_ref_baseline(16, 16, false);
            let mut probe =
                PSearchCtx::new(&pre.recon[1], &pre.recon[0], 16, 16, 64, 64, ip, 2, 0, &[])
                    .unwrap();
            let mut running = fresh_recon(64, 64, base_q_idx);
            for (r, c) in [(0u32, 0u32), (0, 8), (8, 0), (8, 8)] {
                probe
                    .predict_leaf(
                        r,
                        c,
                        BLOCK_32X32,
                        [1, -1],
                        MODE_NEARESTMV,
                        [[0, 0], [0, 0]],
                        EIGHTTAP,
                        CompoundSel::AVERAGE,
                        Some(InterIntraTrial {
                            mode: II_V_PRED,
                            wedge: Some(7),
                            neigh: &running,
                        }),
                        MotionSel::Simple,
                    )
                    .unwrap();
                let (row0, col0) = ((r as usize) * 4, (c as usize) * 4);
                for i in 0..32usize {
                    for j in 0..32usize {
                        let v = probe.scratch[0][(row0 + i) * 64 + col0 + j];
                        target.y[(row0 + i) * 64 + col0 + j] = v;
                        running.y[(row0 + i) * 64 + col0 + j] = v;
                    }
                }
                let (cr0, cc0) = (row0 / 2, col0 / 2);
                for i in 0..16usize {
                    for j in 0..16usize {
                        let u = probe.scratch[1][(cr0 + i) * 32 + cc0 + j];
                        let v = probe.scratch[2][(cr0 + i) * 32 + cc0 + j];
                        target.u[(cr0 + i) * 32 + cc0 + j] = u;
                        target.v[(cr0 + i) * 32 + cc0 + j] = v;
                        running.u[(cr0 + i) * 32 + cc0 + j] = u;
                        running.v[(cr0 + i) * 32 + cc0 + j] = v;
                    }
                }
            }
        }

        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 2, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.enable_interintra_compound = true;
        ip.order_hints = gop_order_hints(2, pre.seq.order_hint_bits);
        let mut ictx = PSearchCtx::new(
            &pre.recon[1],
            &pre.recon[0],
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            2,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree = build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &target, &mut recon, &mut ictx)
            .unwrap();
        fn count(node: &SyntaxNode, wedge_ii: &mut u32, other: &mut u32) {
            let leafc = |b: &SyntaxBlock, wedge_ii: &mut u32, other: &mut u32| {
                if let Some(ib) = b.inter.as_ref() {
                    if ib.interintra_mode.is_some() && ib.wedge_interintra == 1 {
                        *wedge_ii += 1;
                    } else {
                        *other += 1;
                    }
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, wedge_ii, other),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count(ch, wedge_ii, other);
                    }
                }
                rest => {
                    for b in rest.asymmetric_blocks().iter() {
                        leafc(b, wedge_ii, other);
                    }
                }
            }
        }
        let (mut wedge_ii, mut other) = (0u32, 0u32);
        count(&tree, &mut wedge_ii, &mut other);
        assert!(
            wedge_ii > 0,
            "wedge inter-intra blend content must commit wedge_interintra = 1 leaves \
             (got WEDGE_II={wedge_ii} OTHER={other})"
        );

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&[f0, f1, target], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 3);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
    }

    #[cfg(feature = "decoder")]
    /// r417 — sub-8×8 INTRA leaves in inter frames: content whose
    /// 8×8 groups mix a V_PRED-perfect 4×4 cell (its rows replicate
    /// the row above — the §7.11.2 intra copy is near-exact while no
    /// reference contains the vertically-constant patch) with three
    /// trackable moving-texture cells must commit a PARTITION_SPLIT
    /// at BLOCK_8X8 whose leaves MIX `is_inter = 0` and
    /// `is_inter = 1` — the §5.11.33 `someUseIntra` chroma arm fires
    /// on the group's inter `HasChroma` leaf — and the full GOP must
    /// round-trip byte-exact through the spec driver.
    #[test]
    fn r417_search_selects_sub8_intra_in_mixed_groups() {
        let f0 = moving_gradient(64, 64, 0, 0, 71);
        let base_q_idx = 60u8;
        let pre = encode_gop_yuv_with_q(std::slice::from_ref(&f0), base_q_idx).unwrap();
        let kr = &pre.recon[0];

        // Target: the r416 fine-motion checkerboard (per-4×4-cell
        // (0,0) / (4,4) sampling shifts of the KEY recon — proven to
        // drive PARTITION_SPLIT down to BLOCK_4X4), with the NW cell
        // of four 8×8 groups overwritten by V-replication (rows copy
        // the row directly above — vertically constant, absent from
        // the reference, near-exact under §7.11.2 V_PRED).
        let mut f2 = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        let at = |p: &[u16], w: usize, h: usize, i: i64, j: i64| -> u16 {
            let ii = i.clamp(0, h as i64 - 1) as usize;
            let jj = j.clamp(0, w as i64 - 1) as usize;
            p[ii * w + jj]
        };
        for i in 0..64i64 {
            for j in 0..64i64 {
                let par = ((i / 4) + (j / 4)) & 1;
                let (dy, dx) = if par == 0 { (0, 0) } else { (4, 4) };
                f2.y[(i * 64 + j) as usize] = at(&kr.y, 64, 64, i + dy, j + dx);
            }
        }
        f2.u.copy_from_slice(&kr.u);
        f2.v.copy_from_slice(&kr.v);
        for (r0, c0) in [(8usize, 8usize), (8, 40), (40, 8), (40, 40)] {
            for i in 0..4 {
                for j in 0..4 {
                    f2.y[(r0 + i) * 64 + c0 + j] = f2.y[(r0 - 1) * 64 + c0 + j];
                }
            }
        }

        // Direct search drive (LAST = GOLDEN = the KEY recon at
        // p_index = 1) over the target.
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.enable_interintra_compound = true;
        ip.order_hints = gop_order_hints(1, pre.seq.order_hint_bits);
        let mut ictx = PSearchCtx::new(
            &pre.recon[0],
            &pre.recon[0],
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &f2, &mut recon, &mut ictx).unwrap();

        // Walk the committed tree: collect BLOCK_4X4 leaves with
        // §5.11.4 SPLIT geometry.
        fn walk(
            node: &SyntaxNode,
            r: u32,
            c: u32,
            b_size: usize,
            found: &mut Vec<(u32, u32, bool)>,
        ) {
            match node {
                SyntaxNode::Leaf(b) if b_size == BLOCK_4X4 => {
                    found.push((r, c, b.inter.is_some()));
                }
                SyntaxNode::Split(children) => {
                    let sub =
                        crate::cdf::partition_subsize(crate::cdf::PARTITION_SPLIT, b_size).unwrap();
                    let half = (NUM_4X4_BLOCKS_WIDE[b_size] as u32) >> 1;
                    walk(&children[0], r, c, sub, found);
                    walk(&children[1], r, c + half, sub, found);
                    walk(&children[2], r + half, c, sub, found);
                    walk(&children[3], r + half, c + half, sub, found);
                }
                _ => {}
            }
        }
        let mut sub4: Vec<(u32, u32, bool)> = Vec::new();
        walk(&tree, 0, 0, BLOCK_64X64, &mut sub4);
        let n_intra4 = sub4.iter().filter(|&&(_, _, inter)| !inter).count();
        assert!(
            n_intra4 > 0,
            "V-replicated cells must commit BLOCK_4X4 intra leaves (got {sub4:?})"
        );
        // At least one 2×2 group mixes intra and inter — the
        // §5.11.33 someUseIntra chroma arm is live in the stream.
        let mixed = sub4.iter().any(|&(r, c, inter)| {
            !inter
                && sub4
                    .iter()
                    .any(|&(r2, c2, inter2)| inter2 && (r2 & !1, c2 & !1) == (r & !1, c & !1))
        });
        assert!(mixed, "some 2x2 group must mix intra and inter ({sub4:?})");

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&[f0, f2], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
        if let Ok(dir) = std::env::var("OXIDEAV_AV1_SUB8INTRA_FIXDIR") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                format!("{dir}/self-gop-64x64-q60-sub8-intra.ivf"),
                &enc.ivf_bytes,
            )
            .unwrap();
        }
    }

    #[cfg(feature = "decoder")]
    /// r417 — §5.11.28 inter-intra must actually be selected where
    /// the §7.11.3.14 blend is the distortion winner: the target
    /// frame is constructed QUADRANT BY QUADRANT as the encoder's
    /// own smooth II_V_PRED inter-intra blend (zero-MV LAST inter
    /// half, the intra half predicted from the running construction
    /// recon — exactly the §5.11.33 ordering the search and the
    /// decoder both realise), so an inter-intra leaf predicts each
    /// quadrant near-exactly while any plain inter leaf misses the
    /// intra-weighted region — the search tree must commit
    /// inter-intra leaves, and a full GOP over the same construction
    /// must round-trip byte-exact through the spec driver (proving
    /// the coded §5.11.28 cascade + §7.11.3.14 blend end to end).
    #[test]
    fn r417_search_selects_inter_intra_on_blended_content() {
        use crate::cdf::{BLOCK_32X32, II_V_PRED};
        let f0 = moving_gradient(64, 64, 0, 0, 40);
        let f1 = moving_gradient(64, 64, 0, 0, 140);
        let base_q_idx = 60u8;
        let pre = encode_gop_yuv_with_q(&[f0.clone(), f1.clone()], base_q_idx).unwrap();

        // Target: per-32x32-quadrant smooth inter-intra blend of the
        // LAST reconstruction and the §7.11.2 intra half, built
        // through the real driver with the SAME incremental
        // neighbour state the sequential search walk will hold.
        let mut target = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        {
            let ip = SyntaxInterFrameParams::single_ref_baseline(16, 16, false);
            let mut probe =
                PSearchCtx::new(&pre.recon[1], &pre.recon[0], 16, 16, 64, 64, ip, 2, 0, &[])
                    .unwrap();
            let mut running = fresh_recon(64, 64, base_q_idx);
            for (r, c) in [(0u32, 0u32), (0, 8), (8, 0), (8, 8)] {
                probe
                    .predict_leaf(
                        r,
                        c,
                        BLOCK_32X32,
                        [1, -1],
                        MODE_NEARESTMV,
                        [[0, 0], [0, 0]],
                        EIGHTTAP,
                        CompoundSel::AVERAGE,
                        Some(InterIntraTrial {
                            mode: II_V_PRED,
                            wedge: None,
                            neigh: &running,
                        }),
                        MotionSel::Simple,
                    )
                    .unwrap();
                // Adopt the blended quadrant into the target AND the
                // running neighbour recon (the next quadrant's intra
                // half reads it, like the decode walk will).
                let (row0, col0) = ((r as usize) * 4, (c as usize) * 4);
                for i in 0..32usize {
                    for j in 0..32usize {
                        let v = probe.scratch[0][(row0 + i) * 64 + col0 + j];
                        target.y[(row0 + i) * 64 + col0 + j] = v;
                        running.y[(row0 + i) * 64 + col0 + j] = v;
                    }
                }
                let (cr0, cc0) = (row0 / 2, col0 / 2);
                for i in 0..16usize {
                    for j in 0..16usize {
                        let u = probe.scratch[1][(cr0 + i) * 32 + cc0 + j];
                        let v = probe.scratch[2][(cr0 + i) * 32 + cc0 + j];
                        target.u[(cr0 + i) * 32 + cc0 + j] = u;
                        target.v[(cr0 + i) * 32 + cc0 + j] = v;
                        running.u[(cr0 + i) * 32 + cc0 + j] = u;
                        running.v[(cr0 + i) * 32 + cc0 + j] = v;
                    }
                }
            }
        }

        // Direct search drive (LAST = f1 recon, GOLDEN = f0 recon at
        // p_index = 2), inter-intra compound enabled.
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 2, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.enable_interintra_compound = true;
        ip.order_hints = gop_order_hints(2, pre.seq.order_hint_bits);
        let mut ictx = PSearchCtx::new(
            &pre.recon[1],
            &pre.recon[0],
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            2,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree = build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &target, &mut recon, &mut ictx)
            .unwrap();
        fn count(node: &SyntaxNode, ii: &mut u32, other: &mut u32) {
            let leafc = |b: &SyntaxBlock, ii: &mut u32, other: &mut u32| {
                if let Some(ib) = b.inter.as_ref() {
                    if ib.interintra_mode.is_some() {
                        *ii += 1;
                    } else {
                        *other += 1;
                    }
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, ii, other),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count(ch, ii, other);
                    }
                }
                rest => {
                    for b in rest.asymmetric_blocks().iter() {
                        leafc(b, ii, other);
                    }
                }
            }
        }
        let (mut ii, mut other) = (0u32, 0u32);
        count(&tree, &mut ii, &mut other);
        assert!(
            ii > 0,
            "inter-intra blend content must commit §5.11.28 leaves \
             (got II={ii} OTHER={other})"
        );

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&[f0, f1, target], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 3);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
        // Env-gated fixture dump for external black-box validation /
        // corpus pinning (no-op in normal runs).
        if let Ok(dir) = std::env::var("OXIDEAV_AV1_INTERINTRA_FIXDIR") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                format!("{dir}/self-gop-64x64-q60-interintra.ivf"),
                &enc.ivf_bytes,
            )
            .unwrap();
        }
    }

    #[cfg(feature = "decoder")]
    /// r416 — §5.11.29 jnt-comp must actually be selected where the
    /// §7.11.3.15 distance-weighted blend is the distortion winner:
    /// the target frame is constructed as the decoder's OWN
    /// COMPOUND_DISTANCE blend of the two references (through
    /// [`PSearchCtx::predict_leaf`] under the real P-frame order
    /// hints — LAST at distance 1, GOLDEN at distance 2 ⇒ the
    /// asymmetric `(11, 5)/16` weight pair), so a DISTANCE leaf
    /// predicts it exactly while COMPOUND_AVERAGE misses by the
    /// weight asymmetry — the search tree must commit
    /// COMPOUND_DISTANCE leaves, and a full GOP over the same
    /// construction must round-trip byte-exact through the spec
    /// driver (proving the coded `compound_idx` cascade end to end).
    #[test]
    fn r416_search_selects_distance_compound_on_weighted_blend_content() {
        use crate::cdf::BLOCK_32X32;
        use crate::inter_pred::COMPOUND_DISTANCE;
        let f0 = moving_gradient(64, 64, 0, 0, 40);
        let f1 = moving_gradient(64, 64, 0, 0, 140);
        let base_q_idx = 60u8;
        let pre = encode_gop_yuv_with_q(&[f0.clone(), f1.clone()], base_q_idx).unwrap();

        // Target: the §7.11.3.15 DISTANCE blend of the two reference
        // reconstructions through the real kernel under the frame-2
        // order hints (the same hints the GOP encode derives).
        let mut target = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        {
            let mut ip = SyntaxInterFrameParams::single_ref_baseline(16, 16, false);
            ip.order_hints = gop_order_hints(2, pre.seq.order_hint_bits);
            let mut probe =
                PSearchCtx::new(&pre.recon[1], &pre.recon[0], 16, 16, 64, 64, ip, 2, 0, &[])
                    .unwrap();
            let sel = CompoundSel {
                ctype: COMPOUND_DISTANCE,
                wedge_index: 0,
                wedge_sign: 0,
                mask_type: 0,
            };
            for (r, c) in [(0u32, 0u32), (0, 8), (8, 0), (8, 8)] {
                probe
                    .predict_leaf(
                        r,
                        c,
                        BLOCK_32X32,
                        [1, 4],
                        MODE_NEW_NEWMV,
                        [[0, 0], [0, 0]],
                        EIGHTTAP,
                        sel,
                        None,
                        MotionSel::Simple,
                    )
                    .unwrap();
            }
            for (dst, &src) in target.y.iter_mut().zip(probe.scratch[0].iter()) {
                *dst = src;
            }
            for (dst, &src) in target.u.iter_mut().zip(probe.scratch[1].iter()) {
                *dst = src;
            }
            for (dst, &src) in target.v.iter_mut().zip(probe.scratch[2].iter()) {
                *dst = src;
            }
        }

        // Direct search drive (LAST = f1 recon, GOLDEN = f0 recon at
        // p_index = 2), jnt-comp enabled.
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 2, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.enable_masked_compound = true;
        ip.enable_jnt_comp = true;
        ip.order_hints = gop_order_hints(2, pre.seq.order_hint_bits);
        let mut ictx = PSearchCtx::new(
            &pre.recon[1],
            &pre.recon[0],
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            2,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree = build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &target, &mut recon, &mut ictx)
            .unwrap();
        fn count(node: &SyntaxNode, dist: &mut u32, other: &mut u32) {
            let leafc = |b: &SyntaxBlock, dist: &mut u32, other: &mut u32| {
                if let Some(ib) = b.inter.as_ref() {
                    if ib.compound_type == crate::inter_pred::COMPOUND_DISTANCE {
                        *dist += 1;
                    } else {
                        *other += 1;
                    }
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, dist, other),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count(ch, dist, other);
                    }
                }
                rest => {
                    for b in rest.asymmetric_blocks().iter() {
                        leafc(b, dist, other);
                    }
                }
            }
        }
        let (mut dist, mut other) = (0u32, 0u32);
        count(&tree, &mut dist, &mut other);
        assert!(
            dist > 0,
            "distance-blend content must commit COMPOUND_DISTANCE leaves \
             (got DISTANCE={dist} OTHER={other})"
        );

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&[f0, f1, target], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 3);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
        // Env-gated fixture dump for external black-box validation /
        // corpus pinning (no-op in normal runs).
        if let Ok(dir) = std::env::var("OXIDEAV_AV1_JNT_FIXDIR") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(format!("{dir}/self-gop-64x64-q60-jnt.ivf"), &enc.ivf_bytes).unwrap();
        }
    }

    #[cfg(feature = "decoder")]
    /// r416 — walk a committed search tree tracking each leaf's block
    /// size: count sub-8×8 leaves (either axis < 8 samples), bare
    /// BLOCK_4X4 leaves, and four-strip (HORZ_4 / VERT_4) nodes.
    fn count_sub8(node: &SyntaxNode, b_size: usize, n_sub8: &mut u32, n_4x4: &mut u32) {
        use crate::cdf::{
            BLOCK_4X4, PARTITION_HORZ, PARTITION_HORZ_4, PARTITION_HORZ_A, PARTITION_HORZ_B,
            PARTITION_SPLIT, PARTITION_VERT, PARTITION_VERT_4, PARTITION_VERT_A, PARTITION_VERT_B,
            block_height, block_width, partition_subsize,
        };
        let leaf_hit = |sz: usize, n_sub8: &mut u32, n_4x4: &mut u32| {
            if block_width(sz) < 8 || block_height(sz) < 8 {
                *n_sub8 += 1;
            }
            if sz == BLOCK_4X4 {
                *n_4x4 += 1;
            }
        };
        match node {
            SyntaxNode::Leaf(_) => leaf_hit(b_size, n_sub8, n_4x4),
            SyntaxNode::Split(children) => {
                let s = partition_subsize(PARTITION_SPLIT, b_size).unwrap();
                for ch in children.iter() {
                    count_sub8(ch, s, n_sub8, n_4x4);
                }
            }
            SyntaxNode::Horz(_) | SyntaxNode::Vert(_) => {
                let part = if matches!(node, SyntaxNode::Horz(_)) {
                    PARTITION_HORZ
                } else {
                    PARTITION_VERT
                };
                let s = partition_subsize(part, b_size).unwrap();
                for _b in node.asymmetric_blocks() {
                    leaf_hit(s, n_sub8, n_4x4);
                }
            }
            SyntaxNode::HorzA(_)
            | SyntaxNode::HorzB(_)
            | SyntaxNode::VertA(_)
            | SyntaxNode::VertB(_) => {
                // T-shapes: two splitSize quarters + one subSize half.
                let (part, half_first) = match node {
                    SyntaxNode::HorzA(_) => (PARTITION_HORZ_A, false),
                    SyntaxNode::HorzB(_) => (PARTITION_HORZ_B, true),
                    SyntaxNode::VertA(_) => (PARTITION_VERT_A, false),
                    _ => (PARTITION_VERT_B, true),
                };
                let half = partition_subsize(part, b_size).unwrap();
                let quarter = partition_subsize(PARTITION_SPLIT, b_size).unwrap();
                let sizes: [usize; 3] = if half_first {
                    [half, quarter, quarter]
                } else {
                    [quarter, quarter, half]
                };
                for (i, _b) in node.asymmetric_blocks().iter().enumerate() {
                    leaf_hit(sizes[i], n_sub8, n_4x4);
                }
            }
            SyntaxNode::Horz4(_) | SyntaxNode::Vert4(_) => {
                let part = if matches!(node, SyntaxNode::Horz4(_)) {
                    PARTITION_HORZ_4
                } else {
                    PARTITION_VERT_4
                };
                let s = partition_subsize(part, b_size).unwrap();
                for _b in node.asymmetric_blocks() {
                    leaf_hit(s, n_sub8, n_4x4);
                }
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// r416 — sub-8×8 inter leaves must actually be selected where
    /// motion has 4×4 granularity: the target frame samples the KEY
    /// reconstruction with a per-4×4-cell alternating whole-sample
    /// shift, so a BLOCK_8X8 leaf's single MV misses half its cells
    /// while a PARTITION_SPLIT into four BLOCK_4X4 NEWMV leaves
    /// predicts every cell exactly — the search tree must commit
    /// BLOCK_4X4 leaves, and a full GOP over the same construction
    /// must round-trip byte-exact through the spec driver (proving
    /// the §5.11.34 `HasChroma` group-chroma coding end to end).
    #[test]
    fn r416_search_selects_sub8_split_on_fine_motion() {
        let f0 = moving_gradient(64, 64, 0, 0, 71);
        let base_q_idx = 60u8;
        let pre = encode_gop_yuv_with_q(std::slice::from_ref(&f0), base_q_idx).unwrap();
        let kr = &pre.recon[0];

        // Target: cell (ci, cj) reads the KEY recon shifted by
        // (0, 0) / (4, 4) on the cell-parity checkerboard.
        let mut target = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        let at = |p: &[u16], w: usize, h: usize, i: i64, j: i64| -> u16 {
            let ii = i.clamp(0, h as i64 - 1) as usize;
            let jj = j.clamp(0, w as i64 - 1) as usize;
            p[ii * w + jj]
        };
        for i in 0..64i64 {
            for j in 0..64i64 {
                let par = ((i / 4) + (j / 4)) & 1;
                let (dy, dx) = if par == 0 { (0, 0) } else { (4, 4) };
                target.y[(i * 64 + j) as usize] = at(&kr.y, 64, 64, i + dy, j + dx);
            }
        }
        // Chroma: zero-motion copy (luma alone drives the witness;
        // the group-chroma residual absorbs the tiled prediction).
        target.u.copy_from_slice(&kr.u);
        target.v.copy_from_slice(&kr.v);

        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.enable_masked_compound = true;
        ip.enable_jnt_comp = true;
        ip.order_hints = gop_order_hints(1, pre.seq.order_hint_bits);
        let key_recon = GopFrameReconYuv {
            y: kr.y.clone(),
            u: kr.u.clone(),
            v: kr.v.clone(),
        };
        let mut ictx = PSearchCtx::new(
            &key_recon,
            &key_recon,
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree = build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &target, &mut recon, &mut ictx)
            .unwrap();
        let (mut n_sub8, mut n_4x4) = (0u32, 0u32);
        count_sub8(&tree, BLOCK_64X64, &mut n_sub8, &mut n_4x4);
        assert!(
            n_4x4 > 0,
            "4×4-granular motion must commit BLOCK_4X4 leaves (sub8={n_sub8} 4x4={n_4x4})"
        );

        // Full-stream conformance through the spec driver.
        let enc = encode_gop_yuv_with_q(&[f0, target], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
        // Env-gated fixture dump for external black-box validation /
        // corpus pinning (no-op in normal runs).
        if let Ok(dir) = std::env::var("OXIDEAV_AV1_SUB8_FIXDIR") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                format!("{dir}/self-gop-64x64-q60-sub8-split.ivf"),
                &enc.ivf_bytes,
            )
            .unwrap();
        }
    }

    #[cfg(feature = "decoder")]
    /// r416 — 4-sample-high band motion must commit sub-8 STRIPS: the
    /// target samples the KEY recon with a per-4-row-band alternating
    /// horizontal shift, so 16×4 (HORZ_4 at BLOCK_16X16) or 8×4
    /// (HORZ at BLOCK_8X8) leaves predict each band exactly while any
    /// 8-sample-high leaf straddles two bands — the tree must commit
    /// height-4 leaves, and the full GOP round-trips byte-exact.
    #[test]
    fn r416_search_selects_sub8_strips_on_band_motion() {
        let f0 = moving_gradient(64, 64, 0, 0, 93);
        let base_q_idx = 60u8;
        let pre = encode_gop_yuv_with_q(std::slice::from_ref(&f0), base_q_idx).unwrap();
        let kr = &pre.recon[0];

        let mut target = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 0);
        let at = |p: &[u16], w: usize, h: usize, i: i64, j: i64| -> u16 {
            let ii = i.clamp(0, h as i64 - 1) as usize;
            let jj = j.clamp(0, w as i64 - 1) as usize;
            p[ii * w + jj]
        };
        for i in 0..64i64 {
            for j in 0..64i64 {
                let dx = if (i / 4) & 1 == 0 { 0 } else { 5 };
                target.y[(i * 64 + j) as usize] = at(&kr.y, 64, 64, i, j + dx);
            }
        }
        target.u.copy_from_slice(&kr.u);
        target.v.copy_from_slice(&kr.v);

        let fh = build_p_frame_yuv420_8bit_fh_with_q(&pre.seq, 64, 64, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.reference_select = true;
        ip.enable_masked_compound = true;
        ip.enable_jnt_comp = true;
        ip.order_hints = gop_order_hints(1, pre.seq.order_hint_bits);
        let key_recon = GopFrameReconYuv {
            y: kr.y.clone(),
            u: kr.u.clone(),
            v: kr.v.clone(),
        };
        let mut ictx = PSearchCtx::new(
            &key_recon,
            &key_recon,
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree = build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &target, &mut recon, &mut ictx)
            .unwrap();
        let (mut n_sub8, mut n_4x4) = (0u32, 0u32);
        count_sub8(&tree, BLOCK_64X64, &mut n_sub8, &mut n_4x4);
        assert!(
            n_sub8 > 0,
            "band motion must commit sub-8 strip leaves (sub8={n_sub8} 4x4={n_4x4})"
        );
        fn shape_census(node: &SyntaxNode, h4: &mut u32, v4: &mut u32, hz: &mut u32, vt: &mut u32) {
            match node {
                SyntaxNode::Horz4(_) => *h4 += 1,
                SyntaxNode::Vert4(_) => *v4 += 1,
                SyntaxNode::Horz(_) => *hz += 1,
                SyntaxNode::Vert(_) => *vt += 1,
                SyntaxNode::Split(ch) => {
                    for c in ch.iter() {
                        shape_census(c, h4, v4, hz, vt);
                    }
                }
                _ => {}
            }
        }
        let (mut h4, mut v4, mut hz, mut vt) = (0u32, 0u32, 0u32, 0u32);
        shape_census(&tree, &mut h4, &mut v4, &mut hz, &mut vt);
        let _ = (v4, vt);
        assert!(
            h4 > 0 && hz > 0,
            "band motion must commit both HORZ_4 strip nodes and HORZ-at-8x8 halves \
             (horz4={h4} horz={hz} sub8={n_sub8} 4x4={n_4x4})"
        );

        let enc = encode_gop_yuv_with_q(&[f0, target], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        for (idx, fr) in decoded.iter().enumerate() {
            assert_eq!(fr.planes[0], plane8(&enc.recon[idx].y), "frame {idx} luma");
            assert_eq!(fr.planes[1], plane8(&enc.recon[idx].u), "frame {idx} U");
            assert_eq!(fr.planes[2], plane8(&enc.recon[idx].v), "frame {idx} V");
        }
        if let Ok(dir) = std::env::var("OXIDEAV_AV1_SUB8_FIXDIR") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                format!("{dir}/self-gop-64x64-q60-sub8-strips.ivf"),
                &enc.ivf_bytes,
            )
            .unwrap();
        }
    }

    /// r415 — §5.9.22 forward/backward skip mode on a B frame:
    /// identical converged references make the one-symbol skip-mode
    /// block (compound NEAREST_NEARESTMV over
    /// SkipModeFrame[] = {{ LAST, BWDREF }}) the RD winner.
    #[test]
    fn r415_b_search_selects_skip_mode_between_converged_references() {
        let f = moving_gradient(64, 64, 2, 3, 21);
        let base_q_idx = 60u8;
        let k = crate::encoder::key_frame::encode_key_frame_yuv_with_q(&f, base_q_idx).unwrap();
        let anchor = GopFrameReconYuv {
            y: k.recon_y,
            u: k.recon_u,
            v: k.recon_v,
        };
        let future = anchor.clone();
        let mut recon = fresh_recon(64, 64, base_q_idx);
        let mut ictx = b_frame_ctx(&anchor, &future, 16, 16, base_q_idx, true);
        recon.bd.clear_for_sb(0, 0, 16, 16);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &f, &mut recon, &mut ictx).unwrap();
        fn count(node: &SyntaxNode, sm: &mut u32, other: &mut u32) {
            let leafc = |b: &SyntaxBlock, sm: &mut u32, other: &mut u32| {
                if b.inter.as_ref().is_some_and(|ib| ib.skip_mode != 0) {
                    *sm += 1;
                } else {
                    *other += 1;
                }
            };
            match node {
                SyntaxNode::Leaf(b) => leafc(b, sm, other),
                SyntaxNode::Split(children) => {
                    for ch in children.iter() {
                        count(ch, sm, other);
                    }
                }
                rest => {
                    for b in rest.asymmetric_blocks().iter() {
                        leafc(b, sm, other);
                    }
                }
            }
        }
        let (mut sm, mut other) = (0u32, 0u32);
        count(&tree, &mut sm, &mut other);
        assert!(
            sm > 0,
            "converged references on a skip-mode B frame must select \
             skip_mode leaves (got SKIP_MODE={sm} OTHER={other})"
        );
    }

    #[cfg(feature = "decoder")]
    /// Per-leaf §5.11.27 motion-mode census over a search tree.
    fn count_motion_modes(node: &SyntaxNode, counts: &mut [u32; 3]) {
        let leafc = |b: &SyntaxBlock, counts: &mut [u32; 3]| {
            if let Some(ib) = b.inter.as_ref() {
                counts[(ib.motion_mode as usize).min(2)] += 1;
            }
        };
        match node {
            SyntaxNode::Leaf(b) => leafc(b, counts),
            SyntaxNode::Split(children) => {
                for ch in children.iter() {
                    count_motion_modes(ch, counts);
                }
            }
            rest => {
                for b in rest.asymmetric_blocks().iter() {
                    leafc(b, counts);
                }
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// Vertically-sheared motion content: `f0` a dense texture, `f1`
    /// the same texture with a per-ROW horizontal shift that ramps
    /// from `dx_top` (rows above `ramp0`) down to 0 (rows below
    /// `ramp1`). No block-constant MV fits a ramp row band, and no
    /// §5.11.4 partition boundary aligns with it — the §7.11.3.9-10
    /// OBMC blend of the above neighbour's larger shift over a
    /// block's top band is the best model the syntax offers.
    fn shear_pair(w: u32, h: u32, dx_top: usize, ramp0: usize, ramp1: usize) -> [YuvFrame; 2] {
        let (wu, hu) = (w as usize, h as usize);
        let tex = |i: usize, j: usize| -> u16 {
            ((i * 7 + j * 11 + (i / 4) * (j / 8) + ((i * j) / 13)) % 256) as u16
        };
        let mut f0 = YuvFrame::filled(w, h, 8, ChromaFormat::Yuv420, 128);
        for i in 0..hu {
            for j in 0..wu {
                f0.y[i * wu + j] = tex(i, j);
            }
        }
        let dx_of = |i: usize| -> usize {
            if i < ramp0 {
                dx_top
            } else if i >= ramp1 {
                0
            } else {
                dx_top * (ramp1 - i) / (ramp1 - ramp0)
            }
        };
        let mut f1 = YuvFrame::filled(w, h, 8, ChromaFormat::Yuv420, 128);
        for i in 0..hu {
            let dx = dx_of(i);
            for j in 0..wu {
                f1.y[i * wu + j] = tex(i, j + dx);
            }
        }
        [f0, f1]
    }

    #[cfg(feature = "decoder")]
    /// r419 — the §5.11.27 OBMC selection must actually be REACHED:
    /// on vertically-sheared motion (per-row shift ramp misaligned
    /// with every partition boundary) at least one committed leaf
    /// carries `motion_mode = OBMC`, and the emitted GOP stream
    /// round-trips byte-exact through the spec decoder.
    #[test]
    fn r419_p_search_selects_obmc_on_sheared_motion() {
        let [f0, f1] = shear_pair(64, 64, 8, 24, 48);
        let base_q_idx = 100u8;
        let key = crate::encoder::key_frame::encode_key_frame_yuv_with_q(&f0, base_q_idx).unwrap();
        let reference = GopFrameReconYuv {
            y: key.recon_y,
            u: key.recon_u,
            v: key.recon_v,
        };
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&key.seq, 64, 64, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; 64 * 64],
            u: vec![0u16; 32 * 32],
            v: vec![0u16; 32 * 32],
            width: 64,
            height: 64,
            chroma_w: 32,
            chroma_h: 32,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(base_q_idx, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        // r419 — the frame configuration the GOP driver codes.
        ip.is_motion_mode_switchable = true;
        let mut ictx = PSearchCtx::new(
            &reference,
            &reference,
            mi_rows,
            mi_cols,
            64,
            64,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, &f1, &mut recon, &mut ictx).unwrap();
        let mut counts = [0u32; 3];
        count_motion_modes(&tree, &mut counts);
        assert!(
            counts[MOTION_MODE_OBMC as usize] > 0,
            "sheared motion must commit at least one §5.11.27 OBMC leaf \
             (got SIMPLE={} OBMC={} WARP={})",
            counts[0],
            counts[1],
            counts[2]
        );

        // Stream-level: the same content through the public GOP
        // driver decodes byte-exact in the spec driver.
        let enc = encode_gop_yuv_with_q(&[f0, f1], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        for (idx, f) in decoded.iter().enumerate() {
            assert_eq!(
                f.planes[0],
                plane8(&enc.recon[idx].y),
                "display {idx}: luma"
            );
            assert_eq!(f.planes[1], plane8(&enc.recon[idx].u), "display {idx}: U");
            assert_eq!(f.planes[2], plane8(&enc.recon[idx].v), "display {idx}: V");
        }
    }

    #[cfg(feature = "decoder")]
    /// Smoothly zooming texture pair: `f1` samples `f0`'s texture
    /// field scaled about the frame centre by `num/den` (a true
    /// affine motion field — per-block translational MVs vary
    /// linearly across the frame, the §7.10.4 neighbour samples fit
    /// the §7.11.3.8 least squares exactly).
    fn zoom_pair(w: u32, h: u32, num: i64, den: i64) -> [YuvFrame; 2] {
        let (wu, hu) = (w as usize, h as usize);
        // Smooth wide-scale texture (sub-pel interpolable).
        let tex = |y: i64, x: i64| -> u16 {
            let (y, x) = (y as f64 / 8.0, x as f64 / 8.0);
            let v = 96.0
                + 60.0 * ((y * 0.11).sin() * (x * 0.13).cos())
                + 40.0 * ((y * 0.05 + x * 0.07).sin());
            v.clamp(0.0, 255.0) as u16
        };
        let mut f0 = YuvFrame::filled(w, h, 8, ChromaFormat::Yuv420, 128);
        let mut f1 = YuvFrame::filled(w, h, 8, ChromaFormat::Yuv420, 128);
        let (cy, cx) = ((hu / 2) as i64, (wu / 2) as i64);
        for i in 0..hu {
            for j in 0..wu {
                // f0 at identity, f1 zoomed about the centre in
                // 1/8-pel units.
                f0.y[i * wu + j] = tex((i as i64) * 8, (j as i64) * 8);
                let sy = cy * 8 + ((i as i64) - cy) * 8 * num / den;
                let sx = cx * 8 + ((j as i64) - cx) * 8 * num / den;
                f1.y[i * wu + j] = tex(sy, sx);
            }
        }
        [f0, f1]
    }

    #[cfg(feature = "decoder")]
    /// r419 — the §5.11.27 WARPED_CAUSAL selection must actually be
    /// REACHED: on zooming content (a true affine motion field, so
    /// the §7.10.4 neighbour MVs fit the §7.11.3.8 least squares)
    /// at least one committed leaf carries
    /// `motion_mode = WARPED_CAUSAL`, and the emitted GOP stream
    /// round-trips byte-exact through the spec decoder.
    #[test]
    fn r419_p_search_selects_warped_causal_on_zooming_motion() {
        let [f0, f1] = zoom_pair(96, 80, 17, 16);
        let base_q_idx = 100u8;
        let key = crate::encoder::key_frame::encode_key_frame_yuv_with_q(&f0, base_q_idx).unwrap();
        assert!(
            key.seq.enable_warped_motion,
            "r419: the sequence gate must be open for §5.11.27 arm B"
        );
        let reference = GopFrameReconYuv {
            y: key.recon_y,
            u: key.recon_u,
            v: key.recon_v,
        };
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&key.seq, 96, 80, base_q_idx, 1, &[]);
        assert_eq!(fh.allow_warped_motion, Some(true));
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; 96 * 80],
            u: vec![0u16; 48 * 40],
            v: vec![0u16; 48 * 40],
            width: 96,
            height: 80,
            chroma_w: 48,
            chroma_h: 40,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(base_q_idx, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.is_motion_mode_switchable = true;
        ip.allow_warped_motion = true;
        let mut ictx = PSearchCtx::new(
            &reference,
            &reference,
            mi_rows,
            mi_cols,
            96,
            80,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        let mut counts = [0u32; 3];
        // r421 — one persistent tile state across the superblocks (the
        // twin's mirror must carry the earlier superblocks' stamps).
        let mut ts = test_tile_state(&recon, &ictx);
        for (sb_r, sb_c) in [(0u32, 0u32), (0, 16), (16, 0), (16, 16)] {
            if sb_r >= mi_rows || sb_c >= mi_cols {
                continue;
            }
            recon.bd.clear_for_sb(sb_r, sb_c, mi_rows, mi_cols);
            let tree =
                search_and_commit_sb(&mut ts, sb_r, sb_c, &f1, &mut recon, &mut ictx).unwrap();
            count_motion_modes(&tree, &mut counts);
        }
        assert!(
            counts[MOTION_MODE_WARPED_CAUSAL as usize] > 0,
            "zooming motion must commit at least one §5.11.27 \
             WARPED_CAUSAL leaf (got SIMPLE={} OBMC={} WARP={})",
            counts[0],
            counts[1],
            counts[2]
        );

        // Stream-level: the same content through the public GOP
        // driver decodes byte-exact in the spec driver.
        let enc = encode_gop_yuv_with_q(&[f0, f1], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        for (idx, f) in decoded.iter().enumerate() {
            assert_eq!(
                f.planes[0],
                plane8(&enc.recon[idx].y),
                "display {idx}: luma"
            );
            assert_eq!(f.planes[1], plane8(&enc.recon[idx].u), "display {idx}: U");
            assert_eq!(f.planes[2], plane8(&enc.recon[idx].v), "display {idx}: V");
        }
    }

    #[cfg(feature = "decoder")]
    /// Deterministic noise texture (xorshift over the seed).
    fn noise_frame(w: u32, h: u32, seed: u32) -> YuvFrame {
        let mut state = 0x1357_9BDFu32 ^ seed;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut f = YuvFrame::filled(w, h, 8, ChromaFormat::Yuv420, 0);
        for p in f.y.iter_mut() {
            *p = (next() & 0xFF) as u16;
        }
        for p in f.u.iter_mut() {
            *p = 96 + (next() & 0x3F) as u16;
        }
        for p in f.v.iter_mut() {
            *p = 64 + (next() & 0x3F) as u16;
        }
        f
    }

    #[cfg(feature = "decoder")]
    /// GOP census over committed INTRA leaves inside the P-frame
    /// search tree: `(filter_intra, cfl)` counts.
    fn count_intra_tools(node: &SyntaxNode, fi: &mut u32, cfl: &mut u32) {
        let leafc = |b: &SyntaxBlock, fi: &mut u32, cfl: &mut u32| {
            if b.inter.is_none() {
                if b.use_filter_intra == 1 {
                    *fi += 1;
                }
                if b.uv_mode == Some(crate::cdf::UV_CFL_PRED as u8) {
                    *cfl += 1;
                }
            }
        };
        match node {
            SyntaxNode::Leaf(b) => leafc(b, fi, cfl),
            SyntaxNode::Split(children) => {
                for ch in children.iter() {
                    count_intra_tools(ch, fi, cfl);
                }
            }
            rest => {
                for b in rest.asymmetric_blocks().iter() {
                    leafc(b, fi, cfl);
                }
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// Shared driver for the two intra-tool witnesses: encode
    /// `[f0, f1]` through the public GOP driver, re-run the P-frame
    /// search tree with the same reference state, and return the
    /// intra-tool census plus the stream round-trip check.
    fn p_frame_intra_tool_census(f0: &YuvFrame, f1: &YuvFrame, base_q_idx: u8) -> (u32, u32) {
        let enc = encode_gop_yuv_with_q(&[f0.clone(), f1.clone()], base_q_idx).unwrap();
        let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        for (idx, f) in decoded.iter().enumerate() {
            assert_eq!(
                f.planes[0],
                plane8(&enc.recon[idx].y),
                "display {idx}: luma"
            );
            assert_eq!(f.planes[1], plane8(&enc.recon[idx].u), "display {idx}: U");
            assert_eq!(f.planes[2], plane8(&enc.recon[idx].v), "display {idx}: V");
        }
        // Search-tree census with the identical reference state.
        let reference = enc.recon[0].clone();
        let (w, h) = (f0.width, f0.height);
        let key = crate::encoder::key_frame::encode_key_frame_yuv_with_q(f0, base_q_idx).unwrap();
        let fh = build_p_frame_yuv420_8bit_fh_with_q(&key.seq, w, h, base_q_idx, 1, &[]);
        let fs = fh.frame_size.as_ref().unwrap();
        let (mi_rows, mi_cols) = (fs.mi_rows, fs.mi_cols);
        let mut recon = ReconState {
            y: vec![0u16; (w * h) as usize],
            u: vec![0u16; ((w / 2) * (h / 2)) as usize],
            v: vec![0u16; ((w / 2) * (h / 2)) as usize],
            width: w as usize,
            height: h as usize,
            chroma_w: (w / 2) as usize,
            chroma_h: (h / 2) as usize,
            mi_rows,
            mi_cols,
            lossless: false,
            allow_screen_content_tools: true,
            allow_intrabc: false,
            qp: QuantizerParams::neutral(base_q_idx, 8),
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            num_planes: 3,
            search: crate::encoder::key_frame::SearchLimits::default(),
            bd: BlockDecodedMirror::new(1, 1, 3),
            dv_hash: Default::default(),
        };
        let mut ip = SyntaxInterFrameParams::single_ref_baseline(mi_rows, mi_cols, false);
        ip.interpolation_filter = SWITCHABLE;
        ip.is_motion_mode_switchable = true;
        ip.allow_warped_motion = true;
        let mut ictx = PSearchCtx::new(
            &reference,
            &reference,
            mi_rows,
            mi_cols,
            w as usize,
            h as usize,
            ip,
            1,
            base_q_idx,
            &[],
        )
        .unwrap();
        recon.bd.clear_for_sb(0, 0, mi_rows, mi_cols);
        let tree =
            build_p_search_tree_for_tests(0, 0, BLOCK_64X64, f1, &mut recon, &mut ictx).unwrap();
        if std::env::var("OXIDEAV_AV1_DEBUG_CENSUS").is_ok() {
            fn dump(node: &SyntaxNode, depth: usize) {
                let leafd = |b: &SyntaxBlock, depth: usize| {
                    eprintln!(
                        "{:indent$}leaf inter={} y={} uv={:?} fi={} cfl=({:?},{:?})",
                        "",
                        b.inter.is_some(),
                        b.y_mode,
                        b.uv_mode,
                        b.use_filter_intra,
                        b.cfl_alpha_u,
                        b.cfl_alpha_v,
                        indent = depth * 2
                    );
                };
                match node {
                    SyntaxNode::Leaf(b) => leafd(b, depth),
                    SyntaxNode::Split(children) => {
                        for ch in children.iter() {
                            dump(ch, depth + 1);
                        }
                    }
                    rest => {
                        for b in rest.asymmetric_blocks().iter() {
                            leafd(b, depth);
                        }
                    }
                }
            }
            dump(&tree, 0);
        }
        let (mut fi, mut cfl) = (0u32, 0u32);
        count_intra_tools(&tree, &mut fi, &mut cfl);
        (fi, cfl)
    }

    #[cfg(feature = "decoder")]
    /// r419 — §5.11.24 FILTER-INTRA must be reachable on intra leaves
    /// INSIDE inter frames: the SE 32×32 quadrant of the P-frame is
    /// constructed as the §7.11.2.3 recursive prediction of its own
    /// decode-time neighbours (derived from a first static-GOP pass —
    /// blocks above/left of the region commit identically in both
    /// passes, so the region predicts exactly and the FI pick beats
    /// every §7.11.2 plain mode), fresh content the inter search has
    /// no source for.
    #[test]
    fn r419_p_search_selects_filter_intra_inside_inter_frame() {
        let base_q_idx = 60u8;
        let f0 = noise_frame(64, 64, 40);
        // Pass 1 — static GOP: the SE-quadrant neighbours' committed
        // reconstruction.
        let enc1 = encode_gop_yuv_with_q(&[f0.clone(), f0.clone()], base_q_idx).unwrap();
        let rec1 = &enc1.recon[1];
        // §7.11.2 neighbour arrays for the 32×32 TU at (32, 32) —
        // the same derivation the leaf picker runs (frame corners
        // off-screen: no above-right / below-left).
        let (above_ext, left_ext, _, _) = super::super::key_frame::build_tu_neighbours(
            &rec1.y, 64, 64, 32, 32, 0, 0, 32, 32, false, false, 8,
        );
        let target = super::super::key_frame::predict_filter_intra_from_neighbours(
            /* FILTER_D157_PRED-class ordinal = */ 2, 32, 32, &above_ext, &left_ext, 8,
        )
        .expect("32x32 filter-intra prediction");
        // Pass 2 — the region carries exactly that prediction.
        let mut f1 = f0.clone();
        for i in 0..32usize {
            for j in 0..32usize {
                f1.y[(32 + i) * 64 + 32 + j] = target[i * 32 + j];
            }
        }
        let (fi, _) = p_frame_intra_tool_census(&f0, &f1, base_q_idx);
        assert!(
            fi > 0,
            "the FI-constructed fresh region must commit at least one \
             §5.11.24 use_filter_intra = 1 intra leaf inside the \
             P-frame (got {fi})"
        );
    }

    #[cfg(feature = "decoder")]
    /// r419 — §5.11.45 CfL must be reachable on intra leaves INSIDE
    /// inter frames: the SE 32×32 quadrant of the P-frame carries
    /// fresh textured luma whose chroma tracks the subsampled luma AC
    /// (`c = mid ± ac/2`) — the §7.11.5 luma-feedthrough model no
    /// plain §7.11.2 chroma mode can express.
    #[test]
    fn r419_p_search_selects_cfl_inside_inter_frame() {
        let base_q_idx = 60u8;
        // Noise luma, FLAT mid chroma: every plain §7.11.2 chroma
        // mode collapses to the flat field, so the §7.11.5
        // luma-feedthrough is the only model that can track the
        // region's chroma AC.
        let mut f0 = noise_frame(64, 64, 41);
        f0.u.fill(128);
        f0.v.fill(128);
        let mut f1 = f0.clone();
        // Fresh smooth-textured luma in the SE quadrant.
        let tex = |i: usize, j: usize| -> u16 {
            let v = 128.0
                + 70.0 * ((i as f64) * 0.35).sin() * ((j as f64) * 0.29).cos()
                + 30.0 * (((i + j) as f64) * 0.11).sin();
            v.clamp(0.0, 255.0) as u16
        };
        for i in 0..32usize {
            for j in 0..32usize {
                f1.y[(32 + i) * 64 + 32 + j] = tex(i, j);
            }
        }
        // Chroma = mid ± (subsampled luma AC) / 4 over the region —
        // the §7.11.5 model at the (αU, αV) = (2, −2) grid point
        // (`chroma_ac = α · luma_ac / 8`).
        let mut acc = 0i64;
        for i in 0..16usize {
            for j in 0..16usize {
                let s = i64::from(tex(2 * i, 2 * j))
                    + i64::from(tex(2 * i + 1, 2 * j))
                    + i64::from(tex(2 * i, 2 * j + 1))
                    + i64::from(tex(2 * i + 1, 2 * j + 1));
                acc += s;
            }
        }
        let mean4 = acc / 256; // 4x-scaled subsampled mean
        for i in 0..16usize {
            for j in 0..16usize {
                let s = i64::from(tex(2 * i, 2 * j))
                    + i64::from(tex(2 * i + 1, 2 * j))
                    + i64::from(tex(2 * i, 2 * j + 1))
                    + i64::from(tex(2 * i + 1, 2 * j + 1));
                let ac = (s - mean4) / 16; // ± a quarter of the subsampled AC
                let cell = (16 + i) * 32 + 16 + j;
                f1.u[cell] = (128 + ac).clamp(0, 255) as u16;
                f1.v[cell] = (128 - ac).clamp(0, 255) as u16;
            }
        }
        let (_, cfl) = p_frame_intra_tool_census(&f0, &f1, base_q_idx);
        assert!(
            cfl > 0,
            "luma-tracking chroma on a fresh region must commit at \
             least one §5.11.22 UV_CFL_PRED intra leaf inside the \
             P-frame (got {cfl})"
        );
    }

    #[cfg(feature = "decoder")]
    /// r419 conformance-fixture twins: the three self-encoded GOP
    /// streams pinned in `tests/fixture_conformance.rs` regenerate
    /// deterministically from the witness content families —
    /// (1) sheared motion (§5.11.27 OBMC leaves, per the OBMC
    /// selection witness), (2) zooming motion (§5.11.27 WARPED_CAUSAL
    /// leaves, per the warp selection witness), (3) noise + FI-exact +
    /// CfL-tracking regions (§5.11.24 filter-intra and §5.11.22
    /// UV_CFL_PRED intra leaves INSIDE inter frames, per the two
    /// intra-tool witnesses). Each round-trips byte-exact through the
    /// spec driver; when `OXIDEAV_AV1_R419_FIXDIR` is set the exact
    /// streams + display-order reconstructions are written for
    /// external validation / fixture staging.
    #[test]
    fn r419_motion_mode_and_intra_tool_fixture_streams() {
        let dump = |name: &str, enc: &EncodedGopYuv| {
            let decoded = crate::decoder::decode_av1_spec(&enc.ivf_bytes).unwrap();
            assert_eq!(decoded.len(), enc.recon.len(), "{name}");
            for (idx, f) in decoded.iter().enumerate() {
                assert_eq!(
                    f.planes[0],
                    plane8(&enc.recon[idx].y),
                    "{name} display {idx}: luma"
                );
                assert_eq!(
                    f.planes[1],
                    plane8(&enc.recon[idx].u),
                    "{name} display {idx}: U"
                );
                assert_eq!(
                    f.planes[2],
                    plane8(&enc.recon[idx].v),
                    "{name} display {idx}: V"
                );
            }
            if let Ok(dir) = std::env::var("OXIDEAV_AV1_R419_FIXDIR") {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(format!("{dir}/{name}.ivf"), &enc.ivf_bytes).unwrap();
                let mut yuv = Vec::new();
                for rc in &enc.recon {
                    yuv.extend_from_slice(&plane8(&rc.y));
                    yuv.extend_from_slice(&plane8(&rc.u));
                    yuv.extend_from_slice(&plane8(&rc.v));
                }
                std::fs::write(format!("{dir}/{name}.yuv"), &yuv).unwrap();
            }
        };

        // --- self-gop-64x64-q100-shear-obmc: 3-frame shear GOP (the
        // OBMC witness content family — per-row shift ramp 24..48,
        // dx_top = 4k). ---
        {
            let tex = |i: usize, j: usize| -> u16 {
                ((i * 7 + j * 11 + (i / 4) * (j / 8) + ((i * j) / 13)) % 256) as u16
            };
            let frames: Vec<YuvFrame> = (0..3)
                .map(|k| {
                    let mut f = YuvFrame::filled(64, 64, 8, ChromaFormat::Yuv420, 128);
                    for i in 0..64usize {
                        let (ramp0, ramp1, top) = (24usize, 48usize, 4 * k);
                        let dx = if i < ramp0 {
                            top
                        } else if i >= ramp1 {
                            0
                        } else {
                            top * (ramp1 - i) / (ramp1 - ramp0)
                        };
                        for j in 0..64usize {
                            f.y[i * 64 + j] = tex(i, j + dx);
                        }
                    }
                    f
                })
                .collect();
            let enc = encode_gop_yuv_with_q(&frames, 100).unwrap();
            dump("self-gop-64x64-q100-shear-obmc", &enc);
        }

        // --- self-gop-96x80-q100-zoom-warp: 2-frame zoom GOP (the
        // WARPED_CAUSAL witness content itself). ---
        {
            let [f0, f1] = zoom_pair(96, 80, 17, 16);
            let enc = encode_gop_yuv_with_q(&[f0, f1], 100).unwrap();
            dump("self-gop-96x80-q100-zoom-warp", &enc);
        }

        // --- self-gop-64x64-q60-fi-cfl: KEY + FI P-frame + CfL
        // P-frame (the two intra-tool witness constructions composed
        // into one GOP over a noise-luma / flat-chroma anchor). ---
        {
            let base_q_idx = 60u8;
            let mut f0 = noise_frame(64, 64, 41);
            f0.u.fill(128);
            f0.v.fill(128);
            // FI frame: SE quadrant = the §7.11.2.3 prediction of its
            // own decode-time neighbours (static pass 1).
            let enc1 = encode_gop_yuv_with_q(&[f0.clone(), f0.clone()], base_q_idx).unwrap();
            let rec1 = &enc1.recon[1];
            let (above_ext, left_ext, _, _) = super::super::key_frame::build_tu_neighbours(
                &rec1.y, 64, 64, 32, 32, 0, 0, 32, 32, false, false, 8,
            );
            let target = super::super::key_frame::predict_filter_intra_from_neighbours(
                2, 32, 32, &above_ext, &left_ext, 8,
            )
            .expect("32x32 filter-intra prediction");
            let mut f1 = f0.clone();
            for i in 0..32usize {
                for j in 0..32usize {
                    f1.y[(32 + i) * 64 + 32 + j] = target[i * 32 + j];
                }
            }
            // CfL frame: SE quadrant = smooth texture with
            // luma-tracking chroma at the (2, −2) grid point.
            let tex = |i: usize, j: usize| -> u16 {
                let v = 128.0
                    + 70.0 * ((i as f64) * 0.35).sin() * ((j as f64) * 0.29).cos()
                    + 30.0 * (((i + j) as f64) * 0.11).sin();
                v.clamp(0.0, 255.0) as u16
            };
            let mut f2 = f1.clone();
            for i in 0..32usize {
                for j in 0..32usize {
                    f2.y[(32 + i) * 64 + 32 + j] = tex(i, j);
                }
            }
            let mut acc = 0i64;
            for i in 0..16usize {
                for j in 0..16usize {
                    acc += i64::from(tex(2 * i, 2 * j))
                        + i64::from(tex(2 * i + 1, 2 * j))
                        + i64::from(tex(2 * i, 2 * j + 1))
                        + i64::from(tex(2 * i + 1, 2 * j + 1));
                }
            }
            let mean4 = acc / 256;
            for i in 0..16usize {
                for j in 0..16usize {
                    let s = i64::from(tex(2 * i, 2 * j))
                        + i64::from(tex(2 * i + 1, 2 * j))
                        + i64::from(tex(2 * i, 2 * j + 1))
                        + i64::from(tex(2 * i + 1, 2 * j + 1));
                    let ac = (s - mean4) / 16;
                    let cell = (16 + i) * 32 + 16 + j;
                    f2.u[cell] = (128 + ac).clamp(0, 255) as u16;
                    f2.v[cell] = (128 - ac).clamp(0, 255) as u16;
                }
            }
            let enc = encode_gop_yuv_with_q(&[f0, f1, f2], base_q_idx).unwrap();
            dump("self-gop-64x64-q60-fi-cfl", &enc);
        }
    }
}

#[cfg(test)]
mod delta_q_lossless_cap_tests {
    use super::delta_q_lossless_up_cap;

    /// §7.12.2: a lossless `data` exactly at `-base_q_idx` leaves no
    /// headroom (only downward swings); `-255` (the spec note) keeps
    /// the full span; a table without a lossless segment is unbound.
    #[test]
    fn cap_follows_the_lossless_headroom() {
        assert_eq!(delta_q_lossless_up_cap(60, &[0, -60]), 0);
        assert_eq!(delta_q_lossless_up_cap(60, &[0, -68]), 1);
        assert_eq!(delta_q_lossless_up_cap(60, &[0, -76]), 2);
        assert_eq!(delta_q_lossless_up_cap(100, &[0, -255]), 2);
        assert_eq!(delta_q_lossless_up_cap(72, &[0, 24, -72]), 0);
        assert_eq!(delta_q_lossless_up_cap(80, &[0, -40]), 2);
        assert_eq!(delta_q_lossless_up_cap(80, &[]), 2);
    }
}
