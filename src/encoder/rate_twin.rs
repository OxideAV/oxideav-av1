//! r421 — the search-side **rate twin**: true bit-accounting rate
//! costs for the encoder's `D + λ·R` elections.
//!
//! Every RD ladder in this encoder historically priced rate with
//! magnitude heuristics ([`super::key_frame::leaf_rate`] and friends).
//! This module replaces those proxies with the real thing: a shadow of
//! the tile's adaptive symbol-coder state — the §8.3.1 working CDFs
//! ([`TileCdfContext`]), the §5.11 neighbour-context mirror
//! ([`PartitionSyntaxWriter`]), and the §8.2.6 arithmetic-coder
//! `range` — that the search can run candidate symbol sequences
//! through WITHOUT emitting, reading off the exact fractional bit
//! cost each candidate would add to the tile payload.
//!
//! ## Why it can never desync from the writer
//!
//! The twin does not re-implement any syntax: pricing and committing
//! run the very same [`write_partition_tree_syntax`] /
//! [`write_block_syntax`] / [`write_partition_symbol`] functions the
//! emitting pass runs, only with a counting
//! [`SymbolWriter`] ([`SymbolWriter::new_counting`]) that tracks the
//! §8.2.6 `range` trajectory and renormalisation-bit count but keeps
//! no `low` accumulator. CDF adaptation (§8.3), context stamping
//! (§5.11.5 grid fills) and arm gating (§5.11.4 forced arms) are
//! therefore bit-for-bit the writer's own. The search threads one
//! twin per superblock — snapshotted from the LIVE writer state just
//! before the superblock's search — commits each decision as it is
//! made, and the driver `debug_assert!`s the committed twin equals
//! the writer's state after the superblock's real emission
//! ([`RateTwin::matches`]).
//!
//! ## Cost units
//!
//! All prices are in **1/256-bit** fixed point
//! ([`SymbolWriter::cost_bits256`]): exact renormalisation bits plus
//! the fractional `log2(range)` drift, i.e. exactly the bits the
//! emitting writer would append for the same symbols at the same
//! stream position. `D + λ·R` comparisons scale distortion by 256 to
//! match (see [`score256`]).

use core::cell::RefCell;

use crate::Error;
use crate::cdf::{NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE, TileCdfContext};
use crate::encoder::partition_tree::{
    PartitionSyntaxWriter, SyntaxBlock, SyntaxFrameParams, SyntaxNode, WriterScopeSnapshot,
    write_block_syntax, write_partition_symbol, write_partition_tree_syntax,
};
use crate::encoder::symbol_writer::SymbolWriter;

/// r421 — rate-model selector for the RD ladders, kept so the sweep
/// harnesses can measure twin-priced vs heuristic-priced elections on
/// the same inputs. Production entry points always use
/// [`RateModel::Twin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateModel {
    /// Pre-r421 magnitude heuristics (`leaf_rate` / `tree_rate` /
    /// `p_leaf_rate`).
    Heuristic,
    /// Exact bit accounting through the `RateTwin`.
    Twin,
}

/// `D + λ·R` in 1/256-bit-consistent units: distortion is scaled by
/// 256 so `rate_bits256` (from [`SymbolWriter::cost_bits256`]) keeps
/// its sub-bit precision under the SAME `λ` calibration the heuristic
/// integer-rate scores used.
#[inline]
pub(crate) fn score256(distortion: u64, lambda: u64, rate_bits256: u64) -> u64 {
    distortion * 256 + lambda * rate_bits256
}

/// The search-side shadow of one tile's live write state (see the
/// module docs for the desync argument): the rate twin: a private copy of the tile's live
/// entropy state (`cdfs` + writer mirror + arithmetic range) that
/// candidate symbol sequences are priced against.
///
/// r460 — the live state sits behind a `RefCell` so `&self` pricing
/// entries can trial-write a candidate onto it and roll the block's
/// scope back through
/// [`PartitionSyntaxWriter::snapshot_price_scope`] — O(block) per
/// candidate instead of the pre-r460 whole-frame clone (O(frame) per
/// priced transform unit, quadratic over a picture: a 640×480 KEY
/// frame spent two thirds of its wall clock in that clone).
/// Deep [`Clone`] is still available for callers that branch the
/// whole twin.
#[derive(Debug, Clone)]
pub(crate) struct RateTwin {
    /// On the heap: the partition searches hold several forks of the
    /// twin per recursion level (one per candidate shape plus the
    /// running best), and the adapted CDF tables alone are ~15 KiB —
    /// inline, a single level of the exhaustive P search reserved
    /// about 300 KiB of stack in an unoptimised build.
    inner: Box<RefCell<TwinInner>>,
    disable_cdf_update: bool,
}

#[derive(Debug, Clone)]
struct TwinInner {
    cdfs: TileCdfContext,
    state: PartitionSyntaxWriter,
    range: u32,
    /// The last pricing scope, kept for its buffers (a candidate's
    /// capture then allocates nothing).
    spare_scope: Option<WriterScopeSnapshot>,
}

/// r460 — a frozen block-scoped branch of a [`RateTwin`]: the writer
/// scope, the adapted CDF tables and the arithmetic range after (or
/// before) a trial commit. [`RateTwin::restore`] moves the live twin
/// onto it in O(block) + one CDF-table copy.
#[derive(Debug, Clone)]
pub(crate) struct TwinScope {
    writer: WriterScopeSnapshot,
    // Partition search keeps several trial snapshots at each recursion
    // level. Inline CDF copies overflow the Windows main stack in debug
    // builds, even for one 32×32 key frame.
    cdfs: Box<TileCdfContext>,
    range: u32,
}

impl RateTwin {
    /// Fork the live tile state into a twin.
    pub fn snapshot(
        cdfs: &TileCdfContext,
        state: &PartitionSyntaxWriter,
        writer: &SymbolWriter,
    ) -> Self {
        Self {
            inner: Box::new(RefCell::new(TwinInner {
                cdfs: cdfs.clone(),
                state: state.clone(),
                range: writer.range(),
                spare_scope: None,
            })),
            disable_cdf_update: writer.disable_cdf_update(),
        }
    }

    /// Re-arm the §5.11.2 `ReadDeltas` write-side twin (superblock
    /// entry).
    pub fn arm_read_deltas(&mut self) {
        self.inner.get_mut().state.arm_read_deltas();
    }

    /// Whether the next block coded on this twin carries the §5.11.12
    /// / §5.11.13 delta syntax.
    pub fn deltas_pending(&self) -> bool {
        self.inner.borrow().state.deltas_pending()
    }

    /// r460 — capture the block scope `(r, c, b_size)` of the live
    /// twin (see [`TwinScope`]).
    pub fn scope(&self, r: u32, c: u32, b_size: usize, params: &SyntaxFrameParams) -> TwinScope {
        let g = self.inner.borrow();
        TwinScope {
            writer: g.state.snapshot_price_scope(
                r,
                c,
                NUM_4X4_BLOCKS_WIDE[b_size] as u32,
                NUM_4X4_BLOCKS_HIGH[b_size] as u32,
                params,
            ),
            cdfs: Box::new(g.cdfs.clone()),
            range: g.range,
        }
    }

    /// r460 — move the live twin onto a captured [`TwinScope`].
    pub fn restore(&mut self, scope: &TwinScope) {
        let g = self.inner.get_mut();
        g.state.restore_price_scope(&scope.writer);
        g.cdfs.clone_from(&scope.cdfs);
        g.range = scope.range;
    }

    /// Commit a whole subtree's symbols (partition symbols + every
    /// leaf) and return the exact bits it costs.
    pub fn commit_subtree(
        &mut self,
        node: &SyntaxNode,
        r: u32,
        c: u32,
        b_size: usize,
        params: &SyntaxFrameParams,
    ) -> Result<u64, Error> {
        let g = self.inner.get_mut();
        let mut w = SymbolWriter::new_counting(self.disable_cdf_update, g.range);
        write_partition_tree_syntax(
            &mut w,
            &mut g.cdfs,
            &mut g.state,
            node,
            r,
            c,
            b_size,
            params,
        )?;
        g.range = w.range();
        Ok(w.cost_bits256())
    }

    /// Commit one §5.11.4 `partition` symbol.
    pub fn commit_partition_symbol(
        &mut self,
        partition: usize,
        r: u32,
        c: u32,
        b_size: usize,
    ) -> Result<u64, Error> {
        let g = self.inner.get_mut();
        let mut w = SymbolWriter::new_counting(self.disable_cdf_update, g.range);
        write_partition_symbol(&mut w, &mut g.cdfs, &g.state, partition, r, c, b_size)?;
        g.range = w.range();
        Ok(w.cost_bits256())
    }

    /// Commit one leaf block's symbols.
    pub fn commit_block(
        &mut self,
        block: &SyntaxBlock,
        r: u32,
        c: u32,
        b_size: usize,
        params: &SyntaxFrameParams,
    ) -> Result<u64, Error> {
        let g = self.inner.get_mut();
        let mut w = SymbolWriter::new_counting(self.disable_cdf_update, g.range);
        write_block_syntax(
            &mut w,
            &mut g.cdfs,
            &mut g.state,
            block,
            r,
            c,
            b_size,
            params,
        )?;
        g.range = w.range();
        Ok(w.cost_bits256())
    }

    /// Price one leaf block WITHOUT committing it: the exact bits the
    /// emitting writer would append for it at the current state.
    pub fn price_block(
        &self,
        block: &SyntaxBlock,
        r: u32,
        c: u32,
        b_size: usize,
        params: &SyntaxFrameParams,
    ) -> Result<u64, Error> {
        let mut g = self.inner.borrow_mut();
        let g = &mut *g;
        let scope = g.state.snapshot_price_scope_reusing(
            r,
            c,
            NUM_4X4_BLOCKS_WIDE[b_size] as u32,
            NUM_4X4_BLOCKS_HIGH[b_size] as u32,
            params,
            g.spare_scope.take(),
        );
        let cdfs = g.cdfs.clone();
        let mut w = SymbolWriter::new_counting(self.disable_cdf_update, g.range);
        let res = write_block_syntax(
            &mut w,
            &mut g.cdfs,
            &mut g.state,
            block,
            r,
            c,
            b_size,
            params,
        );
        g.state.restore_price_scope(&scope);
        g.spare_scope = Some(scope);
        g.cdfs = cdfs;
        res?;
        Ok(w.cost_bits256())
    }

    /// Price a §5.11.27 `motion_mode` symbol at the current CDF state.
    #[allow(clippy::too_many_arguments)]
    pub fn price_motion_mode(
        &self,
        motion_mode: u8,
        mi_size: usize,
        is_compound: bool,
        ref_frame: [i32; 2],
        y_mode: u8,
        num_samples: u32,
        is_motion_mode_switchable: bool,
        allow_warped_motion: bool,
        force_integer_mv: bool,
        gm_type: [i32; 8],
        is_scaled_per_ref: [bool; 7],
        has_overlappable: bool,
    ) -> Result<u64, Error> {
        let g = self.inner.borrow();
        let mut cdfs = g.cdfs.clone();
        let mut w = SymbolWriter::new_counting(self.disable_cdf_update, g.range);
        crate::encoder::block_mode_info::write_motion_mode(
            &mut w,
            &mut cdfs,
            motion_mode,
            mi_size,
            0,
            is_compound,
            ref_frame,
            y_mode,
            num_samples,
            is_motion_mode_switchable,
            allow_warped_motion,
            force_integer_mv,
            gm_type,
            is_scaled_per_ref,
            has_overlappable,
        )?;
        Ok(w.cost_bits256())
    }

    /// Price the §5.11.23 inter-mode + MV prefix at the current CDF
    /// state.
    #[allow(clippy::too_many_arguments)]
    pub fn price_inter_mode(
        &self,
        ref_frame: [i32; 2],
        y_mode: u8,
        mv: [[i32; 2]; 2],
        ref_mv_idx: u32,
        mv_stack: &crate::cdf::FindMvStackResult,
        mi_size: usize,
        reference_select: bool,
        avail_u: bool,
        avail_l: bool,
        above_ref_frame: [i32; 2],
        left_ref_frame: [i32; 2],
        force_integer_mv: bool,
        allow_high_precision_mv: bool,
    ) -> Result<u64, Error> {
        let g = self.inner.borrow();
        let mut cdfs = g.cdfs.clone();
        let mut w = SymbolWriter::new_counting(self.disable_cdf_update, g.range);
        crate::encoder::block_mode_info::write_inter_mode_mv_prefix(
            &mut w,
            &mut cdfs,
            ref_frame,
            y_mode,
            mv,
            ref_mv_idx,
            mv_stack,
            mi_size,
            /* skip_mode = */ 0,
            [0, 0],
            /* seg_ref_frame_active = */ false,
            0,
            /* seg_skip_active = */ false,
            /* seg_globalmv_active = */ false,
            reference_select,
            avail_u,
            avail_l,
            above_ref_frame[1] <= 0,
            left_ref_frame[1] <= 0,
            above_ref_frame[0] <= 0,
            left_ref_frame[0] <= 0,
            above_ref_frame,
            left_ref_frame,
            force_integer_mv,
            allow_high_precision_mv,
        )?;
        Ok(w.cost_bits256())
    }

    /// §5.11.9 spatial segment-id prediction at `(mi_row, mi_col)`.
    pub fn spatial_segment_pred(&self, mi_row: u32, mi_col: u32) -> u8 {
        self.inner.borrow().state.segment_pred_ctx(mi_row, mi_col).0
    }

    /// Parity check against the emitting writer's live state.
    pub fn matches(&self, cdfs: &TileCdfContext, writer: &SymbolWriter) -> bool {
        let g = self.inner.borrow();
        g.range == writer.range() && g.cdfs == *cdfs
    }

    /// r464 — [`Self::matches`] extended to the syntax mirror: the
    /// twin's whole write state equals the live `state`. The
    /// per-tile twin reuse (one twin per tile, carried across
    /// superblocks) rests on this invariant; the KEY driver
    /// `debug_assert!`s it after every superblock's emission.
    pub fn matches_state(
        &self,
        cdfs: &TileCdfContext,
        state: &PartitionSyntaxWriter,
        writer: &SymbolWriter,
    ) -> bool {
        let g = self.inner.borrow();
        g.range == writer.range() && g.cdfs == *cdfs && g.state.differing_fields(state).is_empty()
    }

    /// r464 — re-seat the coder side of the twin (CDF tables + range)
    /// on the live writer at a superblock boundary. The syntax mirror
    /// is left as the twin committed it (equal to the live state by
    /// construction — see [`Self::matches_state`]), so the superblock
    /// entry costs one 15.7 KB table copy instead of a whole-frame
    /// mirror clone.
    /// r464 — diagnostic: the mirror fields on which the twin and the
    /// live `state` differ.
    #[doc(hidden)]
    pub fn differing_state_fields(&self, state: &PartitionSyntaxWriter) -> Vec<&'static str> {
        self.inner.borrow().state.differing_fields(state)
    }

    pub fn resync_coder(&mut self, cdfs: &TileCdfContext, writer: &SymbolWriter) {
        let g = self.inner.get_mut();
        g.cdfs.clone_from(cdfs);
        g.range = writer.range();
    }

    /// r424 — open a per-transform-unit fork: TU decisions commit onto
    /// the fork progressively (so later TUs are priced with earlier
    /// ones' §5.11.39 contexts in place) and the whole fork is rolled
    /// back when it drops. r460 — the fork lives on this twin's state
    /// under a block scope instead of a whole-frame clone.
    pub fn tu_fork(&self) -> TuFork<'_> {
        TuFork {
            twin: self,
            origin: None,
        }
    }
}

/// r424 — the running per-TU fork of a [`RateTwin`] (see
/// [`RateTwin::tu_fork`]).
pub(crate) struct TuFork<'a> {
    twin: &'a RateTwin,
    /// Only commits need a block snapshot. Pricing rolls back the
    /// individual transform unit before returning, including on errors.
    origin: Option<TwinScope>,
}

/// The per-leaf inputs a TU price needs (the §5.11.39 residual
/// facade's block-level fields).
pub(crate) struct TuCtx<'a> {
    pub params: &'a SyntaxFrameParams,
    pub mi_row: u32,
    pub mi_col: u32,
    pub mi_size: usize,
    pub base_x: u32,
    pub base_y: u32,
    pub is_inter: bool,
    pub segment_id: u8,
    pub y_mode: u8,
    pub use_filter_intra: bool,
    pub filter_intra_mode: Option<u8>,
}

impl TuCtx<'_> {
    fn facade(&self, quant: &[i32], tx_type: u8) -> SyntaxBlock {
        let mut b = SyntaxBlock::skip_leaf(self.y_mode, None);
        b.segment_id = self.segment_id;
        b.use_filter_intra = u8::from(self.use_filter_intra);
        b.filter_intra_mode = self.filter_intra_mode;
        b.residual_quant = vec![quant.to_vec()].into();
        b.residual_tx_type = vec![tx_type];
        b
    }
}

/// Save the CDFs that §5.11.39 and §5.11.47 can adapt for a single
/// luma transform. Coefficient contexts share one size index except
/// for coeff_br, whose selector saturates at TX_32X32 (§8.3.2).
/// Capturing the rows by value lets the writer use the live tables
/// without copying the rest of the tile's entropy state per trial.
fn luma_cdf_rollback(c: &TileCdfContext, tx_sz: usize) -> impl FnOnce(&mut TileCdfContext) + use<> {
    use crate::cdf::{TX_32X32, TX_SIZE_SQR_UP, tx_size_sqr_index};

    let size = (tx_size_sqr_index(tx_sz) + TX_SIZE_SQR_UP[tx_sz]).div_ceil(2);
    let br_size = size.min(TX_32X32);
    let skip = c.txb_skip[size];
    let inter = (
        c.inter_tx_type_set1,
        c.inter_tx_type_set2,
        c.inter_tx_type_set3,
    );
    let intra = (c.intra_tx_type_set1, c.intra_tx_type_set2);
    let eob = (
        c.eob_pt_16[0],
        c.eob_pt_32[0],
        c.eob_pt_64[0],
        c.eob_pt_128[0],
        c.eob_pt_256[0],
        c.eob_pt_512[0],
        c.eob_pt_1024[0],
    );
    let extra = c.eob_extra[size][0];
    let dc = c.dc_sign[0];
    let base_eob = c.coeff_base_eob[size][0];
    let base = c.coeff_base[size][0];
    let br = c.coeff_br[br_size][0];
    move |c| {
        c.txb_skip[size] = skip;
        (
            c.inter_tx_type_set1,
            c.inter_tx_type_set2,
            c.inter_tx_type_set3,
        ) = inter;
        (c.intra_tx_type_set1, c.intra_tx_type_set2) = intra;
        (
            c.eob_pt_16[0],
            c.eob_pt_32[0],
            c.eob_pt_64[0],
            c.eob_pt_128[0],
            c.eob_pt_256[0],
            c.eob_pt_512[0],
            c.eob_pt_1024[0],
        ) = eob;
        c.eob_extra[size][0] = extra;
        c.dc_sign[0] = dc;
        c.coeff_base_eob[size][0] = base_eob;
        c.coeff_base[size][0] = base;
        c.coeff_br[br_size][0] = br;
    }
}

impl TuFork<'_> {
    /// Price one luma TU at the fork's current state (earlier
    /// committed TUs' contexts in place) without committing it.
    pub fn price_luma_tu(
        &self,
        ctx: &TuCtx<'_>,
        tx_sz: usize,
        x: u32,
        y: u32,
        quant: &[i32],
        tx_type: u8,
    ) -> Result<u64, Error> {
        let mut g = self.twin.inner.borrow_mut();
        let g = &mut *g;
        // r464 — the scope is the TRANSFORM UNIT's own rect, not the
        // whole block: a single luma transform block stamps
        // `TxTypes[]` over its rect and the §5.11.39 above / left
        // level + DC contexts over its span (both inside the TU-rect
        // snapshot, whose context spans are widened by one mi), and
        // nothing block-level (a committing fork's origin scope covers
        // the block for the drop-time rollback). A 64×64 leaf priced
        // 256 cells × every grid per candidate before.
        let scope = g.state.snapshot_price_scope_reusing(
            ctx.mi_row + y,
            ctx.mi_col + x,
            (crate::cdf::TX_WIDTH[tx_sz] / 4) as u32,
            (crate::cdf::TX_HEIGHT[tx_sz] / 4) as u32,
            ctx.params,
            g.spare_scope.take(),
        );
        let rollback = luma_cdf_rollback(&g.cdfs, tx_sz);
        let mut w = SymbolWriter::new_counting(self.twin.disable_cdf_update, g.range);
        let res = crate::encoder::partition_tree::write_single_transform_block(
            &mut w,
            &mut g.cdfs,
            &mut g.state,
            &ctx.facade(quant, tx_type),
            ctx.params,
            /* plane = */ 0,
            ctx.base_x,
            ctx.base_y,
            tx_sz,
            x,
            y,
            ctx.mi_row,
            ctx.mi_col,
            ctx.mi_size,
            ctx.is_inter,
        );
        g.state.restore_price_scope(&scope);
        g.spare_scope = Some(scope);
        rollback(&mut g.cdfs);
        res?;
        Ok(w.cost_bits256())
    }

    /// Commit one luma TU onto the fork.
    pub fn commit_luma_tu(
        &mut self,
        ctx: &TuCtx<'_>,
        tx_sz: usize,
        x: u32,
        y: u32,
        quant: &[i32],
        tx_type: u8,
    ) -> Result<(), Error> {
        self.origin.get_or_insert_with(|| {
            self.twin
                .scope(ctx.mi_row, ctx.mi_col, ctx.mi_size, ctx.params)
        });
        let mut g = self.twin.inner.borrow_mut();
        let g = &mut *g;
        let mut w = SymbolWriter::new_counting(self.twin.disable_cdf_update, g.range);
        crate::encoder::partition_tree::write_single_transform_block(
            &mut w,
            &mut g.cdfs,
            &mut g.state,
            &ctx.facade(quant, tx_type),
            ctx.params,
            /* plane = */ 0,
            ctx.base_x,
            ctx.base_y,
            tx_sz,
            x,
            y,
            ctx.mi_row,
            ctx.mi_col,
            ctx.mi_size,
            ctx.is_inter,
        )?;
        g.range = w.range();
        Ok(())
    }
}

impl Drop for TuFork<'_> {
    fn drop(&mut self) {
        if let Some(origin) = self.origin.take() {
            let mut g = self.twin.inner.borrow_mut();
            g.state.restore_price_scope(&origin.writer);
            g.cdfs = *origin.cdfs;
            g.range = origin.range;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::{
        BLOCK_64X64, DC_PRED, DCT_DCT, TX_HEIGHT, TX_SIZES_ALL, TX_WIDTH, TileGeometry,
    };

    #[test]
    fn pricing_luma_restores_the_entire_twin_for_every_transform_size() {
        let tile = TileGeometry {
            mi_row_start: 0,
            mi_row_end: 16,
            mi_col_start: 0,
            mi_col_end: 16,
        };
        let state = PartitionSyntaxWriter::new(16, 16, tile).unwrap();
        let cdfs = TileCdfContext::new_from_defaults();
        let writer = SymbolWriter::new(false);
        let twin = RateTwin::snapshot(&cdfs, &state, &writer);
        let mut params = SyntaxFrameParams::intra_8bit_baseline();
        params.quant.base_q_idx = 92;
        for reduced in [false, true] {
            params.reduced_tx_set = reduced;
            for is_inter in [false, true] {
                let ctx = TuCtx {
                    params: &params,
                    mi_row: 0,
                    mi_col: 0,
                    mi_size: BLOCK_64X64,
                    base_x: 0,
                    base_y: 0,
                    is_inter,
                    segment_id: 0,
                    y_mode: DC_PRED as u8,
                    use_filter_intra: false,
                    filter_intra_mode: None,
                };
                for tx in 0..TX_SIZES_ALL {
                    let mut q = vec![0; TX_WIDTH[tx] * TX_HEIGHT[tx]];
                    let mut fork = twin.tu_fork();
                    // A forbidden transform type fails after the skip symbol.
                    assert!(fork.price_luma_tu(&ctx, tx, 0, 0, &q, 1).is_err());
                    assert!(twin.matches_state(&cdfs, &state, &writer));
                    q[0] = -47;
                    q[1] = 4;
                    q[TX_WIDTH[tx] * 2 + 2] = 2;
                    let price = fork
                        .price_luma_tu(&ctx, tx, 0, 0, &q, DCT_DCT as u8)
                        .unwrap();
                    assert!(price > 0);
                    assert!(fork.origin.is_none());
                    assert!(twin.matches_state(&cdfs, &state, &writer));
                    fork.commit_luma_tu(&ctx, tx, 0, 0, &q, DCT_DCT as u8)
                        .unwrap();
                    let committed = twin.inner.borrow().clone();
                    fork.price_luma_tu(&ctx, tx, 0, 0, &q, DCT_DCT as u8)
                        .unwrap();
                    let live = twin.inner.borrow();
                    assert_eq!(live.cdfs, committed.cdfs);
                    assert_eq!(live.range, committed.range);
                    assert!(live.state.differing_fields(&committed.state).is_empty());
                    drop(live);
                    drop(fork);
                    assert!(twin.matches_state(&cdfs, &state, &writer));
                }
            }
        }
    }
}
