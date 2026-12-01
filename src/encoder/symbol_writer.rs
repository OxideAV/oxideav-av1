//! The AV1 entropy ("Symbol") **encoder** — the inverse of the §8.2
//! `SymbolDecoder` (`init_symbol` / `read_symbol` / `exit_symbol`).
//!
//! Tile content — coefficients, motion vectors, partition trees, etc. —
//! is arithmetically coded with the per-symbol CDFs the spec spells out
//! in §9.4 / §9.5. The encoder side has to produce the very same
//! bytestream the §8.2 decoder will read back. This module is the engine
//! the future tile-content **encode** passes will sit on top of.
//!
//! Like its decoder counterpart, this module is deliberately self
//! contained: only the §8.2 state transitions are implemented here, and
//! the CDF arrays themselves stay with the per-syntax-element wiring
//! (§5.11 / §9.4 / §9.5) that consumes them. The writer accepts any
//! caller-supplied `cdf: &mut [u16]` slice that obeys the §8.2.6
//! contract: length `N + 1`, `cdf[N-1] == 1 << 15`, `cdf[N]` the §8.3
//! adaptation counter (modified in place exactly like the decoder
//! mutates its CDF arrays).
//!
//! ## Derivation of the encoder
//!
//! The decoder's §8.2.2 / §8.2.6 state is `(SymbolValue, SymbolRange,
//! SymbolMaxBits)`. Define `u = (SymbolRange - 1) - SymbolValue`. After
//! §8.2.2 initialisation, `u == paddedBuf` — literally the top 15 bits
//! of the input stream the decoder will consume. The §8.2.6 symbol-
//! decode step `SymbolValue -= cur` rewrites to
//! `u_post = u_pre - (SymbolRange - prev)`. The §8.2.6 renormalisation
//! step expands to `u_new = (u_post << bits) | paddedData`, i.e. each
//! renorm shift makes room for the next `bits` bytestream bits at the
//! bottom of `u`.
//!
//! The encoder is the symmetric construction: maintain `(low, range)`
//! where `low` is the lower edge of the encoder's still-valid `u`
//! interval and `range` is its width. Encoding a symbol whose decoder
//! interval is `[cur, prev)` adds `range_pre - prev` to `low` (shifting
//! the interval's lower edge up to the symbol's slot in `u`-space) and
//! sets `range = prev - cur`. The §8.2.6 renormalisation shifts both
//! `low` and `range` left by `bits = 15 - FloorLog2(range)` — exactly
//! the reverse of the decoder's `(u << bits) | paddedData` step.
//!
//! `low` grows as bits accumulate; at [`Self::finish`] the encoder
//! emits the leading `15 + accumulated_renorm_bits` bits of `low`
//! MSB-first as the bytestream. The decoder's `paddedBuf` is then the
//! top 15 bits of that emission, which by construction lies in the
//! encoder's recorded `[low, low + range)` symbol interval for every
//! decoded symbol.
//!
//! `low` grows by `bits` per renormalisation. r487: it is kept as a
//! byte vector (the high-order part, already moved out) plus a 64-bit
//! window holding the low-order bits — `low = done · 2^window_bits +
//! window`. A symbol adds its offset (below `2^16`) into the window; a
//! carry out of the window's top increments the byte vector from its
//! last byte upwards (a run of `0xFF` bytes rolls over to `0x00`), and
//! a renormalisation shifts the window left, spilling whole bytes off
//! its top once it passes 48 bits. The bytes produced equal the
//! bit-serial big-integer formulation's (kept as the test-side model,
//! `tests::BitSerialModel`) for every symbol sequence.

use crate::Error;

/// `EC_PROB_SHIFT` — number of bits to reduce CDF precision during
/// arithmetic coding (§3, symbol-table constant; value 6). Same as
/// [`crate::symbol_decoder`].
const EC_PROB_SHIFT: u32 = 6;

/// The window is cut back to `16..=23` valid bits once it holds more
/// than this many: a renormalisation adds at most 15, so the window
/// never passes 63 bits and an added offset (below `2^16`) never
/// wraps the `u64`.
const WINDOW_SPILL_BITS: u32 = 48;

/// `EC_MIN_PROB` — minimum probability assigned to each symbol during
/// arithmetic coding (§3, symbol-table constant; value 4). Same as
/// [`crate::symbol_decoder`].
const EC_MIN_PROB: u32 = 4;

/// `FloorLog2(x)` per §4.7.
fn floor_log2(x: u32) -> u32 {
    if x == 0 { 0 } else { 31 - x.leading_zeros() }
}

/// r421 — `round(256 · (log2(x) − 15))` for `x` in the §8.2.6
/// post-renormalisation window `[1 << 15, (1 << 16) - 1]`, i.e. the
/// fractional part of `log2(range)` in 1/256-bit units.
///
/// Deterministic integer fixed-point (no floating point): normalise
/// `x / 2^15` into Q32 `[1, 2)`, then extract 8 fractional bits by the
/// classic repeated-squaring recurrence — square the mantissa; if it
/// reached `[2, 4)` the next log bit is 1 and the mantissa halves,
/// else the bit is 0.
fn log2_frac256(x: u32) -> u32 {
    debug_assert!((1 << 15..1 << 16).contains(&x));
    // Q32 mantissa in [1, 2): (x << 32) >> 15.
    let mut v: u64 = u64::from(x) << 17;
    let mut frac: u32 = 0;
    for _ in 0..8 {
        v = ((u128::from(v) * u128::from(v)) >> 32) as u64;
        frac <<= 1;
        if v >= 2u64 << 32 {
            frac |= 1;
            v >>= 1;
        }
    }
    frac
}

/// `recenter( r, v )` — forward of §5.9.29 `inverse_recenter`. Given the
/// actual value `v` and reference `r`, produce the recentred code the
/// `decode_*_subexp_with_ref_bool` reader recovers via
/// `inverse_recenter(r, code) == v`. Derived by inverting the three
/// `inverse_recenter` branches:
///
/// * `inverse_recenter` returns `code` unchanged for `code > 2r`, so a
///   value `v > 2r` codes as itself.
/// * the even branch maps `code -> r + code/2`, so `v >= r` codes as
///   `2 * (v - r)`.
/// * the odd branch maps `code -> r - (code+1)/2`, so `v < r` codes as
///   `2 * (r - v) - 1`.
pub(crate) fn recenter(r: i64, v: i64) -> i64 {
    if v > 2 * r {
        v
    } else if v >= r {
        2 * (v - r)
    } else {
        2 * (r - v) - 1
    }
}

/// The AV1 symbol (arithmetic) **encoder** — inverse of
/// [`crate::symbol_decoder::SymbolDecoder`].
///
/// Construct with [`SymbolWriter::new`]. Call
/// [`SymbolWriter::write_symbol`] (or [`SymbolWriter::write_bool`]) for
/// each syntax element. Call [`SymbolWriter::finish`] at end-of-payload
/// to flush the accumulated `low` and return the encoded bytes — the
/// resulting `Vec<u8>` can be handed straight to a §8.2 decoder via
/// `SymbolDecoder::init_symbol(&bytes, bytes.len(), …)` and round-trips
/// the same symbol sequence.
///
/// `disable_cdf_update` mirrors the §5.9.2 frame-header flag the
/// decoder side already plumbs: when `true`, [`Self::write_symbol`]
/// skips the §8.3 CDF adaptation. Boolean writes ([`Self::write_bool`])
/// follow the §8.2.3 "fresh CDF per call" pattern and are unaffected.
#[derive(Debug, Clone)]
pub struct SymbolWriter {
    /// The high-order bytes of `low` that have left the window, most
    /// significant first — the head of the final bytestream, still
    /// subject to carries from the window.
    done: Vec<u8>,
    /// The low-order `window_bits` bits of `low` (`low = done ·
    /// 2^window_bits + window`). Bits above `window_bits` are zero
    /// between operations.
    window: u64,
    /// Valid bits in [`Self::window`]: 15 at construction, grown by
    /// each renormalisation, cut back to `16..=23` whenever it passes
    /// [`WINDOW_SPILL_BITS`]. Never below 15 on an emitting writer.
    window_bits: u32,
    /// Width of the current sub-interval. Kept in `[1, 1 << 16]`
    /// transiently and renormalised back to `[1 << 15, 1 << 16]`
    /// before each symbol write completes.
    range: u32,
    /// Honour the §5.9.2 `disable_cdf_update` flag — same semantics as
    /// the decoder side. `read_bool` / `write_bool` are unaffected
    /// (per the §8.2.3 note) because the CDF is reconstructed per
    /// call.
    disable_cdf_update: bool,
    /// r421 — counting ("rate-twin") mode. When `true`, the writer
    /// tracks the §8.2.6 `range` evolution and the renormalisation-bit
    /// count exactly like the emitting writer, but keeps no `low`
    /// accumulator and can never produce bytes. The search side uses
    /// this to price candidate symbol sequences in exact fractional
    /// bits ([`Self::cost_bits256`]) without emitting.
    count_only: bool,
    /// Total §8.2.6 renormalisation bits accumulated since
    /// construction (`bits = 15 - FloorLog2(range)` summed over every
    /// symbol write). In emit mode this equals the bit length of
    /// `low` minus the 15 seed bits.
    renorm_bits: u64,
    /// `256·frac(log2(range))` at construction — the fractional-bit
    /// anchor [`Self::cost_bits256`] subtracts the current value
    /// against.
    initial_log2_frac256: u32,
}

impl SymbolWriter {
    /// Initialise an empty encoder, mirroring §8.2.2's `SymbolRange =
    /// 1 << 15`. The accumulated `low` is conceptually a 15-bit zero;
    /// we represent it as 15 `false` bits so subsequent shifts /
    /// adds operate on a uniform bit grid.
    pub fn new(disable_cdf_update: bool) -> Self {
        Self {
            // The initial `low = 0` in 15-bit precision (matching the
            // §8.2.2 `SymbolRange = 1 << 15` initial window).
            done: Vec::new(),
            window: 0,
            window_bits: 15,
            range: 1 << 15,
            disable_cdf_update,
            count_only: false,
            renorm_bits: 0,
            initial_log2_frac256: 0,
        }
    }

    /// r421 — construct a **counting** writer (the search-side rate
    /// twin's pricing engine). It applies the identical §8.2.6 interval
    /// subdivision + renormalisation and §8.3 CDF adaptation as the
    /// emitting writer, but keeps no `low` accumulator: only the
    /// `range` trajectory and the renormalisation-bit count. Seed
    /// `range` from the live emitting writer's [`Self::range`] so the
    /// fractional bit state lines up exactly with the stream position
    /// being priced; [`Self::finish`] must never be called on it.
    ///
    /// `range` must lie in the §8.2.6 post-renormalisation window
    /// `[1 << 15, (1 << 16) - 1]`.
    pub fn new_counting(disable_cdf_update: bool, range: u32) -> Self {
        debug_assert!(
            (1 << 15..1 << 16).contains(&range),
            "counting writer seeded outside the §8.2.6 range window"
        );
        Self {
            done: Vec::new(),
            window: 0,
            window_bits: 0,
            range,
            disable_cdf_update,
            count_only: true,
            renorm_bits: 0,
            initial_log2_frac256: log2_frac256(range),
        }
    }

    /// Current §8.2.6 sub-interval width (post-renormalisation window
    /// `[1 << 15, (1 << 16) - 1]`). Exposed so a counting twin can be
    /// seeded mid-stream ([`Self::new_counting`]).
    #[must_use]
    pub fn range(&self) -> u32 {
        self.range
    }

    /// The §5.9.2 `disable_cdf_update` flag this writer was
    /// constructed with — so a counting twin seeded from it applies
    /// the identical §8.3 adaptation policy.
    #[must_use]
    pub fn disable_cdf_update(&self) -> bool {
        self.disable_cdf_update
    }

    /// r421 — exact accumulated cost of every symbol written since
    /// construction, in 1/256-bit units.
    ///
    /// Derivation: one §8.2.6 write shrinks `range_pre` to the
    /// sub-interval width `w` (an information content of
    /// `log2(range_pre / w)` bits) and then renormalises by `b` bits
    /// so `range_post = w << b`. Telescoping over the sequence,
    /// `Σ log2(range_pre/w) = Σ b + log2(range_start) −
    /// log2(range_end)` — the renorm-bit count plus the fractional
    /// `log2` drift of `range`, which is exactly what the emitting
    /// writer adds to its bytestream (its emission length is
    /// `15 + Σ b` bits before the §8.2.4 termination).
    #[must_use]
    pub fn cost_bits256(&self) -> u64 {
        let cur = i64::from(log2_frac256(self.range));
        let init = i64::from(self.initial_log2_frac256);
        let total = self.renorm_bits as i64 * 256 + init - cur;
        debug_assert!(total >= 0, "symbol-sequence cost cannot be negative");
        total.max(0) as u64
    }

    /// `write_symbol( symbol, cdf )` — inverse of §8.2.6
    /// `read_symbol( cdf )`. Encodes `symbol` (which must be in
    /// `0..N` where `N = cdf.len() - 1`) and, if
    /// `!disable_cdf_update`, applies the §8.3 CDF update in
    /// lockstep with the decoder so the next encode sees the same
    /// adapted CDF the decoder will.
    pub fn write_symbol(&mut self, symbol: u32, cdf: &mut [u16]) -> Result<(), Error> {
        let n = cdf.len() as u32 - 1;
        debug_assert!(n >= 1, "§8.2.6: N must be greater than 1");
        debug_assert!(symbol < n, "symbol {symbol} out of range for N={n}");
        self.narrow_to_symbol(symbol, cdf, n)?;
        // §8.3 CDF update — identical to the decoder side. Skipped when
        // the frame header's `disable_cdf_update` was set.
        if !self.disable_cdf_update {
            crate::symbol_decoder::update_cdf_for_encoder(cdf, symbol, n);
        }
        Ok(())
    }

    /// [`Self::write_symbol`] over a CDF array of compile-time length
    /// `L = N + 1` (the same bits and the same adaptation; the §8.3
    /// update runs at a fixed length).
    #[inline]
    pub(crate) fn write_symbol_sized<const L: usize>(
        &mut self,
        symbol: u32,
        cdf: &mut [u16; L],
    ) -> Result<(), Error> {
        let n = (L - 1) as u32;
        debug_assert!(symbol < n, "symbol {symbol} out of range for N={n}");
        self.narrow_to_symbol(symbol, &cdf[..], n)?;
        if !self.disable_cdf_update {
            crate::symbol_decoder::adapt_cdf(cdf, symbol, n);
        }
        Ok(())
    }

    /// The §8.2.6 interval step of one symbol write (everything but
    /// the §8.3 adaptation).
    #[inline(always)]
    fn narrow_to_symbol(&mut self, symbol: u32, cdf: &[u16], n: u32) -> Result<(), Error> {
        // §8.2.6: compute the boundary points of the symbol's
        // sub-interval the decoder would land in. For symbol s the
        // decoder's `cur(s)` is the lower edge of the post-decode value
        // range; the upper edge is the previous iteration's `cur(s -
        // 1)` (or `SymbolRange` itself for s == 0).
        let cur = self.cur_for_symbol(cdf, symbol, n);
        let prev = if symbol == 0 {
            self.range
        } else {
            self.cur_for_symbol(cdf, symbol - 1, n)
        };

        // Decoder semantics: `SymbolValue >= cur` lands in symbol s's
        // interval `[cur, prev)`. In `u = (SymbolRange - 1) -
        // SymbolValue` coordinates that's `[range - prev, range - cur)`.
        // Encoder: shift `low` up by `range - prev` (the bottom of the
        // symbol's u-interval) and shrink `range` to the width.
        let offset = self.range - prev;
        self.range = prev - cur;
        debug_assert!(self.range >= 1, "§8.2.6 produced a zero-width sub-interval");
        // §8.2.6 renormalisation: shift `low` and `range` left by
        // `bits = 15 - FloorLog2(range)` so the new `range >= (1 <<
        // 15)`.
        self.advance(offset);

        // §8.2.6 post-renorm invariant — the encoder's `range` is in
        // exactly the same `[32768, 65535]` window the decoder's
        // `SymbolRange` lives in after step 2 of the §8.2.6 ordered
        // renormalisation steps. (`SymbolValue < SymbolRange` is the
        // decoder-side invariant; the encoder maintains the equivalent
        // `low < low + range` trivially by construction, since `low` is
        // grown by `range_pre − prev ≤ range_pre − 1`.) A violation
        // here would indicate either a caller-supplied CDF that does
        // not obey the §8.2.6 contract (`cdf[N-1] != 1 << 15`,
        // out-of-order entries) or an internal precision bug.
        Self::check_range_invariant(self.range)
    }

    /// Verify the §8.2.6 post-renormalisation range invariant
    /// `32768 ≤ range ≤ 65535`.
    ///
    /// Mirrors [`crate::symbol_decoder::SymbolDecoder::check_post_renorm_invariants`]
    /// on the encoder side. The cross-implementation oracle
    /// `docs/video/av1/fixtures/issue_796/msac-trace.md` lists this as
    /// invariant #1 ("`32768 ≤ SymbolRange ≤ 65535`") and observes it
    /// holding across all 256 recorded rows. A violation indicates a
    /// caller-supplied CDF that breaks the §8.2.6 contract or an
    /// internal partition-arithmetic precision bug; we surface it as
    /// [`Error::SymbolStateInvariantBroken`] rather than leaving the
    /// encoder in a state the decoder cannot resync from.
    fn check_range_invariant(range: u32) -> Result<(), Error> {
        const RANGE_MIN: u32 = 1 << 15; // 32768
        const RANGE_MAX: u32 = (1 << 16) - 1; // 65535
        if !(RANGE_MIN..=RANGE_MAX).contains(&range) {
            return Err(Error::SymbolStateInvariantBroken);
        }
        Ok(())
    }

    /// `write_bool( bit )` — inverse of §8.2.3 `read_bool()` (which is
    /// itself §8.2.6 over the fixed CDF `[1<<14, 1<<15, 0]`). The CDF
    /// is reconstructed per call, exactly as on the decoder side, so
    /// the §8.3 update has no observable effect.
    pub fn write_bool(&mut self, bit: u32) -> Result<(), Error> {
        // §8.2.6 over `[ 1 << 14, 1 << 15, 0 ]` evaluated directly:
        // `cur( 0 ) = ( ( SymbolRange >> 8 ) * ( ( 1 << 14 ) >> 6 )
        // >> 1 ) + EC_MIN_PROB`, `cur( 1 ) = 0`. Symbol 0 owns
        // `[cur( 0 ), SymbolRange)` (offset 0 in `u` space), symbol 1
        // owns `[0, cur( 0 ))`.
        let cur0 = (((self.range >> 8) * ((1u32 << 14) >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
            + EC_MIN_PROB;
        debug_assert!(bit <= 1, "write_bool takes 0 or 1");
        let offset = if bit == 0 {
            self.range -= cur0;
            0
        } else {
            let off = self.range - cur0;
            self.range = cur0;
            off
        };
        self.advance(offset);
        Self::check_range_invariant(self.range)
    }

    /// The shared tail of every symbol write: add the symbol's
    /// `offset` into `low` (emitting writers only), then renormalise
    /// `range` back into `[1 << 15, 1 << 16)` and shift `low` by the
    /// same bit count.
    #[inline]
    fn advance(&mut self, offset: u32) {
        // `bits = 15 - FloorLog2( range )`: a non-zero 16-bit range has
        // 16 ..= 31 leading zeros. (A zero range — a CDF that breaks
        // the §8.2.6 contract — stays zero and fails the range check.)
        let bits = self.range.leading_zeros().saturating_sub(16).min(15);
        self.range <<= bits;
        self.renorm_bits += u64::from(bits);
        if self.count_only {
            return;
        }
        // `window < 2^window_bits <= 2^63` and `offset < 2^16`: the
        // sum cannot wrap the `u64`; a carry shows as a bit at
        // `window_bits`.
        self.window += u64::from(offset);
        if self.window >> self.window_bits != 0 {
            self.window &= (1u64 << self.window_bits) - 1;
            self.carry_into_done();
        }
        self.window <<= bits;
        self.window_bits += bits;
        if self.window_bits > WINDOW_SPILL_BITS {
            while self.window_bits >= 24 {
                self.window_bits -= 8;
                self.done.push((self.window >> self.window_bits) as u8);
            }
            self.window &= (1u64 << self.window_bits) - 1;
        }
    }

    /// Add one at the least significant byte of [`Self::done`],
    /// rippling through trailing `0xFF` bytes. The interval invariant
    /// `low + range <= 2^len` (the mirror of the decoder's
    /// `SymbolValue < SymbolRange`) keeps the carry from leaving the
    /// most significant byte.
    #[cold]
    fn carry_into_done(&mut self) {
        for byte in self.done.iter_mut().rev() {
            *byte = byte.wrapping_add(1);
            if *byte != 0 {
                return;
            }
        }
        debug_assert!(
            false,
            "`low + offset` overflowed the §8.2.6 interval invariant"
        );
    }

    /// `write_literal( n, value )` — inverse of §8.2.5
    /// [`crate::symbol_decoder::SymbolDecoder::read_literal`].
    ///
    /// The §8.2.5 decoder is the loop
    /// `for ( i = 0; i < n; i++ ) x = 2 * x + read_bool()`; the
    /// inverse emits the low `n` bits of `value` MSB-first via
    /// [`Self::write_bool`]. `value` must fit in `n` bits (`n <= 32`).
    pub fn write_literal(&mut self, n: u32, value: u32) -> Result<(), Error> {
        debug_assert!(n <= 32, "§8.2.5 read_literal only consumes up to 32 bits");
        debug_assert!(
            n == 32 || value < (1u32 << n),
            "value {value} does not fit in {n} bits"
        );
        // MSB-first: bit (n-1) emitted first so the decoder's `x = 2*x +
        // bit` rebuild yields the original value.
        for i in (0..n).rev() {
            let bit = (value >> i) & 0x1;
            self.write_bool(bit)?;
        }
        Ok(())
    }

    /// `write_ns( n, value )` — inverse of §4.10.10 `NS(n)` (the
    /// arithmetic-coded counterpart of §4.10.7 `ns(n)`), implemented as
    /// the inverse of
    /// [`crate::symbol_decoder::SymbolDecoder::read_ns`].
    ///
    /// The §4.10.10 decoder is
    ///
    /// ```text
    ///   w = FloorLog2(n) + 1
    ///   m = (1 << w) - n
    ///   v = L(w - 1)
    ///   if (v < m) return v
    ///   extra_bit = L(1)
    ///   return (v << 1) - m + extra_bit
    /// ```
    ///
    /// The inverse: values `0..m` are coded directly in `w - 1` literal
    /// bits; values `m..n` are coded as `(value + m)` in `w` literal
    /// bits (the high bit of `value + m` becomes the §4.10.10 `v`
    /// post-condition `v >= m`, and the low bit lands as `extra_bit`).
    /// This mirrors `BitWriter::write_ns` (§4.10.7) one level up the
    /// stack but over the arithmetic-coded literal path.
    pub fn write_ns(&mut self, n: u32, value: u32) -> Result<(), Error> {
        debug_assert!(n >= 1, "§4.10.10 NS(n) requires n >= 1");
        debug_assert!(value < n, "NS({n}) value {value} out of range");
        let w = floor_log2(n) + 1;
        let m = (1u32 << w) - n;
        if value < m {
            self.write_literal(w - 1, value)
        } else {
            // `(value + m)` written in `w` literal bits. The decoder's
            // `L(w - 1)` reads the high `w - 1` bits — call it `v` —
            // and then `L(1)` reads the low bit as `extra_bit`. The
            // reconstruction `(v << 1) - m + extra_bit` rearranges to
            // `(v << 1) | extra_bit - m == (value + m) - m == value`.
            let coded = value + m;
            self.write_literal(w, coded)
        }
    }

    /// `write_subexp_bool( num_syms, k, value )` — inverse of §5.9.28
    /// [`crate::symbol_decoder::SymbolDecoder::decode_subexp_bool`].
    ///
    /// The §5.9.28 decoder loop:
    ///
    /// ```text
    ///   i = 0; mk = 0
    ///   while (1) {
    ///     b2 = i ? k + i - 1 : k
    ///     a = 1 << b2
    ///     if ( numSyms <= mk + 3 * a ) {
    ///       subexp_unif_bools = NS(numSyms - mk)
    ///       return subexp_unif_bools + mk
    ///     } else {
    ///       subexp_more_bools = L(1)
    ///       if ( subexp_more_bools ) { i++; mk += a }
    ///       else { subexp_bools = L(b2); return subexp_bools + mk }
    ///     }
    ///   }
    /// ```
    ///
    /// The inverse walks the same `(i, mk)` ladder against the supplied
    /// `value`: while the current step's `a`-wide chunk does not cover
    /// `value`, emit `subexp_more_bools = 1`, advance to the next rung.
    /// Once the step covers `value`, emit either the uniform tail
    /// (`NS(numSyms - mk)` carrying `value - mk`) or the fixed-width
    /// tail (`subexp_more_bools = 0` followed by `L(b2)` carrying
    /// `value - mk`).
    pub fn write_subexp_bool(&mut self, num_syms: u32, k: u32, value: u32) -> Result<(), Error> {
        debug_assert!(num_syms >= 1, "§5.9.28 subexp requires numSyms >= 1");
        debug_assert!(value < num_syms, "subexp value {value} out of range");
        let mut i: u32 = 0;
        let mut mk: u32 = 0;
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            let a = 1u32 << b2;
            if num_syms <= mk + 3 * a {
                // Uniform tail: the §5.9.28 decoder takes `NS(numSyms -
                // mk)` and adds `mk`. The encoder writes `value - mk`
                // through the same `NS(numSyms - mk)`.
                return self.write_ns(num_syms - mk, value - mk);
            }
            if value >= mk + a {
                // Not yet covered by this rung — emit `subexp_more_bools
                // = 1` and advance.
                self.write_literal(1, 1)?;
                i += 1;
                mk += a;
            } else {
                // Fixed-width tail: emit `subexp_more_bools = 0` then
                // `L(b2)` carrying `value - mk`.
                self.write_literal(1, 0)?;
                return self.write_literal(b2, value - mk);
            }
        }
    }

    /// `write_unsigned_subexp_with_ref_bool( mx, k, r, value )` — inverse
    /// of [`crate::symbol_decoder::SymbolDecoder::decode_unsigned_subexp_with_ref_bool`].
    ///
    /// The decoder is
    /// ```text
    ///   v = decode_subexp_bool(mx, k)
    ///   if ( (r << 1) <= mx ) return inverse_recenter(r, v)
    ///   else return mx - 1 - inverse_recenter(mx - 1 - r, v)
    /// ```
    /// so the encoder recenters `value` back to `v` (via [`recenter`],
    /// the forward of §5.9.29 `inverse_recenter`) and writes it through
    /// [`Self::write_subexp_bool`].
    pub fn write_unsigned_subexp_with_ref_bool(
        &mut self,
        mx: i64,
        k: u32,
        r: i64,
        value: i64,
    ) -> Result<(), Error> {
        let v = if (r << 1) <= mx {
            recenter(r, value)
        } else {
            recenter(mx - 1 - r, mx - 1 - value)
        };
        debug_assert!(v >= 0 && v < mx, "recentred subexp value in 0..mx");
        self.write_subexp_bool(mx as u32, k, v as u32)
    }

    /// `write_signed_subexp_with_ref_bool( low, high, k, r, value )` —
    /// inverse of [`crate::symbol_decoder::SymbolDecoder::decode_signed_subexp_with_ref_bool`].
    ///
    /// ```text
    ///   x = decode_unsigned_subexp_with_ref_bool(high - low, k, r - low)
    ///   return x + low
    /// ```
    pub fn write_signed_subexp_with_ref_bool(
        &mut self,
        low: i64,
        high: i64,
        k: u32,
        r: i64,
        value: i64,
    ) -> Result<(), Error> {
        self.write_unsigned_subexp_with_ref_bool(high - low, k, r - low, value - low)
    }

    /// Compute the decoder's `cur(s)` for the symbol-search step at the
    /// current `range`. Pulled into a helper so [`Self::write_symbol`]
    /// can also use it for `prev = cur(s - 1)`.
    fn cur_for_symbol(&self, cdf: &[u16], s: u32, n: u32) -> u32 {
        let f = (1u32 << 15) - u32::from(cdf[s as usize]);
        let mut cur = ((self.range >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
        cur += EC_MIN_PROB * (n - s - 1);
        cur
    }

    /// Flush the encoder and return the encoded byte sequence, with
    /// the §8.2.4-conformant termination (r409).
    ///
    /// §8.2.4 requires that the bit at `trailingBitPosition` — the
    /// bitstream position right after the decoder's logically-consumed
    /// symbol bits, i.e. exactly the encoder's accumulated renorm-bit
    /// count — equals `1`, and that every bit from there to the padded
    /// byte end equals `0` (the OBU trailing bits of a tile group /
    /// frame OBU, consumed by `exit_symbol`). The final decode
    /// interval `[low, low + range)` with `range >= 1 << 15` always
    /// contains a value whose LAST 15 bits are exactly
    /// `1000_0000_0000_000` (any residue mod `1 << 15` occurs in a
    /// window that wide), so we adjust `low` upward to that value:
    /// its top `len - 15` bits are the symbol payload, its bit at
    /// `trailingBitPosition = len - 15` is the required `1`, and the
    /// 14 zeros after it are droppable padding. Emitting the first
    /// `len - 14` bits (zero-padded to a byte boundary) therefore
    /// yields the minimal §8.2.4-conformant tile payload; the §8.2.2
    /// decoder reads the same symbols (the value is still inside the
    /// final interval; missing lookahead bits read as `0` through the
    /// `Max(0, SymbolMaxBits)` clamp, matching the zeros we dropped).
    ///
    /// Before r409 this flush emitted the raw `low` bits with no
    /// trailing one-bit — this crate's decoder accepted that (the
    /// zero-fill clamp), but the §8.2.4 conformance check in
    /// independent decoders rejects such tile data.
    pub fn finish(mut self) -> Vec<u8> {
        debug_assert!(
            !self.count_only,
            "a counting (rate-twin) writer has no bytestream to flush"
        );
        debug_assert!(
            self.window_bits >= 15,
            "init seeds 15 bits; finish sees at least those"
        );
        if self.window_bits >= 15 {
            // Value of the last 15 bits of `low`.
            let r = (self.window & 0x7FFF) as u32;
            // Adjust to the unique in-interval value with last-15-bits
            // == `1 << 14`. `offset = (2^14 - r) mod 2^15 < 2^15 <=
            // range`, so `low + offset` stays inside `[low, low +
            // range)` and never overflows the bit grid.
            let offset = ((1u32 << 14).wrapping_sub(r)) & 0x7FFF;
            debug_assert!(offset < self.range, "termination offset exceeds range");
            self.window += u64::from(offset);
            if self.window >> self.window_bits != 0 {
                self.window &= (1u64 << self.window_bits) - 1;
                self.carry_into_done();
            }
            debug_assert!(
                self.window & 0x7FFF == 1 << 14,
                "post-adjust low must end in the §8.2.4 trailing pattern"
            );
            // Drop the 14 trailing zeros — they are reconstituted by
            // the decoder's zero-fill and by the byte padding below.
            self.window >>= 14;
            self.window_bits -= 14;
        }
        let mut out = self.done;
        out.reserve(self.window_bits.div_ceil(8) as usize);
        while self.window_bits >= 8 {
            self.window_bits -= 8;
            out.push((self.window >> self.window_bits) as u8);
        }
        if self.window_bits != 0 {
            out.push(((self.window << (8 - self.window_bits)) & 0xFF) as u8);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "decoder")]
    use crate::symbol_decoder::SymbolDecoder;

    /// The bit-serial big-integer formulation of the writer (`low` as
    /// one MSB-first bit per element, offsets added with an explicit
    /// ripple carry, a renormalisation appending zero bits) — the
    /// model the windowed writer must match byte for byte.
    struct BitSerialModel {
        low_bits: Vec<bool>,
        range: u32,
    }

    impl BitSerialModel {
        fn new() -> Self {
            Self {
                low_bits: vec![false; 15],
                range: 1 << 15,
            }
        }

        fn add_to_low(&mut self, offset: u32) {
            let mut carry = u64::from(offset);
            for i in (0..self.low_bits.len()).rev() {
                if carry == 0 {
                    break;
                }
                let sum = u64::from(self.low_bits[i]) + (carry & 1);
                self.low_bits[i] = (sum & 1) != 0;
                carry = (carry >> 1) + (sum >> 1);
            }
            assert_eq!(carry, 0);
        }

        fn write_symbol(&mut self, symbol: u32, cdf: &mut [u16]) {
            let n = cdf.len() as u32 - 1;
            let cur_of = |range: u32, s: u32| {
                let f = (1u32 << 15) - u32::from(cdf[s as usize]);
                (((range >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                    + EC_MIN_PROB * (n - s - 1)
            };
            let cur = cur_of(self.range, symbol);
            let prev = if symbol == 0 {
                self.range
            } else {
                cur_of(self.range, symbol - 1)
            };
            let offset = self.range - prev;
            self.range = prev - cur;
            self.add_to_low(offset);
            let bits = 15 - floor_log2(self.range);
            self.range <<= bits;
            for _ in 0..bits {
                self.low_bits.push(false);
            }
            crate::symbol_decoder::update_cdf_for_encoder(cdf, symbol, n);
        }

        fn finish(mut self) -> Vec<u8> {
            let n = self.low_bits.len();
            let mut r: u32 = 0;
            for &b in &self.low_bits[n - 15..] {
                r = (r << 1) | u32::from(b);
            }
            let offset = ((1u32 << 14).wrapping_sub(r)) & 0x7FFF;
            self.add_to_low(offset);
            self.low_bits.truncate(n - 14);
            let mut out = Vec::new();
            for chunk in self.low_bits.chunks(8) {
                let mut byte = 0u8;
                for (i, &b) in chunk.iter().enumerate() {
                    byte |= u8::from(b) << (7 - i);
                }
                out.push(byte);
            }
            out
        }
    }

    /// r487 — the windowed writer equals the bit-serial model on
    /// random symbol / boolean mixes of every length class, including
    /// carry runs through `0xFF` bytes (skewed CDFs that keep `low`
    /// near the top of its interval) and every finish alignment.
    #[test]
    fn windowed_writer_matches_bit_serial_model() {
        let mut x: u32 = 0x9E37_79B9;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let cdf_sets: [&[u16]; 4] = [
            &[16384, 32768, 0],
            &[32000, 32768, 0],
            &[200, 400, 32768, 0],
            &[3000, 7000, 12000, 16000, 20000, 24000, 28000, 32768, 0],
        ];
        for len in (0..200).chain([1000, 5000, 20000]) {
            for mode in 0..3u32 {
                let mut w = SymbolWriter::new(false);
                let mut m = BitSerialModel::new();
                let mut cw: Vec<Vec<u16>> = cdf_sets.iter().map(|c| c.to_vec()).collect();
                let mut cm = cw.clone();
                for _ in 0..len {
                    let v = next();
                    let k = (v % 5) as usize;
                    if k == 4 {
                        let bit = (v >> 8) & 1;
                        w.write_bool(bit).unwrap();
                        m.write_symbol(bit, &mut [1 << 14, 1 << 15, 0]);
                    } else {
                        let n = cw[k].len() as u32 - 1;
                        // mode 1 leans on the last symbol (offset near
                        // the full range → long carry chains), mode 2
                        // on the first.
                        let s = match mode {
                            0 => (v >> 8) % n,
                            1 if (v >> 8) % 8 != 0 => n - 1,
                            2 if (v >> 8) % 8 != 0 => 0,
                            _ => (v >> 12) % n,
                        };
                        w.write_symbol(s, &mut cw[k]).unwrap();
                        m.write_symbol(s, &mut cm[k]);
                    }
                    assert_eq!(w.range(), m.range);
                }
                assert_eq!(cw, cm);
                assert_eq!(w.finish(), m.finish(), "len {len} mode {mode}");
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// r409 §8.2.4 termination: the emitted tile payload ends with the
    /// OBU trailing-bits pattern — scanning from the end, the padding
    /// is all-zero bits up to a single `1` (the `trailingBitPosition`
    /// bit), and the stream still round-trips through the decoder.
    #[test]
    fn finish_terminates_with_trailing_one_bit_pattern() {
        for pattern_len in [1usize, 3, 17, 64, 200] {
            let mut w = SymbolWriter::new(false);
            let mut cdf_w: [u16; 4] = [12000, 20000, 1 << 15, 0];
            for i in 0..pattern_len {
                w.write_symbol((i % 3) as u32, &mut cdf_w).unwrap();
            }
            let bytes = w.finish();
            // Trailing pattern: strip zero bits from the tail; the
            // first set bit encountered is the §8.2.4 trailing bit.
            let mut bit_idx = bytes.len() * 8;
            let bit_at = |bytes: &[u8], i: usize| (bytes[i / 8] >> (7 - (i % 8))) & 1;
            while bit_idx > 0 && bit_at(&bytes, bit_idx - 1) == 0 {
                bit_idx -= 1;
            }
            assert!(bit_idx > 0, "len {pattern_len}: no trailing one-bit");
            // Fewer than 8 + 14 zero bits of padding may follow it (14
            // dropped zeros are reconstituted by the byte pad; the
            // emission is minimal so at most 7 pad bits exist).
            assert!(
                bytes.len() * 8 - bit_idx < 8,
                "len {pattern_len}: emission is not minimal"
            );
            // Round-trip.
            let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), false).unwrap();
            let mut cdf_r: [u16; 4] = [12000, 20000, 1 << 15, 0];
            for i in 0..pattern_len {
                assert_eq!(
                    d.read_symbol(&mut cdf_r).unwrap(),
                    (i % 3) as u32,
                    "len {pattern_len}: symbol {i} diverged"
                );
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// `write_bool` followed by `read_bool` recovers the original bit.
    #[test]
    fn bool_round_trip_single_zero() {
        let mut w = SymbolWriter::new(true);
        w.write_bool(0).unwrap();
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        assert_eq!(d.read_bool().unwrap(), 0);
    }

    #[cfg(feature = "decoder")]
    #[test]
    fn bool_round_trip_single_one() {
        let mut w = SymbolWriter::new(true);
        w.write_bool(1).unwrap();
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        assert_eq!(d.read_bool().unwrap(), 1);
    }

    #[cfg(feature = "decoder")]
    /// Mixed pattern of bools.
    #[test]
    fn bool_round_trip_pattern() {
        let pattern = [0u32, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1];
        let mut w = SymbolWriter::new(true);
        for &b in &pattern {
            w.write_bool(b).unwrap();
        }
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        for &expected in &pattern {
            assert_eq!(d.read_bool().unwrap(), expected, "bit stream mismatch");
        }
    }

    #[cfg(feature = "decoder")]
    /// Multi-symbol round trip with a uniform-ish N=4 CDF and the §8.3
    /// adaptation enabled on *both* sides.
    #[test]
    fn multi_symbol_round_trip_adapting_cdf() {
        let symbols = [0u32, 2, 1, 3, 0, 1, 2, 3, 0, 0, 1, 2, 3, 1, 2, 0, 3, 1];
        let start_cdf: [u16; 5] = [8192, 16384, 24576, 32768, 0];

        let mut w = SymbolWriter::new(false);
        let mut enc_cdf = start_cdf;
        for &s in &symbols {
            w.write_symbol(s, &mut enc_cdf).unwrap();
        }
        let bytes = w.finish();

        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), false).unwrap();
        let mut dec_cdf = start_cdf;
        for &expected in &symbols {
            let got = d.read_symbol(&mut dec_cdf).unwrap();
            assert_eq!(got, expected, "symbol mismatch");
        }
        assert_eq!(enc_cdf, dec_cdf, "encoder/decoder CDFs diverged");
    }

    #[cfg(feature = "decoder")]
    /// Skewed CDF (heavy bias toward symbol 0).
    #[test]
    fn skewed_cdf_round_trip_disabled_update() {
        let cdf_template: [u16; 3] = [28672, 32768, 0];
        let symbols = [0u32; 32];
        let mut w = SymbolWriter::new(true);
        let mut wc = cdf_template;
        for &s in &symbols {
            w.write_symbol(s, &mut wc).unwrap();
        }
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        let mut dc = cdf_template;
        for &expected in &symbols {
            assert_eq!(d.read_symbol(&mut dc).unwrap(), expected);
        }
    }

    #[cfg(feature = "decoder")]
    /// Opposite skew — encoding the low-probability symbol repeatedly
    /// stresses the carry path because each `range - prev` add is
    /// large.
    #[test]
    fn rare_symbol_round_trip() {
        let cdf_template: [u16; 3] = [4096, 32768, 0];
        let symbols = [1u32; 20];
        let mut w = SymbolWriter::new(true);
        let mut wc = cdf_template;
        for &s in &symbols {
            w.write_symbol(s, &mut wc).unwrap();
        }
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        let mut dc = cdf_template;
        for &expected in &symbols {
            assert_eq!(d.read_symbol(&mut dc).unwrap(), expected);
        }
    }

    #[cfg(feature = "decoder")]
    /// Pseudo-random symbol sequence with a longer N=8 CDF and §8.3
    /// adaptation.
    #[test]
    fn long_sequence_round_trip_with_adaptation() {
        let start_cdf: [u16; 9] = [3000, 7000, 12000, 16000, 20000, 24000, 28000, 32768, 0];
        let mut x: u32 = 0xDEAD_BEEF;
        let mut symbols = Vec::with_capacity(200);
        for _ in 0..200 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            symbols.push(x % 8);
        }

        let mut w = SymbolWriter::new(false);
        let mut enc_cdf = start_cdf;
        for &s in &symbols {
            w.write_symbol(s, &mut enc_cdf).unwrap();
        }
        let bytes = w.finish();

        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), false).unwrap();
        let mut dec_cdf = start_cdf;
        for &expected in &symbols {
            assert_eq!(d.read_symbol(&mut dec_cdf).unwrap(), expected);
        }
        assert_eq!(enc_cdf, dec_cdf);
    }

    #[cfg(feature = "decoder")]
    /// `write_bool` mixed with `write_symbol` on the same writer.
    #[test]
    fn mixed_bool_and_symbol_round_trip() {
        let bools = [1u32, 0, 1, 1];
        let multi: [u32; 4] = [2, 0, 3, 1];
        let start_cdf: [u16; 5] = [6000, 14000, 22000, 32768, 0];

        let mut w = SymbolWriter::new(true);
        for &b in &bools {
            w.write_bool(b).unwrap();
        }
        let mut wc = start_cdf;
        for &s in &multi {
            w.write_symbol(s, &mut wc).unwrap();
        }
        let bytes = w.finish();

        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        for &expected in &bools {
            assert_eq!(d.read_bool().unwrap(), expected);
        }
        let mut dc = start_cdf;
        for &expected in &multi {
            assert_eq!(d.read_symbol(&mut dc).unwrap(), expected);
        }
    }

    #[cfg(feature = "decoder")]
    /// Empty encode — `finish()` on a fresh writer must still produce
    /// a buffer the decoder can wrap (with no symbols read).
    #[test]
    fn empty_payload_finish_does_not_panic() {
        let w = SymbolWriter::new(true);
        let bytes = w.finish();
        let _ = SymbolDecoder::init_symbol(&bytes, bytes.len(), true);
    }

    #[cfg(feature = "decoder")]
    /// All-ones boolean stream.
    #[test]
    fn all_ones_bool_stream_round_trip() {
        let n = 64;
        let mut w = SymbolWriter::new(true);
        for _ in 0..n {
            w.write_bool(1).unwrap();
        }
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        for _ in 0..n {
            assert_eq!(d.read_bool().unwrap(), 1);
        }
    }

    #[cfg(feature = "decoder")]
    /// All-zeros boolean stream.
    #[test]
    fn all_zeros_bool_stream_round_trip() {
        let n = 64;
        let mut w = SymbolWriter::new(true);
        for _ in 0..n {
            w.write_bool(0).unwrap();
        }
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        for _ in 0..n {
            assert_eq!(d.read_bool().unwrap(), 0);
        }
    }

    // -----------------------------------------------------------------
    // §8.2.5 read_literal / §4.10.10 NS / §5.9.28 decode_subexp_bool —
    // composition-wrapper round-trips through the decoder side.
    // -----------------------------------------------------------------

    #[cfg(feature = "decoder")]
    /// `write_literal(n, v)` round-trips through §8.2.5 `read_literal(n)`
    /// for a representative set of widths covering 1 through 16 bits.
    #[test]
    fn write_literal_round_trip_widths_1_to_16() {
        let cases: &[(u32, u32)] = &[
            (1, 0),
            (1, 1),
            (3, 0),
            (3, 5),
            (3, 7),
            (4, 0xA),
            (8, 0xCD),
            (12, 0xABC),
            (16, 0xDEAD),
            (16, 0xBEEF),
            (16, 0),
        ];
        for &(n, v) in cases {
            let mut w = SymbolWriter::new(true);
            w.write_literal(n, v).unwrap();
            let bytes = w.finish();
            let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
            assert_eq!(
                d.read_literal(n).unwrap(),
                v,
                "L({n}) round-trip mismatch for {v}"
            );
        }
    }

    #[cfg(feature = "decoder")]
    /// `write_literal(0, 0)` writes no bits; the decoder's `read_literal(0)`
    /// also consumes no bits, so the writer's state is unchanged.
    #[test]
    fn write_literal_n_zero_emits_no_bits() {
        let mut w = SymbolWriter::new(true);
        w.write_literal(0, 0).unwrap();
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        assert_eq!(d.read_literal(0).unwrap(), 0);
    }

    #[cfg(feature = "decoder")]
    /// Several `write_literal` calls back-to-back on the same writer
    /// must read back in order as separate values.
    #[test]
    fn write_literal_concatenated_round_trip() {
        let mut w = SymbolWriter::new(true);
        w.write_literal(3, 5).unwrap();
        w.write_literal(5, 17).unwrap();
        w.write_literal(8, 0xAB).unwrap();
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        assert_eq!(d.read_literal(3).unwrap(), 5);
        assert_eq!(d.read_literal(5).unwrap(), 17);
        assert_eq!(d.read_literal(8).unwrap(), 0xAB);
    }

    #[cfg(feature = "decoder")]
    /// `write_ns(n, v)` round-trips through §4.10.10 `NS(n)` for every
    /// representable value at a range of `n`s covering the low / power-
    /// of-two / non-power-of-two cases the §5.9 subexp wrappers hit.
    #[test]
    fn write_ns_round_trip_against_read_ns() {
        for n in [1u32, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17] {
            for v in 0..n {
                let mut w = SymbolWriter::new(true);
                w.write_ns(n, v).unwrap();
                let bytes = w.finish();
                let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
                assert_eq!(
                    d.read_ns(n).unwrap(),
                    v,
                    "NS({n}) round-trip mismatch for {v}"
                );
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// `write_ns(1, 0)` is a no-op (the decoder's `L(0)` returns 0
    /// without consuming any bits).
    #[test]
    fn write_ns_n_equals_one_no_bits() {
        let mut w = SymbolWriter::new(true);
        w.write_ns(1, 0).unwrap();
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        assert_eq!(d.read_ns(1).unwrap(), 0);
    }

    #[cfg(feature = "decoder")]
    /// `write_subexp_bool(numSyms, k, v)` round-trips through §5.9.28
    /// `decode_subexp_bool` for a representative numSyms × k × value
    /// grid. Values are sampled rather than exhaustive to keep the test
    /// quick while still exercising the three §5.9.28 code paths:
    /// the immediate-uniform branch (`numSyms <= 3 * a`), the
    /// `subexp_more_bools=0` fixed-width tail, and the
    /// `subexp_more_bools=1` ladder advance.
    #[test]
    fn write_subexp_bool_round_trip_grid() {
        let cases: &[(u32, u32, &[u32])] = &[
            // Small numSyms → immediate uniform branch.
            (2, 0, &[0, 1]),
            (3, 1, &[0, 1, 2]),
            // Larger numSyms with k=1 forces several ladder advances.
            (32, 1, &[0, 1, 2, 3, 6, 7, 8, 15, 16, 31]),
            // numSyms equal to a power of two with k=2.
            (64, 2, &[0, 5, 11, 12, 24, 32, 47, 63]),
            // numSyms not a power of two; exercises the tail uniform
            // branch over a non-power-of-two interval.
            (50, 0, &[0, 1, 2, 10, 25, 40, 49]),
        ];
        for &(num_syms, k, values) in cases {
            for &v in values {
                let mut w = SymbolWriter::new(true);
                w.write_subexp_bool(num_syms, k, v).unwrap();
                let bytes = w.finish();
                let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
                assert_eq!(
                    d.decode_subexp_bool(num_syms, k).unwrap(),
                    v,
                    "subexp_bool(num_syms={num_syms}, k={k}) round-trip mismatch for {v}"
                );
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// Several subexp values back-to-back on the same writer.
    #[test]
    fn write_subexp_bool_concatenated_round_trip() {
        let triples: &[(u32, u32, u32)] = &[(16, 1, 5), (8, 0, 3), (32, 2, 17), (64, 1, 0)];
        let mut w = SymbolWriter::new(true);
        for &(num_syms, k, v) in triples {
            w.write_subexp_bool(num_syms, k, v).unwrap();
        }
        let bytes = w.finish();
        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        for &(num_syms, k, v) in triples {
            assert_eq!(d.decode_subexp_bool(num_syms, k).unwrap(), v);
        }
    }

    /// `recenter` is the exact forward of §5.9.29 `inverse_recenter`
    /// over the whole `0..=2r` plus escape range.
    #[test]
    fn recenter_inverts_inverse_recenter() {
        fn inverse_recenter(r: i64, v: i64) -> i64 {
            if v > 2 * r {
                v
            } else if v & 1 != 0 {
                r - ((v + 1) >> 1)
            } else {
                r + (v >> 1)
            }
        }
        for r in 0..40i64 {
            for v in 0..(2 * r + 8) {
                let code = recenter(r, v);
                assert!(code >= 0, "recenter({r},{v}) = {code} negative");
                assert_eq!(
                    inverse_recenter(r, code),
                    v,
                    "recenter/inverse_recenter mismatch r={r} v={v} code={code}"
                );
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// `write_signed_subexp_with_ref_bool` round-trips against
    /// `decode_signed_subexp_with_ref_bool` across the §5.11.58
    /// Wiener-tap / sgr-xqd ranges, references, and k values.
    #[test]
    fn signed_subexp_with_ref_bool_round_trip() {
        // (low, high, k, ref, values)
        let cases: &[(i64, i64, u32, i64, &[i64])] = &[
            // Wiener_Taps[0]: min=-5 max=10 k=1, mid ref=3.
            (-5, 11, 1, 3, &[-5, -2, 0, 3, 7, 10]),
            // Wiener_Taps[1]: min=-23 max=8 k=2, mid ref=-7.
            (-23, 9, 2, -7, &[-23, -10, -7, 0, 8]),
            // Wiener_Taps[2]: min=-17 max=46 k=3, mid ref=15.
            (-17, 47, 3, 15, &[-17, 0, 15, 30, 46]),
            // Sgr xqd[0]: min=-96 max=31 k=4, mid ref=-32.
            (-96, 32, 4, -32, &[-96, -50, -32, 0, 31]),
            // Sgr xqd[1]: min=-32 max=95 k=4, mid ref=31.
            (-32, 96, 4, 31, &[-32, 0, 31, 60, 95]),
        ];
        for &(low, high, k, r, values) in cases {
            for &v in values {
                let mut w = SymbolWriter::new(true);
                w.write_signed_subexp_with_ref_bool(low, high, k, r, v)
                    .unwrap();
                let bytes = w.finish();
                let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
                assert_eq!(
                    d.decode_signed_subexp_with_ref_bool(low, high, k, r)
                        .unwrap(),
                    v,
                    "signed_subexp(low={low},high={high},k={k},r={r}) mismatch for {v}"
                );
            }
        }
    }

    #[cfg(feature = "decoder")]
    /// §8.2.6 post-renormalisation `32768 ≤ range ≤ 65535` invariant
    /// holds across a representative mixed bool / multi-symbol encode.
    /// The encoder's `range` field is private, so we exercise the
    /// invariant by encoding then immediately decoding and checking
    /// every post-decode `SymbolRange` lands in the documented window —
    /// the encoder's `range` and the decoder's `SymbolRange` evolve
    /// through identical §8.2.6 ordered steps, so a violation on either
    /// side would show up here.
    #[test]
    fn encoder_decoder_state_stays_in_top_half_window() {
        let mut w = SymbolWriter::new(true);
        // Mix bools and multi-symbol writes that exercise renormalisation
        // by different shift amounts.
        let mut cdf_for_write: [u16; 5] = [8192, 16384, 24576, 32768, 0];
        for s in 0..5u32 {
            w.write_symbol(s % 4, &mut cdf_for_write).unwrap();
        }
        for b in [0u32, 1, 1, 0, 1, 0].iter() {
            w.write_bool(*b).unwrap();
        }
        let mut cdf_for_write2: [u16; 5] = [4096, 12288, 22000, 32768, 0];
        for s in [3u32, 0, 2, 1].iter() {
            w.write_symbol(*s, &mut cdf_for_write2).unwrap();
        }
        let bytes = w.finish();

        let mut d = SymbolDecoder::init_symbol(&bytes, bytes.len(), true).unwrap();
        let mut cdf_for_read: [u16; 5] = [8192, 16384, 24576, 32768, 0];
        for _ in 0..5 {
            d.read_symbol(&mut cdf_for_read).unwrap();
            let r = d.symbol_range();
            let v = d.symbol_value();
            assert!(
                (1u32 << 15..=u32::from(u16::MAX)).contains(&r),
                "invariant #1: SymbolRange = {r}"
            );
            assert!(v < r, "invariant #2: SymbolValue={v} SymbolRange={r}");
        }
        for _ in 0..6 {
            d.read_bool().unwrap();
            let r = d.symbol_range();
            let v = d.symbol_value();
            assert!(
                (1u32 << 15..=u32::from(u16::MAX)).contains(&r),
                "invariant #1: SymbolRange = {r}"
            );
            assert!(v < r, "invariant #2: SymbolValue={v} SymbolRange={r}");
        }
        let mut cdf_for_read2: [u16; 5] = [4096, 12288, 22000, 32768, 0];
        for _ in 0..4 {
            d.read_symbol(&mut cdf_for_read2).unwrap();
            let r = d.symbol_range();
            let v = d.symbol_value();
            assert!(
                (1u32 << 15..=u32::from(u16::MAX)).contains(&r),
                "invariant #1: SymbolRange = {r}"
            );
            assert!(v < r, "invariant #2: SymbolValue={v} SymbolRange={r}");
        }
    }

    // -----------------------------------------------------------------
    // r421 — counting ("rate-twin") mode.
    // -----------------------------------------------------------------

    /// `log2_frac256` anchors: exact at the window edges and at the
    /// half-bit point (`√2 · 2^15 ≈ 46341` ⇒ 128/256).
    #[test]
    fn log2_frac256_anchor_points() {
        assert_eq!(log2_frac256(1 << 15), 0);
        // log2(65535/32768) = 0.99997…, floor at 8 fractional bits.
        assert_eq!(log2_frac256((1 << 16) - 1), 255);
        // log2(46341/32768) = 0.500001…
        assert_eq!(log2_frac256(46341), 128);
        // Monotone non-decreasing across the whole window.
        let mut prev = 0;
        for x in (1u32 << 15)..(1 << 16) {
            let f = log2_frac256(x);
            assert!(f >= prev, "log2_frac256 not monotone at {x}");
            prev = f;
        }
    }

    /// A counting writer fed the same symbol sequence as an emitting
    /// writer tracks the identical §8.2.6 `range` trajectory, applies
    /// the identical §8.3 CDF adaptation, and its
    /// [`SymbolWriter::cost_bits256`] agrees with the emitting
    /// writer's renormalisation-bit count to within the sub-bit
    /// fractional window (< 1 bit).
    #[test]
    fn counting_writer_tracks_emitting_writer() {
        let start_cdf: [u16; 9] = [3000, 7000, 12000, 16000, 20000, 24000, 28000, 32768, 0];
        let mut x: u32 = 0x1234_5678;
        let mut emit = SymbolWriter::new(false);
        let mut count = SymbolWriter::new_counting(false, emit.range());
        let mut cdf_e = start_cdf;
        let mut cdf_c = start_cdf;
        for _ in 0..500 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let s = x % 8;
            emit.write_symbol(s, &mut cdf_e).unwrap();
            count.write_symbol(s, &mut cdf_c).unwrap();
            assert_eq!(emit.range(), count.range(), "range trajectory diverged");
        }
        assert_eq!(cdf_e, cdf_c, "§8.3 adaptation diverged");
        let cost = count.cost_bits256();
        let renorm = emit.renorm_bits * 256;
        let diff = cost.abs_diff(renorm);
        assert!(
            diff <= 256,
            "cost {cost} vs renorm-bit count {renorm}: off by more than one bit"
        );
        // The emitting writer's bit accumulation is 15 seed bits plus
        // one per renorm bit — the two books must agree exactly.
        assert_eq!(
            8 * emit.done.len() as u64 + u64::from(emit.window_bits),
            15 + emit.renorm_bits
        );
    }

    /// Seeding a counting twin from a mid-stream emitting writer's
    /// `range` prices a suffix to the exact renorm-bit delta the
    /// emitting writer accumulates for that same suffix (within the
    /// fractional window).
    #[test]
    fn counting_writer_seeded_mid_stream_prices_suffix() {
        let start_cdf: [u16; 5] = [6000, 14000, 22000, 32768, 0];
        let mut emit = SymbolWriter::new(false);
        let mut cdf_e = start_cdf;
        for s in [0u32, 2, 1, 3, 0, 0, 1] {
            emit.write_symbol(s, &mut cdf_e).unwrap();
        }
        let renorm_before = emit.renorm_bits;
        let mut count = SymbolWriter::new_counting(false, emit.range());
        let mut cdf_c = cdf_e;
        for s in [3u32, 3, 2, 0, 1, 2, 3, 1, 0, 2] {
            emit.write_symbol(s, &mut cdf_e).unwrap();
            count.write_symbol(s, &mut cdf_c).unwrap();
        }
        assert_eq!(emit.range(), count.range());
        assert_eq!(cdf_e, cdf_c);
        let suffix_renorm = (emit.renorm_bits - renorm_before) * 256;
        assert!(count.cost_bits256().abs_diff(suffix_renorm) <= 256);
    }

    /// A near-deterministic symbol (p ≈ 7/8 under CDF `[4096, 32768,
    /// 0]`) must price well under one bit, and its complement well
    /// over two bits — the counting mode resolves sub-bit costs the
    /// whole-bit renorm count cannot.
    #[test]
    fn counting_writer_resolves_sub_bit_costs() {
        // 64 likely symbols (symbol 1's §8.2.6 sub-interval is
        // `[0, cur(0))` ≈ 28676/32768 wide): each ≈ 0.19 bit.
        let mut w = SymbolWriter::new_counting(true, 1 << 15);
        for _ in 0..64 {
            let mut cdf: [u16; 3] = [4096, 32768, 0];
            w.write_symbol(1, &mut cdf).unwrap();
        }
        let per_symbol = w.cost_bits256() as f64 / 64.0 / 256.0;
        assert!(
            per_symbol > 0.05 && per_symbol < 0.5,
            "likely-symbol cost {per_symbol} bits: outside the sub-bit window"
        );
        // The rare complement (width ≈ 4092/32768) ≈ 3 bits each.
        let mut w = SymbolWriter::new_counting(true, 1 << 15);
        for _ in 0..64 {
            let mut cdf: [u16; 3] = [4096, 32768, 0];
            w.write_symbol(0, &mut cdf).unwrap();
        }
        let per_symbol = w.cost_bits256() as f64 / 64.0 / 256.0;
        assert!(
            per_symbol > 2.0 && per_symbol < 4.0,
            "rare-symbol cost {per_symbol} bits: outside the expected window"
        );
    }

    /// Direct unit test of [`SymbolWriter::check_range_invariant`] on
    /// the §8.2.6 boundary values and the two out-of-window edges. The
    /// function is private; we route through `super`.
    #[test]
    fn encoder_range_invariant_check_distinguishes_boundaries() {
        // In-window OK.
        assert!(SymbolWriter::check_range_invariant(1 << 15).is_ok());
        assert!(SymbolWriter::check_range_invariant((1 << 16) - 1).is_ok());
        assert!(SymbolWriter::check_range_invariant(40000).is_ok());

        // Below the §8.2.6 lower edge.
        assert_eq!(
            SymbolWriter::check_range_invariant((1 << 15) - 1).unwrap_err(),
            Error::SymbolStateInvariantBroken
        );
        assert_eq!(
            SymbolWriter::check_range_invariant(0).unwrap_err(),
            Error::SymbolStateInvariantBroken
        );

        // Above the §8.2.6 upper edge.
        assert_eq!(
            SymbolWriter::check_range_invariant(1 << 16).unwrap_err(),
            Error::SymbolStateInvariantBroken
        );
        assert_eq!(
            SymbolWriter::check_range_invariant(u32::MAX).unwrap_err(),
            Error::SymbolStateInvariantBroken
        );
    }
}
