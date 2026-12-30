//! Provenance: discopt's own dual simplex, with parts derived from HiGHS 1.15.1
//! (<https://github.com/ERGO-Code/HiGHS>, Copyright (c) HiGHS, MIT License; see
//! `THIRD_PARTY_NOTICES.md` at the repository root for the license text). Those parts,
//! each cited where it is implemented: the row/column price switch
//! (`HEkk::choosePriceTechnique`, `HighsSparseMatrix::priceByRowWithSwitch`), the
//! warm-start dual correction (`correctDual`), the exact dual steepest-edge weights and
//! their retention across bound changes (`HEkk::computeDualSteepestEdgeWeights`,
//! `HEkk::updateStatus`), the dual phase-1 bounds (`HEkk::initialiseBound`), the
//! near-optimal start and optimal clean-up of `HEkkDual::solve`, the Devex framework
//! (`HEkkDual::initialiseDevexFramework`), the leaving-row candidate set (`HEkkDualRHS`),
//! the grouped bound-flipping ratio test (`HEkkDualRow`), the DSE weight check
//! (`HEkkDual::chooseRow`), the pivot verification (`HEkkDual::updateVerify`) and the
//! iteration-limit bail-out (`HEkk::bailout`), all from `highs/simplex/`.
//!
//! Bounded-variable **dual** simplex — the warm-start engine.
//!
//! After a branch-and-bound node tightens one variable bound, the parent's
//! optimal basis is still **dual-feasible** (reduced costs unchanged) but may be
//! **primal-infeasible** (a basic variable now violates the tightened bound).
//! The dual simplex repairs this in a few pivots — the cheap re-optimization
//! that makes node throughput competitive, versus a cold solve from scratch.
//!
//! [`solve_lp_warm`] factorizes the given basis, checks dual feasibility, and
//! runs dual pivots to primal feasibility (= optimality, since dual feasibility
//! is maintained). On *any* difficulty — a dual-infeasible starting basis, a
//! failed dual ratio test, a singular/over-updated factorization, the iteration
//! cap, or the **stall guard** (discopt F2:
//! [`SimplexOptions::warm_stall_guard`](super::SimplexOptions::warm_stall_guard),
//! a size-derived pivot budget that bounds a floating-point degenerate stall near
//! the feasibility tolerance) — it falls back to a cold
//! [`super::primal::solve_lp`], so the result is always correct; warm-start only
//! ever saves time, never risks it.

#![allow(clippy::needless_range_loop)]

use super::linsolve::{node_feral_lu, FeralLU, LinearSolver};
use super::primal::{
    downgrade_false_optimal, optimal_fails_original_audit, retry_decided, solve_lp_cols,
    solve_lp_cols_warm,
};
use super::scaling::{ScaledLp, Scaling};
use super::sparse::SparseCols;
use super::{LpSolve, LpStatus, SimplexOptions};
use crate::lp::basis::{Basis, DseWeights, AT_LOWER, AT_UPPER, BASIC};
use crate::lp::crossover::LpView;

const INF: f64 = 1e20;

/// Max in-place recoveries from a near-zero pivot per deadline-carrying dual
/// re-solve (#928). Each recovery is a refactorize + exact recompute — the same
/// drift repair the loop already runs on a cadence — so the cap bounds the extra
/// cost while a genuinely singular pivot selection (which recurs on the exact
/// values) still reaches the robust cold fallback within a handful of attempts.
const UNSTABLE_RECOVERY_MAX: usize = 5;

/// Consecutive **degenerate** (zero-length) dual pivots that count as a
/// degeneracy *episode* for the #1013 stall detector.
///
/// The dual loop's only anti-degeneracy escalation was Bland's rule at
/// `2·(n+1)` consecutive degenerate pivots. On a lifted relaxation that is tens
/// of thousands of pivots (`n` = structural + slack columns), so it never fires:
/// over the 100-LP in-repo relaxation panel `DualBlandActivations` is 0 on
/// **every** LP, including cells with 98% degenerate pivots and runs of
/// thousands.
///
/// This is deliberately a low bar — it marks "this solve has degenerate runs
/// worth counting", not "this solve is stalled" (that is [`STALL_PATIENCE`], two
/// orders of magnitude higher). It exists so the *detector* reports a number on
/// the many LPs that are degenerate without stalling, which is exactly what
/// `DualStallTrips` could not do.
const DEGEN_ARM_RUN: usize = 32;

/// Consecutive degenerate pivots after which the warm dual loop gives up and
/// hands the LP to the trusted cold solve (#1013).
///
/// A degenerate dual pivot raises no dual objective, so a run of them is a run
/// with no progress in the loop's primary measure. The threshold separates two
/// measured populations on the 100-LP in-repo relaxation panel: every LP whose
/// warm loop *converges* peaks at a run of **902** pivots (median 120), while
/// every cell that does not converge — an iteration-limit exit, a cold
/// fallback, or the `QPLIB_3814_rlt1` `infeasible` verdict that HiGHS and every
/// perturbed arm of this engine contradict — runs **≥ 1274**. 2048 sits 2.3x
/// above the highest converging run and below every non-converging one.
///
/// It is a corpus-derived constant and is stated as one:
/// `DISCOPT_LP_DUAL_STALL_BAIL=<n≥2>` overrides it (and `=0` disables the bail
/// entirely) so a future panel can re-derive it without a rebuild.
///
/// The loop's *other* progress measure — the total primal infeasibility it drives
/// to zero — was implemented and measured as a second, conjunctive test
/// ("bail only if NEITHER improves"). On all 100 panel LPs it never once reset
/// the counter that the degeneracy test had not already reset, i.e. it added no
/// discriminating power for its cost, so it was removed rather than shipped as
/// an untested branch (CLAUDE.md §3). See `scratchpad/i1013/FINDINGS.md` §4.
const STALL_PATIENCE: usize = 2048;

/// Default for [`SimplexOptions::dual_stall_patience`], from
/// `DISCOPT_LP_DUAL_STALL_BAIL`: unset → **disabled** (the pre-#1013 loop),
/// `1`/`true`/`on` → [`STALL_PATIENCE`], `0`/`false`/`off` → disabled, any
/// integer ≥ 2 → that patience.
///
/// **Default-OFF since #1008.** #1013 graduated this flag default-ON on a panel
/// whose stalling cells all had a cold fallback that succeeded, so the bail read
/// as bound-neutral: it only changed *which* engine finished the solve. That is a
/// property of those cells, not of the bail. On an LP whose cold fallback fails,
/// abandoning the warm solve loses the bound outright — measured on the captured
/// QPLIB_2170 relaxation, where the warm loop reaches the HiGHS optimum after
/// ~22.8k Bland-driven degenerate pivots and the bail's handoff instead returns
/// `Unbounded`. The detector cannot tell "stalled" from "converging slowly", and
/// §1 does not trade a certificate for wall-clock. See
/// `dual_stall_bail_can_cost_a_bound_when_the_cold_solve_fails`; the opt-in path
/// and the measured escape it provides are kept intact for a future panel that
/// gates on bound retention as well as speed.
///
/// `1` is deliberately **not** read as "a patience of one pivot": every other
/// flag in this engine is an on/off switch, so `=1` reads as "on" to a caller
/// and to every A/B harness. Taking it literally made one measurement in this
/// issue's own tree panel bail on the *first* degenerate pivot of every node LP
/// and report a 17x regression that had nothing to do with the shipped default.
/// A patience of 1 is meaningless anyway — every degenerate pivot would bail.
///
/// Read once per process: the bail changes which engine solves a stalled LP, so
/// flipping it mid-solve would make a measurement incomparable with itself.
/// The pivot row is computed row-wise unless `ρ` is denser than this, HiGHS's
/// `density_for_column_price_switch` (`HEkk::choosePriceTechnique`, 1.15.1, under its
/// default `simplex_price_strategy` `RowSwitchColSwitch`). Speed only: both ways give
/// the same pivot row, bit for bit.
const COL_PRICE_DENSITY: f64 = 0.75;

/// Row-wise PRICE stops keeping the list of touched columns once it passes this
/// fraction of the columns and finishes with a dense result, HiGHS's
/// `kHyperPriceDensity` switch in `HighsSparseMatrix::priceByRowWithSwitch`. The
/// values are unchanged; only the ratio test then scans every column.
const HYPER_PRICE_DENSITY: f64 = 0.1;

pub(super) fn stall_patience_default() -> usize {
    static PATIENCE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PATIENCE.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_DUAL_STALL_BAIL").unwrap_or_default();
        parse_stall_patience(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

#[cfg(test)]
thread_local! {
    /// Tests only: the next this many dual loops on this thread break down (return no
    /// answer) at once.
    pub(crate) static FORCE_BREAKDOWNS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Tests only: every dual loop inside a [`NoColdFallback`] scope breaks down.
    pub(crate) static FORCE_BREAKDOWN_IN_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// [`NoColdFallback`]'s nesting depth and the fallbacks it has skipped.
    static NO_COLD_FALLBACK: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// While alive, a dual re-optimization on this thread that breaks down
/// ([`PreparedDual::reoptimize`]: the dual loop returned no answer, e.g. after repeated
/// refactorization failures) returns `Numerical` with no dual instead of cold-solving
/// the LP with the two-phase primal. For a caller that re-solves the same LP itself on
/// such a breakdown, so the rescue is not paid twice.
///
/// #2722: `lp_presolve::solve_equality_presolved` enters it for its first, cheap
/// attempt at the reduced LP (inside `ExactFarkasNotNeeded`); on a breakdown it
/// re-solves the reduced LP as before that scope existed (exact rung and cold
/// fallback on). Measured on HiGHS's `vol1` (Rust engine): the scoped attempt broke
/// down three times and its cold fallbacks spent 2,724 phase-1 pivots on a result
/// that was then discarded (solve 0.27 s; the re-solve alone 0.17 s).
///
/// **Why it is sound.** It only turns a rescued answer into "no answer"; every caller
/// already reads `Numerical` as failure.
pub(crate) struct NoColdFallback {
    skipped_at_entry: u32,
}

impl NoColdFallback {
    pub(crate) fn enter() -> Self {
        let (depth, skipped) = NO_COLD_FALLBACK.with(|c| c.get());
        NO_COLD_FALLBACK.with(|c| c.set((depth + 1, skipped)));
        Self {
            skipped_at_entry: skipped,
        }
    }

    /// Whether a cold fallback was skipped while this scope was alive.
    pub(crate) fn skipped(&self) -> bool {
        NO_COLD_FALLBACK.with(|c| c.get().1) > self.skipped_at_entry
    }
}

impl Drop for NoColdFallback {
    fn drop(&mut self) {
        NO_COLD_FALLBACK.with(|c| {
            let (depth, skipped) = c.get();
            c.set((depth - 1, skipped));
        });
    }
}

/// How many product-form updates may accumulate before the basis is refactorized
/// from scratch, read once from `DISCOPT_LP_REFAC_INTERVAL` (#1008 D3).
///
/// Default **48**, the constant both simplex loops hardcoded before this gate
/// existed — unset, every solve is byte-identical to the previous engine.
///
/// The constant is under measurement because it is the *only* thing that sets how
/// often the dominant cost is paid. Attribution over 19 captured relaxation LPs:
/// `LuNumeric` is **72.6%** of LP wall while `FtUpdate` is **1.9%**, i.e. in
/// aggregate the updates this cap truncates are ~38x cheaper than the
/// factorizations it forces. On `QPLIB_1451_rlt0` every one of the 265 primal
/// refactorizations was cap-triggered (`RefacCap`; 12764 pivots / 48 = 266) — the
/// adaptive `refac_work_budget` gate beside it never fired, because the fixed cap
/// always trips first. A cap tuned for cheap factors is exactly backwards when a
/// factor costs ~0.6s at a 19x fill ratio.
///
/// Read once per process: the interval changes the pivot *path* (a refactorization
/// reseeds `x_B` exactly), so flipping it mid-solve would make a measurement
/// incomparable with itself.
///
/// #1008's sweep of this interval (100 / 200 / 500) never ran past 64 updates: feral's
/// default `max_updates` of 64 cut every arm (`FeralLU::params` now raises it to the
/// interval). Under [`refac_synthetic_clock`] the `HFactor` route refactorizes on cost
/// instead and this interval applies only to the feral and dense routes (#2705).
pub(super) fn refac_interval_default() -> usize {
    static INTERVAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *INTERVAL.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_REFAC_INTERVAL").unwrap_or_default();
        parse_refac_interval(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// HiGHS `kSyntheticTickReinversionMinUpdateCount` (`highs/util/HFactorConst.h`): the
/// synthetic clock may call for a refactorization only after this many updates.
pub(super) const SYNTHETIC_CLOCK_MIN_UPDATES: usize = 50;

/// HiGHS's default `simplex_update_limit` (`highs/lp_data/HighsOptions.h`): the most
/// updates a factor takes under the synthetic clock, whatever the clock says.
pub(super) const SIMPLEX_UPDATE_LIMIT: usize = 5000;

/// `DISCOPT_LP_REFAC_SYNTHETIC_CLOCK` (#2705): decide when to refactorize from cost,
/// as HiGHS does, instead of after a fixed [`refac_interval_default`] updates.
///
/// HiGHS (`HEkk::updateFactor`, 1.15.1) refactorizes once the synthetic ticks of the
/// solves made since the last build (`total_synthetic_tick_`: the entering column's
/// FTRAN and the pivot row's BTRAN, plus the DSE FTRAN in the dual) reach the build's
/// own ticks (`build_synthetic_tick_`), after at least
/// [`SYNTHETIC_CLOCK_MIN_UPDATES`] updates, and at [`SIMPLEX_UPDATE_LIMIT`] updates in
/// any case. A fixed count fits no basis: near-triangular bases whose solves are cheap
/// refactorize far more often than they need to (piperout-d27's root LP spends ~7 of
/// 16 s refactorizing), and bases whose solves grow expensive quickly refactorize too
/// late. The ticks come from discopt's port of `HFactor` (`crate::lp::hfactor`), which
/// counts them exactly as HiGHS does, so the rule applies only on that route; the feral
/// and dense routes keep the fixed interval. With the clock on, the interval does not
/// apply on the `HFactor` route. A failed or refused update still refactorizes at once.
///
/// HiGHS also halves the update limit after a rank-deficient build that it recovers by
/// backtracking (`HEkk::getNonsingularInverse`); discopt's loops do not backtrack (a
/// singular build ends the warm solve), so that half of the rule has nothing to act on.
///
/// Default ON since 2026-12-20 (a faithful HiGHS component, §5 bar 2): cert-clean and
/// refactorizations 15,965 -> 2,220 on 57 MIPLIB LP relaxations (wall geomean 0.883).
/// It was first held OFF because on the Rust MILP route it cost swath1 its
/// certificate; the cause was the node bound, not the clock (any pivot-path change,
/// e.g. a fixed interval of 56, 64 or 100, lost swath1 too), and the basis-guided
/// projection retry (`DISCOPT_NS_PROJECT_BASIS`) fixed it. On that base: MIPLIB
/// population certified 21 -> 22, MIPLIB-38 32 -> 33, MINLP corpus 60 -> 60, no
/// soundness problem. The panels are in `docs/dev/performance-plan.md` §185 and the
/// flag audit row. On a random 1,184 of MINLPLib's 1,609 instances (#2792, §205) it is
/// neutral, and the certificates it moves are path variance.
///
/// Path-changing (the refactorization points reseed `x_B` and the duals exactly), so
/// read once per process. Unset / `1` / `on` uses the clock, `0` / `off` restores the
/// fixed interval; anything else is refused.
pub(super) fn refac_synthetic_clock() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_REFAC_SYNTHETIC_CLOCK").unwrap_or_default();
        parse_refac_synthetic_clock(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

fn parse_refac_synthetic_clock(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" => Ok(false),
        "" | "1" | "on" | "true" => Ok(true),
        t => Err(format!(
            "DISCOPT_LP_REFAC_SYNTHETIC_CLOCK={t:?}: use 1 (refactorize on HiGHS's \
             synthetic clock, the default) or 0 (every DISCOPT_LP_REFAC_INTERVAL updates)."
        )),
    }
}

/// Why a factor is due for a refactorization after an update (see
/// [`refac_synthetic_clock`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RefacDue {
    No,
    /// The fixed interval (`DISCOPT_LP_REFAC_INTERVAL`).
    Interval,
    /// The synthetic clock: the solve ticks since the build reached the build's.
    Clock,
    /// HiGHS's update limit under the synthetic clock.
    UpdateLimit,
}

/// The refactorization rule after `updates` updates of the current factor: HiGHS's
/// synthetic clock when `clock` is on and the factor keeps one (`HFactor` route), the
/// fixed `interval` otherwise.
pub(super) fn refac_due(
    lu: &super::linsolve::FeralLU,
    updates: usize,
    interval: usize,
    clock: bool,
) -> RefacDue {
    match lu.synthetic_clock().filter(|_| clock) {
        Some((charged, build)) => {
            if updates >= SIMPLEX_UPDATE_LIMIT {
                RefacDue::UpdateLimit
            } else if updates >= SYNTHETIC_CLOCK_MIN_UPDATES && charged >= build {
                RefacDue::Clock
            } else {
                RefacDue::No
            }
        }
        None if updates >= interval => RefacDue::Interval,
        None => RefacDue::No,
    }
}

/// `DISCOPT_LP_DUAL_REFRESH_AT_REFACTOR`: recompute `x_B` and the reduced costs
/// exactly only where the dual loop refactorizes (and at its other anchors: the
/// optimality confirmation, the unstable-pivot and pivot-trouble recoveries), not
/// also every 32 pivots in between. HiGHS recomputes the primal and dual values at
/// each `reinvert` and nowhere else. Default **on** (graduated 2026-12-03); `0`
/// restores the 32-pivot refresh; anything else is refused. Path-changing: the
/// incremental values between refactorizations drift for up to `refac_interval`
/// pivots instead of 32, so the choices made on them can differ. Optimality is
/// still declared only on an exact recompute.
///
/// Measured 2026-12-03: on neos-799711's LP relaxation 1,863 refreshes at 2.6 ms,
/// half of them the periodic ones; ON halves them (pivot loop 42.9 -> 40.7 s).
/// Graduation panels (OFF vs ON, Rust engine): 50 MIPLIB LP relaxations, statuses
/// and objectives agree on all 50 (within 1e-9), wall 0.999x; MIPLIB population
/// (112 readable, 20 s) 0 violations over 224 solves, certified 15 -> 16, bounds
/// 103 = 103; MINLP corpus (74 x 2, 20 s) 0 problems, certified 114 = 114. Cert-clean
/// and neutral; graduated as HiGHS's own recompute schedule (bar 2's clause for a
/// faithful reference-solver component). Read once per process.
pub(crate) fn dual_refresh_at_refactor() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_DUAL_REFRESH_AT_REFACTOR").unwrap_or_default();
        parse_refresh_at_refactor(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

fn parse_refresh_at_refactor(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "0" => Ok(false),
        "" | "1" => Ok(true),
        t => Err(format!(
            "DISCOPT_LP_DUAL_REFRESH_AT_REFACTOR={t:?}: use 1 / unset (refresh \
             only at refactorization) or 0 (also every 32 pivots)."
        )),
    }
}

/// The parse table behind [`refac_interval_default`]. Unrecognized input is
/// refused rather than defaulted, for the reason on [`parse_stall_patience`]: an
/// A/B arm whose value silently reads as the default makes the harness measure one
/// arm twice. Zero is refused too — it would refactorize on every pivot, which is
/// not a cap anyone means to ask for.
fn parse_refac_interval(raw: &str) -> Result<usize, String> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(48);
    }
    match t.parse::<usize>() {
        Ok(0) => Err("DISCOPT_LP_REFAC_INTERVAL=0 would refactorize on every \
                      pivot; use a positive interval (the default is 48)."
            .to_string()),
        Ok(n) => Ok(n),
        Err(_) => Err(format!(
            "DISCOPT_LP_REFAC_INTERVAL={t:?} is not a positive integer. \
             Use a positive update count, or leave it unset for the default 48."
        )),
    }
}

/// Default for [`SimplexOptions::dual_cost_perturb`], read once from
/// `DISCOPT_LP_DUAL_COST_PERTURB`: unset → [`COST_PERTURB_EPS`] (**on**),
/// `1`/`true`/`on` → the same, `0`/`false`/`off` → off, any finite float > 0 →
/// that relative size.
///
/// Read once per process for the reason on [`stall_patience_default`]: the
/// perturbation changes the pivot *path*, so flipping it mid-solve would make a
/// measurement incomparable with itself.
pub(super) fn cost_perturb_default() -> f64 {
    static EPS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    f64::from_bits(*EPS.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_DUAL_COST_PERTURB").unwrap_or_default();
        parse_cost_perturb(&raw)
            .unwrap_or_else(|e| panic!("{e}"))
            .to_bits()
    }))
}

/// Relative perturbation size behind the `=1` spelling of
/// `DISCOPT_LP_DUAL_COST_PERTURB`.
///
/// Measured over the four captured stall fixtures (`qplib2170`, `tspn12`,
/// `st_testgr3`, `nvs01`) at 1e-9 / 1e-7 / 1e-5 / 1e-3: 1e-5 is the only size that
/// drives `DualDegeneratePivots` to **0** on all four while keeping the clean-up
/// short. Too small and the ties survive rounding — at 1e-9 the `qplib2170`
/// clean-up costs 26 164 pivots, *worse* than the 17 794 of the unperturbed solve;
/// too large and the perturbed problem is a different LP whose optimum is far from
/// the true one (1e-3 costs 1920 perturbed pivots against 534 at 1e-5).
///
/// The `qplib2170` figures above predate #1229: its 17 794-pivot stall was free
/// basic columns being pivoted onto the ±1e20 sentinel in `select_leaving`, not
/// cost ties. After that fix it converges unperturbed in 613 pivots and perturbed
/// in 912, so it no longer argues for the perturbation; `tspn12` (1727 → 906) and
/// `st_testgr3` (216 → 47) still do.
const COST_PERTURB_EPS: f64 = 1e-5;

/// Consecutive degenerate dual pivots after which the warm loop is abandoned for
/// the cost-perturbed restart (#1013).
///
/// Derived from the 102-LP in-repo relaxation panel, not chosen: arming on every
/// warm solve saves 14 754 pivots across the panel and costs 640, but makes all
/// 100 comparable LPs pay for an attempt most of them do not need. Sweeping the
/// arming run over the base arm's `DualDegenerateRunMax`:
///
/// | arm at | LPs armed | pivots saved | pivots lost | net    |
/// |-------:|----------:|-------------:|------------:|-------:|
/// | 0 (always) |   100 |       14 754 |         640 | 14 114 |
/// | 32     |        27 |       14 584 |         429 | 14 155 |
/// | **64** |    **20** |   **14 581** |     **395** | **14 186** |
/// | 200    |        13 |       14 158 |         308 | 13 850 |
/// | 900    |         6 |       12 442 |         308 | 12 134 |
///
/// 64 is the net maximum: it keeps 99% of the pivots always-on arming saves while
/// 80 of the 100 LPs never leave the ordinary path. Well below the 902-pivot run
/// that the #1018 panel measured as the longest run on a *converging* warm loop,
/// because unlike that bail this arming does not abandon the LP — it re-solves it
/// with the ties broken, and falls back to the untouched path if that fails.
const PERTURB_ARM_RUN: usize = 64;

/// The parse table behind [`cost_perturb_default`]. Unrecognized input is refused
/// rather than defaulted, for the reason spelled out on [`parse_stall_patience`].
fn parse_cost_perturb(raw: &str) -> Result<f64, String> {
    match raw.trim() {
        "" | "1" | "true" | "True" | "on" | "ON" => Ok(COST_PERTURB_EPS),
        "0" | "false" | "False" | "off" | "OFF" => Ok(0.0),
        other => match other.parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
            _ => Err(format!(
                "DISCOPT_LP_DUAL_COST_PERTURB={other:?} is not a recognized value. \
                 Use 1/true/on (={COST_PERTURB_EPS:e}, the default), 0/false/off, \
                 or a finite positive float."
            )),
        },
    }
}

/// The parse table behind [`stall_patience_default`], split out so the accepted
/// and rejected spellings are testable without a process-global `OnceLock`.
///
/// An unrecognized value is an **error**, not a silent default. The house pattern
/// elsewhere in this engine (anything unrecognized reads as on) is harmless only
/// where a typo turns a feature *on* and shows up in the measurement. Here it once
/// cut the other way: while this flag was default-ON, a typo in an A/B harness's
/// *off* arm left the bail on and reported two identical arms as a clean "no
/// effect". Python's `str(False)` == `"False"` hits exactly this — it is neither
/// `"false"` nor a parseable integer. The flag is default-OFF again as of #1008,
/// but the loud refusal stays: it is CLAUDE.md §3, and it is what keeps the next
/// graduation panel from measuring one arm twice.
fn parse_stall_patience(raw: &str) -> Result<usize, String> {
    match raw.trim() {
        // Unset joins the *off* arm: the bail is opt-in until a panel gates on
        // bound retention, not only on speed.
        "" | "0" | "false" | "False" | "off" | "OFF" => Ok(0),
        "1" | "true" | "True" | "on" | "ON" => Ok(STALL_PATIENCE),
        other => match other.parse::<usize>() {
            Ok(n) if n >= 2 => Ok(n),
            _ => Err(format!(
                "DISCOPT_LP_DUAL_STALL_BAIL={other:?} is not a recognized value. \
                 Use 1/true/on (patience {STALL_PATIENCE}), 0/false/off (the \
                 default, disabled), or an integer >= 2 (explicit patience). A \
                 patience of 1 is rejected because it would bail on the first \
                 degenerate pivot; =1 means \"on\"."
            )),
        },
    }
}

/// Whether to emit the per-pivot dual trace (`DISCOPT_LP_DUAL_TRACE=1`).
///
/// One `DUALTRACE` line per pivot on stderr with the chosen pivot magnitude, the
/// primal and dual step lengths, and the ratio-test state — the instrument the
/// #1013 diagnosis runs on (`scratchpad/i1013/trace_report.py`). Off by default
/// and read once per process; when off the trace costs one relaxed load per pivot.
/// Diagnostic: `DISCOPT_LP_DUMP_UNCERTIFIED=<dir>` writes the first few warm dual
/// solves that ended in an uncertified Farkas ray as JSON (the `testdata` fixture
/// layout plus the ray `rho`), in the space the loop solved (scaled when the caller
/// scaled). For investigating why a ray fails certification; no effect when unset.
#[allow(clippy::too_many_arguments)]
fn dump_uncertified_lp(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    rho: &[f64],
    delta: f64,
    x_leave: f64,
    start_basic: &[usize],
    start_stat: &[i8],
) {
    static DIR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(dir) = DIR
        .get_or_init(|| std::env::var("DISCOPT_LP_DUMP_UNCERTIFIED").ok())
        .as_ref()
    else {
        return;
    };
    let k = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if k >= 8 {
        return;
    }
    let ray = format!(
        ", \"rho\": {}, \"delta\": {delta:e}, \"x_leave\": {x_leave:e}",
        json_floats(rho)
    );
    let json = lp_json(sp, m, n, c, l, u, b, start_basic, start_stat, &ray);
    let path = format!("{dir}/uncertified_{k}.json");
    if let Err(e) = std::fs::write(&path, json) {
        eprintln!("DISCOPT_LP_DUMP_UNCERTIFIED: could not write {path}: {e}");
    }
}

fn json_floats(v: &[f64]) -> String {
    let s: Vec<String> = v.iter().map(|x| format!("{x:e}")).collect();
    format!("[{}]", s.join(","))
}

/// An LP and a start basis as one JSON object (the `testdata` fixture layout), `extra`
/// appended verbatim.
#[allow(clippy::too_many_arguments)]
fn lp_json(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start_basic: &[usize],
    start_stat: &[i8],
    extra: &str,
) -> String {
    fn ints<T: ToString>(v: &[T]) -> String {
        let s: Vec<String> = v.iter().map(|x| x.to_string()).collect();
        format!("[{}]", s.join(","))
    }
    let (mut col_ptr, mut row_idx, mut vals) = (vec![0usize], Vec::new(), Vec::new());
    for j in 0..n {
        let (r, v) = sp.col(j);
        row_idx.extend_from_slice(r);
        vals.extend_from_slice(v);
        col_ptr.push(row_idx.len());
    }
    format!(
        "{{\"m\": {m}, \"n\": {n}, \"col_ptr\": {}, \"row_idx\": {}, \"vals\": {}, \"c\": {}, \
         \"l\": {}, \"u\": {}, \"b\": {}, \"basic_vars\": {}, \"col_status\": {}{extra}}}",
        ints(&col_ptr),
        ints(&row_idx),
        json_floats(&vals),
        json_floats(c),
        json_floats(l),
        json_floats(u),
        json_floats(b),
        ints(start_basic),
        ints(start_stat),
    )
}

/// Diagnostic: `DISCOPT_LP_DUMP_WARM=<dir>` writes warm dual solves, with their start
/// basis, as JSON (the layout of `DISCOPT_LP_DUMP_UNCERTIFIED`), so the LPs of a real
/// search can be replayed (`issue2795_milp_lp_replay.py`). Every
/// `DISCOPT_LP_DUMP_WARM_EVERY`-th solve (default 100) is written, at most 400; no
/// effect when unset. An unwritable directory panics: a capture must not read as empty.
#[allow(clippy::too_many_arguments)]
fn dump_warm_lp(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: &Basis,
    opts: &SimplexOptions,
    sol: &LpSolve,
) {
    static CONF: std::sync::OnceLock<Option<(String, usize)>> = std::sync::OnceLock::new();
    static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let conf = CONF.get_or_init(|| {
        let dir = std::env::var("DISCOPT_LP_DUMP_WARM").ok()?;
        let every = match std::env::var("DISCOPT_LP_DUMP_WARM_EVERY") {
            Err(_) => 100,
            Ok(v) => match v.trim().parse::<usize>() {
                Ok(k) if k > 0 => k,
                _ => panic!("DISCOPT_LP_DUMP_WARM_EVERY={v:?} is not a positive integer"),
            },
        };
        Some((dir, every))
    });
    let Some((dir, every)) = conf else {
        return;
    };
    let k = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !k.is_multiple_of(*every) || k / every >= 400 {
        return;
    }
    let extra = format!(
        ", \"iters\": {}, \"optimal\": {}, \"objective_bound\": {}",
        sol.iters,
        sol.status == LpStatus::Optimal,
        opts.objective_bound
            .map_or("null".into(), |v| format!("{v:e}")),
    );
    let json = lp_json(
        sp,
        m,
        n,
        c,
        l,
        u,
        b,
        &start.basic_vars,
        &start.col_status,
        &extra,
    );
    let path = format!("{dir}/warm_{k:07}.json");
    std::fs::write(&path, json).unwrap_or_else(|e| panic!("DISCOPT_LP_DUMP_WARM: {path}: {e}"));
}

/// HiGHS's `primal_feasibility_tolerance` default: the largest leaving-row violation
/// `DISCOPT_LP_DUAL_NOISE_ROWS` tolerates when nothing can repair it.
const NOISE_ROW_TOL: f64 = 1e-7;

#[cfg(test)]
thread_local! {
    /// Test override of [`noise_row_run`] (its environment read is once per process).
    static NOISE_ROW_RUN_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// `DISCOPT_LP_NOISE_ROW_RUN=<k>` (default 16; `0` examines every row on its own): after
/// `k` noise-level rows in a row that no column can repair and no ray proves, on one
/// basis, the dual loop leaves out every other row violated by at most
/// [`NOISE_ROW_TOL`] at once instead of paying a BTRAN, a PRICE and a certificate check
/// for each. HiGHS does not look at such rows at all (its primal feasibility tolerance
/// is above them). The result is within the tolerance the one-by-one rule already
/// accepts, and the bound taken from it is the Neumaier-Shcherbina bound on the duals.
/// Measured (#2795): 33,667 of the 45,421 dual iterations of maxcsp-geo50-20-d4-75-36's
/// search were such rows, about 120 per node LP, and all of them ended tolerated.
/// Garbage is refused.
fn noise_row_run() -> usize {
    #[cfg(test)]
    if let Some(k) = NOISE_ROW_RUN_TEST.with(|k| k.get()) {
        return k;
    }
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| match std::env::var("DISCOPT_LP_NOISE_ROW_RUN") {
        Err(_) => 16,
        Ok(v) => v
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("DISCOPT_LP_NOISE_ROW_RUN={v:?} is not a count")),
    })
}

/// Default for [`SimplexOptions::dual_noise_rows`] from `DISCOPT_LP_DUAL_NOISE_ROWS`
/// (default OFF): see the empty-ratio-test arm of the warm dual loop. Garbage is
/// refused.
/// Default for [`SimplexOptions::dual_perturb_first`] from
/// `DISCOPT_LP_DUAL_PERTURB_FIRST` (default OFF). Garbage is refused.
pub(super) fn perturb_first_default() -> bool {
    member_env("DISCOPT_LP_DUAL_PERTURB_FIRST").unwrap_or_else(crate::highs_config::lp_default)
}

/// Default for [`SimplexOptions::subtol_ladder`] from `DISCOPT_LP_SUBTOL_LADDER`
/// (default OFF): see `primal::subtol_suspects_matter`. Garbage is refused.
pub(super) fn subtol_ladder_default() -> bool {
    member_env("DISCOPT_LP_SUBTOL_LADDER").unwrap_or_else(crate::highs_config::lp_default)
}

/// Default for [`SimplexOptions::warm_flip_boxed`] from `DISCOPT_LP_WARM_FLIP_BOXED`
/// (default OFF; a member of `DISCOPT_HIGHS_CONFIG`). HiGHS corrects a warm start's
/// dual infeasibilities on boxed columns by flipping them to their other bound
/// (`HEkk` `correctDual`) instead of abandoning the basis; measured on p0201 under the
/// HiGHS configuration, all 162 rejected warm starts in 100 nodes had their dual
/// infeasibilities on boxed columns only (median |d_j| ~ 600), each one a primal
/// phase 1 (56 to the iteration limit). Garbage is refused.
/// A HiGHS-configuration member's own switch as set (`None` when unset), read once per
/// variable; garbage refused. An empty value counts as unset, as every other parser
/// here treats it: it used to read as `0`, so `DISCOPT_LP_DUAL_SPARSE_SOLVES=` silently
/// turned a default-ON feature off (review of #2220). The value is parsed before the
/// cache lock is taken, so a refused value panics without poisoning the mutex.
fn member_env(var: &'static str) -> Option<bool> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<&'static str, Option<bool>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = cache.lock().ok().and_then(|c| c.get(var).copied()) {
        return v;
    }
    let parsed = parse_member(var, std::env::var(var).ok().as_deref());
    if let Ok(mut c) = cache.lock() {
        c.entry(var).or_insert(parsed);
    }
    parsed
}

/// [`member_env`]'s parse table: `None` for unset or empty, garbage refused.
fn parse_member(var: &str, raw: Option<&str>) -> Option<bool> {
    let v = raw?.trim().to_ascii_lowercase();
    match v.as_str() {
        "" => None,
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        other => panic!("{var}={other:?} is not recognized (expected 1 or 0)"),
    }
}

/// The MILP engine's LP options: the HiGHS configuration's LP-level members follow
/// their own switch, else `DISCOPT_HIGHS_CONFIG` as the MILP engine reads it
/// (graduated default-ON), whatever `SimplexOptions::default()` gave the caller.
pub fn milp_lp_members(s: &mut SimplexOptions) {
    let on = crate::highs_config::enabled();
    s.dual_noise_rows = member_env("DISCOPT_LP_DUAL_NOISE_ROWS").unwrap_or(on);
    s.dual_perturb_first = member_env("DISCOPT_LP_DUAL_PERTURB_FIRST").unwrap_or(on);
    s.subtol_ladder = member_env("DISCOPT_LP_SUBTOL_LADDER").unwrap_or(on);
    s.warm_flip_boxed = member_env("DISCOPT_LP_WARM_FLIP_BOXED").unwrap_or(on);
    s.dual_phase1 = member_env("DISCOPT_LP_DUAL_PHASE1").unwrap_or(on);
    s.dual_iter_limit_exit = member_env("DISCOPT_LP_DUAL_ITER_LIMIT_EXIT").unwrap_or(on);
    s.skip_uncertified_retry = member_env("DISCOPT_LP_SKIP_UNCERTIFIED_RETRY").unwrap_or(true);
}

/// The cost-perturbation timing of the native spatial kernel's node LPs (#2430):
/// [`SimplexOptions::dual_perturb_first`] from `DISCOPT_KERNEL_PERTURB_FIRST`
/// (default OFF), with `DISCOPT_LP_DUAL_PERTURB_FIRST`, when set, still deciding.
///
/// The kernel's node LPs are dual degenerate in the way the MILP engine's are: on
/// orth_d3m6's presolved kernel spec (#2430, 1,500 deterministic nodes) 115k of 294k
/// dual pivots raise no dual objective, and 1,628 of 3,693 warm solves reach the
/// 64-pivot degenerate run that arms the #1013 perturbation only after the fact.
/// Perturbing from the first pivot, as HiGHS does by default, takes degenerate pivots
/// to 5.8k and node-LP time 18.9 -> 11.6 s at the same node count and bound;
/// orth_d4m6_pl (3,000 nodes) 20.0 -> 17.1 s. Verdict-neutral by construction (the
/// answer is always the true-cost clean-up), but the optimal vertex the tree branches
/// on can differ, so it is gated. Held OFF: its panel is cert-clean but loses on the orth
/// class through numerical trouble on the perturbed path (performance-plan section 128).
pub fn kernel_perturb_first_default() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *F.get_or_init(|| match std::env::var("DISCOPT_KERNEL_PERTURB_FIRST") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "no" | "off" => false,
            "1" | "true" | "yes" | "on" => true,
            other => panic!("DISCOPT_KERNEL_PERTURB_FIRST={other:?} is not recognized"),
        },
    });
    member_env("DISCOPT_LP_DUAL_PERTURB_FIRST").unwrap_or(on)
}

/// Whether the native spatial kernel's warm node LPs start dual steepest-edge pricing
/// from exact weights (#2430). Default: no, they start from Devex (unit) weights;
/// `DISCOPT_KERNEL_DEVEX_WARM=0` restores the exact start (HiGHS's rule, the general
/// LP default); `DISCOPT_LP_DUAL_DSE_EXACT_START`, when set, still decides.
///
/// HiGHS computes exact weights for a non-logical start and then keeps them across
/// bound changes, recomputing only when the matrix changes. In the kernel the matrix
/// changes at every node (envelope coefficients follow the box), so the weights cannot
/// be carried (the exact-key `DISCOPT_LP_DUAL_DSE_CARRY` hits 2 of 3,679 solves on
/// orth_d3m6) and every warm solve pays `m` BTRANs: 21% of node-LP time on orth_d3m6's
/// kernel spec (715 rows, 1.4 ms a solve). Devex warm starts, 1,500 / 3,000
/// deterministic nodes: orth_d3m6 node-LP 18.9 -> 12.7 s (dual pivots +8%),
/// orth_d4m6_pl 19.8 -> 12.9 s. Pricing only: verdicts and safe bounds are unchanged,
/// the tree path differs. Panel (134 instances, 30 s): cert-clean, 114 -> 114, SGM
/// wall 0.985; the cost is ex1233, about 1% lower bound at 30-50 s from unit weights'
/// ill-conditioned row choices (pivot-trouble refactors 33 -> 779). Performance-plan
/// section 130.
pub fn kernel_dse_exact_start() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let devex_warm = *F.get_or_init(|| match std::env::var("DISCOPT_KERNEL_DEVEX_WARM") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => false,
            "" | "1" | "true" | "yes" | "on" => true,
            other => panic!("DISCOPT_KERNEL_DEVEX_WARM={other:?} is not recognized"),
        },
    });
    dual_dse_exact_start_env().unwrap_or(!devex_warm)
}

/// Default for [`SimplexOptions::dual_phase1`] outside the MILP engine.
pub(super) fn dual_phase1_default() -> bool {
    member_env("DISCOPT_LP_DUAL_PHASE1").unwrap_or_else(crate::highs_config::lp_default)
}

/// Default for [`SimplexOptions::dual_iter_limit_exit`] outside the MILP engine.
pub(super) fn dual_iter_limit_exit_default() -> bool {
    member_env("DISCOPT_LP_DUAL_ITER_LIMIT_EXIT").unwrap_or_else(crate::highs_config::lp_default)
}

pub(super) fn warm_flip_boxed_default() -> bool {
    member_env("DISCOPT_LP_WARM_FLIP_BOXED").unwrap_or_else(crate::highs_config::lp_default)
}

pub(super) fn noise_rows_default() -> bool {
    member_env("DISCOPT_LP_DUAL_NOISE_ROWS").unwrap_or_else(crate::highs_config::lp_default)
}

/// Sparse-in/sparse-out basis solves in the dual pivot loop (default on;
/// `DISCOPT_LP_DUAL_SPARSE_SOLVES=0` restores the dense solves). The pivot row
/// `ρ = eᵣᵀB⁻¹`, the entering column `B⁻¹A_q` and the bound-flip correction go
/// through feral's hypersparse solves (`FeralLU::{btran,ftran}_sparse`), which
/// read only the right-hand side's nonzeros and visit only the rows the answer
/// can reach, and the Devex and `x_B` updates walk the solve's support instead
/// of all `m` rows. Measured on piperout-d27 (m = 17 470): btran of a unit
/// vector 0.197 -> 0.0079 ms, ftran of a column 0.082 -> 0.024 ms
/// (`highs-mip-replacement-plan.md` §8.8). Kept as an opt-out so the two
/// routes can be A/B'd: feral does not promise the sparse solves are
/// bit-identical to the dense ones (they were on every entry compared).
/// `DISCOPT_LP_DUAL_DSE`: dual steepest-edge pricing (HiGHS's default dual pricing)
/// from starts whose exact weights are free, i.e. the slack basis of a cold root
/// solve; Devex otherwise. Measured 2026-11-15 on the nine population rows without a
/// root bound: our Devex root LPs take 1.5-5.4x HiGHS's iterations (neos-799711
/// 78,939 vs 14,614, reblock420 21,504 vs 5,134). Changes the pivot path only.
/// Unset or empty: `choose` (the default). `=0` restores Devex; garbage is refused.
///
/// **Graduated 2026-12-02 with `DISCOPT_LP_DUAL_DSE_EXACT_START`** (owner's call under
/// bar 2's clause for a faithful reference-solver component): HiGHS's default dual
/// pricing, less the weight carry (`DISCOPT_LP_DUAL_DSE_CARRY`, default off, see there).
/// Rows and panels in `docs/dev/flag-retirement-audit.md`.
///
/// `DISCOPT_LP_DUAL_DSE=choose` is HiGHS's default strategy
/// (`simplex_dual_edge_weight_strategy = choose`): DSE as above, plus the switch to Devex
/// for the rest of the solve when DSE stops paying for itself (`dse_switch.rs`). `=1`
/// is HiGHS's `steepest edge` strategy, DSE with no switch.
pub(super) fn dual_dse_enabled() -> bool {
    dual_dse_mode() != DseMode::Off
}

/// `DISCOPT_LP_DUAL_DSE_EXACT_START`: with DSE on, a start that is not all-logical
/// gets HiGHS's treatment (`HEkkDual::solve`) instead of Devex: exact weights, one
/// BTRAN per row, unless the start is near optimal (then Devex, as HiGHS). Default ON
/// (graduated 2026-12-02 with `DISCOPT_LP_DUAL_DSE`; see there); `=0` opts out, garbage
/// is refused. Without carried weights this pays the
/// BTRANs on every warm re-solve, where HiGHS keeps its weights across bound changes
/// (`HEkk::updateStatus`, `kNewBounds`) and recomputes only after new rows.
pub(super) fn dual_dse_exact_start_enabled() -> bool {
    dual_dse_exact_start_env().unwrap_or(true)
}

/// `DISCOPT_LP_DUAL_DSE_EXACT_START` as set, `None` when unset.
fn dual_dse_exact_start_env() -> Option<bool> {
    static F: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_LP_DUAL_DSE_EXACT_START") {
        Err(_) => None,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => Some(true),
            "0" | "false" | "no" | "off" => Some(false),
            other => panic!("DISCOPT_LP_DUAL_DSE_EXACT_START={other:?} is not recognized"),
        },
    })
}

/// `DISCOPT_LP_DUAL_DSE_CARRY`: with exact DSE starts on, an exact-weight start whose
/// basis matrix is bit-identical to the one an earlier optimal DSE solve ended on reuses
/// that solve's final weights instead of computing them (one BTRAN per row). HiGHS keeps
/// its weights across bound changes (`HEkk::updateStatus`, `kNewBounds`) and recomputes
/// only after the matrix changes. The weights ride on the returned optimal `Basis`
/// (`Basis::dse`), so a warm start reuses them exactly when the basis it is handed came
/// from that solve: a child warm-started from its parent's basis, a strong-branching
/// probe or re-solve from the node's basis. Default ON since 2026-12-21 (graduated with the #2674 bundle, performance-plan section 193);
/// `=0` opts out. Garbage is
/// refused. See `DseCarry`.
///
/// Deterministic since #2674: the weights used to live in a thread-local cache, so a
/// solve's pivot path followed the history of LP solves on its thread, i.e. the rayon
/// scheduler and the clock (measured 2026-12-02 on `test_1940`'s ex1264 lift race: 20
/// of 30 trees differed with that cache on, 0 of 20 off). Carried on the basis, a hit
/// depends on the tree alone. Measured 2026-12-20 on edgecross20-040 (Rust engine, 30 s):
/// the carried weights agree with a fresh exact computation to three decimals in log
/// ratio on all 158 hits checked; exact-weight time 6.2 -> 1.2 s, node-LP time per dual
/// iteration 0.35 -> 0.26 ms.
pub(super) fn dual_dse_carry_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_LP_DUAL_DSE_CARRY") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!("DISCOPT_LP_DUAL_DSE_CARRY={other:?} is not recognized"),
        },
    })
}

/// Final dual steepest-edge weights of recent optimal solves, for
/// `DISCOPT_LP_DUAL_DSE_CARRY`.
///
/// A DSE weight `w_i = ||e_iᵀB⁻¹||²` is a function of the basis matrix `B` alone, and
/// belongs to the basic column in slot `i` (reordering the slots permutes the rows of
/// `B⁻¹` with them). So a solve that starts from a basis whose matrix is the one an
/// earlier solve in the same `DseCarryScope` ended on -- a strong-branching probe or a
/// re-solve warm-started from the node's optimal basis, where only bounds changed -- can
/// take that solve's final weights, matched by basic column, instead of `m` BTRANs.
///
/// Rows whose own slack (any singleton column) is basic may differ (#2795). For such a
/// column `s` in row `r`, `B⁻¹B = I` gives `(B⁻¹)_{ir} = 0` for every other slot `i`, so
/// adding or deleting the row with its slack changes no other weight. The rest of `B`, its
/// core, is fingerprinted as a whole (each entry's column index and value bits), and each
/// singleton's row on its own: a matching core makes the core weights valid, a matching row
/// that singleton's, and a singleton in a row the carry does not know is left to the
/// caller. The weights are the ones the updates left (HiGHS carries its updated weights the
/// same way). Weights only rank leaving rows: a stale or colliding entry could make pricing
/// worse, never a verdict or a certificate wrong.
pub(super) struct DseCarry;

/// The fingerprints of a basis matrix (see [`DseCarry`]).
pub(super) struct DseSignature {
    core: u64,
    /// By slot: the row fingerprint of a basic singleton, 0 for a core column.
    row: Vec<u64>,
}

impl DseCarry {
    /// SplitMix64's finalizer.
    fn mix(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Fingerprint the matrix of `basis`. Sums of mixed entries, so neither the slot order
    /// nor the row numbers matter.
    pub(super) fn sign(sp: &SparseCols, m: usize, basis: &[usize]) -> DseSignature {
        let mut rows = vec![0u64; m];
        let mut covered = vec![false; m];
        for &j in basis {
            let (ri, va) = sp.col(j);
            if let [r] = *ri {
                covered[r] = true;
            } else {
                let id = Self::mix(j as u64);
                for (&r, v) in ri.iter().zip(va) {
                    rows[r] = rows[r].wrapping_add(Self::mix(id ^ v.to_bits()));
                }
            }
        }
        let core = (0..m)
            .filter(|&r| !covered[r])
            .fold(0u64, |h, r| h.wrapping_add(Self::mix(rows[r])));
        let row = basis
            .iter()
            .map(|&j| match sp.col(j) {
                ([r], [v]) => Self::mix(rows[*r] ^ v.to_bits()) | 1,
                _ => 0,
            })
            .collect();
        DseSignature { core, row }
    }

    /// The weights `gamma` (by slot) of `basis`, with its fingerprints, to ride on the
    /// returned optimal basis.
    #[cfg(test)]
    pub(super) fn store(
        sp: &SparseCols,
        basis: &[usize],
        gamma: &[f64],
    ) -> std::sync::Arc<DseWeights> {
        Self::store_with(sp, basis, Some(gamma), None)
    }

    /// As [`Self::store`], with the weights optional and the solve's final
    /// factorization (`SimplexOptions::dual_lu_carry`) alongside; `None` when there
    /// is neither. The factorization is taken over, not copied: the solve is returning.
    pub(super) fn store_opt(
        sp: &SparseCols,
        basis: &[usize],
        gamma: Option<&[f64]>,
        lu: Option<(FeralLU, usize)>,
    ) -> Option<std::sync::Arc<DseWeights>> {
        (gamma.is_some() || lu.is_some()).then(|| Self::store_with(sp, basis, gamma, lu))
    }

    fn store_with(
        sp: &SparseCols,
        basis: &[usize],
        gamma: Option<&[f64]>,
        lu: Option<(FeralLU, usize)>,
    ) -> std::sync::Arc<DseWeights> {
        let sig = Self::sign(sp, basis.len(), basis);
        let mut w: Vec<(usize, f64, u64)> = match gamma {
            Some(g) => (0..basis.len())
                .map(|s| (basis[s], g[s], sig.row[s]))
                .collect(),
            None => Vec::new(),
        };
        w.sort_unstable_by_key(|e| e.0);
        if gamma.is_some() {
            crate::profile::incr(crate::profile::Ctr::DualDseCarryStores);
        }
        let lu = lu.map(|(lu, updates)| crate::lp::basis::CarriedLu {
            basis: basis.to_vec(),
            bmat: basis_matrix_bits(sp, basis),
            lu,
            updates,
        });
        std::sync::Arc::new(DseWeights {
            core: sig.core,
            w,
            lu,
        })
    }

    /// `sol` with `carry` attached to its basis (unchanged when `carry` is `None`).
    pub(super) fn attach(carry: Option<std::sync::Arc<DseWeights>>, mut sol: LpSolve) -> LpSolve {
        if carry.is_some() {
            sol.basis.dse = carry;
        }
        sol
    }

    /// Fill `gamma` (by slot) from `carry` and return the slots it says nothing about:
    /// basic singletons of rows it does not know. `None` if there is no carry or the
    /// core differs, and `gamma` is then unspecified.
    pub(super) fn load(
        carry: Option<&DseWeights>,
        sig: &DseSignature,
        basis: &[usize],
        gamma: &mut [f64],
    ) -> Option<Vec<usize>> {
        let c = carry.filter(|c| !c.w.is_empty() && c.core == sig.core)?;
        let mut missing = Vec::new();
        for (slot, &j) in basis.iter().enumerate() {
            let known = c.w.binary_search_by_key(&j, |e| e.0).ok().map(|i| c.w[i]);
            match known.filter(|e| e.2 == sig.row[slot]) {
                Some(e) => gamma[slot] = e.1,
                None if sig.row[slot] != 0 => missing.push(slot),
                None => return None,
            }
        }
        Some(missing)
    }
}

/// `DISCOPT_LP_DUAL_DSE_CARRY_ROWS` (#2795): carried steepest-edge weights survive rows
/// being added or deleted with their slacks basic ([`DseCarry`]): every appended or dropped
/// cut. Only a new row's weight is computed (one BTRAN), where any change of the matrix
/// used to cost one per row; on a row permutation of edgecross20-040 that was 263 starts
/// of 4,600 BTRANs in 28 s. HiGHS recomputes them all. The weights are the ones a
/// recomputation gives, up to the drift of their updates; they rank leaving rows and
/// decide nothing else. Applies from [`DSE_CARRY_ROWS_MIN`] rows. Default ON (panel:
/// performance-plan section 206); `=0` carries weights only between identical matrices.
/// Garbage is refused.
pub(crate) fn dual_dse_carry_rows_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_LP_DUAL_DSE_CARRY_ROWS") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!("DISCOPT_LP_DUAL_DSE_CARRY_ROWS={other:?} is not recognized"),
        },
    })
}

/// The rows an LP needs before its weights are carried across a change of rows
/// ([`dual_dse_carry_rows_enabled`]). Computing them afresh costs one BTRAN per row: 0.15 s
/// at 5,000 rows, a millisecond or two at 300, where there is little to save and HiGHS's
/// way is kept. Carried weights equal recomputed ones up to rounding, but they break the
/// ties of a degenerate LP differently: `enlight_hard` (300 rows) certified in 33 of 40
/// runs with the carry and 37 without. performance-plan section 206.
const DSE_CARRY_ROWS_MIN: usize = 500;

/// Whether an LP of `m` rows keeps its weights across a change of rows.
fn dual_dse_carry_rows(m: usize) -> bool {
    m >= DSE_CARRY_ROWS_MIN && dual_dse_carry_rows_enabled()
}

/// The weights of a basis whose rows were deleted together with their basic slacks, under
/// the new column numbers ([`dual_dse_carry_rows_enabled`]; `None` when it is off).
pub(crate) fn dse_after_row_deletion(
    basis: &Basis,
    map: impl Fn(usize) -> Option<usize>,
) -> Option<std::sync::Arc<DseWeights>> {
    let w = basis.dse.as_ref()?;
    dual_dse_carry_rows(basis.basic_vars.len()).then(|| w.remap(map))
}

/// The basis matrix of `basis` on `sp`, entry for entry: per basic column (in slot
/// order) its length, then `(row, value bits)` of each entry.
fn basis_matrix_bits(sp: &SparseCols, basis: &[usize]) -> Vec<(usize, u64)> {
    let mut out = Vec::new();
    for &j in basis {
        let (rows, vals) = sp.col(j);
        out.push((rows.len(), 0));
        out.extend(rows.iter().zip(vals).map(|(&r, v)| (r, v.to_bits())));
    }
    out
}

/// Whether `bmat` ([`basis_matrix_bits`]) is the basis matrix of `basis` on `sp`.
fn basis_matrix_eq(bmat: &[(usize, u64)], sp: &SparseCols, basis: &[usize]) -> bool {
    let mut it = bmat.iter();
    for &j in basis {
        let (rows, vals) = sp.col(j);
        if it.next() != Some(&(rows.len(), 0)) {
            return false;
        }
        for (&r, v) in rows.iter().zip(vals) {
            if it.next() != Some(&(r, v.to_bits())) {
                return false;
            }
        }
    }
    it.next().is_none()
}

#[cfg(test)]
thread_local! {
    /// Carried-factorization starts on this thread (a test proves its comparison used them).
    pub(crate) static LU_CARRY_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The factorization `carry` holds when `basis` on `sp` is exactly its basis (the same
/// columns in the same slots, the matrix entry for entry), with its update count.
fn lu_carry_load(
    carry: Option<&DseWeights>,
    sp: &SparseCols,
    basis: &[usize],
) -> Option<(FeralLU, usize)> {
    let e = carry?.lu.as_ref()?;
    (e.basis.as_slice() == basis && basis_matrix_eq(&e.bmat, sp, basis))
        .then(|| (e.lu.clone(), e.updates))
}

/// Whether the DSE-to-Devex switch is armed (`DISCOPT_LP_DUAL_DSE=choose`).
pub(super) fn dual_dse_switch_enabled() -> bool {
    dual_dse_mode() == DseMode::Choose
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DseMode {
    Off,
    On,
    Choose,
}

fn dual_dse_mode() -> DseMode {
    static F: std::sync::OnceLock<DseMode> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_LP_DUAL_DSE") {
        Err(_) => DseMode::Choose,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => DseMode::On,
            "choose" | "" => DseMode::Choose,
            "0" | "false" | "no" | "off" => DseMode::Off,
            other => panic!("DISCOPT_LP_DUAL_DSE={other:?} is not recognized"),
        },
    })
}

pub(super) fn sparse_solves_enabled() -> bool {
    member_env("DISCOPT_LP_DUAL_SPARSE_SOLVES").unwrap_or(true)
}

/// `DISCOPT_LP_PERTURB_PRIMAL_CLEANUP`: clean up a cost-perturbed dual optimum with a
/// warm primal phase 2 before the dual route (see `cost_perturbed_warm_solve`).
/// Changes the pivot path and possibly which optimal vertex is returned, never the
/// LP optimum or a verdict. **Default ON** since 2026-12-03 (`=0` opts out; garbage is
/// refused). HiGHS cleans up a perturbed optimum the same way
/// (`HEkkDual::solve`, `kSolvePhaseOptimalCleanup` -> primal).
///
/// Why: the dual-loop clean-up stalls in dual degeneracy on the MILP root cut loop's
/// warm re-solves (a 22.5k-pivot zero-step run on drayage-25-32). Root time with it
/// (20 s, Rust engine): mkc1 16.4 -> 0.37 s, drayage-25-32 18.6 -> 4.9 s,
/// neos-827175 no bound -> certified in 11.8 s.
///
/// History: graduated 2026-11-15 and returned to OFF the same day because
/// portfol_roundlot (OA, `test_1263_recertification_gap`) lost its certificate with it
/// on. That no longer reproduces at `cc8857c` (after the HFactor port and DSE): with
/// it on, `optimal` in 13.6 / 13.5 / 12.8 s, off 24.4 / 25.4 / 24.3 s (120 s limit,
/// three runs each). The cause of the 2026-11-15 loss was not identified.
/// Graduation panels (2026-12-03, `cc8857c`, 20 s, arms interleaved): MIPLIB
/// population (112 readable of 120) 0 problems over 224 solves, certified 14 -> 15
/// (+neos-827175, none lost), bounds better/worse 23/15, incumbents 13/18, wall
/// geomean 0.991 (n 14); MINLP corpus (74 instances, 2 reps) 0 problems, 267
/// incumbent checks, certified 114 = 114.
pub(super) fn perturb_primal_cleanup_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(
        || match std::env::var("DISCOPT_LP_PERTURB_PRIMAL_CLEANUP") {
            Err(_) => true,
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" | "" => true,
                "0" | "false" | "no" | "off" => false,
                other => panic!("DISCOPT_LP_PERTURB_PRIMAL_CLEANUP={other:?} is not recognized"),
            },
        },
    )
}

fn dual_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DISCOPT_LP_DUAL_TRACE").is_some())
}

/// Re-optimize `min cᵀx s.t. A x = b, l ≤ x ≤ u` from a warm `start` basis via
/// the dual simplex, falling back to a cold solve on any difficulty.
///
/// Like [`solve_lp`](super::solve_lp), an ill-scaled matrix is equilibrated
/// first so the basis factorization stays well-conditioned, and the scaled
/// solution is mapped back. The warm-start basis is scaling-invariant (a column
/// is basic or not regardless of its scale) and the factors come from `A` alone,
/// so the basis a child inherits from its parent stays valid across the tree.
pub fn solve_lp_warm(lp: &LpView<'_>, b: &[f64], start: &Basis, opts: &SimplexOptions) -> LpSolve {
    match ScaledLp::maybe_new(lp, b) {
        Some(scaled) => {
            let view = scaled.view();
            let mut sol = solve_lp_warm_scaled(&view, scaled.b(), start, opts);
            scaled.unscale_x(&mut sol.x);
            // Map the certificate vectors back to the original space too (see the
            // matching note in `primal::solve_lp`): the duals/Farkas ray are in
            // scaled coordinates and must align with the unscaled A/b the caller
            // checks against.
            scaled.unscale_dual(&mut sol.dual);
            scaled.unscale_ray(&mut sol.ray);
            // #1935: the scaled audit can pass a point the original LP refuses.
            if sol.status == LpStatus::Optimal {
                let cols = SparseCols::from_dense(lp.a, lp.m, lp.n);
                if optimal_fails_original_audit(&sol, &cols, lp.m, lp.n, b, lp.l, lp.u) {
                    let alt = solve_lp_warm_scaled(lp, b, start, opts);
                    return if retry_decided(&alt) {
                        alt
                    } else {
                        downgrade_false_optimal(sol)
                    };
                }
            }
            sol
        }
        None => solve_lp_warm_scaled(lp, b, start, opts),
    }
}

/// Sparse-native warm LP solve from a CSC matrix: equilibrate (sparse factors +
/// in-place scaling, `O(nnz)`), warm dual-simplex re-optimize from `start` (or
/// cold-solve when absent / the basis is unusable), then map the solution and
/// certificates back through the scaling. The whole path avoids materializing the
/// dense `m×n` matrix that [`solve_lp_warm`] builds via `from_dense` — the lifted
/// relaxations are ~0.3% dense, so this is the difference between scanning 54M
/// entries and touching ~19k per solve. `start` is `(col_status, basic_vars)`.
#[allow(clippy::too_many_arguments)]
pub fn solve_lp_warm_csc(
    sp: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: Option<&Basis>,
    opts: &SimplexOptions,
) -> LpSolve {
    if start.is_none() && super::primal::huge_bound_relax_enabled() {
        if let Some(sol) = solve_huge_box_relaxed(&sp, m, n, c, l, u, b, opts) {
            return sol;
        }
    }
    let original = logical_dual_rescue_enabled().then(|| sp.clone());
    let sol = solve_lp_warm_csc_counted(sp, m, n, c, l, u, b, start, opts);
    match original {
        Some(orig) => logical_dual_rescue(sol, &orig, m, n, c, l, u, b, opts),
        None => sol,
    }
}

/// `DISCOPT_LP_LOGICAL_DUAL_RESCUE` (#2212, **default ON** since its panel; `=0` opts out):
/// when a solve
/// through a public engine entry ([`solve_lp_warm_csc`],
/// [`super::primal::solve_lp_cols_scaled`]) ends `Numerical`, re-solve the ORIGINAL LP
/// with the dual simplex from the all-logical basis (HiGHS's start; the #2163 stage,
/// [`super::scaled_problem::logical_basis_dual_csc`]), accepting only a certificate
/// checked on the original data. Until now only two callers carried this as their own
/// retry (the MILP driver's `ScaledProblem`, the spatial kernel's slack retry); every
/// other engine caller got the `Numerical`. Entry experiment
/// (`entry_2212_logical_basis_dual_on_pinned_fixtures`): on the 7 pinned fixtures the
/// engine decides 2 and this stage 6, all matching HiGHS (the `cstr` #2142 fixture
/// stays undecided). Fires only on `Numerical`, so a decided LP takes exactly its old
/// path; `IterLimit` is left alone (it can be the caller's deadline).
///
/// **Graduated 2026-11-08** (§5 panel, `issue2115_graduation_panel.py`, in-repo
/// corpus, 74 instances, 30 s, arms interleaved; data
/// `docs/dev/data/2212-logical-dual-rescue/`): 794 checks; certified 55 -> 55 with
/// `ex14_1_7` gained (30.4 s uncertified -> 5.3 s certified); 2 bounds tighter, 0
/// looser; nodes -5 %, wall -3 % (-5.5 % where it fired); the stage decided 609 LPs on
/// 11 instances. The one violation (`cvxnonsep_nsig30` certified OFF, not ON) had 0
/// attempts in both arms -- identical code -- and missed its 30 s limit at load 5.2;
/// re-run 3x at low load it certifies in both arms every time. Failed attempts cost
/// little (worst `nvs09`, 25 attempts, +1.5 s).
pub(crate) fn logical_dual_rescue_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_LOGICAL_DUAL_RESCUE").unwrap_or_default();
        parse_logical_dual_rescue(&raw)
    })
}

/// The parse table behind [`logical_dual_rescue_enabled`]; garbage is refused.
fn parse_logical_dual_rescue(raw: &str) -> bool {
    match raw.trim() {
        "0" | "false" | "off" => false,
        "" | "1" | "true" | "on" => true,
        other => panic!(
            "DISCOPT_LP_LOGICAL_DUAL_RESCUE={other:?} is not a recognized value; use 1/on or \
             0/off"
        ),
    }
}

thread_local! {
    static IN_LOGICAL_RESCUE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Apply the [`logical_dual_rescue_enabled`] stage to `sol` (a solve of the LP whose
/// ORIGINAL, unscaled matrix is `original`). Never re-entered: the stage's own solve
/// cannot trigger it again.
#[allow(clippy::too_many_arguments)]
pub(crate) fn logical_dual_rescue(
    sol: LpSolve,
    original: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> LpSolve {
    if sol.status != LpStatus::Numerical || IN_LOGICAL_RESCUE.with(|f| f.get()) {
        return sol;
    }
    crate::profile::incr(crate::profile::Ctr::LpLogicalRescueAttempts);
    IN_LOGICAL_RESCUE.with(|f| f.set(true));
    let alt = super::scaled_problem::logical_basis_dual_csc(original, m, n, c, l, u, b, opts);
    IN_LOGICAL_RESCUE.with(|f| f.set(false));
    match alt {
        Some(a) => {
            crate::profile::incr(crate::profile::Ctr::LpLogicalRescueDecided);
            a
        }
        None => sol,
    }
}

/// A finite bound at or past this magnitude is a **huge** bound (#2125).
///
/// Derived, not tuned: the simplex parks a nonbasic column at its bound `v`, so the
/// residual `b − Σ A_j x_j` it solves against carries `A_ij·v` terms whose own
/// rounding is `~ε·|v|`. Once that passes the final audit's absolute `1e-6`
/// ([`AUDIT_FEAS`](super::primal::AUDIT_FEAS)), a single cancellation of such a term
/// can fail the audit by itself: `1e-6 / ε ≈ 4.5e9`, rounded up to a decade.
const HUGE_BOUND: f64 = 1e10;

/// Most relax-and-verify rounds [`solve_huge_box_relaxed`] runs before handing the
/// LP to the ordinary solve. Each round restores at least one huge side, so the
/// loop terminates anyway; this caps the cost of an LP whose huge bounds are active
/// one at a time.
const HUGE_BOX_ROUNDS: usize = 4;

/// Cold-solve an LP with **huge-but-finite** bounds as a relaxation that drops
/// them, keeping only an answer that provably holds for the original box (#2125).
///
/// **The defect.** A cold solve starts every column nonbasic at a bound — at
/// `l_j = −1e17` for a column boxed `[−1e17, 5]`. Phase 1 then works on residuals
/// and basic values of magnitude `~1e17`, and the column's eventual move to a
/// moderate value cancels them, leaving absolute error `~ε·1e17 ≈ 10` in every
/// basic it touched. The basis handed to phase 2 is off its box by that much, and
/// the audit (correctly) refuses: `Numerical`, on bounded feasible LPs HiGHS
/// solves, from `~1e16` on a 200×260 GDP M-value LP and on seeded random LPs alike.
/// The bound was never active; the same LP with that side open (`±inf`) solves.
///
/// **The fix, and why it is sound.** Drop every huge side to the `INF` sentinel and
/// solve that relaxation `R`. The original feasible set is a subset of `R`'s, so:
///
/// * `R` **infeasible** ⇒ the original is infeasible, and `R`'s Farkas ray proves
///   it for the original too (its box-maximum of `(Aᵀy)ᵀz` over the *smaller*
///   original box can only be lower).
/// * `R` **optimal at a point inside the original box** ⇒ that point is optimal for
///   the original: feasible for it, and no feasible point of it beats `R`'s
///   optimum. The duals carry over (a dropped side contributes no reduced-cost
///   sign condition that the original's box would not also satisfy). Inside the
///   box is tested EXACTLY (`l_j ≤ x_j ≤ u_j`, no tolerance) on every relaxed
///   side, and every column whose BOTH sides were dropped must be basic: a free
///   nonbasic sits at `0`, which is not a vertex of the original and would be
///   exported as "at lower bound" in the basis.
///
/// Anything else (the point leaves the box on a relaxed side, `R` is unbounded
/// along one, `R` breaks down) restores the offending sides — those the point
/// violates, or along which the unbounded ray moves — and re-solves. When no
/// relaxed side remains the LP being solved IS the original, and its answer is
/// returned as is. When a round restores nothing, or the round cap is hit, the
/// original LP is solved unchanged (with the same dual cleanup). So this can change how
/// an LP with a huge bound is solved, never what is certified: every returned
/// verdict is either the original LP's own or one that implies it.
///
/// Every solve here goes through [`cold_with_dual_cleanup`]. LPs with no finite
/// side at or past [`HUGE_BOUND`] return `None` at once, without a clone. That is
/// most, not all, of the in-repo corpus: measured on the 74 `minlplib_nl`
/// instances at a 20 s budget, 6 reach this path (`4stufen`, `beuster`,
/// `ex14_1_7`, `nvs05`, `nvs06`, `nvs21`; 76 armed solves, 46 decided here, 30
/// handed to the original), all through relaxation-lifted columns — none of them
/// declares a bound that large itself. On those six every `solve_huge_active_fixed`
/// attempt declined (measured: 0 decided), and node counts and certified objectives
/// were unchanged; the bounds of `beuster` and `4stufen` at a 3-node budget moved
/// (17742 vs 6352, 19947 vs 20712), both below their reference objectives.
#[allow(clippy::too_many_arguments)]
fn solve_huge_box_relaxed(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    let huge = |v: f64| v.abs() >= HUGE_BOUND && v.abs() < INF;
    // Sides currently dropped.
    let mut lo_open: Vec<bool> = l.iter().map(|&v| huge(v)).collect();
    let mut hi_open: Vec<bool> = u.iter().map(|&v| huge(v)).collect();
    if !lo_open.iter().chain(hi_open.iter()).any(|&o| o) {
        return None;
    }
    crate::profile::incr(crate::profile::Ctr::HugeBoxRelaxArmed);
    for _ in 0..HUGE_BOX_ROUNDS {
        let lr: Vec<f64> = (0..n)
            .map(|j| if lo_open[j] { -INF } else { l[j] })
            .collect();
        let ur: Vec<f64> = (0..n)
            .map(|j| if hi_open[j] { INF } else { u[j] })
            .collect();
        let sol = cold_with_dual_cleanup(sp, m, n, c, &lr, &ur, b, opts);
        let mut restored = false;
        match sol.status {
            LpStatus::Infeasible => {
                crate::profile::incr(crate::profile::Ctr::HugeBoxRelaxDecided);
                return Some(sol);
            }
            LpStatus::Optimal if sol.x.len() == n => {
                for j in 0..n {
                    let xj = sol.x[j];
                    if lo_open[j] && (xj.is_nan() || xj < l[j]) {
                        lo_open[j] = false;
                        restored = true;
                    }
                    if hi_open[j] && (xj.is_nan() || xj > u[j]) {
                        hi_open[j] = false;
                        restored = true;
                    }
                    // A column the relaxation made FREE (a dropped side, the other
                    // dropped or already open) that ends nonbasic sits at 0: not a
                    // vertex of the original box. Restore the nearer finite side.
                    let made_free = (lo_open[j] || hi_open[j]) && lr[j] <= -INF && ur[j] >= INF;
                    if made_free && sol.basis.col_status.get(j) != Some(&BASIC) {
                        if lo_open[j] && (!hi_open[j] || l[j].abs() <= u[j].abs()) {
                            lo_open[j] = false;
                        } else {
                            hi_open[j] = false;
                        }
                        restored = true;
                    }
                }
                if !restored {
                    // Audit the accepted point against the ORIGINAL LP here rather
                    // than trusting the route that produced it: a warm path that
                    // skips the audit is how #1287's infeasible model came back
                    // `feasible` (see `cold_with_dual_cleanup`). A refused point
                    // decides nothing; the original LP is solved below.
                    if !super::primal::point_passes_original_audit(&sol.x, sp, m, n, b, l, u) {
                        break;
                    }
                    crate::profile::incr(crate::profile::Ctr::HugeBoxRelaxDecided);
                    return Some(sol);
                }
            }
            LpStatus::Unbounded if sol.ray.len() == n => {
                for j in 0..n {
                    if hi_open[j] && sol.ray[j] > 0.0 {
                        hi_open[j] = false;
                        restored = true;
                    }
                    if lo_open[j] && sol.ray[j] < 0.0 {
                        lo_open[j] = false;
                        restored = true;
                    }
                }
            }
            _ => {}
        }
        if !restored {
            break;
        }
        if !lo_open.iter().chain(hi_open.iter()).any(|&o| o) {
            // Every huge side is back: the next solve is the original LP.
            break;
        }
    }
    if let Some(sol) = solve_huge_active_fixed(sp, m, n, c, l, u, b, opts) {
        crate::profile::incr(crate::profile::Ctr::HugeBoxRelaxDecided);
        return Some(sol);
    }
    crate::profile::incr(crate::profile::Ctr::HugeBoxRelaxFellBack);
    Some(cold_with_dual_cleanup(sp, m, n, c, l, u, b, opts))
}

/// Neumaier-compensated sum of `terms` (#2125: rows mixing `~1e19` and `O(1)`).
fn compensated_sum(terms: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    for t in terms {
        let s = sum + t;
        comp += if sum.abs() >= t.abs() {
            (sum - s) + t
        } else {
            (t - s) + sum
        };
        sum = s;
    }
    sum + comp
}

/// Solve an LP whose huge bound is **active** at the optimum by fixing that column
/// at its bound and removing the rows it makes slack, then certify the result for
/// the original LP from duals (#2125).
///
/// **The defect.** With `x_j` at `u = 1e19`, every `≤` row it touches carries a
/// slack basic at `~|a·u|`. Pivoting with those magnitudes in the basis leaves
/// `~ε·1e20` of absolute error in the moderate basics: refined and unrefined `x_B`
/// of one basis differ by `~3e3` (measured), the basis handed back is off its box,
/// and every route in [`solve_huge_box_relaxed`] ends `Numerical`.
///
/// **The construction.** A probe with each huge side clamped to `±HUGE_BOUND`
/// (a restriction, numerically safe) names the candidates: columns that end at a
/// clamp, fixed at their ORIGINAL huge bound. Each row they touch that has a
/// cost-free singleton column (its slack) is removed together with that column.
/// The remaining LP has the candidates' contribution moved to its right-hand side
/// (compensated) and every other huge side opened, as in the relaxation rounds.
///
/// **Why an `Optimal` is a certificate for the original.** The reassembled point
/// `x` (candidates at their bounds, each removed slack recomputed from its row) is
/// checked against the ORIGINAL LP by the engine's own audit, and every opened side
/// is checked exactly. The duals `y` of the reduced LP, extended with `0` on the
/// removed rows, are then dual feasible for the original on every column except
/// the fixed ones: a kept column's reduced cost is unchanged (the removed rows
/// carry `y = 0`), a removed slack has cost `0` and is basic, and a column whose
/// side was opened is held to the same conditions under a smaller box. So it only
/// remains to check the fixed columns' reduced costs `d_j = c_j − A_jᵀy`, which
/// must have the sign their bound needs (`≤ 0` at an upper, `≥ 0` at a lower) by a
/// clear margin. With complementary slackness (removed rows slack with `y = 0`,
/// fixed columns at their bound) the pair is optimal. Any check that fails returns
/// `None`, and the caller solves the original LP unchanged.
#[allow(clippy::too_many_arguments)]
fn solve_huge_active_fixed(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    let huge = |v: f64| v.abs() >= HUGE_BOUND && v.abs() < INF;
    // Clamp only an OUTWARD huge side (a huge-negative lower, a huge-positive
    // upper); a huge side pointing inward cannot be clamped to a smaller box.
    let mut lp = l.to_vec();
    let mut up = u.to_vec();
    for j in 0..n {
        if huge(l[j]) {
            if l[j] >= 0.0 {
                return None;
            }
            lp[j] = -HUGE_BOUND;
        }
        if huge(u[j]) {
            if u[j] <= 0.0 {
                return None;
            }
            up[j] = HUGE_BOUND;
        }
    }
    crate::profile::incr(crate::profile::Ctr::HugeBoxFixActiveAttempts);
    let probe = cold_with_dual_cleanup(sp, m, n, c, &lp, &up, b, opts);
    if probe.status != LpStatus::Optimal || probe.x.len() != n {
        return None;
    }
    // Candidates, with the bound each is fixed at. `fixed_upper[j]` says which side.
    let at_clamp = |x: f64, side: f64| (x - side).abs() <= 1e-9 * HUGE_BOUND;
    let mut fixed: Vec<Option<bool>> = vec![None; n];
    for j in 0..n {
        if huge(u[j]) && at_clamp(probe.x[j], HUGE_BOUND) {
            fixed[j] = Some(true);
        } else if huge(l[j]) && at_clamp(probe.x[j], -HUGE_BOUND) {
            fixed[j] = Some(false);
        }
    }
    if fixed.iter().all(|f| f.is_none()) {
        return None;
    }
    let fixed_val = |j: usize| match fixed[j] {
        Some(true) => u[j],
        Some(false) => l[j],
        None => unreachable!(),
    };
    // Rows touched by a fixed column, and each one's cost-free singleton absorber.
    let mut touched = vec![false; m];
    for j in (0..n).filter(|&j| fixed[j].is_some()) {
        for &i in sp.col(j).0 {
            touched[i] = true;
        }
    }
    let mut absorber: Vec<Option<usize>> = vec![None; m];
    for j in 0..n {
        let (rows, vals) = sp.col(j);
        if fixed[j].is_none() && rows.len() == 1 && vals[0] != 0.0 && c[j] == 0.0 {
            let i = rows[0];
            if touched[i] && absorber[i].is_none() {
                absorber[i] = Some(j);
            }
        }
    }
    let dropped: Vec<bool> = (0..m).map(|i| absorber[i].is_some()).collect();
    let is_absorber = {
        let mut v = vec![false; n];
        for j in absorber.iter().flatten() {
            v[*j] = true;
        }
        v
    };
    // Reduced LP: kept rows / kept columns, renumbered.
    let mut row_new = vec![usize::MAX; m];
    let mut m2 = 0usize;
    for i in 0..m {
        if !dropped[i] {
            row_new[i] = m2;
            m2 += 1;
        }
    }
    if m2 == 0 {
        return None;
    }
    let kept: Vec<usize> = (0..n)
        .filter(|&j| fixed[j].is_none() && !is_absorber[j])
        .collect();
    let n2 = kept.len();
    let (mut ptr, mut idx, mut val) = (vec![0usize], Vec::new(), Vec::new());
    for &j in &kept {
        let (rows, vals) = sp.col(j);
        for (k, &i) in rows.iter().enumerate() {
            if !dropped[i] {
                idx.push(row_new[i]);
                val.push(vals[k]);
            }
        }
        ptr.push(idx.len());
    }
    let sp2 = SparseCols::from_csc(ptr, idx, val);
    // b' = b − Σ_F a_ij v_j on the kept rows, compensated.
    let mut terms: Vec<Vec<f64>> = (0..m)
        .filter(|&i| !dropped[i])
        .map(|i| vec![b[i]])
        .collect();
    for j in (0..n).filter(|&j| fixed[j].is_some()) {
        let v = fixed_val(j);
        let (rows, vals) = sp.col(j);
        for (k, &i) in rows.iter().enumerate() {
            if !dropped[i] {
                terms[row_new[i]].push(-vals[k] * v);
            }
        }
    }
    let b2: Vec<f64> = terms
        .into_iter()
        .map(|t| compensated_sum(t.into_iter()))
        .collect();
    let c2: Vec<f64> = kept.iter().map(|&j| c[j]).collect();
    let l2: Vec<f64> = kept
        .iter()
        .map(|&j| if huge(l[j]) { -INF } else { l[j] })
        .collect();
    let u2: Vec<f64> = kept
        .iter()
        .map(|&j| if huge(u[j]) { INF } else { u[j] })
        .collect();
    let sol2 = cold_with_dual_cleanup(&sp2, m2, n2, &c2, &l2, &u2, &b2, opts);
    if sol2.status != LpStatus::Optimal
        || sol2.x.len() != n2
        || sol2.dual.len() != m2
        || sol2.basis.basic_vars.len() != m2
    {
        return None;
    }
    // Reassemble x in the original space.
    let mut x = vec![0.0f64; n];
    for j in (0..n).filter(|&j| fixed[j].is_some()) {
        x[j] = fixed_val(j);
    }
    for (k, &j) in kept.iter().enumerate() {
        let xj = sol2.x[k];
        // An opened side must hold exactly; a column the opening made free must be
        // basic (a free nonbasic sits at 0, which is no vertex of the original).
        if (huge(l[j]) && (xj.is_nan() || xj < l[j])) || (huge(u[j]) && (xj.is_nan() || xj > u[j]))
        {
            return None;
        }
        if l2[k] <= -INF
            && u2[k] >= INF
            && (huge(l[j]) || huge(u[j]))
            && sol2.basis.col_status.get(k) != Some(&BASIC)
        {
            return None;
        }
        x[j] = xj;
    }
    // Removed slacks, from their rows: s = (b_i − Σ_{k≠s} a_ik x_k) / a_s.
    let mut row_terms: Vec<Vec<f64>> = vec![Vec::new(); m];
    for j in (0..n).filter(|&j| !is_absorber[j]) {
        let (rows, vals) = sp.col(j);
        for (k, &i) in rows.iter().enumerate() {
            if dropped[i] {
                row_terms[i].push(-vals[k] * x[j]);
            }
        }
    }
    for i in (0..m).filter(|&i| dropped[i]) {
        let s = absorber[i].unwrap();
        let a_s = sp.col(s).1[0];
        let rest = compensated_sum(std::iter::once(b[i]).chain(row_terms[i].iter().copied()));
        x[s] = rest / a_s;
    }
    if !super::primal::point_passes_original_audit(&x, sp, m, n, b, l, u) {
        return None;
    }
    // Duals: the reduced LP's on kept rows, 0 on removed ones. The fixed columns'
    // reduced costs must carry their bound's sign by a clear margin.
    let mut y = vec![0.0f64; m];
    for i in (0..m).filter(|&i| !dropped[i]) {
        y[i] = sol2.dual[row_new[i]];
    }
    for j in (0..n).filter(|&j| fixed[j].is_some()) {
        let (dot, mag, _) = sp.dot_with_magnitude(j, &y);
        let d = c[j] - dot;
        let margin = 1e-7 * (1.0 + c[j].abs() + mag);
        let ok = if fixed[j] == Some(true) {
            d < -margin
        } else {
            d > margin
        };
        if !ok {
            return None;
        }
    }
    // A basis of the original: the reduced LP's (mapped back), every removed slack
    // basic in its own row, the fixed columns nonbasic at their bound.
    let mut col_status = vec![AT_LOWER; n];
    for j in (0..n).filter(|&j| fixed[j].is_some()) {
        col_status[j] = if fixed[j] == Some(true) {
            AT_UPPER
        } else {
            AT_LOWER
        };
    }
    for (k, &j) in kept.iter().enumerate() {
        col_status[j] = sol2.basis.col_status[k];
    }
    let mut basic_vars: Vec<usize> = sol2.basis.basic_vars.iter().map(|&k| kept[k]).collect();
    for s in absorber.iter().flatten() {
        col_status[*s] = BASIC;
        basic_vars.push(*s);
    }
    let obj = compensated_sum((0..n).map(|j| c[j] * x[j]));
    crate::profile::incr(crate::profile::Ctr::HugeBoxFixActiveDecided);
    Some(LpSolve {
        status: LpStatus::Optimal,
        x,
        obj,
        basis: Basis {
            dse: None,
            col_status,
            basic_vars,
        },
        iters: probe.iters + sol2.iters,
        dual: y,
        ray: Vec::new(),
        obj_bound_exit: false,
    })
}

/// Cold-solve, and when that ends `Numerical` with a full basis, re-optimize that
/// basis with the warm DUAL simplex (#2125). Used only on LPs carrying a huge side.
///
/// A primal phase 2 that pivots on `x_B` drifted by `~ε·|huge|` can stop at a basis
/// whose reduced costs are optimal but whose *fresh* `x_B` is off its box — the
/// final audit rightly refuses it (measured on the #2125 fixture at `u = 1e17`: a
/// `[−5, 5]` basic at `6.07`, the same after a refined re-solve, so the basis, not
/// the last solve, is infeasible). Such a basis is dual feasible, which is exactly
/// the dual simplex's starting condition, and the warm start re-derives `x_B` from
/// scratch instead of inheriting the drift.
///
/// **Only an `Optimal` that passes the ORIGINAL-LP audit here is accepted.** This
/// used to say "the warm solve runs its own audit" and accept any decided warm
/// verdict. That was false (retracted, CLAUDE.md §11): the warm dual re-optimize
/// never runs `audit_feasibility`, and on an LP that `Scaling::from_sparse`
/// declines (unit coefficients) nothing in the warm path audits its point at all.
/// Measured on #1287's infeasible default-box model (`x ≥ 3.5`,
/// `x + y + w − z ≤ 1`, `y + w ≥ −1`): the warm solve from the cold `Numerical`
/// basis returned `Optimal` at `y = 9.999e19, w = −9.999e19`, a point whose row 0 is
/// off by `2.5`, and this cleanup handed it to the MILP layer as an incumbent
/// (`feasible` on an infeasible model). A warm `Infeasible` / `Unbounded` carries
/// no certificate this function can check, so it is not accepted either: the cold
/// `Numerical` stands.
#[allow(clippy::too_many_arguments)]
fn cold_with_dual_cleanup(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> LpSolve {
    let sol = solve_lp_warm_csc_counted(sp.clone(), m, n, c, l, u, b, None, opts);
    if sol.status != LpStatus::Numerical || sol.basis.basic_vars.len() != m {
        return sol;
    }
    crate::profile::incr(crate::profile::Ctr::HugeBoxDualCleanupAttempts);
    let warm = solve_lp_warm_csc_counted(sp.clone(), m, n, c, l, u, b, Some(&sol.basis), opts);
    if warm.status == LpStatus::Optimal
        && super::primal::point_passes_original_audit(&warm.x, sp, m, n, b, l, u)
    {
        crate::profile::incr(crate::profile::Ctr::HugeBoxDualCleanupRescues);
        return warm;
    }
    sol
}

/// The #2236 clean-up (`DISCOPT_LP_PRIMAL_DUAL_CLEANUP`, see
/// [`super::primal::primal_dual_cleanup_enabled`]): `sol` is a cold primal solve of
/// this LP that the final audit refused on a bounds excursion. Re-optimize it warm
/// with the dual simplex from `sol`'s own basis and return that answer only when it is
/// `Optimal`, its point passes the audit on `sp`, and its value is certified by weak
/// duality on the same data; otherwise return `sol` unchanged.
///
/// Only the prepared-dual path runs: a basis the dual will not prepare is declined
/// here rather than handed to the primal-warm / cold fallback, which would re-run
/// the solve that just failed. The warm dual's own deep fallback may still cold-solve;
/// [`super::primal::IN_PRIMAL_DUAL_CLEANUP`] keeps that solve from cleaning up again.
#[allow(clippy::too_many_arguments)]
pub(super) fn bounds_refusal_dual_cleanup(
    sol: LpSolve,
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> LpSolve {
    use super::primal::IN_PRIMAL_DUAL_CLEANUP;
    crate::profile::incr(crate::profile::Ctr::PrimalDualCleanupAttempts);
    if sol.basis.basic_vars.len() != m || sol.basis.col_status.len() != n {
        crate::profile::incr(crate::profile::Ctr::PrimalDualCleanupPrepRefused);
        return sol;
    }
    let Some(p) = PreparedDual::prepare_cols(sp, m, n, c, l, u, &sol.basis, opts) else {
        crate::profile::incr(crate::profile::Ctr::PrimalDualCleanupPrepRefused);
        return sol;
    };
    let outer = IN_PRIMAL_DUAL_CLEANUP.replace(true);
    let mut warm = warm_dual_armed(&p, sp, m, n, c, l, u, b, &sol.basis, opts);
    IN_PRIMAL_DUAL_CLEANUP.set(outer);
    // Point AND value, both on this solve's data, as the #2212 logical-dual rescue
    // accepts (PR #2196 review item 2, PR #2256 review): the clean-up turns a
    // `Numerical` into `Optimal` for every caller of `solve_lp_cols`, some of which
    // read `obj` as a bound without NS verification, so the warm dual's own optimality
    // claim is checked by weak duality rather than taken on faith.
    let point_ok = warm.status == LpStatus::Optimal
        && super::primal::point_passes_original_audit(&warm.x, sp, m, n, b, l, u);
    if point_ok {
        let obj_x: f64 = warm.x.iter().zip(c).map(|(xj, cj)| xj * cj).sum();
        let certified = if super::primal::dual_value_certifies_cols(
            &warm.dual, sp, n, m, c, b, l, u, obj_x, 1e-6,
        ) {
            true
        } else if projected_value_certifies(&warm.dual, sp, m, n, c, b, l, u, obj_x, 1e-6) {
            crate::profile::incr(crate::profile::Ctr::PrimalDualCleanupProjectedAccepts);
            true
        } else {
            false
        };
        if !certified {
            crate::profile::incr(crate::profile::Ctr::PrimalDualCleanupValueRejected);
            return sol;
        }
        crate::profile::incr(crate::profile::Ctr::PrimalDualCleanupRescues);
        warm.iters += sol.iters;
        return warm;
    }
    sol
}

/// #2236: whether the duals `y` prove the value `obj` of `min cᵀx, A x = b, l ≤ x ≤ u`
/// after projecting them onto `{a_jᵀy = c_j}` for the open columns whose reduced cost
/// is rounding noise (`project::project_dual_closed`, the MILP driver's
/// `DISCOPT_NS_PROJECT` rung). [`super::primal::dual_value_certifies_cols`] puts the
/// weak-duality bound at `−∞` as soon as a free column's reduced cost cannot be shown
/// to vanish, which a dual that is exact in real arithmetic still fails in floating
/// point. The enclosed Neumaier–Shcherbina bound is rigorous for every dual in the
/// enclosure, so `obj − g ≤ rel_tol·(1 + |obj|)` with `obj` attained by an audited
/// point proves `obj` optimal to the same tolerance the unprojected check uses. A
/// projection that does not verify certifies nothing.
#[allow(clippy::too_many_arguments)]
fn projected_value_certifies(
    y: &[f64],
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    b: &[f64],
    l: &[f64],
    u: &[f64],
    obj: f64,
    rel_tol: f64,
) -> bool {
    use super::project::{ns_bound_enclosed, project_dual_closed};
    if y.len() != m || !obj.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return false;
    }
    let Ok(pd) = project_dual_closed(y, c, sp, m, n, l, |j| u[j] >= INF) else {
        return false;
    };
    match ns_bound_enclosed(&pd, c, sp, m, n, b, l, u) {
        Some(g) if g.is_finite() => obj - g <= rel_tol * (1.0 + obj.abs()),
        _ => false,
    }
}

/// [`solve_lp_warm_csc`] without the #2125 huge-box relaxation: the solve plus
/// its terminal-verdict count.
///
/// This was the #671 hardened retry (`DISCOPT_LP_FACTORIZATION_HARDENING`, default
/// OFF): on a `Numerical`/`IterLimit` verdict, re-solve once under
/// `PerturbToEps` + double-double refinement. Retired by #2211 with its
/// measurements recorded in `docs/dev/flag-retirement-audit.md`: it did not rescue
/// hda (#671, the class it was built for), and #2212 reports it deciding 0 of 10
/// captured nous1 node LPs. The primitive, [`super::linsolve::FeralLU::with_singular_perturb`],
/// stays, with its tests in `regularized_lu.rs`.
#[allow(clippy::too_many_arguments)]
fn solve_lp_warm_csc_counted(
    sp: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: Option<&Basis>,
    opts: &SimplexOptions,
) -> LpSolve {
    let sol = solve_lp_warm_csc_inner(sp, m, n, c, l, u, b, start, opts);
    warm_verdict(sol.status);
    sol
}

/// Count the warm path's terminal verdict (#956 follow-through instrumentation).
#[inline]
fn warm_verdict(status: LpStatus) {
    crate::profile::incr(match status {
        LpStatus::Optimal => crate::profile::Ctr::WarmVerdictOptimal,
        LpStatus::Infeasible => crate::profile::Ctr::WarmVerdictInfeasible,
        LpStatus::Numerical => crate::profile::Ctr::WarmVerdictNumerical,
        LpStatus::IterLimit => crate::profile::Ctr::WarmVerdictIterLimit,
        LpStatus::Unbounded => crate::profile::Ctr::WarmVerdictUnbounded,
    });
}

/// The body of [`solve_lp_warm_csc`] (scaling + warm/cold solve + the #649 unscaled
/// retry), split from the verdict count in [`solve_lp_warm_csc_counted`].
#[allow(clippy::too_many_arguments)]
fn solve_lp_warm_csc_inner(
    mut sp: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: Option<&Basis>,
    opts: &SimplexOptions,
) -> LpSolve {
    match Scaling::from_sparse(&sp, m, n) {
        Some(scaling) => {
            scaling.scale_cols(&mut sp);
            let c_s = scaling.scale_c(c);
            let b_s = scaling.scale_b(b);
            let l_s = scaling.scale_lower(l);
            let u_s = scaling.scale_upper(u);
            let mut sol = solve_csc_core(&sp, m, n, &c_s, &l_s, &u_s, &b_s, start, opts);
            // Map x and the dual/Farkas/primal-ray certificates back to the
            // original space (see the matching note in `solve_lp_warm`).
            scaling.unscale_x(&mut sol.x);
            scaling.unscale_dual(&mut sol.dual);
            scaling.unscale_ray(&mut sol.ray);
            // #649: geometric-mean (pow2) equilibration is a heuristic — on some
            // LPs it is counterproductive. On an already-equilibrated lifted
            // relaxation with a wide *residual* range (bchoco06's root: scaled
            // range 3.3e8, still coupled) the scaled optimum unscales just past the
            // feasibility audit and returns `Numerical` (or the scaled search
            // stalls to `IterLimit`), while the UNSCALED cold solve of the identical
            // LP is clean (bchoco06: unscaled → Optimal obj −1.0, matching HiGHS;
            // scaled → Numerical). Since neither scaling nor no-scaling dominates
            // (scaling is *needed* on the issue-#170 degenerate LPs), keep
            // scaling-first and, only when it yields a bound-losing verdict, retry
            // on the exactly-reconstructed unscaled matrix and prefer that resolved
            // answer. Sound: the unscaled solve carries its own feasibility audit,
            // so a returned Optimal/Infeasible/Unbounded is genuine — we never
            // accept a scaled point the audit rejected, only recover a bound the
            // scaling lost. No allocation on the success path (the common case).
            if matches!(sol.status, LpStatus::Numerical | LpStatus::IterLimit) {
                scaling.unscale_cols(&mut sp); // exact pow2 → original matrix
                let alt = solve_csc_core(&sp, m, n, c, l, u, b, start, opts);
                if matches!(
                    alt.status,
                    LpStatus::Optimal | LpStatus::Infeasible | LpStatus::Unbounded
                ) {
                    return alt;
                }
                return sol;
            }
            // #1935: the scaled audit can pass a point the original LP refuses
            // (`optimal_fails_original_audit`). Same recovery as #649 above: retry on
            // the exactly-reconstructed unscaled matrix, whose own audit runs in
            // original units; if that decides nothing either, refuse the point.
            if sol.status == LpStatus::Optimal {
                scaling.unscale_cols(&mut sp); // exact pow2 → original matrix
                if optimal_fails_original_audit(&sol, &sp, m, n, b, l, u) {
                    let alt = solve_csc_core(&sp, m, n, c, l, u, b, start, opts);
                    return if retry_decided(&alt) {
                        alt
                    } else {
                        downgrade_false_optimal(sol)
                    };
                }
            }
            sol
        }
        None => solve_csc_core(&sp, m, n, c, l, u, b, start, opts),
    }
}

/// Warm dual re-optimization with the #1013 perturbed restart armed by a stall.
///
/// The cost perturbation is armed by the degeneracy signal, not applied to every
/// warm solve: the ordinary loop runs first with the degenerate-run bail set to
/// [`PERTURB_ARM_RUN`], so an LP that converges without a long degenerate run
/// returns from here having paid nothing at all, and only one that stalls goes on
/// to the perturbed restart. Anything the restart cannot finish falls through to
/// the unmodified [`PreparedDual::reoptimize`], so the mechanism can change how
/// many pivots a solve takes but never what it certifies.
///
/// Every warm entry point routes through here. The B&B driver's per-node path is
/// [`solve_lp_warm_scaled_csc`], NOT the CSC entry — wiring only the latter left
/// the mechanism unreachable from an actual solve (`DualCostPerturbAttempts` = 0
/// through a 307-node solve whose longest degenerate run was 4870) while a
/// tree-level panel reported 16/16 identical results and read as a pass. That is
/// the CLAUDE.md §6 failure mode: the probe measured nothing.
#[allow(clippy::too_many_arguments)]
fn warm_dual_armed(
    p: &PreparedDual<'_>,
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    basis: &Basis,
    opts: &SimplexOptions,
) -> LpSolve {
    let sol = warm_dual_armed_inner(p, sp, m, n, c, l, u, b, basis, opts);
    dump_warm_lp(sp, m, n, c, l, u, b, basis, opts, &sol);
    repair_subtol_dual_optimum(sol, sp, m, n, c, l, u, b, opts)
}

/// Re-check a warm DUAL `Optimal` for sub-`tol` reduced costs that can still move
/// the objective ([`super::primal::subtol_candidates`]) and, when one may, finish
/// the solve with a primal phase 2 from that basis (#1595).
///
/// The dual loop holds dual feasibility only to the absolute `tol`, so it can stop
/// at a primal-feasible vertex whose wrong-signed, sub-`tol` reduced cost is real:
/// `|d_j| < tol` on a column with a lot of room (or none bounding it) moves the
/// objective by far more than any tolerance — the state the cold primal used to
/// certify on the #1595 witness, publishing `0` for an LP whose minimum is `-1`.
/// The candidate filter here only bounds each column's step by its own box; the
/// primal warm re-solve from the (primal-feasible) terminal basis measures the
/// true ratio-test step (`Simplex::subtol_entering` in `primal.rs`) and pivots only when it is
/// worth more than the objective floor. When it takes no pivot the dual's own
/// result is returned untouched, so the hand-off is bound-neutral wherever nothing
/// is wrong. A hand-off that does not return `Optimal` turns the solve
/// `Numerical` — the caller then falls back — and never claims the optimum.
#[allow(clippy::too_many_arguments)]
fn repair_subtol_dual_optimum(
    sol: LpSolve,
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> LpSolve {
    if !opts.subtol_repair {
        return sol;
    }
    if sol.status != LpStatus::Optimal
        || sol.dual.len() != m
        || sol.basis.col_status.len() != n
        || !sol.obj.is_finite()
    {
        return sol;
    }
    let floor = super::primal::subtol_impact_floor(sol.obj);
    let (cands, suspects) =
        super::primal::subtol_scan(sp, n, c, l, u, &sol.basis.col_status, &sol.dual, floor);
    // #1953: a suspect (set aside only by the noise test) also hands off when the
    // NS bound from these duals leaves the vertex uncertified; the primal then
    // settles it with refined duals.
    if cands.is_empty()
        && (suspects.is_empty()
            || !super::primal::subtol_suspects_matter(
                sp,
                m,
                n,
                c,
                l,
                u,
                b,
                &sol.dual,
                sol.obj,
                floor,
                opts.subtol_ladder,
            ))
    {
        return sol;
    }
    crate::profile::incr(crate::profile::Ctr::WarmSubtolRepair);
    let fixed = solve_lp_cols_warm(sp.clone(), m, n, c, l, u, b, &sol.basis, opts);
    if fixed.status == LpStatus::Optimal && fixed.iters == 0 {
        // The primal measured every candidate's actual step and took no pivot:
        // the dual's vertex is optimal at the objective tolerance. Return the
        // dual's own result so this path is bound-neutral when nothing is wrong.
        crate::profile::incr(crate::profile::Ctr::WarmSubtolRepairNoop);
        return sol;
    }
    if fixed.status == LpStatus::Optimal {
        let mut fixed = fixed;
        fixed.iters = fixed.iters.saturating_add(sol.iters);
        return fixed;
    }
    crate::profile::incr(crate::profile::Ctr::WarmSubtolRepairFailed);
    LpSolve {
        status: LpStatus::Numerical,
        dual: Vec::new(),
        ..sol
    }
}

#[allow(clippy::too_many_arguments)]
fn warm_dual_armed_inner(
    p: &PreparedDual<'_>,
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    basis: &Basis,
    opts: &SimplexOptions,
) -> LpSolve {
    if opts.dual_cost_perturb > 0.0 && opts.dual_perturb_first {
        // HiGHS perturbs the costs of every dual solve up front rather than after a
        // degenerate run is seen (`HEkkDual` cost perturbation); the clean-up on the
        // true costs keeps the verdict exactly the unperturbed one's
        // (`cost_perturbed_warm_solve`).
        crate::profile::incr(crate::profile::Ctr::DualWarmSolves);
        if let Some(sol) = cost_perturbed_warm_solve(sp, m, n, c, l, u, b, basis, opts, Some(p)) {
            return sol;
        }
        return p.reoptimize(l, u, b, opts);
    }
    if opts.dual_cost_perturb > 0.0 {
        let mut probe = opts.clone();
        probe.dual_stall_patience = match opts.dual_stall_patience {
            0 => PERTURB_ARM_RUN,
            set => set.min(PERTURB_ARM_RUN),
        };
        // Counted here as well as in `reoptimize`: a warm dual solve ran, and a
        // harness that gates on `DualWarmSolves >= 1` to prove it measured
        // anything (CLAUDE.md §6) must see it. A solve that falls through to
        // `reoptimize` below therefore counts twice — correctly: two warm dual
        // loops really did run on it.
        crate::profile::incr(crate::profile::Ctr::DualWarmSolves);
        let mut banked = Vec::new();
        if let Some(sol) = p.run_dual(p.lu.clone(), l, u, b, &probe, &mut banked) {
            return sol;
        }
        if let Some(sol) = cost_perturbed_warm_solve(sp, m, n, c, l, u, b, basis, opts, None) {
            return sol;
        }
    }
    p.reoptimize(l, u, b, opts)
}

/// The #1013 cost-perturbed warm start: solve the LP once with ties among the
/// nonbasic reduced costs broken by a tiny cost perturbation, then re-solve on the
/// **true** costs from the basis that lands on.
///
/// Returns `Some` only when the clean-up solve — the one carrying the true `c` —
/// returns `Optimal`. That solve is an ordinary call into the same engine on the
/// caller's own data, so the point, objective, basis and duals it produces are
/// exactly what the unperturbed path would have had to certify; the perturbation
/// only chose where the search started. Every other outcome returns `None` and the
/// caller runs the unperturbed path, so this can change a solve's pivot count but
/// never its verdict. Statuses from the *perturbed* problem are never propagated:
/// a different cost vector can be unbounded (or bounded) where the true one is not.
///
/// Budget: the attempt gets half the remaining wall time and half the iteration
/// cap, so a rejected attempt leaves the ordinary path its full iteration budget
/// and at least half the caller's deadline. A perturbation must never be able to
/// cost a bound the plain solve would have returned (CLAUDE.md §1).
///
/// The returned [`LpSolve::iters`] is the sum of both solves' pivots, so the cost
/// of the perturbed attempt is visible in the same number an A/B harness reads.
#[allow(clippy::too_many_arguments)]
fn cost_perturbed_warm_solve(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    basis: &Basis,
    opts: &SimplexOptions,
    prepared: Option<&PreparedDual<'_>>,
) -> Option<LpSolve> {
    let eps = opts.dual_cost_perturb;
    // `is_nan` first: a NaN eps must disable the mechanism, not slip through a
    // negated comparison (and `parse_cost_perturb` already refuses one at the
    // source, so this only guards a caller that set the field directly).
    if eps.is_nan() || eps <= 0.0 || basis.col_status.len() != n {
        return None;
    }
    let mut attempt = opts.clone();
    attempt.dual_cost_perturb = 0.0; // the attempt itself is never re-perturbed
    attempt.max_iter = (opts.max_iter / 2).max(1);
    // `objective_bound` is tested on the true costs: only a loop that holds them as
    // its clean costs (perturb-first) can test it.
    if !opts.dual_perturb_first {
        attempt.objective_bound = None;
    }
    if let Some(d) = opts.deadline {
        let now = crate::clock::Instant::now();
        let left = d.checked_duration_since(now)?; // already expired: do not start
        attempt.deadline = Some(now + left / 2);
    }

    crate::profile::incr(crate::profile::Ctr::DualCostPerturbAttempts);
    let reject = || {
        crate::profile::incr(crate::profile::Ctr::DualCostPerturbRejected);
        None
    };

    // With the start already prepared on the true costs (perturb-first), perturb
    // relative to the prepared statuses (after any boxed flips) and re-price that
    // factorization instead of building a second LU of the same basis.
    let prepared_basis = prepared.map(|p| p.prepared_basis());
    let cp = perturbed_costs(c, l, u, prepared_basis.as_ref().unwrap_or(basis), eps);
    // Perturb-first (HiGHS configuration) re-prices the perturbed optimum on the
    // true costs with the loop's own factor instead of a second prepare + solve.
    let in_loop_clean = opts.dual_perturb_first;
    let cleaned_in_loop;
    let start_pert = match prepared {
        Some(p0) => p0
            .repriced(&cp, l, u, &attempt)
            .or_else(|| PreparedDual::prepare_cols(sp, m, n, &cp, l, u, basis, &attempt)),
        None => PreparedDual::prepare_cols(sp, m, n, &cp, l, u, basis, &attempt),
    };
    let pert = match start_pert {
        Some(p) => {
            let p = if in_loop_clean {
                p.with_clean_costs(c)
            } else {
                p
            };
            let mut p = p;
            let sol = p.reoptimize_last(l, u, b, &attempt);
            cleaned_in_loop = p.cleaned();
            sol
        }
        None => return reject(),
    };
    if dual_trace_enabled() {
        eprintln!(
            "DUALPERTURB pert status={:?} iters={}",
            pert.status, pert.iters
        );
    }
    if pert.status == LpStatus::Infeasible {
        // Feasibility does not depend on the cost vector: the perturbed and the true
        // LP share `A`, `b`, `l`, `u`, so a Farkas ray that certifies on them proves
        // the true LP empty. Re-verified here on the true data rather than trusted
        // from the status (and the B&B caller verifies it again before fathoming).
        // Discarding it sent every degenerate infeasible node LP down the
        // unperturbed loop to the warm stall cap and then a cold solve, to reach the
        // same verdict: bppc8-02 with its load column integer spent 77 % of its dual
        // pivots there (7,680 zero-length pivots per such LP, 15 LPs in 1,500 nodes).
        if pert.dual.len() == m
            && super::primal::farkas_ray_certifies_cols(
                opts.deadline,
                &pert.dual,
                sp,
                n,
                m,
                b,
                l,
                u,
            )
        {
            crate::profile::incr(crate::profile::Ctr::DualCostPerturbInfeasible);
            let mut sol = pert;
            super::primal::adopt_certified_ray(&mut sol.dual);
            sol.obj = c.iter().zip(&sol.x).map(|(cj, xj)| cj * xj).sum();
            return Some(sol);
        }
        return reject();
    }
    if pert.status == LpStatus::IterLimit && pert.obj_bound_exit && in_loop_clean {
        // `objective_bound` exit: the exported duals are on the true costs (the
        // loop's clean costs), so the stop holds for the true LP.
        return Some(pert);
    }
    if pert.status != LpStatus::Optimal {
        return reject();
    }
    if cleaned_in_loop && pert.status == LpStatus::Optimal {
        // Already optimal for the true costs (objective, duals and basis all
        // priced on `c`); the pivots reported are the perturbed solve's.
        crate::profile::incr(crate::profile::Ctr::DualCostPerturbAccepted);
        return Some(pert);
    }

    // Clean-up on the true costs. The perturbed optimum is primal feasible for the
    // same rows and bounds, so it is a legitimate warm start either way: the dual
    // loop takes it when it is still dual feasible for `c`, and the primal warm
    // re-solve (which only needs primal feasibility) takes it when it is not.
    //
    // `DISCOPT_LP_PERTURB_PRIMAL_CLEANUP`: try the primal phase 2 first, as HiGHS
    // does after removing its perturbation. The dual route repairs the start's dual
    // infeasibilities by flipping boxed columns to their other bound, which makes it
    // primal infeasible again, and then grinds through the true costs' ties:
    // measured 2026-11-15 on drayage-25-27's root, one clean-up took 8,851 dual
    // pivots (the perturbed solve itself 571, HiGHS's whole LP 554).
    let primal_first = opts
        .perturb_primal_cleanup
        .then(|| {
            super::primal::solve_lp_cols_warm_only(
                sp.clone(),
                m,
                n,
                c,
                l,
                u,
                b,
                &pert.basis,
                &attempt,
            )
        })
        .flatten()
        .filter(|s| s.status == LpStatus::Optimal);
    if primal_first.is_some() {
        crate::profile::incr(crate::profile::Ctr::DualCostPerturbPrimalCleanup);
    }
    let clean = match primal_first {
        Some(s) => s,
        None => match PreparedDual::prepare_cols(sp, m, n, c, l, u, &pert.basis, &attempt) {
            Some(p) => p.reoptimize(l, u, b, &attempt),
            None => match perturb_cleanup_primal(sp, m, n, c, l, u, b, &pert.basis, &attempt) {
                Some(s) => s,
                None => return reject(),
            },
        },
    };
    if dual_trace_enabled() {
        eprintln!(
            "DUALPERTURB clean status={:?} iters={}",
            clean.status, clean.iters
        );
    }
    if clean.status != LpStatus::Optimal {
        return reject();
    }
    crate::profile::incr(crate::profile::Ctr::DualCostPerturbAccepted);
    // Report the pivots BOTH solves cost, not just the clean-up's. `iters` is the
    // work measure a caller (and every A/B harness here) compares arms on; charging
    // it only the second solve would make the perturbation look free.
    let mut clean = clean;
    clean.iters = clean.iters.saturating_add(pert.iters);
    Some(clean)
}

/// The primal clean-up of [`cost_perturbed_warm_solve`] when the perturbed
/// optimum's basis is not dual feasible on the true costs: a **warm** primal
/// phase 2 from that basis, and nothing else.
///
/// The perturbed optimum is primal feasible, so the warm primal is the cheap
/// re-price the clean-up exists for. When it fails, the attempt is rejected and the
/// caller runs the unperturbed dual from its own (accepted) start, with the full
/// iteration budget. It used to call `solve_lp_cols_warm`, whose failure handling
/// (the dense-LU retry and the cold two-phase fallback) belongs to a top-level
/// solve, not to a speculative half-budget attempt. Measured 2026-11-26 on neos17
/// with `DISCOPT_HIGHS_SEARCH_SEPA=1` (2,000 nodes, deterministic): 104 clean-ups
/// took this route; 26 warm phase-2 runs ended `Numerical` at the bounds audit
/// (drift after a near-singular pivot); each one then ran a cold two-phase solve,
/// 17 of them to the 50,000-pivot attempt cap. That is about 0.93 M of the run's
/// 1.24 M phase-1 pivots; those 17 attempts were then rejected and discarded.
///
/// A cold re-solve that did reach a verified `Optimal` used to be *accepted*. Now
/// the caller's unperturbed dual answers instead, with an equally verified optimum
/// that can be a different vertex, so where the refusal fires the search tree can
/// change. Measured at the 2026-11-26 main defaults (61 MILP rows, 2,000 nodes,
/// deterministic), it fired on 4 rows: 3 were bit-identical, and neos-911970 took a
/// different tree.
///
/// A clean-up that the warm primal finishes `Optimal` is unchanged, so the solve is
/// unchanged too: same point, basis, duals and pivots. HiGHS likewise cleans up the
/// dual infeasibilities left by removing the cost perturbation with primal simplex
/// from the current basis (`HEkkDual::solve`, `kSolvePhaseOptimalCleanup`,
/// `highs/simplex/HEkkDual.cpp`), not with a cold restart.
#[allow(clippy::too_many_arguments)]
fn perturb_cleanup_primal(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    basis: &Basis,
    attempt: &SimplexOptions,
) -> Option<LpSolve> {
    let sol = super::primal::solve_lp_cols_warm_only(sp.clone(), m, n, c, l, u, b, basis, attempt);
    if !sol.as_ref().is_some_and(|s| s.status == LpStatus::Optimal) {
        crate::profile::incr(crate::profile::Ctr::DualCostPerturbCleanupRefused);
        return None;
    }
    sol
}

/// HiGHS's default `dual_feasibility_tolerance`: the scale of its cost shifts and
/// of the test that skips dual phase 1 (`HEkkDual::solve`'s `force_phase2`).
const HIGHS_DUAL_FEASIBILITY_TOLERANCE: f64 = 1e-7;

/// The largest dual infeasibility of `raw`'s start on costs `c` that no boxed
/// flip removes, and whether a nonbasic FREE column carries one. Reduced costs
/// `d` are over all columns (0 for basic ones).
fn unrepaired_dual_infeasibility(
    raw: &PreparedDual<'_>,
    d: &[f64],
    l: &[f64],
    u: &[f64],
    opts: &SimplexOptions,
) -> (f64, bool) {
    let tol = opts.tol;
    let (mut worst, mut free_inf) = (0.0f64, false);
    for j in 0..raw.n {
        if raw.stat[j] == BASIC || u[j] - l[j] <= tol {
            continue;
        }
        let (lo_inf, hi_inf) = (l[j] <= -INF, u[j] >= INF);
        let inf = if lo_inf && hi_inf {
            if d[j].abs() > tol {
                free_inf = true;
            }
            d[j].abs()
        } else if opts.warm_flip_boxed && !lo_inf && !hi_inf {
            0.0 // `verify_dual_start` flips it
        } else if raw.stat[j] == AT_UPPER {
            d[j]
        } else {
            -d[j]
        };
        if inf > tol {
            worst = worst.max(inf);
        }
    }
    (worst, free_inf)
}

/// HiGHS's dual phase-1 bounds (`HEkk::initialiseBound`, `solve_phase` 1): free
/// `[-1000, 1000]`, upper-only `[-1, 0]`, lower-only `[0, 1]`, boxed and fixed
/// `[0, 0]`. With `b = 0` the LP is the dual phase-1 problem: its optimum is 0
/// exactly when its basis is dual feasible for the true bounds.
fn dual_phase1_bounds(l: &[f64], u: &[f64]) -> (Vec<f64>, Vec<f64>) {
    l.iter()
        .zip(u)
        .map(|(&lo, &hi)| match (lo <= -INF, hi >= INF) {
            (true, true) => (-1000.0, 1000.0),
            (true, false) => (-1.0, 0.0),
            (false, true) => (0.0, 1.0),
            (false, false) => (0.0, 0.0),
        })
        .unzip()
}

/// A warm start the dual refuses as dual infeasible, solved the way HiGHS's dual
/// simplex solves one (`HEkkDual::solve`, `highs/simplex/HEkkDual.cpp`), instead of
/// by the primal warm solve the caller falls back to (`None`).
///
/// HiGHS computes the start's duals on the true costs; if the largest dual
/// infeasibility `δ` has `δ² < dual_feasibility_tolerance` it forces phase 2 and
/// removes them by flipping boxed columns and shifting the costs of the rest
/// (`force_phase2`, `correctDualInfeasibilities`); otherwise it runs dual phase 1
/// (`solvePhase1`): the dual simplex on the LP with the artificial bounds of
/// [`dual_phase1_bounds`], whose zero optimum is a dual-feasible basis for the true
/// LP, and then phase 2 from it, shifting whatever infeasibility is left. The
/// shifts are removed at the end and the primal simplex cleans up
/// (`kSolvePhaseOptimalCleanup`), as for a cost perturbation.
///
/// Why: the caller's primal warm solve starts from a basis the node's branching
/// made primal infeasible, so it runs primal phase 1 from it. Measured on neos17
/// with `DISCOPT_HIGHS_SEARCH_SEPA=1` (5,000 nodes, deterministic): 12.7 M phase-1
/// pivots, 100 node LPs ended `IterLimit` at the 100,000-pivot default, and the
/// run hit its 900 s limit at 2,659 nodes.
///
/// Sound by construction: every answer is an ordinary solve of the TRUE LP (the
/// phase-2 dual from a start `prepare` verified dual feasible, or the shifted
/// solve's clean-up on the true costs, or a Farkas ray re-verified on the true
/// data), and the caller verifies it as any other. A path that fails returns
/// `None` and the caller's old route runs.
#[allow(clippy::too_many_arguments)]
fn dual_infeasible_start(
    raw: &PreparedDual<'_>,
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    crate::profile::incr(crate::profile::Ctr::DualInfStart);
    let d = raw.reduced_costs(c)?;
    let (worst, free_inf) = unrepaired_dual_infeasibility(raw, &d, l, u, opts);
    if free_inf {
        crate::profile::incr(crate::profile::Ctr::DualInfStartFree);
    }
    if !free_inf && worst * worst < HIGHS_DUAL_FEASIBILITY_TOLERANCE {
        return shifted_cost_solve(raw, &d, sp, m, n, c, l, u, b, opts, 0);
    }

    // Dual phase 1.
    crate::profile::incr(crate::profile::Ctr::DualInfStartPhase1);
    let (l1, u1) = dual_phase1_bounds(l, u);
    let b1 = vec![0.0; m];
    let mut o1 = opts.clone();
    o1.warm_flip_boxed = true; // every phase-1 column is boxed: flips repair all
    o1.subtol_repair = false;
    o1.dual_phase1 = false;
    // Phase 1 runs on artificial bounds: its dual objective bounds another LP.
    o1.objective_bound = None;
    let p1 = raw.repriced(c, &l1, &u1, &o1)?;
    let start1 = p1.prepared_basis();
    let s1 = warm_dual_armed(&p1, sp, m, n, c, &l1, &u1, &b1, &start1, &o1);
    if s1.status != LpStatus::Optimal || s1.basis.col_status.len() != n {
        return None;
    }
    // Back to the true bounds (`initialiseBound` phase 2 +
    // `initialiseNonbasicValueAndMove`): a one-sided column sits at its finite
    // bound, a free one at the engines' free encoding.
    let mut basis = s1.basis;
    for j in 0..n {
        if basis.col_status[j] == BASIC {
            continue;
        }
        basis.col_status[j] = match (l[j] <= -INF, u[j] >= INF) {
            (true, true) => AT_LOWER,
            (true, false) => AT_UPPER,
            (false, true) => AT_LOWER,
            (false, false) => basis.col_status[j],
        };
    }
    let lp = LpView {
        a: &[],
        m,
        n,
        c,
        l,
        u,
    };
    match PreparedDual::prepare_classified(&lp, &basis, opts, sp) {
        Prep::Ready(p) => {
            crate::profile::incr(crate::profile::Ctr::DualInfStartPhase1Ok);
            let mut sol = warm_dual_armed(&p, sp, m, n, c, l, u, b, &basis, opts);
            sol.iters = sol.iters.saturating_add(s1.iters);
            Some(sol)
        }
        // Phase 1's optimum left infeasibilities: phase 2 shifts them
        // (`correctDualInfeasibilities` on the first rebuild), unless one is on a
        // free column (no shift exists) -- then the LP may be dual infeasible.
        Prep::DualInfeasible(p2) => {
            let d2 = p2.reduced_costs(c)?;
            let (_, free2) = unrepaired_dual_infeasibility(&p2, &d2, l, u, opts);
            if free2 {
                return None;
            }
            shifted_cost_solve(&p2, &d2, sp, m, n, c, l, u, b, opts, s1.iters)
        }
        Prep::Refused => None,
    }
}

/// Phase 2 of [`dual_infeasible_start`] on shifted costs, then the clean-up on
/// the true costs. `d` are `raw`'s reduced costs on `c`. Each column with an
/// unrepaired dual infeasibility gets the cost shift that leaves its reduced
/// cost `(1 + r)·1e-7` on the feasible side (`correctDualInfeasibilities`,
/// `r ∈ [0, 1)`); the dual then solves the shifted LP from `raw`'s basis, and its
/// optimum is re-priced on `c` in the loop (`with_clean_costs`) or cleaned up by
/// the primal simplex from that basis, exactly as after a cost perturbation.
/// `prior` pivots (phase 1's) are added to the result's count.
#[allow(clippy::too_many_arguments)]
fn shifted_cost_solve(
    raw: &PreparedDual<'_>,
    d: &[f64],
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
    prior: usize,
) -> Option<LpSolve> {
    crate::profile::incr(crate::profile::Ctr::DualInfStartShift);
    let tol = opts.tol;
    let mut cs = c.to_vec();
    for j in 0..n {
        if raw.stat[j] == BASIC || u[j] - l[j] <= tol {
            continue;
        }
        let (lo_inf, hi_inf) = (l[j] <= -INF, u[j] >= INF);
        if lo_inf && hi_inf {
            if d[j].abs() > tol {
                return None; // a free column cannot be shifted feasible
            }
            continue;
        }
        if opts.warm_flip_boxed && !lo_inf && !hi_inf {
            continue; // `verify_dual_start` flips it
        }
        let shift = (1.0 + (jitter(j) - 0.5)) * HIGHS_DUAL_FEASIBILITY_TOLERANCE;
        if raw.stat[j] == AT_UPPER && d[j] > tol {
            cs[j] += -shift - d[j];
        } else if raw.stat[j] != AT_UPPER && d[j] < -tol {
            cs[j] += shift - d[j];
        }
    }
    let ps = raw.repriced(&cs, l, u, opts)?;
    let ps = if opts.dual_perturb_first {
        ps.with_clean_costs(c)
    } else {
        ps
    };
    // The objective bound is tested on the true costs, which the loop has only as
    // its clean costs (`with_clean_costs`).
    let no_bound;
    let opts = if opts.objective_bound.is_some() && !opts.dual_perturb_first {
        let mut o = opts.clone();
        o.objective_bound = None;
        no_bound = o;
        &no_bound
    } else {
        opts
    };
    let mut sol = ps.reoptimize(l, u, b, opts);
    let pivots = sol.iters.saturating_add(prior);
    match sol.status {
        // `objective_bound`: the duals are the true costs' (the loop's clean costs).
        LpStatus::IterLimit if sol.obj_bound_exit => {
            sol.iters = pivots;
            Some(sol)
        }
        // Feasibility does not depend on the costs; the ray is re-verified on the
        // true data (and again by the caller before any fathom).
        LpStatus::Infeasible => {
            if sol.dual.len() == m
                && super::primal::farkas_ray_certifies_cols(
                    opts.deadline,
                    &sol.dual,
                    sp,
                    n,
                    m,
                    b,
                    l,
                    u,
                )
            {
                crate::profile::incr(crate::profile::Ctr::DualInfStartShiftOk);
                super::primal::adopt_certified_ray(&mut sol.dual);
                sol.obj = c.iter().zip(&sol.x).map(|(cj, xj)| cj * xj).sum();
                sol.iters = pivots;
                return Some(sol);
            }
            None
        }
        LpStatus::Optimal if ps.cleaned() => {
            crate::profile::incr(crate::profile::Ctr::DualInfStartShiftOk);
            sol.iters = pivots;
            Some(sol)
        }
        LpStatus::Optimal => {
            let clean = super::primal::solve_lp_cols_warm_only(
                sp.clone(),
                m,
                n,
                c,
                l,
                u,
                b,
                &sol.basis,
                opts,
            )
            .filter(|s| s.status == LpStatus::Optimal)
            .or_else(|| {
                PreparedDual::prepare_cols(sp, m, n, c, l, u, &sol.basis, opts)
                    .map(|p| p.reoptimize(l, u, b, opts))
                    .filter(|s| s.status == LpStatus::Optimal)
            })?;
            crate::profile::incr(crate::profile::Ctr::DualInfStartShiftOk);
            let mut clean = clean;
            clean.iters = clean.iters.saturating_add(pivots);
            Some(clean)
        }
        // The budget is spent (`dual_iter_limit_exit`): HiGHS stops here too. The
        // row duals are the SHIFTED costs', so none is exported.
        LpStatus::IterLimit if opts.dual_iter_limit_exit => {
            sol.dual = Vec::new();
            sol.iters = pivots;
            Some(sol)
        }
        _ => None,
    }
}

/// The perturbed cost vector behind [`cost_perturbed_warm_solve`].
///
/// `c_j ± eps·r_j·(1+|c_j|)` on nonbasic columns only, `+` at a lower bound and
/// `-` at an upper one — the signs in which a nonbasic reduced cost is dual
/// feasible, so the perturbation can only push the start further inside dual
/// feasibility, never out of it. Basic costs are untouched, which leaves
/// `y = B⁻ᵀc_B` (and every basic reduced cost) exactly as it was.
///
/// A nonbasic **free** column is skipped: it is dual feasible only at `d_j = 0`
/// exactly, so any perturbation of its cost makes the start dual infeasible and
/// the warm loop refuses it outright. Measured: `qplib2170` has 351 such columns,
/// and perturbing them turned every arm of the entry experiment into a rejected
/// start (no warm solve at all) rather than a faster one.
///
/// `r_j ∈ [0.5, 1.5)` comes from a splitmix hash of the column index, not an RNG:
/// the perturbation must be a pure function of the LP so that two runs of the same
/// solve take the same pivot path and a bound-neutrality check compares like with
/// like.
fn perturbed_costs(c: &[f64], l: &[f64], u: &[f64], basis: &Basis, eps: f64) -> Vec<f64> {
    let mut cp = c.to_vec();
    for j in 0..cp.len() {
        if l[j] <= -INF && u[j] >= INF {
            continue;
        }
        let dir = match basis.col_status[j] {
            AT_LOWER => 1.0,
            AT_UPPER => -1.0,
            _ => continue,
        };
        cp[j] += dir * eps * jitter(j) * (1.0 + c[j].abs());
    }
    cp
}

/// Deterministic `r_j ∈ [0.5, 1.5)` for column `j` (splitmix64 finalizer). Spread
/// matters more than quality here: equal perturbations would leave the ties this
/// is meant to break intact between equal-cost columns.
fn jitter(j: usize) -> f64 {
    let mut z = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    0.5 + (z >> 11) as f64 / (1u64 << 53) as f64
}

/// Warm dual (or cold) solve of an already-scaled CSC LP. Shared by the scaled and
/// unscaled branches of [`solve_lp_warm_csc`].
#[allow(clippy::too_many_arguments)]
fn solve_csc_core(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: Option<&Basis>,
    opts: &SimplexOptions,
) -> LpSolve {
    match start {
        Some(basis) => match PreparedDual::prepare_classified(
            &LpView {
                a: &[],
                m,
                n,
                c,
                l,
                u,
            },
            basis,
            opts,
            sp,
        ) {
            Prep::Ready(p) => warm_dual_armed(&p, sp, m, n, c, l, u, b, basis, opts),
            Prep::DualInfeasible(raw) if opts.dual_phase1 => {
                dual_infeasible_start(&raw, sp, m, n, c, l, u, b, opts).unwrap_or_else(|| {
                    crate::profile::incr(crate::profile::Ctr::DualInfStartLegacy);
                    solve_lp_cols_warm(sp.clone(), m, n, c, l, u, b, basis, opts)
                })
            }
            // Warm basis rejected by the dual (wrong size / singular /
            // dual-infeasible). cert:T1.4: try a *primal* warm re-solve from the
            // same basis first — a coefficient-patched child is usually still
            // primal-feasible, so phase 2 finishes in a few pivots — and only fall
            // to the full cold two-phase solve if that basis is unusable too.
            Prep::DualInfeasible(_) | Prep::Refused => {
                solve_lp_cols_warm(sp.clone(), m, n, c, l, u, b, basis, opts)
            }
        },
        None => solve_lp_cols(sp.clone(), m, n, c, l, u, b, opts),
    }
}

/// Warm dual re-optimization on an already-equilibrated (or known well-scaled)
/// LP, with the cold primal fallback (also on the scaled matrix, so it is never
/// scaled twice). Like [`solve_lp_scaled`], the B&B driver calls this directly
/// when it has equilibrated the working matrix once and shares it across nodes;
/// the caller owns the [`scaling::Scaling`] and unscales the returned `x`.
pub fn solve_lp_warm_scaled(
    lp: &LpView<'_>,
    b: &[f64],
    start: &Basis,
    opts: &SimplexOptions,
) -> LpSolve {
    let sp = SparseCols::from_dense(lp.a, lp.m, lp.n);
    solve_lp_warm_scaled_csc(lp, b, start, opts, &sp)
}

/// As [`solve_lp_warm_scaled`], but reusing a caller-built CSC view of `lp.a`
/// instead of rebuilding it. The B&B driver solves a whole batch of nodes
/// against one constant working matrix (cuts are folded in only between batches),
/// so it builds the CSC **once per batch** and shares it across every node solve
/// here — eliminating the per-node `SparseCols::from_dense` O(m·n) rebuild, which
/// is otherwise pure repeated work (it scans the same dense matrix each node).
/// `sp` must be the CSC of exactly `lp.a` (same `m`, `n`, row-major); a mismatch
/// would silently solve the wrong system, so the entry point is internal.
pub fn solve_lp_warm_scaled_csc(
    lp: &LpView<'_>,
    b: &[f64],
    start: &Basis,
    opts: &SimplexOptions,
    sp: &SparseCols,
) -> LpSolve {
    let legacy = || {
        // cert:T1.4: try a primal warm re-solve from the inherited basis before the
        // full cold solve (same rationale as the CSC path above). Safe: falls to
        // cold two-phase whenever the warm basis is unusable.
        solve_lp_cols_warm(sp.clone(), lp.m, lp.n, lp.c, lp.l, lp.u, b, start, opts)
    };
    match PreparedDual::prepare_classified(lp, start, opts, sp) {
        Prep::Ready(p) => warm_dual_armed(&p, sp, lp.m, lp.n, lp.c, lp.l, lp.u, b, start, opts),
        Prep::DualInfeasible(raw) if opts.dual_phase1 => dual_infeasible_start(
            &raw, sp, lp.m, lp.n, lp.c, lp.l, lp.u, b, opts,
        )
        .unwrap_or_else(|| {
            crate::profile::incr(crate::profile::Ctr::DualInfStartLegacy);
            legacy()
        }),
        Prep::DualInfeasible(_) | Prep::Refused => legacy(),
    }
}

/// The warm routes of [`solve_lp_warm_scaled_csc`] without its cold fallback: the dual
/// from `start`, dual phase 1 when `start` is dual infeasible, or primal phase 2 when it
/// is primal feasible; `None` when `start` serves none of them (#2676). For a caller
/// with a cold route of its own ([`super::persistent`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_lp_warm_or_none(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: &Basis,
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    let lp = LpView {
        a: &[],
        m,
        n,
        c,
        l,
        u,
    };
    match PreparedDual::prepare_classified(&lp, start, opts, sp) {
        Prep::Ready(p) => Some(warm_dual_armed(&p, sp, m, n, c, l, u, b, start, opts)),
        Prep::DualInfeasible(raw) => opts
            .dual_phase1
            .then(|| dual_infeasible_start(&raw, sp, m, n, c, l, u, b, opts))
            .flatten()
            .or_else(|| {
                super::primal::solve_lp_cols_warm_only(sp.clone(), m, n, c, l, u, b, start, opts)
            }),
        Prep::Refused => None,
    }
}

/// Solve an LP by the dual simplex alone, in five stages (#2858): warm from `start`;
/// presolved from the slack basis; warm again at the looser [`DUAL_ROUTES_RETRY_TOL`];
/// the full LP from the slack basis, finished unscaled when its point misses the audit
/// ([`cleanup_unscaled`]); the same at the looser tolerance. `None` when none of them decides
/// it; the caller then runs its own route, the cold two-phase primal among it.
///
/// [`solve_lp_warm_csc`] answers a warm breakdown with the cold primal inside the scaled
/// solve, and once more on the unscaled matrix. On the MINLPLib crudeoil_pooling node LPs
/// (945-1,449 rows) that was most of the LP time: 3% of the ct2 node LPs took 57% of it.
/// Presolved, most of the same LPs take the dual about 25 ms.
///
/// The first three stages are capped, because a warm solve that has not finished in
/// `m / 2` pivots seldom does, and the stage after it is cheap. An LP the warm stage
/// decides ends on the point, duals and basis [`solve_lp_warm_csc`] gives it (same
/// scaling, options and original-data audit).
///
/// Soundness is each stage's own: an `Optimal` passes the audit on the original data
/// and an `Infeasible` carries a ray certified there. The looser tolerance decides only
/// when a stage stops, not what is accepted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_lp_dual_routes_csc(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: Option<&Basis>,
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    let past = || crate::clock::over(opts.deadline);
    // A breakdown goes to the next stage, not to the cold primal of this one.
    let _own_cold_route = NoColdFallback::enter();
    let mut warm = opts.clone();
    warm.max_iter = warm.max_iter.min(m / 2 + 200);
    if let Some(basis) = start {
        let sol = warm_dual_audited(sp, m, n, c, l, u, b, basis, &warm);
        if sol.is_some() || past() {
            return sol;
        }
    }
    let mut cold = opts.clone();
    milp_lp_members(&mut cold);
    cold.max_iter = cold.max_iter.min(2 * m + 200);
    let usable = |s: &LpSolve| decided_on_original(s, sp, m, n, l, u, b);
    if super::lp_presolve::lp_presolve_enabled() {
        let sol = super::lp_presolve::solve_equality_presolved(sp, m, n, c, l, u, b, &cold, &cold)
            .map(|solved| solved.0)
            .filter(usable);
        if sol.is_some() || past() {
            return sol;
        }
    }
    if let Some(basis) = start {
        warm.tol = warm.tol.max(DUAL_ROUTES_RETRY_TOL);
        let sol = warm_dual_audited(sp, m, n, c, l, u, b, basis, &warm);
        if sol.is_some() || past() {
            return sol;
        }
    }
    // The first LP of a search has no `start`, so it has had no solve at the looser tolerance
    // yet: without one, the root of MINLPLib hda went to the cold primal, which took the
    // 17 s that were left of the limit and decided nothing. It takes 0.05 s here.
    for (pass, tol) in [cold.tol, DUAL_ROUTES_RETRY_TOL].into_iter().enumerate() {
        if pass > 0 && (tol <= cold.tol || past()) {
            return None;
        }
        let o = SimplexOptions {
            tol,
            ..cold.clone()
        };
        let (sol, accepted) =
            super::scaled_problem::cold_dual_csc_unchecked(sp, m, n, c, l, u, b, &o);
        if accepted && usable(&sol) {
            return Some(sol);
        }
        let clean = cleanup_unscaled(&sol, sp, m, n, c, l, u, b, opts);
        if clean.is_some() {
            return clean;
        }
    }
    None
}

/// Whether a stage of [`solve_lp_dual_routes_csc`] decided the given LP. The children start
/// from an optimum's basis, so it must be complete. `Infeasible` needs no check here: each
/// stage returns it only with a ray in `dual` certified on the given LP, and the kernel tests
/// that ray again before it fathoms.
fn decided_on_original(
    s: &LpSolve,
    sp: &SparseCols,
    m: usize,
    n: usize,
    l: &[f64],
    u: &[f64],
    b: &[f64],
) -> bool {
    match s.status {
        LpStatus::Optimal => {
            s.basis.basic_vars.len() == m
                && s.dual.len() == m
                && super::primal::point_passes_original_audit(&s.x, sp, m, n, b, l, u)
        }
        LpStatus::Infeasible => true,
        _ => false,
    }
}

/// `DISCOPT_KERNEL_NODE_LP_UNSCALED_CLEANUP`: [`cleanup_unscaled`].
fn node_lp_unscaled_cleanup_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(
        || match std::env::var("DISCOPT_KERNEL_NODE_LP_UNSCALED_CLEANUP") {
            Err(_) => true,
            Ok(v) => match v.trim() {
                "" | "1" => true,
                "0" => false,
                other => panic!(
                    "DISCOPT_KERNEL_NODE_LP_UNSCALED_CLEANUP={other:?} is not recognized (0|1)"
                ),
            },
        },
    )
}

/// Finish `sol`, an optimum of the SCALED LP whose point misses the audit on the original
/// data, with the pivots the original LP still needs from its basis (HiGHS's rule: solve
/// scaled, clean up unscaled). `None` when it is no such optimum or the result fails too.
///
/// The solve holds its bounds to `tol` in scaled units, and unscaling multiplies that by the
/// column's factor: on MINLPLib waterno2_03 a 1e-9 tolerance came back as a 1.47e-6 bound
/// violation, past the audit's 1e-6. Every dual stage then ended like that or broke down, and the
/// cold primal took 2 to 7 s for an LP this finishes in 12 to 65 pivots.
#[allow(clippy::too_many_arguments)]
fn cleanup_unscaled(
    sol: &LpSolve,
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    if !node_lp_unscaled_cleanup_enabled()
        || sol.status != LpStatus::Optimal
        || sol.basis.basic_vars.len() != m
        || sol.basis.col_status.len() != n
    {
        return None;
    }
    crate::profile::incr(crate::profile::Ctr::UnscaledCleanups);
    let mut o = opts.clone();
    o.max_iter = o.max_iter.min(m / 2 + 200);
    let clean = solve_lp_warm_or_none(sp, m, n, c, l, u, b, &sol.basis, &o)?;
    let ok = decided_on_original(&clean, sp, m, n, l, u, b);
    if ok {
        crate::profile::incr(crate::profile::Ctr::UnscaledCleanupsDecided);
    }
    ok.then_some(clean)
}

/// The simplex tolerance of the retries in [`solve_lp_dual_routes_csc`]. It is HiGHS's
/// default; as the node LPs' first tolerance it was measured worse in the tree (#2858).
const DUAL_ROUTES_RETRY_TOL: f64 = 1e-7;

/// `DISCOPT_KERNEL_NODE_LP_BASIS_COMPLETION` (#2911): [`warm_or_completed`]'s second start.
fn node_lp_basis_completion_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(
        || match std::env::var("DISCOPT_KERNEL_NODE_LP_BASIS_COMPLETION") {
            Err(_) => true,
            Ok(v) => match v.trim() {
                "" | "1" => true,
                "0" => false,
                other => panic!(
                    "DISCOPT_KERNEL_NODE_LP_BASIS_COMPLETION={other:?} is not recognized (0|1)"
                ),
            },
        },
    )
}

/// [`solve_lp_warm_or_none`], and when `start` serves none of its routes because it is
/// singular, once more from its completion ([`super::persistent::completed_start`]).
///
/// A child's envelope rows have other coefficients than its parent's, so the parent's basis
/// can be singular there although all but a few of its columns still fit. Refusing it cost a
/// cold solve (#2911: MINLPLib cecil_13, 21% of the node LPs with the root c-MIR cuts and 8%
/// without, about 1,000 pivots each against 30 for a warm one).
#[allow(clippy::too_many_arguments)]
fn warm_or_completed(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: &Basis,
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    let sol = solve_lp_warm_or_none(sp, m, n, c, l, u, b, start, opts);
    let past = || {
        opts.deadline
            .is_some_and(|d| crate::clock::Instant::now() >= d)
    };
    if sol.is_some() || !node_lp_basis_completion_enabled() || past() {
        return sol;
    }
    let done = super::persistent::completed_start(sp, m, n, l, u, start)
        .filter(|d| d.col_status != start.col_status)?;
    // The logicals that entered can price dual infeasible, which phase 1 repairs.
    let mut o = opts.clone();
    o.dual_phase1 = true;
    solve_lp_warm_or_none(sp, m, n, c, l, u, b, &done, &o)
}

/// The scaled warm solve of [`solve_lp_dual_routes_csc`], back in the original space;
/// `None` when it decides nothing or its point fails the audit there.
#[allow(clippy::too_many_arguments)]
fn warm_dual_audited(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    basis: &Basis,
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    let sol = match Scaling::from_sparse(sp, m, n) {
        Some(scaling) => {
            let mut sp_s = sp.clone();
            scaling.scale_cols(&mut sp_s);
            let (c_s, b_s) = (scaling.scale_c(c), scaling.scale_b(b));
            let (l_s, u_s) = (scaling.scale_lower(l), scaling.scale_upper(u));
            let mut sol = warm_or_completed(&sp_s, m, n, &c_s, &l_s, &u_s, &b_s, basis, opts)?;
            scaling.unscale_x(&mut sol.x);
            scaling.unscale_dual(&mut sol.dual);
            scaling.unscale_ray(&mut sol.ray);
            if optimal_fails_original_audit(&sol, sp, m, n, b, l, u) {
                return None;
            }
            sol
        }
        None => warm_or_completed(sp, m, n, c, l, u, b, basis, opts)?,
    };
    retry_decided(&sol).then_some(sol)
}

/// The first nonbasic, non-fixed, non-free column of a warm-start basis that sits
/// on an INFINITE side of its box (`AT_UPPER` with `u = +inf`, or `AT_LOWER` with
/// `l = -inf` while `u` is finite), or `None` (#1510).
///
/// Such a column has no vertex value. Both simplex engines read a nonbasic
/// at-lower column with `l = -inf` as sitting at 0, an interior point it can
/// leave in either direction, but price it as if it could only increase; an
/// `AT_UPPER` column with `u = +inf` sits at the 1e20 sentinel. A start that
/// contains one is not a basis of the LP, and neither warm path may run from it.
/// Free columns (both sides infinite) keep the engines' free encoding, which is
/// priced two-sided and solves correctly.
pub(crate) fn nonbasic_at_infinite_bound(
    stat: &[i8],
    l: &[f64],
    u: &[f64],
    tol: f64,
) -> Option<usize> {
    (0..stat.len()).find(|&j| {
        if stat[j] == BASIC || u[j] - l[j] <= tol {
            return false;
        }
        let (lo_inf, hi_inf) = (l[j] <= -INF, u[j] >= INF);
        if lo_inf && hi_inf {
            return false; // free: the engines' two-sided encoding
        }
        if stat[j] == AT_UPPER {
            hi_inf
        } else {
            lo_inf
        }
    })
}

/// The dual-feasibility precondition [`PreparedDual::prepare`] verifies on a
/// factorized start basis: with `y = B⁻ᵀc_B`, every nonbasic reduced cost has the
/// sign its bound requires (boxed columns flipped to the other bound when
/// `opts.warm_flip_boxed`). Anything but `Ok` refuses the start (counter
/// incremented).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StartCheck {
    Ok,
    Singular,
    DualInfeasible,
}

#[allow(clippy::too_many_arguments)]
fn verify_dual_start(
    lu: &mut FeralLU,
    sp: &SparseCols,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    basis: &[usize],
    stat: &mut [i8],
    n: usize,
    opts: &SimplexOptions,
) -> StartCheck {
    let tol = opts.tol;

    let mut y: Vec<f64> = basis.iter().map(|&j| c[j]).collect();
    if lu.btran(&mut y).is_err() {
        crate::profile::incr(crate::profile::Ctr::DualPrepRejectSingular);
        return StartCheck::Singular;
    }
    let mut flips = 0u64;
    for j in 0..n {
        if stat[j] == BASIC || u[j] - l[j] <= tol {
            continue; // basic or fixed: dual feasibility is unconstrained
        }
        let dj = c[j] - sp.dot(j, &y);
        let free = l[j] <= -INF && u[j] >= INF;
        let ok = if free {
            dj.abs() <= tol
        } else if stat[j] == AT_UPPER {
            dj <= tol
        } else {
            dj >= -tol
        };
        if !ok {
            // #1935: a boxed column's wrong-signed `d_j` is right-signed at
            // its other bound (`!ok` means `|d_j| > tol` in the direction
            // the move fixes). Only the nonbasic VALUE changes, so the
            // factorization above still describes the basis.
            if opts.warm_flip_boxed && l[j] > -INF && u[j] < INF {
                stat[j] = if stat[j] == AT_UPPER {
                    AT_LOWER
                } else {
                    AT_UPPER
                };
                flips += 1;
                continue;
            }
            crate::profile::incr(crate::profile::Ctr::DualPrepRejectDualInf);
            return StartCheck::DualInfeasible; // → `dual_infeasible_start` or the primal
        }
    }
    if flips > 0 {
        crate::profile::incr_by(crate::profile::Ctr::DualPrepFlipColumns, flips);
        crate::profile::incr(crate::profile::Ctr::DualPrepFlipAccepts);
    }

    StartCheck::Ok
}

/// [`PreparedDual::prepare_classified`]'s verdict on a warm start.
pub(super) enum Prep<'a> {
    /// Dual feasible (after any boxed flips): run the dual from it.
    Ready(PreparedDual<'a>),
    /// Factorized, but dual infeasible on a column no flip repairs. Holds the
    /// start's own statuses; NOT a valid dual start.
    DualInfeasible(PreparedDual<'a>),
    /// Malformed, singular, or a nonbasic column at an infinite bound.
    Refused,
}

/// A basis factorization prepared once for repeated dual re-optimizations that
/// differ only in their bounds and right-hand side.
///
/// `prepare` builds the sparse matrix, factorizes the start basis, and verifies
/// dual feasibility (the precondition the dual simplex maintains but does not
/// establish). Each [`reoptimize`](Self::reoptimize) then **clones** the pristine
/// factorization and runs dual pivots from it, so the expensive factorize and the
/// sparse-matrix build are paid once rather than per solve. This is what lets the
/// B&B probe a node's many strong-branching children (one bound each) from the
/// single node-optimal factorization instead of refactorizing it every probe.
///
/// The dual-feasibility check is bound-*value* independent (it depends on the
/// objective, the basis, and which bound each nonbasic sits at), and the
/// re-optimizations only perturb bounds of basic variables (a branch tightens the
/// fractional, hence basic, variable), so the precondition verified at `prepare`
/// holds for every `reoptimize` from the same basis.
pub struct PreparedDual<'a> {
    m: usize,
    n: usize,
    c: &'a [f64],
    sp: &'a SparseCols,
    lu: FeralLU, // pristine factorization of `basis`
    /// Product-form updates `lu` already carries (non-zero only for a factorization
    /// carried on the start basis, `SimplexOptions::dual_lu_carry`): the loop's
    /// refactorization count starts here.
    lu_updates: usize,
    basis: Vec<usize>,
    slot_of: Vec<i64>,
    stat: Vec<i8>,
    /// The true costs when this LP carries a perturbed `c` (HiGHS `correctDual`
    /// clean-up, see [`Self::with_clean_costs`]); `None` otherwise.
    clean_c: Option<&'a [f64]>,
    /// Set by `run_dual` when it returned the optimum already re-priced on
    /// `clean_c` (so the caller's separate clean-up solve is not needed).
    cleaned: std::cell::Cell<bool>,
    /// DSE weights the start basis carries (`Basis::dse`, `DISCOPT_LP_DUAL_DSE_CARRY`).
    carry_in: Option<std::sync::Arc<crate::lp::basis::DseWeights>>,
}

impl<'a> PreparedDual<'a> {
    /// Re-price the perturbed optimum on the true costs `c` inside the dual loop,
    /// with the loop's own factorization. `x_B` does not depend on the costs, so a
    /// final basis that is primal feasible (already verified on an exact recompute)
    /// and dual feasible for `c` on exact reduced costs is optimal for the true LP
    /// -- the verdict a second prepare + re-solve of that basis reaches at 0 pivots,
    /// minus its fresh LU. HiGHS removes its cost perturbation the same way
    /// (`HEkk::cleanup` re-computes the duals on the existing factor). When the
    /// re-priced basis is not dual feasible nothing changes: the perturbed optimum
    /// is returned and [`Self::cleaned`] stays false.
    pub(super) fn with_clean_costs(mut self, c: &'a [f64]) -> Self {
        self.clean_c = Some(c);
        self
    }

    /// This prepared basis re-priced on costs `c` at bounds `l`/`u`, reusing its
    /// factorization: every precondition [`Self::prepare`] checks on a start (no
    /// nonbasic column at an infinite bound, dual feasibility for `c`, boxed flips)
    /// is re-checked exactly as `prepare` checks it; only the LU is not rebuilt (it
    /// depends on the basic columns alone). `None` when a check refuses.
    pub(super) fn repriced<'b>(
        &self,
        c: &'b [f64],
        l: &[f64],
        u: &[f64],
        opts: &SimplexOptions,
    ) -> Option<PreparedDual<'b>>
    where
        'a: 'b,
    {
        if c.len() != self.n || l.len() != self.n || u.len() != self.n {
            return None;
        }
        let _t_prep = crate::profile::Timer::new(crate::profile::Phase::DualPrepare);
        let mut lu = self.lu.clone();
        let mut stat = self.stat.clone();
        if nonbasic_at_infinite_bound(&stat, l, u, opts.tol).is_some() {
            crate::profile::incr(crate::profile::Ctr::DualPrepRejectInfBound);
            return None;
        }
        if verify_dual_start(
            &mut lu,
            self.sp,
            c,
            l,
            u,
            &self.basis,
            &mut stat,
            self.n,
            opts,
        ) != StartCheck::Ok
        {
            return None;
        }
        crate::profile::incr(crate::profile::Ctr::DualPrepRepriced);
        Some(PreparedDual {
            m: self.m,
            n: self.n,
            c,
            sp: self.sp,
            lu,
            lu_updates: self.lu_updates,
            basis: self.basis.clone(),
            slot_of: self.slot_of.clone(),
            stat,
            clean_c: None,
            cleaned: std::cell::Cell::new(false),
            carry_in: self.carry_in.clone(),
        })
    }

    /// Reduced costs `c_j - yᵀA_j` (`y = B⁻ᵀc_B`) of every column on costs `c`
    /// from this factorization; 0 for basic columns. `None` if the solve fails.
    fn reduced_costs(&self, c: &[f64]) -> Option<Vec<f64>> {
        let mut lu = self.lu.clone();
        let mut y: Vec<f64> = self.basis.iter().map(|&j| c[j]).collect();
        lu.btran(&mut y).ok()?;
        Some(
            (0..self.n)
                .map(|j| {
                    if self.stat[j] == BASIC {
                        0.0
                    } else {
                        c[j] - self.sp.dot(j, &y)
                    }
                })
                .collect(),
        )
    }

    /// The prepared basis (basic columns and nonbasic statuses, after any flips).
    pub(super) fn prepared_basis(&self) -> Basis {
        Basis {
            dse: None,
            basic_vars: self.basis.clone(),
            col_status: self.stat.clone(),
        }
    }

    /// Whether the last `run_dual` returned an optimum re-priced on the clean costs.
    pub(super) fn cleaned(&self) -> bool {
        self.cleaned.get()
    }

    /// Factorize `start` for the LP `lp` and verify dual feasibility, or `None`
    /// if the basis is unusable (wrong size, a nonbasic column at an infinite
    /// bound, singular, or dual-infeasible) and the caller should cold-solve
    /// instead. Every refusal increments its own `DualPrepReject*` counter. `lp.l`/`lp.u` are the bounds at which the
    /// basis is dual-feasible (the reference for the precondition check).
    pub fn prepare(
        lp: &LpView<'a>,
        start: &Basis,
        opts: &SimplexOptions,
        sp: &'a SparseCols,
    ) -> Option<Self> {
        match Self::prepare_classified(lp, start, opts, sp) {
            Prep::Ready(p) => Some(p),
            Prep::DualInfeasible(_) | Prep::Refused => None,
        }
    }

    /// [`Self::prepare`], keeping a start refused ONLY for dual infeasibility as
    /// [`Prep::DualInfeasible`]: its factorization and its statuses as given (no
    /// flips), for [`dual_infeasible_start`]. Not a usable dual start.
    pub(super) fn prepare_classified(
        lp: &LpView<'a>,
        start: &Basis,
        opts: &SimplexOptions,
        sp: &'a SparseCols,
    ) -> Prep<'a> {
        let _t_prep = crate::profile::Timer::new(crate::profile::Phase::DualPrepare);
        let (m, n, l, u, c) = (lp.m, lp.n, lp.l, lp.u, lp.c);
        if start.basic_vars.len() != m {
            crate::profile::incr(crate::profile::Ctr::DualPrepRejectShape);
            return Prep::Refused;
        }
        let tol = opts.tol;
        let basis = start.basic_vars.clone();
        let mut stat = start.col_status.clone();
        if stat.len() != n {
            crate::profile::incr(crate::profile::Ctr::DualPrepRejectShape);
            return Prep::Refused;
        }
        // #2212: `basic_vars` and `col_status` must describe ONE basis: every listed
        // column in range, listed once, and marked BASIC, and nothing else marked
        // BASIC. A column marked BASIC but unlisted has no slot, and `assemble`
        // indexed `xb` with its `-1` slot and panicked; reaching that from a public
        // binding is an exception out of an LP solve. Refuse it like any other
        // malformed start: the caller solves cold.
        let mut slot_of = vec![-1i64; n];
        for (slot, &j) in basis.iter().enumerate() {
            if j >= n || slot_of[j] >= 0 || stat[j] != BASIC {
                crate::profile::incr(crate::profile::Ctr::DualPrepRejectShape);
                crate::profile::incr(crate::profile::Ctr::DualPrepRejectInconsistent);
                return Prep::Refused;
            }
            slot_of[j] = slot as i64;
        }
        if stat.iter().filter(|&&s| s == BASIC).count() != m {
            crate::profile::incr(crate::profile::Ctr::DualPrepRejectShape);
            crate::profile::incr(crate::profile::Ctr::DualPrepRejectInconsistent);
            return Prep::Refused;
        }
        // #1510: a nonbasic column must sit at a FINITE bound (or be free). One
        // parked on an infinite side has no vertex value: the engine reads it at
        // 0 (or the 1e20 sentinel), a point it can leave in both directions, so
        // the one-sided reduced-cost test below would accept a dual-infeasible
        // start and the loop would stop `Optimal` at a non-optimal vertex
        // (#1492: -0.5 against the true -2.07).
        if let Some(j) = nonbasic_at_infinite_bound(&stat, l, u, tol) {
            crate::profile::incr(crate::profile::Ctr::DualPrepRejectInfBound);
            if dual_trace_enabled() {
                eprintln!("DUALPREP reject: column {j} nonbasic at an infinite bound");
            }
            return Prep::Refused;
        }

        // `SimplexOptions::dual_lu_carry`: the factorization the solve that returned this
        // basis ended on, when this start's basis matrix is exactly that one.
        let carried_lu = if opts.dual_lu_carry {
            lu_carry_load(start.dse.as_deref(), sp, &basis)
        } else {
            None
        };
        let mut lu_updates = 0usize;
        let mut lu = if let Some((lu, updates)) = carried_lu {
            crate::profile::incr(crate::profile::Ctr::DualLuCarryHits);
            #[cfg(test)]
            LU_CARRY_HITS.with(|h| h.set(h.get() + 1));
            lu_updates = updates;
            lu
        } else {
            let mut lu = node_feral_lu();
            // Sparse basis columns straight from the CSC view — O(nnz) factorize, no
            // dense m×m basis (discopt#268 / feral#87). Bit-identical to `col()`.
            if lu.factorize_basis(m, sp, &basis).is_err() {
                crate::profile::incr(crate::profile::Ctr::DualPrepRejectSingular);
                return Prep::Refused; // singular warm basis → fall back to cold
            }
            lu
        };

        // Verify the starting basis is actually dual-feasible — the precondition
        // the dual simplex *maintains* but does not *establish*. With y = B⁻ᵀc_B
        // the reduced cost is d_j = c_j − yᵀA_j; a nonbasic-at-lower needs
        // d_j ≥ −tol, a nonbasic-at-upper needs d_j ≤ tol, and a nonbasic *free*
        // variable (both bounds infinite) needs |d_j| ≤ tol. A dual-infeasible
        // start would silently converge to a wrong Optimal/Infeasible.
        let given = stat.clone();
        match verify_dual_start(&mut lu, sp, c, l, u, &basis, &mut stat, n, opts) {
            StartCheck::Ok => {}
            StartCheck::Singular => return Prep::Refused,
            StartCheck::DualInfeasible => {
                return Prep::DualInfeasible(PreparedDual {
                    m,
                    n,
                    c,
                    sp,
                    lu,
                    lu_updates,
                    basis,
                    slot_of,
                    stat: given,
                    clean_c: None,
                    cleaned: std::cell::Cell::new(false),
                    carry_in: start.dse.clone(),
                });
            }
        }

        crate::profile::incr(crate::profile::Ctr::DualPrepAccept);
        Prep::Ready(PreparedDual {
            m,
            n,
            c,
            sp,
            lu,
            lu_updates,
            basis,
            slot_of,
            stat,
            clean_c: None,
            cleaned: std::cell::Cell::new(false),
            carry_in: start.dse.clone(),
        })
    }

    /// As [`Self::prepare`] but from a borrowed CSC matrix + bound/cost slices
    /// instead of a dense [`LpView`] — the sparse-native warm path. Identical
    /// preconditions and factorization (both already build the basis from `sp`).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_cols(
        sp: &'a SparseCols,
        m: usize,
        n: usize,
        c: &'a [f64],
        l: &'a [f64],
        u: &'a [f64],
        start: &Basis,
        opts: &SimplexOptions,
    ) -> Option<Self> {
        let lp = LpView {
            a: &[],
            m,
            n,
            c,
            l,
            u,
        };
        Self::prepare(&lp, start, opts, sp)
    }

    /// [`Self::reoptimize`] through the same degeneracy-armed path every other warm
    /// entry takes ([`warm_dual_armed`]: the cost-perturbed restart after a
    /// degenerate run, then the sub-tolerance repair). `start` is the basis this
    /// `PreparedDual` was prepared from. D2 W1: strong-branch probes called
    /// [`Self::reoptimize`] directly and so never reached the perturbation; on
    /// `ex1266` with folded cut rows their only escape from degeneracy was Bland's
    /// rule (21,856 Bland pivots against 21 perturbation attempts). HiGHS runs its
    /// probes through the ordinary `resolveLp` (`HighsSearch.cpp:575`).
    pub fn reoptimize_armed(
        &self,
        l: &[f64],
        u: &[f64],
        b: &[f64],
        start: &Basis,
        opts: &SimplexOptions,
    ) -> LpSolve {
        warm_dual_armed(self, self.sp, self.m, self.n, self.c, l, u, b, start, opts)
    }

    /// Dual re-optimization from the prepared basis for bounds `l`/`u` and rhs
    /// `b`, returning a valid solution. On any numerical difficulty it cold-solves
    /// the same LP, so the result is always correct.
    pub fn reoptimize(&self, l: &[f64], u: &[f64], b: &[f64], opts: &SimplexOptions) -> LpSolve {
        self.reoptimize_with(self.lu.clone(), l, u, b, opts)
    }

    /// [`Self::reoptimize`] for the last solve from this start: it runs on the prepared
    /// factorization itself instead of a copy, and leaves an empty one behind. A node LP
    /// prepares, re-prices and solves once, and copying the factor twice for that was
    /// 16 % of maxcsp-geo50-20-d4-75-36's tree time (m = 33,000; #2795).
    fn reoptimize_last(
        &mut self,
        l: &[f64],
        u: &[f64],
        b: &[f64],
        opts: &SimplexOptions,
    ) -> LpSolve {
        let lu = std::mem::replace(&mut self.lu, FeralLU::new());
        self.reoptimize_with(lu, l, u, b, opts)
    }

    fn reoptimize_with(
        &self,
        lu: FeralLU,
        l: &[f64],
        u: &[f64],
        b: &[f64],
        opts: &SimplexOptions,
    ) -> LpSolve {
        crate::profile::incr(crate::profile::Ctr::DualWarmSolves);
        // #928: the dual loop's most recent exact-refresh duals, banked so a
        // breakdown → cold-fallback → deadline-cut sequence does not forfeit the
        // floor the (dual-feasible, monotone) loop had already proved. Filled only
        // when `opts.bank_deadline_duals` is set; empty otherwise.
        let mut banked_y: Vec<f64> = Vec::new();
        match self.run_dual(lu, l, u, b, opts, &mut banked_y) {
            Some(sol) => sol,
            // Cold fallback from the prepared CSC matrix (clone is O(nnz), paid only
            // on the rare numerical-breakdown path) — no dense matrix is kept.
            None if NO_COLD_FALLBACK.with(|c| c.get().0 > 0) => {
                // #2722: the caller re-solves this LP itself on a breakdown (see
                // `NoColdFallback`); no verdict, no dual.
                NO_COLD_FALLBACK.with(|c| c.set((c.get().0, c.get().1 + 1)));
                crate::profile::incr(crate::profile::Ctr::DualColdFallbackSkipped);
                LpSolve {
                    status: LpStatus::Numerical,
                    x: vec![0.0; self.n],
                    obj: f64::NAN,
                    basis: Basis {
                        col_status: Vec::new(),
                        basic_vars: Vec::new(),
                        dse: None,
                    },
                    iters: 0,
                    dual: Vec::new(),
                    ray: Vec::new(),
                    obj_bound_exit: false,
                }
            }
            None => {
                crate::profile::incr(crate::profile::Ctr::DualColdFallbacks);
                let mut sol = solve_lp_cols(self.sp.clone(), self.m, self.n, self.c, l, u, b, opts);
                // #928: the rescue was itself cut short (`IterLimit` can only be the
                // deadline or the pivot cap). Its exported dual is a mid-primal
                // candidate that proves close to nothing — measured on the hda node
                // LP, a phase-1 exit's `y` is identically zero, i.e. the trivial
                // `g(0)` box floor — while `banked_y` is from a dual-FEASIBLE basis,
                // so its Neumaier–Shcherbina value is the dual objective the loop
                // had monotonically pushed up before breaking down. Both are
                // candidates the caller independently verifies (NS is sound for ANY
                // multiplier vector), so preferring the banked one can only tighten
                // the recovered floor, never make it unsound. `banked_y` is
                // non-empty only when a deadline was set, so plain pivot-cap exits
                // keep the historical dual untouched.
                if sol.status == LpStatus::IterLimit && !banked_y.is_empty() {
                    sol.dual = banked_y;
                }
                sol
            }
        }
    }

    /// The dual pivots, on `lu` (the prepared factorization or a clone of it) and a
    /// fresh clone of the basis.
    /// `None` requests the cold fallback (numerical breakdown or iteration cap).
    ///
    /// When `opts.bank_deadline_duals` is set, `banked_out` is kept up to date
    /// with the row duals `y = B⁻ᵀc_B` of the most recent exact refresh (#928) —
    /// the floor the caller falls back on if this loop breaks down and the cold
    /// rescue is then itself cut by the deadline. Otherwise it is never written
    /// (no extra work on the default path).
    fn run_dual(
        &self,
        mut lu: FeralLU,
        l: &[f64],
        u: &[f64],
        b: &[f64],
        opts: &SimplexOptions,
        banked_out: &mut Vec<f64>,
    ) -> Option<LpSolve> {
        #[cfg(test)]
        if FORCE_BREAKDOWNS.with(|f| {
            let k = f.get();
            f.set(k.saturating_sub(1));
            k > 0
        }) || (FORCE_BREAKDOWN_IN_SCOPE.with(|f| f.get())
            && NO_COLD_FALLBACK.with(|c| c.get().0 > 0))
        {
            return None;
        }
        let (m, n, c, sp) = (self.m, self.n, self.c, &self.sp);
        let tol = opts.tol;
        // Row-wise PRICE (see the pivot-row computation): needs every column's rows
        // ascending for the result to be the column dots' exactly; the row copy is
        // built on the first sparse pivot row and reused for this solve.
        let rows_ok = sp.rows_ascending();
        let mut row_copy: Option<super::sparse::SparseRows> = None;
        // Clone the pristine prepared state; the loop mutates these in place.
        let mut basis = self.basis.clone();
        let mut slot_of = self.slot_of.clone();
        let mut stat = self.stat.clone();

        // Exact reduced-cost refresh that additionally banks the refresh's row
        // duals into `banked_out` when `opts.bank_deadline_duals` is set (#928) —
        // one assignment, no extra linear algebra (the `y` falls out of the
        // recompute for free).
        macro_rules! refresh_rc {
            () => {{
                let (d_new, y_new) = tagged(
                    recompute_reduced_costs(&mut lu, sp, c, n, &basis),
                    crate::profile::Ctr::DualExitRcSolveFail,
                )?;
                if opts.bank_deadline_duals {
                    *banked_out = y_new;
                }
                d_new
            }};
        }

        let nb_value = |stat: &[i8], j: usize| -> f64 {
            if stat[j] == AT_UPPER {
                u[j]
            } else if l[j] <= -INF {
                0.0
            } else {
                l[j]
            }
        };

        // Exact basic values and reduced costs — the soundness anchor. Maintained
        // incrementally through the loop and refreshed from these (see the doc).
        let mut xb;
        let mut dvec;
        {
            let _t_rc = crate::profile::Timer::new(crate::profile::Phase::DualRecompute);
            xb = tagged(
                recompute_basic_values(&mut lu, sp, b, n, l, u, &stat),
                crate::profile::Ctr::DualExitXbSolveFail,
            )?;
            dvec = refresh_rc!();
        }
        // Iterations since the last exact refresh; bound roundoff in the rank-1
        // updates by refreshing at least this often (still far cheaper than the
        // per-iteration full recompute it replaces).
        let refresh = if opts.dual_refresh_at_refactor {
            usize::MAX
        } else {
            32
        };
        let mut since_refresh = 0usize;

        let mut updates = self.lu_updates;
        let refac_interval = refac_interval_default();
        let refac_clock = refac_synthetic_clock();
        // #2705: the synthetic ticks of this pivot's solves HiGHS charges to its
        // refactorization clock (`HEkkDual::updatePrimal`): the pivot row's BTRAN (the
        // last one, when the DSE weight check re-chooses the row), the entering
        // column's FTRAN and, under DSE, the FTRAN of the pivot row. Not the bound-flip
        // FTRAN, and not the recomputes after a build.
        let mut tau_tick = 0.0f64;
        // Dual Devex reference weights γ_i ≥ 1, one per basic slot. The leaving
        // variable maximizes (bound violation)²/γ_i — a cheap steepest-edge
        // approximation that cuts dual iterations versus plain largest-violation
        // pricing. Pricing only chooses *which* primal-infeasible row leaves, never
        // affects correctness (any infeasible basic var is a valid leaving choice).
        let mut gamma = vec![1.0f64; m];
        // Dual steepest edge (`SimplexOptions::dual_dse`): `gamma` then holds the exact
        // Forrest-Goldfarb weights `w_i = ||e_iᵀB⁻¹||²`. Only from a start whose
        // weights are known exactly for free -- every basic column a singleton (the
        // slack basis of a cold root solve), so `B⁻¹` is a scaled permutation and
        // `w_i = 1/d_i²`. Any other start keeps Devex: exact weights would cost `m`
        // btrans and unit ones are wrong (performance-plan §79a).
        let mut dse_switch = super::dse_switch::DseSwitch::new();
        let logical_start = opts.dual_dse && {
            let mut ok = true;
            let mut seen = vec![false; m];
            for (slot, &j) in basis.iter().enumerate() {
                let (rows, vals) = sp.col(j);
                if rows.len() != 1 || vals[0] == 0.0 || seen[rows[0]] {
                    ok = false;
                    break;
                }
                seen[rows[0]] = true;
                gamma[slot] = 1.0 / (vals[0] * vals[0]);
            }
            if !ok {
                gamma.iter_mut().for_each(|g| *g = 1.0);
            }
            ok
        };
        let mut use_dse = logical_start;
        // Any other start (`DISCOPT_LP_DUAL_DSE_EXACT_START`): HiGHS's rule in
        // `HEkkDual::solve` -- a near-optimal start (dual feasible on the true costs,
        // fewer than 1000 primal infeasibilities, the largest below 1e-3) prices by
        // Devex; otherwise the exact weights are computed, one BTRAN per row
        // (`HEkk::computeDualSteepestEdgeWeights`). Without it, Devex as before.
        // `DISCOPT_LP_DUAL_DSE_CARRY`: the weights an earlier solve ended on, when this
        // start's basis matrix is the one it ended on (HiGHS keeps its weights then).
        let want_carry =
            opts.dual_dse && !logical_start && opts.dual_dse_exact_start && opts.dual_dse_carry;
        let mut carried = false;
        if want_carry {
            let missing = self.carry_in.as_deref().and_then(|c| {
                let sig = DseCarry::sign(sp, m, &basis);
                DseCarry::load(Some(c), &sig, &basis, &mut gamma)
            });
            carried = missing.is_some_and(|slots| {
                (slots.is_empty() || dual_dse_carry_rows(m))
                    && exact_dse_weights_at(
                        &mut lu,
                        m,
                        opts.dual_sparse_solves,
                        slots.iter().copied(),
                        &mut gamma,
                        &mut dse_switch,
                    )
            });
            if carried {
                crate::profile::incr(crate::profile::Ctr::DualDseCarryHits);
            } else {
                gamma.iter_mut().for_each(|g| *g = 1.0);
                crate::profile::incr(crate::profile::Ctr::DualDseCarryMisses);
            }
        }
        if carried {
            use_dse = true;
        } else if opts.dual_dse && !logical_start && opts.dual_dse_exact_start {
            if dse_start_near_optimal(&mut lu, sp, self.clean_c, n, &basis, &stat, &xb, l, u, tol) {
                crate::profile::incr(crate::profile::Ctr::DualDseNearOptimalDevex);
            } else {
                let _t = crate::profile::Timer::new(crate::profile::Phase::DualDseExactWeights);
                if exact_dse_weights(
                    &mut lu,
                    m,
                    opts.dual_sparse_solves,
                    &mut gamma,
                    &mut dse_switch,
                ) {
                    use_dse = true;
                    crate::profile::incr(crate::profile::Ctr::DualDseExactWeightStarts);
                } else {
                    // A failed solve leaves Devex in charge: unit weights again.
                    gamma.iter_mut().for_each(|g| *g = 1.0);
                }
            }
        }
        if use_dse {
            crate::profile::incr(crate::profile::Ctr::DualDseSolves);
        }
        // HiGHS's `choose` strategy (`dse_switch.rs`): DSE until it stops paying for
        // itself, then Devex for the rest of this solve. Fresh state per solve, as
        // `HEkk::initialiseControl` at the start of `HEkk::solve`.
        let dse_switch_armed = use_dse && opts.dual_dse_devex_switch;
        let mut dse_iterations = 0usize;
        let mut tau = if use_dse { vec![0.0f64; m] } else { Vec::new() };
        let mut tau_at: Vec<f64> = Vec::new();
        // The basic variables' bounds by slot (`select_leaving_slots`); `basis`
        // changes only at the pivot slot, where these follow it.
        let mut lb_b: Vec<f64> = basis.iter().map(|&j| l[j]).collect();
        let mut ub_b: Vec<f64> = basis.iter().map(|&j| u[j]).collect();
        // Anti-cycling: consecutive degenerate dual pivots (entering reduced cost
        // ≈ 0 → no dual-objective progress) accumulate `stall`; once it crosses the
        // threshold the pivot rules switch to Bland's smallest-index selection
        // (both leaving row and entering column), which is guaranteed cycle-free.
        // A productive pivot resets the count. Without this the only cycle escape
        // was the iteration cap → cold fallback; Bland resolves it in place.
        let mut stall = 0usize;
        // Basic variables tolerated at the noise level (`DISCOPT_LP_DUAL_NOISE_ROWS`);
        // allocated on first use.
        let mut tolerated: Option<Vec<bool>> = None;
        let bland_threshold = 2 * (n + 1);
        let trace = dual_trace_enabled();
        // #928: in-place recoveries from a near-zero pivot, attempted only on a
        // deadline-carrying solve (see the unstable-pivot arm below). Capped per
        // solve so a persistently singular selection still reaches the cold
        // fallback promptly.
        let mut unstable_recoveries = 0usize;
        // Warm-restart **stall guard** (discopt F2). Bland's rule above makes the
        // dual loop cycle-free in exact arithmetic, but a warm re-solve after a
        // row-append can still spin near the *feasibility tolerance* in floating
        // point — the leaving-row violation oscillates just above `tol` (nvs01: the
        // two 8.7 s calls reached `max_iter` = 100 000 pivots, one with every pivot
        // degenerate and Bland engaged, the other with almost none flagged
        // degenerate so Bland never triggered). A cold solve of the same LP costs
        // ~5 ms. So we cap the *warm* loop at a size-derived budget well above any
        // healthy solve (≤25 pivots on this class) and, on trip, hand off to the
        // cold fallback the numerical-breakdown path already uses — returning the
        // identical optimum. The full `max_iter` remains the hard backstop when the
        // guard is disabled. Bland still runs below the cap, so the common case is
        // untouched; the cap only bounds the pathological tail.
        let stall_cap = if opts.warm_stall_guard {
            opts.warm_stall_cap(m, n)
        } else {
            opts.max_iter
        };
        // The loop index is the pivot count: each completed iteration performs one
        // pivot, and every early return happens at the loop top (before this
        // iteration's pivot), so `pivots` is exactly the number performed so far.
        // THRU-5: time the whole pivot loop (RAII, records on any return path).
        let _t_loop = crate::profile::Timer::new(crate::profile::Phase::DualPivotLoop);
        // Per-pivot work vectors, allocated once per solve and cleaned between
        // pivots by the entries the last pivot wrote. Allocating them per pivot
        // (six `m`- or `n`-vectors, zero-filled) was ~1.8 s of malloc/memset in the
        // 17.5 s root LP of piperout-d27 (m = 17 470, 14 749 pivots; py-spy).
        // Every vector is all `+0.0` (or `false`) when it is next written, which is
        // what the fresh allocation gave, so the arithmetic is unchanged.
        let mut rho = vec![0.0f64; m];
        let mut rho_nz: Vec<usize> = Vec::new();
        // Rows of `rho` whose bits are not `+0.0` (its nonzeros and any `-0.0`).
        let mut rho_dirty: Vec<usize> = Vec::new();
        let mut alpha_r = vec![0.0f64; n];
        let mut mark = vec![false; n];
        let mut touched: Option<Vec<usize>> = None;
        let mut touched_buf: Vec<usize> = Vec::new();
        // The last PRICE was the dense one: `alpha_r` may be nonzero anywhere.
        let mut alpha_r_dense = false;
        let mut raw_q = vec![0.0f64; m];
        let mut raw_q_col: Option<usize> = None;
        let mut alpha = vec![0.0f64; m];
        let mut rd = vec![0.0f64; m];
        // Sparse-solve state (`sparse_solves_enabled`): the solve outputs, and the
        // rows of `alpha` the last entering-column solve wrote.
        let sparse_solves = opts.dual_sparse_solves;
        let mut sp_rhs: Vec<(usize, f64)> = Vec::new();
        let mut sp_out: Vec<(usize, f64)> = Vec::new();
        let mut alpha_nz: Vec<usize> = Vec::new();
        let mut rd_rows: Vec<usize> = Vec::new();
        // The rows the leaving-row choice scans (`LeavingRows`): a superset of the
        // primal-infeasible slots, kept up to date from the rows each pivot changes.
        let mut rows = LeavingRows::new(m);
        let mut obj_bound_next = 0usize;
        // `xb` and `dvec` are the exact recomputes for the current basis and bound flags:
        // true from an empty ratio test's confirmation until the next pivot. A row
        // tolerated as noise changes neither, so the next one reuses them (#2795: on
        // maxcsp-geo50-20-d4-75-36's 33,000-row node LPs these recomputes and the full
        // certificate passes below were most of the tree's time).
        let mut exact_now = false;
        // Rows tolerated as noise since the last pivot.
        let mut noise_run = 0usize;
        // How often each sliver column was flipped ([`sliver_candidates`]).
        let mut sliver_flips: Vec<u8> = Vec::new();
        // [`super::primal::slack_upper_bounds`] of this LP, for those rows' rays.
        let mut noise_slack_ub: Option<Vec<f64>> = None;
        for pivots in 0..stall_cap {
            let bland = stall > bland_threshold;
            // Poll the wall-clock deadline (see SimplexOptions::deadline). On a
            // timeout, bank the progress instead of discarding it (#928): the
            // dual simplex maintains DUAL FEASIBILITY throughout, so the current
            // basis's row duals `y = B⁻ᵀc_B` evaluate (via the caller's
            // Neumaier–Shcherbina check) to the monotone best-so-far dual
            // objective — the tightest floor this solve has proved. Returning
            // `None` here (the pre-#928 behaviour) fell back to a cold primal
            // whose budget was already spent, so it bailed `IterLimit` from its
            // INITIAL basis and the recovered floor was near-useless: on the hda
            // node LP the banked floor was -141697 at ANY deadline fraction
            // while the LP optimum -64473 was fractions of a second away. The
            // status is still `IterLimit` — no consumer may trust `x`/`obj`
            // (the point is primal-infeasible mid-loop); only the dual candidate
            // is exported, and the caller independently verifies any bound built
            // from it (NS is sound for ANY multiplier vector). Non-deadline
            // difficulties (stall cap, unstable pivot, factorization loss) still
            // return `None` → cold fallback, which then shares the same
            // remaining deadline; and without `opts.bank_deadline_duals` (the
            // default — e.g. the MILP driver's own deadline route) the exit is
            // the legacy `None`, keeping that pivot path untouched. Polled every
            // 256 pivots to keep the now() cost negligible.
            // A heuristic sub-MIP's work budget (`crate::work::Limit`) stops the
            // loop the same way: deterministic, and only inside such a sub-MIP.
            //
            // The wall deadline is polled every `DEADLINE_POLL_PIVOTS`, not every 256:
            // a pivot on a 125k-column node LP costs milliseconds, so the 256 cadence
            // let a solve run on past its deadline (measured: finer polling took
            // ~0.1-0.2 s off a 125k-column MILP's overrun). `Instant::now()` is a
            // vDSO read (tens of ns), negligible against any pivot. The work
            // budget stays on the 256 cadence: it is deterministic, and moving where it
            // stops would move a sub-MIP's search (#912).
            if ((pivots & (super::DEADLINE_POLL_PIVOTS - 1)) == 0
                && crate::clock::over(opts.deadline))
                || ((pivots & 255) == 0 && crate::work::over_limit())
            {
                if opts.bank_deadline_duals {
                    return Some(banked_deadline_solve(
                        &mut lu, &basis, &slot_of, &stat, &xb, c, l, u, n, m, pivots,
                    ));
                }
                crate::profile::incr(crate::profile::Ctr::DualExitDeadline);
                return None;
            }
            // HiGHS's `bailoutOnDualObjective` (`HEkkDual.cpp`): the basis is dual
            // feasible, so the objective of the current basic solution is the dual
            // objective, which only rises. Past `objective_bound` (on the loop's
            // costs, every `OBJ_BOUND_POLL` pivots), confirm on the true costs: the
            // dual objective of `y = B^-T c_B` over the box, `b.y + sum_j min(d_j l_j,
            // d_j u_j)`, is a lower bound for the LP whatever `y` is. Above the bound,
            // stop and export that `y`; the caller proves the cutoff from it with a
            // safe bound before using it. A failed confirmation waits as HiGHS's
            // `reachedExactObjectiveBound` frequency does.
            if let Some(ob) = opts.objective_bound {
                if pivots >= obj_bound_next && (pivots & (OBJ_BOUND_POLL - 1)) == 0 {
                    let mut v = 0.0f64;
                    for (slot, &j) in basis.iter().enumerate() {
                        v += c[j] * xb[slot];
                    }
                    for j in 0..n {
                        if stat[j] == BASIC || c[j] == 0.0 {
                            continue;
                        }
                        let x = if stat[j] == AT_UPPER {
                            u[j]
                        } else if l[j] <= -INF {
                            0.0
                        } else {
                            l[j]
                        };
                        v += c[j] * x;
                    }
                    if v > ob {
                        crate::profile::incr(crate::profile::Ctr::DualObjBoundChecks);
                        let cc = self.clean_c.unwrap_or(c);
                        if let Some((lb, y)) = box_dual_objective(&mut lu, sp, cc, b, l, u, &basis)
                        {
                            if lb > ob {
                                crate::profile::incr(crate::profile::Ctr::DualObjBoundExit);
                                let mut sol = assemble(
                                    n,
                                    m,
                                    &basis,
                                    &slot_of,
                                    &stat,
                                    &xb,
                                    cc,
                                    l,
                                    u,
                                    LpStatus::IterLimit,
                                    pivots,
                                    y,
                                    Vec::new(),
                                );
                                sol.obj_bound_exit = true;
                                return Some(sol);
                            }
                        }
                        obj_bound_next = pivots + OBJ_BOUND_RETRY;
                    }
                }
            }
            // Periodic exact refresh to bound increment roundoff.
            if since_refresh >= refresh {
                let _t_refresh = crate::profile::Timer::new(crate::profile::Phase::DualRefresh);
                xb = tagged(
                    recompute_basic_values(&mut lu, sp, b, n, l, u, &stat),
                    crate::profile::Ctr::DualExitXbSolveFail,
                )?;
                rows.invalidate();
                dvec = refresh_rc!();
                since_refresh = 0;
            }

            // Leaving variable from the *maintained* `xb`. If it shows primal
            // feasibility, confirm with an *exact* recompute before declaring
            // optimality, and verify dual feasibility on *exact* reduced costs —
            // so a drifted increment can never return a wrong optimum.
            let t_chuzr = crate::profile::Timer::new(crate::profile::Phase::DualChuzr);
            let chosen = rows.select(
                &basis,
                &lb_b,
                &ub_b,
                &gamma,
                &xb,
                tol,
                bland,
                tolerated.as_deref(),
            );
            drop(t_chuzr);
            let (r, to_lower, delta) = match chosen {
                Some(sel) => sel,
                None => {
                    let _t_fin = crate::profile::Timer::new(crate::profile::Phase::DualFinish);
                    xb = tagged(
                        recompute_basic_values(&mut lu, sp, b, n, l, u, &stat),
                        crate::profile::Ctr::DualExitXbSolveFail,
                    )?;
                    rows.invalidate();
                    since_refresh = 0;
                    match select_leaving_slots(
                        m,
                        &basis,
                        &lb_b,
                        &ub_b,
                        &gamma,
                        &xb,
                        tol,
                        bland,
                        tolerated.as_deref(),
                    ) {
                        Some(sel) => sel,
                        None => {
                            dvec = refresh_rc!();
                            if dual_feasible(n, &stat, l, u, &dvec, tol) {
                                // In-engine refined recovery (discopt#364): if the
                                // working factor's growth signal flags possible digit
                                // loss, re-derive the optimality decision from a
                                // fresh, refinement-polished factorization of the
                                // same basis: x_B (a hidden primal infeasibility ->
                                // cold solve) AND the reduced costs (#2708: a hidden
                                // dual infeasibility -> cold solve), and certify with
                                // the sharper values. If the fresh factorization is
                                // refused, the basis is numerically singular and the
                                // flagged working factor is the only evidence of
                                // optimality: that is no certificate, so this also
                                // hands to the cold solve. Measured (#2708): on the
                                // nous1 node LP under feral's `MarkowitzSuhl`, growth
                                // 2.9e7, the fresh factor refused the final basis
                                // (rank 367 of 368), and certifying anyway returned
                                // `Optimal` at 1.21010 against HiGHS's 1.20608 with
                                // duals whose exact Lagrangian bound is -0.170. The
                                // primal side already refuses there (`LpAuditRowsFail`).
                                //
                                // growth is one-sided (see KAPPA_REFINE_TRIGGER): it
                                // cannot see a near-singular basis that elimination
                                // never had to fight. When the κ₁ check is enabled it
                                // covers that blind spot, and is evaluated *only* if
                                // growth stayed quiet — the 0.2% that already recover
                                // must not pay for an estimate whose answer they do
                                // not use.
                                let unstable =
                                    lu.growth().is_some_and(|g| g > GROWTH_REFINE_TRIGGER)
                                        || kappa_refine_trigger().is_some_and(|line| {
                                            basis_condition(&mut lu, sp, m, &basis)
                                                .is_some_and(|k| k > line)
                                        });
                                let mut refined: Option<(Vec<f64>, FeralLU)> = None;
                                if unstable {
                                    crate::profile::incr(
                                        crate::profile::Ctr::RefinedRecoveryAttemptsDual,
                                    );
                                    let Some((xb_r, mut fresh)) =
                                        refined_basic_values(sp, b, n, m, l, u, &basis, &stat)
                                    else {
                                        crate::profile::incr(
                                            crate::profile::Ctr::RefinedRecoveryFactorFailDual,
                                        );
                                        return None; // no fresh factor of B → cold fallback
                                    };
                                    if select_leaving_slots(
                                        m,
                                        &basis,
                                        &lb_b,
                                        &ub_b,
                                        &gamma,
                                        &xb_r,
                                        tol,
                                        bland,
                                        tolerated.as_deref(),
                                    )
                                    .is_some()
                                    {
                                        crate::profile::incr(
                                            crate::profile::Ctr::RefinedRecoveryRescuesDual,
                                        );
                                        return None; // sharper x_B infeasible → cold fallback
                                    }
                                    let dual_ok =
                                        refined_reduced_costs(&mut fresh, sp, c, n, &basis)
                                            .is_some_and(|(d_r, _)| {
                                                dual_feasible(n, &stat, l, u, &d_r, tol)
                                            });
                                    if !dual_ok {
                                        crate::profile::incr(
                                            crate::profile::Ctr::RefinedRecoveryDualInfeasDual,
                                        );
                                        return None; // sharper d infeasible → cold fallback
                                    }
                                    refined = Some((xb_r, fresh));
                                }
                                // Duals are exported from the fresh factor when there
                                // is one: the flagged working factor's are no sharper
                                // than its x_B.
                                let (refined_xb, mut fresh_lu) = match refined {
                                    Some((xb_r, f)) => (Some(xb_r), Some(f)),
                                    None => (None, None),
                                };
                                let xb_final: &[f64] = refined_xb.as_deref().unwrap_or(&xb);
                                // Unflagged: the working factor, whose refined solves
                                // are its plain ones (no numeric focus), bit for bit.
                                let cert_lu: &mut FeralLU = match fresh_lu.as_mut() {
                                    Some(f) => f,
                                    None => &mut lu,
                                };
                                if let Some(cc) = self.clean_c {
                                    if let Some((d_clean, y_clean)) =
                                        refined_reduced_costs(cert_lu, sp, cc, n, &basis)
                                    {
                                        if dual_feasible(n, &stat, l, u, &d_clean, tol) {
                                            crate::profile::incr(
                                                crate::profile::Ctr::DualCostPerturbCleanInLoop,
                                            );
                                            self.cleaned.set(true);
                                            let carry_out = DseCarry::store_opt(
                                                sp,
                                                &basis,
                                                (use_dse && opts.dual_dse_carry)
                                                    .then_some(&gamma[..]),
                                                opts.dual_lu_carry.then(|| {
                                                    (
                                                        std::mem::replace(&mut lu, FeralLU::new()),
                                                        updates,
                                                    )
                                                }),
                                            );
                                            return Some(DseCarry::attach(
                                                carry_out,
                                                assemble(
                                                    n,
                                                    m,
                                                    &basis,
                                                    &slot_of,
                                                    &stat,
                                                    xb_final,
                                                    cc,
                                                    l,
                                                    u,
                                                    LpStatus::Optimal,
                                                    pivots,
                                                    y_clean,
                                                    Vec::new(),
                                                ),
                                            ));
                                        }
                                    }
                                }
                                // Row duals `y = B⁻ᵀ c_B` for the safe dual bound;
                                // empty (caller falls back) if the btran fails.
                                let mut y: Vec<f64> = basis.iter().map(|&j| c[j]).collect();
                                let dual = if cert_lu.btran_refined(&mut y).is_ok() {
                                    y
                                } else {
                                    Vec::new()
                                };
                                let carry_out = DseCarry::store_opt(
                                    sp,
                                    &basis,
                                    (use_dse && opts.dual_dse_carry).then_some(&gamma[..]),
                                    opts.dual_lu_carry.then(|| {
                                        (std::mem::replace(&mut lu, FeralLU::new()), updates)
                                    }),
                                );
                                return Some(DseCarry::attach(
                                    carry_out,
                                    assemble(
                                        n,
                                        m,
                                        &basis,
                                        &slot_of,
                                        &stat,
                                        xb_final,
                                        c,
                                        l,
                                        u,
                                        LpStatus::Optimal,
                                        pivots,
                                        dual,
                                        Vec::new(),
                                    ),
                                ));
                            }
                            // Exact reduced costs reveal dual infeasibility (a drifted
                            // pivot): hand off to the robust cold solve.
                            crate::profile::incr(crate::profile::Ctr::DualExitDualInfeasAtOptimum);
                            return None;
                        }
                    }
                }
            };

            // #1013: a stalled warm loop hands the LP to the cold solve. `stall` is
            // the run of consecutive degenerate pivots — pivots that raise no dual
            // objective — and past `dual_stall_patience` the loop is not converging
            // slowly, it is stalled: no LP in the measured panel that converges warm
            // ever reaches this run length, and the ones that do reach it end in an
            // iteration limit, a cold fallback anyway, or a verdict that independent
            // solvers contradict. The action is the one every other difficulty in
            // this loop already takes — return `None` so the caller cold-solves —
            // so it cannot make a solve wrong, only slower or faster. The two
            // escapes that were supposed to cover this are both unreachable here:
            // Bland's rule needs `2·(n+1)` consecutive degenerate pivots (58 194 on
            // the panel's worst cell) and the F2 guard needs the size-derived pivot
            // cap (~10⁶).
            if opts.dual_stall_patience > 0 && stall >= opts.dual_stall_patience {
                crate::profile::incr(crate::profile::Ctr::DualDegenerateStallBails);
                return None;
            }

            // Pivot row ρ = e_rᵀ B⁻¹, then α_rj = ρ·A_j for every nonbasic j (kept
            // for both the ratio test and the incremental reduced-cost update). No
            // per-iteration `y = B⁻ᵀc_B` btran: the reduced costs are maintained.
            for &i in &rho_dirty {
                rho[i] = 0.0;
            }
            rho_dirty.clear();
            rho_nz.clear();
            let t_btran = crate::profile::Timer::new(crate::profile::Phase::DualBtran);
            if sparse_solves {
                // `rho` is all `+0.0` here and comes back with its nonzeros listed
                // ascending, as the dense scan below would list them.
                if lu
                    .btran_pivot_row(m, r, &mut rho, &mut rho_nz, &mut sp_out)
                    .is_err()
                {
                    crate::profile::incr(crate::profile::Ctr::DualExitRhoBtranFail);
                    return None;
                }
                rho_dirty.clone_from(&rho_nz);
            } else {
                rho[r] = 1.0;
                if lu.btran(&mut rho).is_err() {
                    crate::profile::incr(crate::profile::Ctr::DualExitRhoBtranFail);
                    return None;
                }
            }
            let rho_tick = lu.last_solve_tick();
            drop(t_btran);
            // HiGHS's DSE weight check (`HEkkDual::chooseRow`,
            // `acceptDualSteepestEdgeWeight`): the pivot row gives the exact weight
            // `||ρ||²` of the chosen row; store it, and if the updated weight was below
            // a quarter of it (the row looked too attractive), choose again with the
            // corrected weight instead of pivoting. Re-choosing the same row is then
            // accepted, so this cannot loop.
            let mut rho_norm2 = 0.0f64;
            if use_dse {
                let wr: f64 = if sparse_solves {
                    rho_nz.iter().map(|&i| rho[i] * rho[i]).sum()
                } else {
                    rho.iter().map(|v| v * v).sum()
                };
                rho_norm2 = wr;
                let updated = gamma[r];
                if dse_switch_armed {
                    dse_switch.assess_weight_error(wr, updated);
                }
                gamma[r] = wr.max(1e-4);
                if updated < 0.25 * wr {
                    crate::profile::incr(crate::profile::Ctr::DualDseWeightRejects);
                    continue;
                }
            }
            let t_price = crate::profile::Timer::new(crate::profile::Phase::DualPrice);
            // Row-wise when `ρ` is sparse (HiGHS's PRICE): only the rows where `ρ` is
            // nonzero are visited, and `touched` lists the nonbasic columns
            // the pivot row can be nonzero on, so the ratio test and the reduced-cost
            // update skip the rest. Bit-identical to the column dots: with every
            // column's rows ascending (`rows_ascending`, checked once), each α_rj
            // receives the same nonzero terms in the same order from 0.0, and a skipped
            // `ρ_i = 0` term only ever added ±0 to a sum that is never −0.
            // Measured (2026-11-13, `highs-mip-replacement-plan.md` §8.6): the root LP
            // of piperout-d27 ran 27 s here against HiGHS's 0.66 s.
            if !sparse_solves {
                for (i, &v) in rho.iter().enumerate() {
                    if v.to_bits() != 0 {
                        rho_dirty.push(i);
                        if v != 0.0 {
                            rho_nz.push(i);
                        }
                    }
                }
            }
            match touched.take() {
                Some(mut t) => {
                    for &j in &t {
                        alpha_r[j] = 0.0;
                        mark[j] = false;
                    }
                    t.clear();
                    touched_buf = t;
                }
                None if alpha_r_dense => alpha_r.fill(0.0),
                None => {}
            }
            alpha_r_dense = false;
            if rows_ok && (rho_nz.len() as f64) <= COL_PRICE_DENSITY * m as f64 {
                let rows = row_copy
                    .get_or_insert_with(|| sp.transpose_rows(m).partition(|j| stat[j] == BASIC));
                let mut t = std::mem::take(&mut touched_buf);
                // HiGHS's switch: track the touched columns while they stay
                // hyper-sparse, then accumulate the remaining rows densely.
                let track_cap = (HYPER_PRICE_DENSITY * n as f64) as usize;
                let mut next = 0;
                while next < rho_nz.len() && t.len() <= track_cap {
                    let i = rho_nz[next];
                    let yi = rho[i];
                    let (cols, vals) = rows.nonbasic_row(i);
                    for (&j, &a) in cols.iter().zip(vals) {
                        let j = j as usize;
                        alpha_r[j] += yi * a;
                        if !mark[j] {
                            mark[j] = true;
                            t.push(j);
                        }
                    }
                    next += 1;
                }
                if next < rho_nz.len() {
                    for &i in &rho_nz[next..] {
                        let yi = rho[i];
                        let (cols, vals) = rows.nonbasic_row(i);
                        for (&j, &a) in cols.iter().zip(vals) {
                            alpha_r[j as usize] += yi * a;
                        }
                    }
                    for &j in &t {
                        mark[j] = false;
                    }
                    t.clear();
                    // HiGHS's `priceByRowDenseResult`: once the row has been
                    // accumulated densely, one pass lists its entries (ascending),
                    // and the ratio test and the reduced-cost update walk the list
                    // instead of all `n` columns. Every entry the accumulation
                    // wrote is listed (`-0.0` included, so the next pivot's clean
                    // still reaches it); an unlisted column holds `+0.0`, which no
                    // consumer distinguishes from absent.
                    for (j, a) in alpha_r.iter().enumerate() {
                        if a.to_bits() != 0 {
                            t.push(j);
                        }
                    }
                    touched = Some(t);
                    crate::profile::incr(crate::profile::Ctr::DualRowwisePriceDense);
                } else {
                    touched = Some(t);
                }
                crate::profile::incr(crate::profile::Ctr::DualRowwisePrice);
            } else {
                alpha_r_dense = true;
                for (j, arj) in alpha_r.iter_mut().enumerate() {
                    if stat[j] != BASIC {
                        *arj = sp.dot(j, &rho);
                    }
                }
            }

            drop(t_price);
            let t_ratio = crate::profile::Timer::new(crate::profile::Phase::DualRatio);
            // Bound-flipping (long-step) dual ratio test on the *maintained*
            // reduced costs: walk eligible breakpoints in increasing |d_j/α_rj|,
            // flipping each finite-bounded one to its opposite bound until the
            // infeasibility `delta` is closed; the last breakpoint enters. If no
            // column is eligible the LP is primal-infeasible — but confirm on
            // *exact* reduced costs first, since a drifted `dvec` could spuriously
            // empty the set. Flips only change which bound a nonbasic sits at.
            let cols = touched.as_deref();
            let mut cand = build_candidates(n, cols, &stat, l, u, &alpha_r, &dvec, to_lower, tol);
            if cand.is_empty() {
                if !exact_now {
                    dvec = refresh_rc!();
                    cand = build_candidates(n, cols, &stat, l, u, &alpha_r, &dvec, to_lower, tol);
                }
                if cand.is_empty() {
                    if !exact_now {
                        xb = tagged(
                            recompute_basic_values(&mut lu, sp, b, n, l, u, &stat),
                            crate::profile::Ctr::DualExitXbSolveFail,
                        )?;
                        rows.invalidate();
                        exact_now = true;
                    }
                    // #2858: the ratio test leaves out columns whose box is narrower than
                    // `tol`, but a large pivot-row entry times that width can be the
                    // whole violation. With no other column eligible they are tried
                    // before the row is called infeasible ([`sliver_candidates`]).
                    if sliver_columns_enabled() {
                        let (wrong_side, slivers) =
                            sliver_candidates(n, &stat, l, u, &alpha_r, &dvec, to_lower, tol);
                        sliver_flips.resize(n, 0);
                        if wrong_side
                            .iter()
                            .any(|&j| sliver_flips[j] >= sliver_flip_limit())
                        {
                            // The flips and the pivots between them repeat: these
                            // columns do not repair the row. It ends as one that no
                            // column repairs.
                            crate::profile::incr(crate::profile::Ctr::DualSliverCycles);
                        } else if !wrong_side.is_empty() {
                            crate::profile::incr(crate::profile::Ctr::DualSliverFlips);
                            #[cfg(test)]
                            SLIVER_FLIPS_SEEN.with(|k| k.set(k.get() + 1));
                            for &j in &wrong_side {
                                sliver_flips[j] = sliver_flips[j].saturating_add(1);
                                stat[j] = if stat[j] == AT_LOWER {
                                    AT_UPPER
                                } else {
                                    AT_LOWER
                                };
                            }
                            xb = tagged(
                                recompute_basic_values(&mut lu, sp, b, n, l, u, &stat),
                                crate::profile::Ctr::DualExitXbSolveFail,
                            )?;
                            rows.invalidate();
                            exact_now = false;
                            continue;
                        } else if !slivers.is_empty() {
                            crate::profile::incr(crate::profile::Ctr::DualSliverPivots);
                            cand = slivers;
                        }
                    }
                }
                if cand.is_empty() {
                    // Farkas dual ray: the leaving row's `ρ = eᵣᵀ B⁻¹`. With the ratio
                    // test finding no entering column, `ρ` (or `−ρ`) is a candidate
                    // direction along which `bᵀy` beats the box-max of `(Aᵀy)ᵀz`. But a
                    // warm re-solve on an ill-conditioned / cut-augmented LP can empty
                    // the candidate set *numerically* on a feasible LP (discopt C-39:
                    // kall_circles / nvs06-cut), so a returned `Infeasible` here can be
                    // a numerical false-infeasible. Verify the ray *inside the engine*
                    // (the same Neumaier–Shcherbina test the caller applies): only a
                    // certified ray returns `Infeasible`; otherwise return `None` so the
                    // caller cold-falls-back to the trusted two-phase primal solve
                    // (which self-verifies its own phase-1 verdict), never emitting a
                    // false `Infeasible`.
                    // A noise-level row (`dual_noise_rows`) is tolerated when its ray does
                    // not certify, so only the floating-point rungs are worth paying for.
                    let noise_row = opts.dual_noise_rows && delta <= NOISE_ROW_TOL;
                    let certified = if noise_row {
                        let by_row = row_copy.get_or_insert_with(|| {
                            sp.transpose_rows(m).partition(|j| stat[j] == BASIC)
                        });
                        let support = ray_support(by_row, &rho_nz, n);
                        let support = support.as_deref().map(|cols| (&rho_nz[..], cols));
                        super::primal::farkas_ray_certifies_support(
                            &rho,
                            support,
                            &mut noise_slack_ub,
                            sp,
                            n,
                            m,
                            b,
                            l,
                            u,
                        )
                    } else {
                        // #2225: the exact rung may start from this basis's own ray.
                        let _hint = super::farkas_exact::BasisHint::set(&basis, r);
                        super::primal::farkas_ray_certifies_cols(
                            opts.deadline,
                            &rho,
                            sp,
                            n,
                            m,
                            b,
                            l,
                            u,
                        )
                    };
                    if certified {
                        // #2225: export the ray the exact rung proved, when it did.
                        let mut ray = rho.clone();
                        super::primal::adopt_certified_ray(&mut ray);
                        return Some(assemble(
                            n,
                            m,
                            &basis,
                            &slot_of,
                            &stat,
                            &xb,
                            c,
                            l,
                            u,
                            LpStatus::Infeasible,
                            pivots,
                            ray,
                            Vec::new(),
                        ));
                    }
                    if opts.dual_noise_rows && delta <= NOISE_ROW_TOL {
                        // The leaving row is violated by no more than HiGHS's primal
                        // feasibility tolerance, no column can repair it (empty ratio
                        // test) and its ray proves nothing: the LP is feasible to that
                        // tolerance along this row (measured on neos17's cut LP: every
                        // such exit was a basic variable at 1.0e-9 / 1.96e-9 above a
                        // bound of 0 on an LP HiGHS solves to optimality). Leave the
                        // row out instead of sending a feasible LP cold. The bound the
                        // caller takes is the Neumaier-Shcherbina bound on the duals,
                        // valid whatever the primal residual.
                        crate::profile::incr(crate::profile::Ctr::DualNoiseRowTolerated);
                        let tol_rows = tolerated.get_or_insert_with(|| vec![false; n]);
                        tol_rows[basis[r]] = true;
                        noise_run += 1;
                        if noise_run == noise_row_run() {
                            // `noise_run` of them in a row on one basis: the rest at this
                            // level are left out together ([`noise_row_run`]).
                            for (i, &bi) in basis.iter().enumerate() {
                                if LeavingRows::violation(lb_b[i], ub_b[i], xb[i], tol)
                                    .is_some_and(|(v, _)| v <= NOISE_ROW_TOL)
                                {
                                    tol_rows[bi] = true;
                                }
                            }
                            crate::profile::incr(crate::profile::Ctr::DualNoiseRowsLeftOut);
                        }
                        continue;
                    }
                    crate::profile::incr(crate::profile::Ctr::DualExitFarkasUncertified);
                    dump_uncertified_lp(
                        sp,
                        m,
                        n,
                        c,
                        l,
                        u,
                        b,
                        &rho,
                        delta,
                        xb[r],
                        &self.basis,
                        &self.stat,
                    );
                    // #2225: a caller inside `ExactFarkasNotNeeded` (a primal heuristic's
                    // completion LP) reads every non-`Optimal` status as "no point", so
                    // the cold primal re-solve that guards against a false infeasible
                    // verdict buys it nothing it uses. HiGHS's `tryRoundedPoint` takes
                    // its dual simplex's infeasible verdict as is. Measured on a MIPcc27
                    // vertex-cover IIS probe: the warm completion LPs ended here and
                    // each cold re-solve took about 5,000 phase-1 pivots.
                    if super::farkas_exact::exact_farkas_not_needed()
                        && super::primal::heur_skip_drive_out_enabled()
                    {
                        crate::profile::incr(crate::profile::Ctr::HeurDualUncertifiedKept);
                        return Some(assemble(
                            n,
                            m,
                            &basis,
                            &slot_of,
                            &stat,
                            &xb,
                            c,
                            l,
                            u,
                            LpStatus::Numerical,
                            pivots,
                            rho.clone(),
                            Vec::new(),
                        ));
                    }
                    // #2676: the deadline passed, possibly inside the exact check: the
                    // exit of the poll above.
                    if crate::clock::over(opts.deadline) {
                        if opts.bank_deadline_duals {
                            return Some(banked_deadline_solve(
                                &mut lu, &basis, &slot_of, &stat, &xb, c, l, u, n, m, pivots,
                            ));
                        }
                        crate::profile::incr(crate::profile::Ctr::DualExitDeadline);
                    }
                    return None;
                }
            }
            exact_now = false;
            noise_run = 0;
            // Ratio-test state for the per-pivot trace (written only when tracing).
            let (mut trace_stop, mut trace_ncand) = (0usize, 0usize);
            let (q, flips): (usize, Vec<usize>) = if bland {
                cand.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap_or(std::cmp::Ordering::Equal));
                // Bland (anti-cycling): the plain min-ratio dual pivot with the
                // smallest-index tie-break and NO bound flips (a short step). The
                // long-step bound-flipping below can revisit a basis under
                // degeneracy; the smallest-index rule provably cannot cycle.
                let min_ratio = cand[0].1;
                let q = cand
                    .iter()
                    .filter(|&&(_, ratio, _)| ratio <= min_ratio + tol)
                    .map(|&(j, _, _)| j)
                    .min()
                    .expect("cand is non-empty");
                (q, Vec::new())
            } else {
                // Walk breakpoints, flipping finite-bounded ones until `delta` is
                // closed. The last candidate is always taken as the entering column
                // (never flipped), so even if the bound gaps can't fully close
                // `delta` the step is a valid dual pivot and the search progresses.
                let (q, flips) = bfrt_walk(&cand, l, u, delta, tol);
                crate::profile::incr_by(crate::profile::Ctr::DualRatioCands, cand.len() as u64);
                crate::profile::incr_by(
                    crate::profile::Ctr::DualRatioWalked,
                    flips.len() as u64 + 1,
                );
                if trace {
                    trace_stop = flips.len();
                    trace_ncand = cand.len();
                }
                (q, flips)
            };
            // Apply the bound flips (no basis change); their effect on x_B and the
            // reduced costs is realized by the next iteration's exact recompute.
            for &j in &flips {
                stat[j] = if stat[j] == AT_LOWER {
                    AT_UPPER
                } else {
                    AT_LOWER
                };
            }

            drop(t_ratio);
            let t_ftran = crate::profile::Timer::new(crate::profile::Phase::DualFtran);
            // Entering column α = B⁻¹A_q for the Devex weight update (and reused as
            // the raw column for the product-form basis update). Scattered from the
            // CSC view into a dense buffer (O(nnz_q)), not read from a dense matrix.
            if let Some(qp) = raw_q_col.take() {
                for &i in sp.col(qp).0 {
                    raw_q[i] = 0.0;
                }
            }
            sp.scatter(q, &mut raw_q);
            raw_q_col = Some(q);
            if sparse_solves {
                for &i in &alpha_nz {
                    alpha[i] = 0.0;
                }
                alpha_nz.clear();
                if lu
                    .ftran_pivot_col(m, sp.col(q), &mut alpha, &mut alpha_nz, &mut sp_out)
                    .is_err()
                {
                    crate::profile::incr(crate::profile::Ctr::DualExitAlphaFtranFail);
                    return None;
                }
                crate::profile::incr(crate::profile::Ctr::DualSparseSolvePivots);
            } else {
                alpha.copy_from_slice(&raw_q);
                if lu.ftran(&mut alpha).is_err() {
                    crate::profile::incr(crate::profile::Ctr::DualExitAlphaFtranFail);
                    return None;
                }
            }
            let alpha_tick = lu.last_solve_tick();
            drop(t_ftran);
            let piv = alpha[r];
            if piv.abs() <= tol {
                // Unstable (near-zero) pivot. Without the recovery this hands off
                // to the robust cold fallback.
                //
                // #928 motivated the recovery from the deadline side: the
                // hand-off forfeits the dual loop's anytime floor — the cold
                // primal proves no usable bound
                // mid-run, so if IT is then cut by the deadline the recovered
                // floor collapses to the trivial `g(y=0)` box bound (measured on
                // the hda node LP: floor -141697 vs optimum -64473 at every
                // deadline fraction, after this very bail at pivot 563). The tiny
                // pivot is usually Forrest–Tomlin update drift, and the existing
                // recovery for drift is refactorize + exact recompute — so do
                // that in place and re-select, keeping the (monotone-bound) dual
                // loop alive.
                //
                // But nothing in that reasoning is about deadlines, and #1008 R1
                // is what a deadline-shaped gate costs: on QPLIB_2170's root
                // relaxation the recovery fires once at `time_limit=40` and the
                // LP solves to `optimal 0`; at `time_limit=None` the bail fires
                // once instead and the caller gets nothing — same LP, same
                // starting basis. The gate is now its own option, so a caller can
                // ask for the recovery without inventing a deadline to get it.
                //
                // Bounded: a few attempts per solve, then the old
                // cold bail; a genuinely singular selection re-trips immediately
                // and exits through it. Sound: refactorize + exact recompute is
                // the loop's soundness anchor already, and no pivot is taken on
                // the near-zero element.
                if opts.recover_unstable_pivot && unstable_recoveries < UNSTABLE_RECOVERY_MAX {
                    unstable_recoveries += 1;
                    if lu.factorize_basis(m, sp, &basis).is_ok() {
                        xb = tagged(
                            recompute_basic_values(&mut lu, sp, b, n, l, u, &stat),
                            crate::profile::Ctr::DualExitXbSolveFail,
                        )?;
                        rows.invalidate();
                        dvec = refresh_rc!();
                        updates = 0;
                        since_refresh = 0;
                        crate::profile::incr(crate::profile::Ctr::DualUnstablePivotRecoveries);
                        continue;
                    }
                }
                crate::profile::incr(crate::profile::Ctr::DualUnstablePivotBails);
                return None; // unstable (near-zero) pivot → robust cold fallback
            }
            // HiGHS `HEkkDual::updateVerify`, before the pivot is taken, on the `HFactor`
            // route (`FeralLU::pivot_in_trouble`): the pivot from the column (`piv`)
            // against the one from the row (`alpha_r[q]`, PRICE). On disagreement,
            // refactorize the current basis and choose again, as the unstable-pivot
            // recovery above does (the bound flips already applied are realized by the
            // exact recompute).
            if updates > 0
                && lu.wants_pivot_verify()
                && lu.pivot_in_trouble(piv, alpha_r[q], updates)
            {
                crate::profile::incr(crate::profile::Ctr::DualPivotTroubleRefactors);
                crate::profile::incr(crate::profile::Ctr::DualRefactorizations);
                if lu.factorize_basis(m, sp, &basis).is_err() {
                    crate::profile::incr(crate::profile::Ctr::DualExitRefacFail);
                    return None;
                }
                xb = tagged(
                    recompute_basic_values(&mut lu, sp, b, n, l, u, &stat),
                    crate::profile::Ctr::DualExitXbSolveFail,
                )?;
                rows.invalidate();
                dvec = refresh_rc!();
                updates = 0;
                since_refresh = 0;
                continue;
            }
            let t_dse = crate::profile::Timer::new(crate::profile::Phase::DualDseUpdate);
            if use_dse {
                // Forrest-Goldfarb dual steepest edge, as HiGHS's
                // `updateWeightDualSteepestEdge`: with `ρ` the pivot row (current basis),
                // `w_r = ||ρ||²` exactly, `τ = B⁻¹ρᵀ`, and for every other slot on the
                // entering column's support
                // `w_i ← w_i - 2 (α_i/α_r) τ_i + (α_i/α_r)² w_r` (floored at 1e-4);
                // the entering slot gets `w_r / α_r²`. Off the support `α_i = 0` and
                // the weight is unchanged.
                const MIN_W: f64 = 1e-4;
                let wr = rho_norm2;
                let mut tau_count = m;
                let updated = |w: f64, ai: f64, ti: f64| {
                    let ratio = ai / piv;
                    (w + ratio * (ratio * wr - 2.0 * ti)).max(MIN_W)
                };
                if sparse_solves {
                    // `tau_at[k]` is `τ` at slot `alpha_nz[k]`, the only places it is read.
                    let solved = lu.ftran_dse(
                        m,
                        &rho,
                        &rho_nz,
                        &alpha_nz,
                        &mut tau_at,
                        &mut tau,
                        &mut sp_out,
                    );
                    let Ok(nnz) = solved else {
                        crate::profile::incr(crate::profile::Ctr::DualExitAlphaFtranFail);
                        return None;
                    };
                    tau_count = nnz;
                    for (&i, &ti) in alpha_nz.iter().zip(&tau_at) {
                        if i != r {
                            gamma[i] = updated(gamma[i], alpha[i], ti);
                        }
                    }
                } else {
                    tau.copy_from_slice(&rho);
                    if lu.ftran(&mut tau).is_err() {
                        crate::profile::incr(crate::profile::Ctr::DualExitAlphaFtranFail);
                        return None;
                    }
                    for i in 0..m {
                        if i != r && alpha[i] != 0.0 {
                            gamma[i] = updated(gamma[i], alpha[i], tau[i]);
                        }
                    }
                }
                tau_tick = lu.last_solve_tick();
                gamma[r] = (wr / (piv * piv)).max(MIN_W);
                if dse_switch_armed {
                    // The iteration's result densities, as HiGHS records them in
                    // `chooseRow` (row_ep), `updateFtran` (col_aq), `tableauRowPrice`
                    // (row_ap) and `updateFtranDSE` (row_DSE); then
                    // `iterationAnalysis`'s switch test. Counting nonzeros is O(m) /
                    // O(n) only on the dense-solve route, which is O(m) / O(n) per
                    // pivot already.
                    let nz = |v: &[f64]| v.iter().filter(|x| **x != 0.0).count();
                    let mf = m as f64;
                    let col_aq = if sparse_solves {
                        alpha_nz.len()
                    } else {
                        nz(&alpha)
                    };
                    let row_dse = if sparse_solves { tau_count } else { nz(&tau) };
                    let row_ap = match touched.as_ref() {
                        Some(t) => t.len(),
                        None => nz(&alpha_r),
                    };
                    dse_switch.record_densities(
                        rho_nz.len() as f64 / mf,
                        col_aq as f64 / mf,
                        row_ap as f64 / n.max(1) as f64,
                        row_dse as f64 / mf,
                    );
                    dse_iterations += 1;
                    if let Some(reason) = dse_switch.switch_to_devex(dse_iterations, n) {
                        // `HEkkDual::initialiseDevexFramework`: every weight 1.
                        use_dse = false;
                        gamma.fill(1.0);
                        crate::profile::incr(match reason {
                            super::dse_switch::SwitchReason::Cost => {
                                crate::profile::Ctr::DualDseDevexSwitchCost
                            }
                            super::dse_switch::SwitchReason::Accuracy => {
                                crate::profile::Ctr::DualDseDevexSwitchAccuracy
                            }
                        });
                    }
                }
            } else {
                // Goldfarb–Reid dual Devex update (uses the still-current basis).
                let gamma_r = gamma[r];
                // Off the solve's support `alpha[i] = 0`, so `cand = 0` never beats
                // a weight (all are ≥ 1): walking the support is the same update.
                let mut devex = |i: usize| {
                    if i != r {
                        let cand = (alpha[i] / piv).powi(2) * gamma_r;
                        if cand > gamma[i] {
                            gamma[i] = cand;
                        }
                    }
                };
                if sparse_solves {
                    alpha_nz.iter().for_each(|&i| devex(i));
                } else {
                    (0..m).for_each(devex);
                }
                // Slot r now holds the entering variable; give it a fresh weight.
                gamma[r] = (gamma_r / (piv * piv)).max(1.0);
                if gamma[r] > 1e10 {
                    for g in gamma.iter_mut() {
                        *g = 1.0; // reframe when weights blow up
                    }
                }
            }

            // Pivot: q enters at slot r; leaving var pinned at the violated bound.
            drop(t_dse);
            let t_update = crate::profile::Timer::new(crate::profile::Phase::DualUpdate);
            let leaving = basis[r];

            // Degeneracy for anti-cycling: a dual pivot makes no dual-objective
            // progress when the entering variable's reduced cost is ≈ 0 (a
            // zero-length dual step). Consecutive such pivots are what cycle;
            // captured here (before `dvec[q]` is zeroed) and fed to `stall` below.
            let degenerate = dvec[q].abs() <= tol;

            // Incremental reduced-cost update (rank-1): d_j −= (d_q/piv)·α_rj for
            // every nonbasic j; the entering q becomes basic (0) and the leaving
            // column takes −d_q/piv. Bound flips don't change reduced costs.
            let theta_d = dvec[q] / piv;
            crate::profile::incr(crate::profile::Ctr::DualPivots);
            match touched.as_deref() {
                // α_rj = 0 off `touched`: those d_j are unchanged.
                Some(t) => {
                    for &j in t {
                        if stat[j] != BASIC && j != q {
                            dvec[j] -= theta_d * alpha_r[j];
                        }
                    }
                }
                None => {
                    for j in 0..n {
                        if stat[j] != BASIC && j != q {
                            dvec[j] -= theta_d * alpha_r[j];
                        }
                    }
                }
            }
            dvec[leaving] = -theta_d;
            dvec[q] = 0.0;

            // Incremental basic-value update. First the bound flips' RHS effect:
            // x_B −= B⁻¹(Σ_flipped A_j·Δx_j). Then the primal step driving the
            // leaving variable to its bound: x_B −= t·α_q, with the entering column
            // taking value v_q + t at slot r. (`stat` already reflects the flips;
            // q/leaving statuses are set just below, so `nb_value(q)` is its bound.)
            if !flips.is_empty() {
                if sparse_solves {
                    // The flipped columns' sum, accumulated in `rd` in the dense
                    // route's order, then handed over by its touched rows (sorted)
                    // and `rd` cleaned by them.
                    for &j in &flips {
                        let gap = u[j] - l[j];
                        let dxj = if stat[j] == AT_UPPER { gap } else { -gap };
                        let (rows, vals) = sp.col(j);
                        for (k, &rr) in rows.iter().enumerate() {
                            if rd[rr].to_bits() == 0 {
                                rd_rows.push(rr);
                            }
                            rd[rr] += vals[k] * dxj;
                        }
                    }
                    rd_rows.sort_unstable();
                    rd_rows.dedup();
                    sp_rhs.clear();
                    for &rr in &rd_rows {
                        if rd[rr] != 0.0 {
                            sp_rhs.push((rr, rd[rr]));
                        }
                        rd[rr] = 0.0;
                    }
                    rd_rows.clear();
                    if lu.ftran_sparse_uncached(m, &sp_rhs, &mut sp_out).is_err() {
                        crate::profile::incr(crate::profile::Ctr::DualExitFlipFtranFail);
                        return None;
                    }
                    for &(i, v) in &sp_out {
                        xb[i] -= v;
                        rows.touch(i);
                    }
                } else {
                    rows.invalidate();
                    rd.fill(0.0);
                    for &j in &flips {
                        let gap = u[j] - l[j];
                        let dxj = if stat[j] == AT_UPPER { gap } else { -gap };
                        let (rows, vals) = sp.col(j);
                        for (k, &rr) in rows.iter().enumerate() {
                            rd[rr] += vals[k] * dxj;
                        }
                    }
                    if lu.ftran(&mut rd).is_err() {
                        crate::profile::incr(crate::profile::Ctr::DualExitFlipFtranFail);
                        return None;
                    }
                    for (xi, ri) in xb.iter_mut().zip(rd.iter()) {
                        *xi -= *ri;
                    }
                }
            }
            let bound_p = if to_lower { l[leaving] } else { u[leaving] };
            let t = (xb[r] - bound_p) / piv;
            let v_q = nb_value(&stat, q);
            if sparse_solves {
                for &i in &alpha_nz {
                    xb[i] -= t * alpha[i];
                    rows.touch(i);
                }
            } else {
                for (xi, ai) in xb.iter_mut().zip(alpha.iter()) {
                    *xi -= t * *ai;
                }
                rows.invalidate();
            }
            xb[r] = v_q + t;
            // Slot `r`'s value and bounds both change (just below).
            rows.touch(r);

            stat[leaving] = if to_lower { AT_LOWER } else { AT_UPPER };
            slot_of[leaving] = -1;
            basis[r] = q;
            lb_b[r] = l[q];
            ub_b[r] = u[q];
            slot_of[q] = r as i64;
            stat[q] = BASIC;
            if let Some(rows) = row_copy.as_mut() {
                rows.enter_basis(q, sp.col(q).0);
                rows.leave_basis(leaving, sp.col(leaving).0);
            }
            drop(t_update);
            let t_luup = crate::profile::Timer::new(crate::profile::Phase::DualLuUpdate);
            lu.charge_solve_ticks(rho_tick + alpha_tick + tau_tick);
            tau_tick = 0.0;
            let need_refac = if sparse_solves {
                lu.update_pivot(r, &raw_q, piv)
            } else {
                lu.update(r, &raw_q)
            }
            .is_err();
            drop(t_luup);
            updates += 1;
            let due = refac_due(&lu, updates, refac_interval, refac_clock);
            if need_refac || due != RefacDue::No {
                // #1008 D3: attribute the trigger. Priority FT-fail > cap, matching
                // the primal loop's convention so the two are comparable.
                crate::profile::incr(match due {
                    _ if need_refac => crate::profile::Ctr::DualRefacFtFail,
                    RefacDue::Clock => crate::profile::Ctr::DualRefacClock,
                    RefacDue::UpdateLimit => crate::profile::Ctr::DualRefacUpdateLimit,
                    _ => crate::profile::Ctr::DualRefacCap,
                });
                crate::profile::incr(crate::profile::Ctr::DualRefactorizations);
                let t_refac = crate::profile::Timer::new(crate::profile::Phase::DualRefactor);
                if lu.factorize_basis(m, sp, &basis).is_err() {
                    crate::profile::incr(crate::profile::Ctr::DualExitRefacFail);
                    return None;
                }
                drop(t_refac);
                updates = 0;
                // Fresh factorization → reseed exact values, reset the drift clock.
                let _t_refresh = crate::profile::Timer::new(crate::profile::Phase::DualRefresh);
                xb = tagged(
                    recompute_basic_values(&mut lu, sp, b, n, l, u, &stat),
                    crate::profile::Ctr::DualExitXbSolveFail,
                )?;
                rows.invalidate();
                dvec = refresh_rc!();
                since_refresh = 0;
            } else {
                since_refresh += 1;
            }

            // Anti-cycling bookkeeping: a degenerate pivot advances the stall count
            // (and, once over the threshold, keeps Bland engaged); any productive
            // pivot resets it. Count Bland-mode pivots for observability.
            if bland {
                crate::profile::incr(crate::profile::Ctr::DualBlandActivations);
            }
            if degenerate {
                stall += 1;
                crate::profile::incr(crate::profile::Ctr::DualDegeneratePivots);
                crate::profile::record_max(crate::profile::Ctr::DualDegenerateRunMax, stall as u64);
                // #1013: the degeneracy-stall detector. It counts the *episode*
                // (exactly at the crossing), and is recorded whether or not the
                // bail below is enabled, so the signal stays measurable with the
                // mechanism off.
                if stall == DEGEN_ARM_RUN {
                    crate::profile::incr(crate::profile::Ctr::DualDegenerateRunArms);
                }
            } else {
                stall = 0;
            }
            if trace {
                // One line per pivot: the diagnostic for "is this a run of
                // zero-length steps on tiny pivots, or genuine cycling?" (#1013).
                eprintln!(
                    "DUALTRACE it={pivots} piv={:.6e} t={:.6e} dstep={:.6e} degen={} \
                     run={stall} ncand={trace_ncand} stop={trace_stop} flips={} \
                     bland={} delta={:.6e} q={q} qinf={} leave={leaving} r={r} lowr={}",
                    piv.abs(),
                    t.abs(),
                    theta_d.abs(),
                    degenerate as u8,
                    flips.len(),
                    bland as u8,
                    delta.abs(),
                    (u[q] >= INF || l[q] <= -INF) as u8,
                    to_lower as u8,
                );
            }
        }
        // Loop exhausted the pivot budget without converging. When the stall guard
        // set a size-derived cap below `max_iter`, this is a *stall trip* (F2):
        // record it so the cold-fallback it triggers is auditable and its
        // bound-neutrality (same optimum via the cold path) is measurable. When the
        // guard is off, `stall_cap == max_iter` and this is the plain iteration cap.
        if opts.warm_stall_guard && stall_cap < opts.max_iter {
            crate::profile::incr(crate::profile::Ctr::DualStallTrips);
        }
        crate::profile::incr(crate::profile::Ctr::DualExitPivotCap);
        // `dual_iter_limit_exit`: the run spent the solve's whole budget, so it ends
        // `IterLimit` as HiGHS's dual does (`HEkk::bailout` → `kIterationLimit`, no
        // re-solve). The cold fallback would spend up to `max_iter` more pivots on
        // the same LP and, on a node LP under the node iteration limit, end
        // `IterLimit` too. The basis is dual feasible, so the exported `y` is the
        // loop's best dual floor (a candidate the caller verifies, as for the
        // deadline exit above); `x` is not a primal point and no consumer may use it.
        if opts.dual_iter_limit_exit && stall_cap >= opts.max_iter {
            crate::profile::incr(crate::profile::Ctr::DualIterLimitExit);
            return Some(banked_deadline_solve(
                &mut lu, &basis, &slot_of, &stat, &xb, c, l, u, n, m, stall_cap,
            ));
        }
        None // stall cap / iteration cap → cold fallback
    }
}

/// #2142 B0: count a `None` before `?` propagates it, so every silent exit of
/// [`PreparedDual::run_dual`] names itself in the profile. Pure bookkeeping —
/// the `Option` is returned unchanged.
#[inline(always)]
fn tagged<T>(o: Option<T>, ctr: crate::profile::Ctr) -> Option<T> {
    if o.is_none() {
        crate::profile::incr(ctr);
    }
    o
}

/// Exact basic values `x_B = B⁻¹(b − Σ_nonbasic A_j x_j)` for the current basis.
/// The soundness anchor for the incremental dual loop: the maintained `xb` is
/// refreshed from this on a cadence and whenever optimality/infeasibility is
/// claimed, so a drifted increment never decides the returned result.
/// The right-hand side the basic-variable solve runs against:
/// `b − Σ_{nonbasic} A_j x_j` (so that `B x_B = rhs`).
fn reduced_rhs(
    sp: &SparseCols,
    b: &[f64],
    n: usize,
    l: &[f64],
    u: &[f64],
    stat: &[i8],
) -> Vec<f64> {
    let mut xb = b.to_vec();
    for j in 0..n {
        if stat[j] != BASIC {
            let v = if stat[j] == AT_UPPER {
                u[j]
            } else if l[j] <= -INF {
                0.0
            } else {
                l[j]
            };
            if v != 0.0 {
                let (rows, vals) = sp.col(j);
                for (k, &rr) in rows.iter().enumerate() {
                    xb[rr] -= vals[k] * v;
                }
            }
        }
    }
    xb
}

/// The ascending columns with an entry in one of the rows `nz`, or `None` when listing
/// them would visit more than about a quarter of the columns.
fn ray_support(by_row: &super::sparse::SparseRows, nz: &[usize], n: usize) -> Option<Vec<usize>> {
    let mut cols: Vec<usize> = Vec::new();
    for &i in nz {
        cols.extend(by_row.row(i).0.iter().map(|&j| j as usize));
        if cols.len() > n / 4 {
            return None;
        }
    }
    cols.sort_unstable();
    cols.dedup();
    Some(cols)
}

fn recompute_basic_values(
    lu: &mut FeralLU,
    sp: &SparseCols,
    b: &[f64],
    n: usize,
    l: &[f64],
    u: &[f64],
    stat: &[i8],
) -> Option<Vec<f64>> {
    let mut xb = reduced_rhs(sp, b, n, l, u, stat);
    if lu.ftran(&mut xb).is_err() {
        return None;
    }
    Some(xb)
}

/// Growth high-water ratio (feral#93) above which the optimality gate re-solves
/// `x_B` with a fresh refinement-polished factorization before certifying. A
/// benign basis has growth ≈ 1; only a factor that lost digits (≫ 1) pays for the
/// refined recompute, so well-conditioned nodes — the overwhelming majority — are
/// untouched.
const GROWTH_REFINE_TRIGGER: f64 = 1e4;

/// Condition-number line above which the optimality gate re-solves `x_B`, when
/// `DISCOPT_LP_KAPPA_RECOVERY` is on.
///
/// **Why a second trigger at all.** [`GROWTH_REFINE_TRIGGER`] reads
/// `‖U‖∞ / ‖U₀‖∞` — how far elimination pushed the factor. That is one-sided: on
/// a basis where no elimination happens, growth is exactly 1 however singular the
/// basis is (`linsolve::growth_is_blind_to_a_class_kappa_sees`). Measured over the
/// 66-instance `minlplib_nl` corpus at 20 s/instance, 335,033 confirmation points:
/// 677 (0.20%) trip growth, while 13,749 (4.10%) sit at growth ≤ 1e4 with
/// κ₁ > 1e10, the worst at growth exactly 1.000 and κ₁ ≈ 7.1e18.
///
/// Those κ₁ figures are the number *this* code path reads — the estimate against
/// the working factor, Forrest-Tomlin etas included — not a fresh refactorization.
/// The two were measured to be the same signal before the line was set: over the
/// same 335,033 points the cheap/fresh ratio has p01 = median = p99 = 1.0000 and
/// 100.00% of pairs agree within one order of magnitude (extremes 0.08 and 6.2).
///
/// **Why 1e12 and not the textbook line.** A solve against a basis of condition
/// `κ` carries relative error ≈ `κ·u`, `u = 2.2e-16`; setting that equal to the
/// feasibility tolerance the certified `x_B` is tested against gives `κ ≈ 4.5e6`.
/// That line is *useless as a trigger*: the same corpus puts the **median** κ₁ at
/// 1.39e6, with 52.0% of all confirmation points above 1e6, so recovery would run
/// on half of every solve. Real LP codes live with κ that large and lean on
/// refinement, which is what this engine already does. 1e12 is the line where the
/// error swamps the decision rather than merely approaching it: `κ·u ≈ 2e-4`, so
/// `x_B` has under four correct digits and the feasibility test that certifies it
/// is comparing noise. Below that, a refined recompute mostly re-confirms what the
/// working factor already said; above it, the answer is not trustworthy at all.
/// The measured exceedance curve is why the line lands here and not a decade
/// either side: 1e8 → 19.1% of confirmations, 1e10 → 4.10%, **1e12 → 2.66%**,
/// 1e14 → 0.92%. 1e12 is ≈ the 97.3rd percentile (p95 2.39e9, p99 8.03e13).
const KAPPA_REFINE_TRIGGER: f64 = 1e12;

/// The κ₁ line for the optimality-gate recovery, or `None` when the check is off.
///
/// Default **off**, and — per the three-state rule (CLAUDE.md §5, #1345) — this is
/// a **documented opt-in, not a stalled graduation**. A κ₁ trip makes the engine
/// certify a *different* `x_B`, and can send a node to the cold fallback that
/// would otherwise have returned `Optimal`, so it is bound-changing and the
/// graduation gate applies. **The panel has been run** — do not read this flag as
/// owing one.
///
/// `discopt_benchmarks/scripts/kappa_recovery_graduation_panel.py`, 66 instances of
/// `python/tests/data/minlplib_nl` × 2 arms, 20 s/instance, interleaved with the
/// arm order alternating:
///
/// - **Cert-clean bar: passed.** 543 executed checks, 0 violations, certification
///   48/48 in both arms, 0 status or certification disagreements, every incumbent
///   independently re-verified by the false-primal screen. The single loosened dual
///   bound (`heatexch_gen2`) was chased down and is a budget-boundary artifact: a
///   6-replicate interleaved control found it bimodal *within* the OFF arm, with
///   the within-OFF spread exactly equal to the OFF↔ON gap (7696.9029).
/// - **Fired, provably** (§6): 10,818 κ₁-caused refined recomputes over 12
///   instances, **5 of them rescues** — the refined `x_B` was primal-infeasible
///   where the working `x_B` looked feasible, so an optimality confirmation from a
///   basis with under four correct digits was averted. `nvs05` ON reaches the true
///   global optimum (5.470934111 vs. reference 5.470934108) where OFF finishes
///   7.6% above it.
/// - **Net-positive bar: not met.** Nodes +0.72% (5827 → 5869), wall +2.80%
///   (428.5 s → 440.6 s; one replicate per instance at load average 4–10, so treat
///   the wall figure as indicative, §9). `clay0303hfsg` is the cost shape to know:
///   +10,194 attempts, ≈54 refined recomputes per node on a 189-node solve.
///
/// **Why it is not the default, and what would change that.** The OFF arm produced
/// no wrong answer on this corpus, so ON buys the removal of a *latent* risk at a
/// measured cost — which is negative against §5's net-positive bar as written
/// (nodes / wall / bound). The `DISCOPT_TREE_SENTINEL_PRUNE_GUARD` precedent
/// graduated a soundness guard over exactly this objection, but it had a
/// *demonstrated* false certificate behind it and this does not. Two findings would
/// flip it: a corpus instance where the OFF arm certifies a bound the oracle
/// refutes (then it graduates as a soundness guard, cost irrelevant), or an
/// estimate cadence cheap enough to erase the +2.8% — the obvious candidate being
/// to re-estimate only after a refactorization or eta-count threshold rather than
/// at every confirmation point, which is what `clay0303hfsg` is paying for.
///
/// `1/true/on` selects [`KAPPA_REFINE_TRIGGER`]; an explicit positive float
/// overrides the line so the panel can sweep it.
///
/// Unrecognized input is refused rather than defaulted, for the reason on
/// [`parse_stall_patience`]: a typo in an A/B harness's arm that reads as a valid
/// setting makes the harness measure one arm twice.
fn kappa_refine_trigger() -> Option<f64> {
    static LINE: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *LINE.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_KAPPA_RECOVERY").unwrap_or_default();
        parse_kappa_recovery(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The parse table behind [`kappa_refine_trigger`], split out so the accepted and
/// rejected spellings are testable without a process-global `OnceLock`.
fn parse_kappa_recovery(raw: &str) -> Result<Option<f64>, String> {
    match raw.trim() {
        "" | "0" | "false" | "False" | "off" | "OFF" => Ok(None),
        "1" | "true" | "True" | "on" | "ON" => Ok(Some(KAPPA_REFINE_TRIGGER)),
        other => match other.parse::<f64>() {
            Ok(v) if v.is_finite() && v > 1.0 => Ok(Some(v)),
            _ => Err(format!(
                "DISCOPT_LP_KAPPA_RECOVERY={other:?} is not a recognized value. \
                 Use 1/true/on (κ₁ > {KAPPA_REFINE_TRIGGER:e}), 0/false/off (the \
                 default, disabled), or an explicit finite threshold > 1. A \
                 threshold ≤ 1 is rejected because κ₁ ≥ 1 always, so it would fire \
                 on every basis."
            )),
        },
    }
}

/// κ₁ of the current basis, estimated against the factor already in hand.
///
/// Rebuilds the basis columns the same way [`PreparedDual::prepare`] does — the
/// O(nnz) CSC slice, no dense `m × m` intermediate — and hands them to feral's
/// Hager–Higham estimator. Costs ≤ 11 ftran/btran solves against `lu`; it does
/// **not** refactorize, and needs no numeric-focus retention.
///
/// `None` means *no estimate*, never *well-conditioned*: the caller keeps the
/// decision it would have made without κ₁.
fn basis_condition(lu: &mut FeralLU, sp: &SparseCols, m: usize, basis: &[usize]) -> Option<f64> {
    let cols: Vec<Vec<(usize, f64)>> = basis
        .iter()
        .map(|&j| {
            let (rows, vals) = sp.col(j);
            rows.iter().zip(vals).map(|(&r, &v)| (r, v)).collect()
        })
        .collect();
    lu.condition_estimate_sparse(m, &cols)
}

/// Recompute `x_B` for the final basis via a **fresh** numeric-focus factorization
/// with iterative refinement (discopt#364). The dual's working factor accumulates
/// Forrest–Tomlin update error across pivots; a fresh factor of the same basis
/// carries none of it, and refinement then polishes the residual `b − B·x`, so the
/// optimality decision is made on the sharpest `x_B` available — recovered *inside*
/// the engine rather than by handing off to another solver. Returns the fresh factor
/// too, for the caller's refined duals (#2708). `None` if the fresh factorization or
/// refined solve fails: the caller then has no certificate for this basis.
#[allow(clippy::too_many_arguments)]
fn refined_basic_values(
    sp: &SparseCols,
    b: &[f64],
    n: usize,
    m: usize,
    l: &[f64],
    u: &[f64],
    basis: &[usize],
    stat: &[i8],
) -> Option<(Vec<f64>, FeralLU)> {
    // Sparse basis columns straight from the CSC view, in the canonical form
    // (sorted rows, exact zeros dropped) that `factorize` read off the dense
    // scatter this used to build -- so the route decision, the factor and the
    // refined solve are those of the dense build, at O(nnz) instead of O(m²)
    // (#2153: m = 22 501 on the GDPlib stranded_gas LOA master, where the dense
    // build made one recovery take 13-21 s of a 2 s MILP budget).
    let raw: Vec<Vec<(usize, f64)>> = basis
        .iter()
        .map(|&j| {
            let (rows, vals) = sp.col(j);
            rows.iter().zip(vals).map(|(&r, &v)| (r, v)).collect()
        })
        .collect();
    let cols = super::linsolve::canonical_sparse_columns(m, &raw);
    let mut lu = node_feral_lu().with_numeric_focus();
    lu.factorize_sparse(m, &cols).ok()?;
    let mut xb = reduced_rhs(sp, b, n, l, u, stat);
    lu.ftran_refined(&mut xb).ok()?;
    Some((xb, lu))
}

/// Exact reduced costs `d_j = c_j − yᵀA_j` (with `y = B⁻ᵀ c_B`) for every column,
/// returned together with the row duals `y` they were derived from (`y` falls out
/// of the computation for free; #928 banks it as the deadline floor candidate).
/// Basic columns get ≈0. Used to seed and periodically refresh the maintained
/// `dvec`, and to verify dual feasibility before `Optimal` is returned.
/// HiGHS's `near_optimal` test for a dual start (`HEkkDual::solve`): dual feasible
/// on the true costs, and at most 999 basic variables primal infeasible, none by
/// 1e-3 or more. `clean_c` is the true cost vector when the loop's `c` is perturbed;
/// otherwise the loop's own precondition (verified at `prepare`) is dual feasibility
/// on `c`. HiGHS counts infeasibilities at its primal feasibility tolerance; this
/// uses the loop's `tol`, the one its leaving-row choice uses. The primal test runs
/// first: it is O(m) and decides most starts, the dual one needs a BTRAN.
#[allow(clippy::too_many_arguments)]
fn dse_start_near_optimal(
    lu: &mut FeralLU,
    sp: &SparseCols,
    clean_c: Option<&[f64]>,
    n: usize,
    basis: &[usize],
    stat: &[i8],
    xb: &[f64],
    l: &[f64],
    u: &[f64],
    tol: f64,
) -> bool {
    let (mut num, mut max) = (0usize, 0.0f64);
    for (slot, &j) in basis.iter().enumerate() {
        let v = xb[slot];
        let infeas = (l[j] - v).max(v - u[j]);
        if infeas > tol {
            num += 1;
            max = max.max(infeas);
        }
    }
    if num >= 1000 || max >= 1e-3 {
        return false;
    }
    match clean_c {
        None => true,
        Some(cc) => match recompute_reduced_costs(lu, sp, cc, n, basis) {
            Some((d, _)) => dual_feasible(n, stat, l, u, &d, tol),
            None => false,
        },
    }
}

/// HiGHS `HEkk::computeDualSteepestEdgeWeights`: the exact dual steepest-edge weight
/// `||e_iᵀB⁻¹||²` of every basic slot, one BTRAN of a unit vector each, floored at
/// the loop's `1e-4` (HiGHS's `kMinDualSteepestEdgeWeight`). Each solve's result
/// density feeds the DSE-to-Devex switch's row_ep running average, as HiGHS's
/// `computeDualSteepestEdgeWeight` does. `false` (weights unusable) if a solve fails.
fn exact_dse_weights(
    lu: &mut FeralLU,
    m: usize,
    sparse: bool,
    gamma: &mut [f64],
    switch: &mut super::dse_switch::DseSwitch,
) -> bool {
    exact_dse_weights_at(lu, m, sparse, 0..m, gamma, switch)
}

/// [`exact_dse_weights`] of the given slots alone.
fn exact_dse_weights_at(
    lu: &mut FeralLU,
    m: usize,
    sparse: bool,
    slots: impl Iterator<Item = usize>,
    gamma: &mut [f64],
    switch: &mut super::dse_switch::DseSwitch,
) -> bool {
    let mf = m as f64;
    if sparse {
        let mut out: Vec<(usize, f64)> = Vec::new();
        for i in slots {
            // The last row's solve stays the cached packed BTRAN an update can reuse, as
            // it was when every row went through `btran_sparse`.
            let Ok((sum, nz)) = lu.btran_unit_norm2(m, i, i + 1 == m, &mut out) else {
                return false;
            };
            gamma[i] = sum.max(1e-4);
            switch.record_row_ep_density(nz as f64 / mf);
        }
    } else {
        let mut v = vec![0.0f64; m];
        for i in slots {
            v.fill(0.0);
            v[i] = 1.0;
            if lu.btran(&mut v).is_err() {
                return false;
            }
            gamma[i] = v.iter().map(|x| x * x).sum::<f64>().max(1e-4);
            let nz = v.iter().filter(|x| **x != 0.0).count();
            switch.record_row_ep_density(nz as f64 / mf);
        }
    }
    true
}

fn recompute_reduced_costs(
    lu: &mut FeralLU,
    sp: &SparseCols,
    c: &[f64],
    n: usize,
    basis: &[usize],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut y: Vec<f64> = basis.iter().map(|&j| c[j]).collect();
    if lu.btran(&mut y).is_err() {
        return None;
    }
    let mut d = vec![0.0; n];
    for (j, dj) in d.iter_mut().enumerate() {
        *dj = c[j] - sp.dot(j, &y);
    }
    Some((d, y))
}

/// [`recompute_reduced_costs`] with the row duals from `btran_refined`: refined
/// against the true basis on a numeric-focus factor (the fresh one of
/// [`refined_basic_values`]), and the plain `btran`, bit for bit, on any other.
fn refined_reduced_costs(
    lu: &mut FeralLU,
    sp: &SparseCols,
    c: &[f64],
    n: usize,
    basis: &[usize],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut y: Vec<f64> = basis.iter().map(|&j| c[j]).collect();
    if lu.btran_refined(&mut y).is_err() {
        return None;
    }
    let mut d = vec![0.0; n];
    for (j, dj) in d.iter_mut().enumerate() {
        *dj = c[j] - sp.dot(j, &y);
    }
    Some((d, y))
}

/// Most primal-infeasible basic variable by dual-Devex score `violation²/γ`, or
/// `None` if every basic variable is within its bounds (primal feasible). Returns
/// `(slot, to_lower, violation)` where `to_lower` is the bound the leaving
/// variable is pinned at. Pricing only — choosing any infeasible row is valid.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn select_leaving(
    m: usize,
    basis: &[usize],
    l: &[f64],
    u: &[f64],
    gamma: &[f64],
    xb: &[f64],
    tol: f64,
    bland: bool,
    tolerated: Option<&[bool]>,
) -> Option<(usize, bool, f64)> {
    let lb: Vec<f64> = basis.iter().map(|&j| l[j]).collect();
    let ub: Vec<f64> = basis.iter().map(|&j| u[j]).collect();
    select_leaving_slots(m, basis, &lb, &ub, gamma, xb, tol, bland, tolerated)
}

/// The dual loop's leaving-row candidates, as HiGHS keeps them (`HEkkDualRHS`'s
/// infeasibility list, updated from the rows a pivot changes): a list that is always a
/// superset of the primal-infeasible slots. A pivot changes `x_B` only on the support
/// of its solves and slot `r`, so those are the only rows that can join; a row that
/// stops being violated is dropped on the next scan; any full recompute of `x_B`
/// invalidates the list, and the next choice rebuilds it with one full scan.
///
/// [`Self::select`] makes exactly [`select_leaving_slots`]'s choice: the same
/// candidates (the superset adds only rows that are not violated, which the scan skips
/// too) and the same tie rule (the scan keeps the first strict maximum in slot order,
/// i.e. the smallest slot among equal scores; Bland's minimum variable is
/// order-free). The loop's verdict never rests on it: an empty choice still goes to the
/// full recompute and full scan before `Optimal` is declared.
/// Measured on neos-799711's cold dual (m = 59,218): the full scan was 131 us of the
/// pivot against HiGHS's 6 us for its CHUZR.
struct LeavingRows {
    list: Vec<usize>,
    mark: Vec<bool>,
    valid: bool,
}

impl LeavingRows {
    fn new(m: usize) -> Self {
        LeavingRows {
            list: Vec::new(),
            mark: vec![false; m],
            valid: false,
        }
    }

    /// `x_B` (or a slot's bounds) changed wholesale: rebuild at the next choice.
    fn invalidate(&mut self) {
        self.valid = false;
    }

    /// Slot `i`'s value or bounds changed: it may have become violated.
    fn touch(&mut self, i: usize) {
        if self.valid && !self.mark[i] {
            self.mark[i] = true;
            self.list.push(i);
        }
    }

    fn violation(li: f64, ui: f64, xi: f64, tol: f64) -> Option<(f64, bool)> {
        // As `select_leaving_slots`: a sentinel side (`±INF`) is no bound at all. `&`,
        // not `&&`: which side is violated is a coin toss, so only the violated-or-not
        // test should be a branch.
        let below = (li > -INF) & (xi < li - tol);
        let above = (ui < INF) & (xi > ui + tol);
        if below | above {
            Some((if below { li - xi } else { xi - ui }, below))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn select(
        &mut self,
        basis: &[usize],
        lb: &[f64],
        ub: &[f64],
        gamma: &[f64],
        xb: &[f64],
        tol: f64,
        bland: bool,
        tolerated: Option<&[bool]>,
    ) -> Option<(usize, bool, f64)> {
        if !self.valid {
            for &i in &self.list {
                self.mark[i] = false;
            }
            self.list.clear();
            for i in 0..xb.len() {
                if Self::violation(lb[i], ub[i], xb[i], tol).is_some() {
                    self.mark[i] = true;
                    self.list.push(i);
                }
            }
            self.valid = true;
        }
        let mut r: Option<usize> = None;
        let mut best_score = 0.0f64;
        let mut best_var = usize::MAX;
        let mut to_lower = true;
        let mut delta = 0.0f64;
        let mut k = 0;
        while k < self.list.len() {
            let i = self.list[k];
            let Some((v, lo)) = Self::violation(lb[i], ub[i], xb[i], tol) else {
                // No longer violated: out of the list (order is irrelevant to the
                // choice, see the tie rule).
                self.mark[i] = false;
                self.list.swap_remove(k);
                continue;
            };
            k += 1;
            let bi = basis[i];
            if v <= NOISE_ROW_TOL && tolerated.is_some_and(|t| t.get(bi).copied().unwrap_or(false))
            {
                continue;
            }
            let score = v * v / gamma[i];
            let take = if bland {
                bi < best_var
            } else {
                score > best_score || (score == best_score && r.is_some_and(|b| i < b))
            };
            if take {
                best_score = score;
                best_var = bi;
                r = Some(i);
                to_lower = lo;
                delta = v;
            }
        }
        r.map(|r| (r, to_lower, delta))
    }
}

/// [`select_leaving`] with the basic variables' bounds by slot (`lb[i] = l[basis[i]]`,
/// `ub[i] = u[basis[i]]`): the same values read in slot order instead of through
/// `basis`, so the scan streams instead of gathering. Same rows, same order, same
/// choice. Measured (2026-11-13, piperout-d27 root LP, m = 17,470): the gather scan
/// was 2.0 s of 20 s.
#[allow(clippy::too_many_arguments)]
fn select_leaving_slots(
    m: usize,
    basis: &[usize],
    lb: &[f64],
    ub: &[f64],
    gamma: &[f64],
    xb: &[f64],
    tol: f64,
    bland: bool,
    tolerated: Option<&[bool]>,
) -> Option<(usize, bool, f64)> {
    let mut r = None;
    let mut best_score = 0.0f64;
    // Bland's rule tracks the smallest *variable* index among infeasible rows.
    let mut best_var = usize::MAX;
    let mut to_lower = true;
    let mut delta = 0.0f64;
    for i in 0..m {
        // A sentinel side (`±INF`, 1e20) is no bound at all. Testing it as one made
        // a basic free column that drifted past 1e20 "leave" pinned AT 1e20, so a
        // warm re-solve ended `Optimal` with columns sitting at x = 1e20.
        let (li, ui, xi) = (lb[i], ub[i], xb[i]);
        let viol = if li > -INF && xi < li - tol {
            Some((li - xi, true))
        } else if ui < INF && xi > ui + tol {
            Some((xi - ui, false))
        } else {
            continue;
        };
        let bi = basis[i];
        // A row tolerated at the noise level (`NOISE_ROW_TOL`, see the empty-ratio-test
        // arm of the loop) stays out while its violation stays that small.
        let viol = viol.filter(|&(v, _)| {
            !(v <= NOISE_ROW_TOL && tolerated.is_some_and(|t| t.get(bi).copied().unwrap_or(false)))
        });
        if let Some((v, lo)) = viol {
            // Bland (anti-cycling): smallest variable index. Devex (default):
            // largest bound-violation steepest-edge score. Either choice is a
            // *valid* leaving row — any primal-infeasible basic var may leave — so
            // this only affects the pivot path, never correctness.
            let take = if bland {
                bi < best_var
            } else {
                v * v / gamma[i] > best_score
            };
            if take {
                best_score = v * v / gamma[i];
                best_var = bi;
                r = Some(i);
                to_lower = lo;
                delta = v;
            }
        }
    }
    r.map(|r| (r, to_lower, delta))
}

/// The bound-flipping walk of the dual ratio test: breakpoints in increasing ratio
/// (ties in candidate order, as a stable sort gives), flipping each finite-bounded one
/// until the slope closes `delta`; the breakpoint where the walk stops enters. Returns
/// the entering column and the flipped columns in walk order.
///
/// Only the breakpoints the walk reaches are ordered: a heap keyed by (ratio,
/// position) yields exactly the stable sort's prefix. The walk usually stops within
/// two breakpoints while the candidate set can hold most columns (measured: 1.6 of
/// 17,000 per pivot on tbfp-network's LP, where the full sort was 8.2 of the dual
/// loop's 11.9 s; HiGHS's `HEkkDualRow` likewise works through groups of breakpoints
/// rather than sorting them all). Ordered by `total_cmp`, which for these ratios
/// (`|d/a|`, never -0.0) agrees with the `partial_cmp` sort this replaced; a NaN ratio,
/// on which that sort could panic ("does not correctly implement a total order"), now
/// orders last instead.
fn bfrt_walk(
    cand: &[(usize, f64, f64)],
    l: &[f64],
    u: &[f64],
    delta: f64,
    tol: f64,
) -> (usize, Vec<usize>) {
    let step = |j: usize, aj: f64, slope: &mut f64, is_last: bool| -> bool {
        let gap = u[j] - l[j];
        *slope += aj * gap;
        is_last || gap >= INF || *slope >= delta - tol
    };
    let last = cand.len() - 1;
    let mut slope = 0.0f64;
    let mut flips = Vec::new();
    // Ratios are `|d/a|`, never -0.0, so `total_cmp` agrees with `partial_cmp` here.
    #[derive(PartialEq)]
    struct Key(f64, usize);
    impl Eq for Key {}
    impl PartialOrd for Key {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for Key {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            // Reversed: `BinaryHeap` is a max-heap.
            o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
        }
    }
    let mut heap: std::collections::BinaryHeap<Key> =
        cand.iter().enumerate().map(|(k, c)| Key(c.1, k)).collect();
    let mut idx = 0;
    while let Some(Key(_, k)) = heap.pop() {
        let (j, _, aj) = cand[k];
        if step(j, aj, &mut slope, idx == last) {
            return (j, flips);
        }
        flips.push(j);
        idx += 1;
    }
    unreachable!("the last breakpoint always stops the walk");
}

/// Eligible entering breakpoints for the bound-flipping dual ratio test, each
/// `(j, |d_j/α_rj|, |α_rj|)`. `alpha_r[j] = ρ·A_j` (the pivot row) is precomputed
/// for every nonbasic `j`; `dvec` supplies the reduced costs (maintained, not
/// recomputed). Eligibility is the usual dual sign test against the leaving bound.
#[allow(clippy::too_many_arguments)]
fn build_candidates(
    n: usize,
    cols: Option<&[usize]>,
    stat: &[i8],
    l: &[f64],
    u: &[f64],
    alpha_r: &[f64],
    dvec: &[f64],
    to_lower: bool,
    tol: f64,
) -> Vec<(usize, f64, f64)> {
    let mut cand = Vec::new();
    // `cols`: the columns the pivot row can be nonzero on (row-wise PRICE), in any order;
    // every other column has α_rj = 0 and is not eligible. The candidates come out
    // ascending by column either way.
    // Without a list every column is scanned in order (no index vector is built).
    let mut visit = |j: usize| {
        if stat[j] == BASIC || u[j] - l[j] <= tol {
            return;
        }
        let arj = alpha_r[j];
        let eligible = if stat[j] == AT_LOWER {
            if to_lower {
                arj < -tol
            } else {
                arj > tol
            }
        } else if to_lower {
            arj > tol
        } else {
            arj < -tol
        };
        if eligible {
            cand.push((j, (dvec[j] / arj).abs(), arj.abs()));
        }
    };
    match cols {
        Some(c) => {
            c.iter().for_each(|&j| visit(j));
            // The ratio test breaks ties by position. Sorting the few eligible columns
            // costs less than sorting every column the row touches (#2795).
            if !cand.is_sorted_by_key(|e| e.0) {
                cand.sort_unstable_by_key(|e| e.0);
            }
        }
        None => (0..n).for_each(visit),
    }
    cand
}

#[cfg(test)]
thread_local! {
    /// Test override of [`sliver_columns_enabled`] (its environment read is once per process).
    static SLIVER_COLUMNS_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// The same for [`SLIVER_FLIPS`].
    static SLIVER_FLIPS_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// The sliver flips on this thread.
    static SLIVER_FLIPS_SEEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `DISCOPT_LP_DUAL_SLIVER_COLUMNS` (#2858): an empty dual ratio test looks at the
/// columns of [`sliver_candidates`] before the row is called infeasible.
fn sliver_columns_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = SLIVER_COLUMNS_TEST.with(|k| k.get()) {
        return on;
    }
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_LP_DUAL_SLIVER_COLUMNS") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!("DISCOPT_LP_DUAL_SLIVER_COLUMNS={other:?} is not recognized (0|1)"),
        },
    })
}

/// Flips of one sliver column per solve. Rows that disagree by 2e-8 over columns 1e-9 wide
/// repeated six pivots and two flips until the stall cap, 80,000 iterations and seconds at
/// a time, on a 317-row LP of clay0303hfsg's tree (#2610).
const SLIVER_FLIPS: u8 = 10;

fn sliver_flip_limit() -> u8 {
    #[cfg(test)]
    if let Some(limit) = SLIVER_FLIPS_TEST.with(|k| k.get()) {
        return limit;
    }
    SLIVER_FLIPS
}

/// The columns [`build_candidates`] leaves out as fixed although their box is not a
/// point (`0 < u - l <= tol`) and that could repair the leaving row: `(wrong_side,
/// candidates)` (#2858).
///
/// The exclusion reads the box alone; what the column can move the row by is
/// `|alpha_rj| (u_j - l_j)`. Measured on MINLPLib crudeoil_pooling node LPs, where
/// branching and propagation leave boxes 1e-10 wide: rows violated by 1e-7 to 1e-1 with
/// an empty candidate set, each repairable to the last digit by one such column with a
/// pivot-row entry of 1e2 to 1e6. The loop then had a row that no column repairs and no
/// ray proves infeasible, on a feasible LP, and gave up.
///
/// For use only when no other column is eligible: then no other reduced cost blocks the
/// dual step, so a candidate whose own reduced cost has the right sign enters without
/// losing dual feasibility. One with the wrong sign (`dual_feasible` does not look at
/// these columns) belongs at its other bound, which also moves the row the right way, so
/// it is flipped, not entered; that cannot repeat before a pivot changes its sign.
///
/// Pivots can change it back and forth, as the ordinary ratio test does not look at these
/// columns: see [`SLIVER_FLIPS`].
#[allow(clippy::too_many_arguments)]
fn sliver_candidates(
    n: usize,
    stat: &[i8],
    l: &[f64],
    u: &[f64],
    alpha_r: &[f64],
    dvec: &[f64],
    to_lower: bool,
    tol: f64,
) -> (Vec<usize>, Vec<(usize, f64, f64)>) {
    let (mut wrong_side, mut cand) = (Vec::new(), Vec::new());
    for j in 0..n {
        let width = u[j] - l[j];
        if stat[j] == BASIC || width <= 0.0 || width > tol {
            continue;
        }
        let at_upper = stat[j] == AT_UPPER;
        let arj = alpha_r[j];
        let repairs = arj.abs() > tol && (arj > 0.0) == (at_upper == to_lower);
        if !repairs {
            continue;
        }
        let wrong = if at_upper {
            dvec[j] > tol
        } else {
            dvec[j] < -tol
        };
        if wrong {
            wrong_side.push(j);
        } else {
            cand.push((j, (dvec[j] / arj).abs(), arj.abs()));
        }
    }
    (wrong_side, cand)
}

/// Whether every non-fixed nonbasic column is dual-feasible at `dvec`: a column at
/// its lower bound needs `d ≥ −tol`, at its upper bound `d ≤ tol`, and a free
/// column `|d| ≤ tol`. Checked (with **exact** `dvec`) before `Optimal` is
/// returned, so incremental reduced-cost drift can never yield a wrong optimum.
fn dual_feasible(n: usize, stat: &[i8], l: &[f64], u: &[f64], dvec: &[f64], tol: f64) -> bool {
    for j in 0..n {
        if stat[j] == BASIC || u[j] - l[j] <= tol {
            continue;
        }
        let free = l[j] <= -INF && u[j] >= INF;
        let ok = if free {
            dvec[j].abs() <= tol
        } else if stat[j] == AT_UPPER {
            dvec[j] <= tol
        } else {
            dvec[j] >= -tol
        };
        if !ok {
            return false;
        }
    }
    true
}

/// The solution a deadline-cut dual re-solve hands back instead of `None` (#928):
/// status [`LpStatus::IterLimit`] with the *current* basis's row-dual candidate
/// `y = B⁻ᵀc_B`. The dual simplex maintains dual feasibility, so a caller-side
/// Neumaier–Shcherbina evaluation of this `y` recovers the monotone best-so-far
/// dual objective — the tightest floor the cut-short solve has proved. `x`/`obj`
/// are the mid-loop (primal-infeasible) state and MUST NOT be trusted by any
/// consumer — the `IterLimit` status already enforces that contract everywhere.
/// The dual is a *candidate*: NS is sound for ANY multiplier vector, so a drifted
/// `y` only loosens the recovered floor, never lifts it above the optimum. On a
/// btran failure the dual is left empty (the caller then banks nothing, exactly
/// the pre-#928 outcome).
#[allow(clippy::too_many_arguments)]
/// Pivots between [`SimplexOptions::objective_bound`] polls (a power of two).
const OBJ_BOUND_POLL: usize = 4;
/// Pivots before a poll after an exact check that did not confirm the bound.
const OBJ_BOUND_RETRY: usize = 16;

/// The dual objective of `y = B^-T c_B` over the box: `b.y + sum_j min(d_j l_j,
/// d_j u_j)` with `d = c - A^T y`, a lower bound on `min c.x` over `A x = b`,
/// `l <= x <= u` for any `y` in exact arithmetic (`-inf` when a reduced cost faces
/// an infinite bound). With the row duals; `None` if the BTRAN fails.
fn box_dual_objective(
    lu: &mut FeralLU,
    sp: &SparseCols,
    c: &[f64],
    b: &[f64],
    l: &[f64],
    u: &[f64],
    basis: &[usize],
) -> Option<(f64, Vec<f64>)> {
    let mut y: Vec<f64> = basis.iter().map(|&j| c[j]).collect();
    lu.btran(&mut y).ok()?;
    let mut v: f64 = b.iter().zip(&y).map(|(bi, yi)| bi * yi).sum();
    for j in 0..c.len() {
        let d = c[j] - sp.dot(j, &y);
        if d > 0.0 {
            if l[j] <= -INF {
                return Some((f64::NEG_INFINITY, y));
            }
            v += d * l[j];
        } else if d < 0.0 {
            if u[j] >= INF {
                return Some((f64::NEG_INFINITY, y));
            }
            v += d * u[j];
        }
    }
    Some((v, y))
}

#[allow(clippy::too_many_arguments)]
fn banked_deadline_solve(
    lu: &mut FeralLU,
    basis: &[usize],
    slot_of: &[i64],
    stat: &[i8],
    xb: &[f64],
    c: &[f64],
    l: &[f64],
    u: &[f64],
    n: usize,
    m: usize,
    pivots: usize,
) -> LpSolve {
    let mut y: Vec<f64> = basis.iter().map(|&j| c[j]).collect();
    let dual = if lu.btran(&mut y).is_ok() {
        y
    } else {
        Vec::new()
    };
    assemble(
        n,
        m,
        basis,
        slot_of,
        stat,
        xb,
        c,
        l,
        u,
        LpStatus::IterLimit,
        pivots,
        dual,
        Vec::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble(
    n: usize,
    _m: usize,
    basis: &[usize],
    slot_of: &[i64],
    stat: &[i8],
    xb: &[f64],
    c: &[f64],
    l: &[f64],
    u: &[f64],
    status: LpStatus,
    pivots: usize,
    dual: Vec<f64>,
    ray: Vec<f64>,
) -> LpSolve {
    let mut x = vec![0.0; n];
    for j in 0..n {
        x[j] = if stat[j] == BASIC {
            xb[slot_of[j] as usize]
        } else if stat[j] == AT_UPPER {
            u[j]
        } else if l[j] <= -INF {
            0.0
        } else {
            l[j]
        };
    }
    let obj: f64 = (0..n).map(|j| c[j] * x[j]).sum();
    let basic_vars = basis.to_vec();
    let col_status = stat.to_vec();
    LpSolve {
        status,
        x,
        obj,
        basis: Basis {
            dse: None,
            col_status,
            basic_vars,
        },
        iters: pivots,
        dual,
        ray,
        obj_bound_exit: false,
    }
}

#[cfg(test)]
mod tests {

    /// #2858: a box narrower than `tol` still moves a row whose pivot-row entry is large.
    /// `y - 1e6 s = 0`, `y` in `[2e-4, 1]`, `s` in `[0, 5e-10]` is feasible at
    /// `s >= 2e-10` only. The ratio test skipped `s` as fixed, and the warm dual ended with
    /// no candidate and a ray that proves nothing.
    #[test]
    fn a_sliver_column_repairs_the_leaving_row_2858() {
        let sp = SparseCols::from_dense(&[1.0, -1e6], 1, 2);
        let (l, u, b) = ([2e-4, 0.0], [1.0, 5e-10], [0.0]);
        let _own = NoColdFallback::enter();
        let solve = |c_s: f64, s_at: i8| {
            let start = Basis {
                col_status: vec![BASIC, s_at],
                basic_vars: vec![0],
                dse: None,
            };
            let opts = SimplexOptions::default();
            solve_lp_warm_or_none(&sp, 1, 2, &[0.0, c_s], &l, &u, &b, &start, &opts)
                .expect("the start basis factorizes")
        };
        // Without the rule the loop gives up on this feasible LP.
        SLIVER_COLUMNS_TEST.with(|k| k.set(Some(false)));
        assert_ne!(solve(0.0, AT_LOWER).status, LpStatus::Optimal);
        SLIVER_COLUMNS_TEST.with(|k| k.set(Some(true)));
        // By a pivot (`s` costs nothing) and by a flip (`s` is priced to its upper bound).
        for (c_s, s_at) in [(0.0, AT_LOWER), (1.0, AT_LOWER), (-1.0, AT_LOWER)] {
            let sol = solve(c_s, s_at);
            assert_eq!(sol.status, LpStatus::Optimal, "cost {c_s}");
            assert!(sol.x[0] >= 2e-4 - 1e-9 && sol.x[1] <= 5e-10, "{:?}", sol.x);
            assert!((sol.x[0] - 1e6 * sol.x[1]).abs() <= 1e-9, "{:?}", sol.x);
        }
        assert!((solve(-1.0, AT_LOWER).x[1] - 5e-10).abs() < 1e-15);
        SLIVER_COLUMNS_TEST.with(|k| k.set(None));
    }

    /// Rows and columns of an LP of clay0303hfsg's tree on which two sliver columns went
    /// from one bound to the other until the pivot cap (#2610).
    #[test]
    fn slivers_that_flip_back_and_forth_are_given_up() {
        #[rustfmt::skip]
        let entries = [
            (3, 0, -4.254275419809286), (4, 0, 10.116639770167868), (5, 0, -3.8833602298321264),
            (3, 1, -7.132833250690476), (4, 1, 0.43327588422186825), (5, 1, -9.566724115778136),
            (0, 2, 9643.5), (1, 2, 8943.5), (2, 2, 1.0), (3, 2, 8927.42606390575),
            (4, 2, 9108.030895861606), (5, 2, 9108.030895861608),
            (2, 3, 1.0), (6, 3, 3016.8795751114085), (7, 3, 3146.0376756863243),
            (6, 4, 1.0), (7, 4, 1.0), (0, 5, 1.0), (4, 5, 1.0), (3, 6, 1.0), (5, 6, 1.0),
            (1, 7, 1.0), (0, 8, 1.0), (1, 9, 1.0), (6, 10, -1.0), (7, 11, -1.0),
        ];
        let (m, n) = (8, 12);
        let mut a = vec![0.0; m * n];
        for (i, j, v) in entries {
            a[i * n + j] = v;
        }
        let sp = SparseCols::from_dense(&a, m, n);
        #[rustfmt::skip]
        let l = [
            48.51293127707324, 77.5275951474121, 1.0, 0.0, -4.198597025606442e-11,
            -9667.85071985241, -8168.224048525851, -8964.31896211134, 0.0, 0.0,
            3.019899474620796, 3.149186862593746,
        ];
        #[rustfmt::skip]
        let u = [
            51.5, 82.0818962111354, 1.0, 0.0, 6.380768480632784e-12,
            -9643.499999999982, -8143.499999999984, -8943.499999999982, 24.350719852426558,
            20.818962111355642, 3.01989947467231, 3.1491868626427686,
        ];
        #[rustfmt::skip]
        let b = [
            0.0, 0.0, 1.0, -8.936362426696155, -9.117148044201661, -9.117148044191707,
            -3.0198994746640198, -3.149186862635866,
        ];
        let mut c = vec![0.0; n];
        c[5] = -5.9213655274462455e-6;
        c[9] = 1.3819049690983495e-5;
        c[10] = 8.656883341489607e-6;
        c[11] = 6.7005290891992455e-6;
        #[rustfmt::skip]
        let col_status = vec![
            BASIC, BASIC, BASIC, BASIC, BASIC, AT_UPPER, BASIC, AT_UPPER, BASIC, BASIC,
            AT_UPPER, AT_LOWER,
        ];
        let start = Basis {
            col_status,
            basic_vars: vec![1, 9, 0, 6, 2, 4, 8, 3],
            dse: None,
        };
        let opts = SimplexOptions {
            warm_stall_cap_override: Some(400),
            ..SimplexOptions::default()
        };
        let _own = NoColdFallback::enter();
        let flips = |limit: Option<u8>| {
            SLIVER_FLIPS_TEST.with(|k| k.set(limit));
            SLIVER_FLIPS_SEEN.with(|k| k.set(0));
            solve_lp_warm_or_none(&sp, m, n, &c, &l, &u, &b, &start, &opts)
                .expect("the start basis factorizes");
            SLIVER_FLIPS_SEEN.with(|k| k.get())
        };
        let (free, capped) = (flips(Some(u8::MAX)), flips(None));
        assert!(free > 100, "{free} flips: the LP no longer cycles");
        assert!(capped <= 3 * SLIVER_FLIPS as usize, "{capped} flips");
    }

    /// The same row beyond the sliver's reach (`y >= 0.1`, at most `5e-4`) is infeasible,
    /// and is still called so.
    #[test]
    fn a_sliver_column_that_cannot_reach_leaves_the_row_infeasible_2858() {
        let sp = SparseCols::from_dense(&[1.0, -1e6], 1, 2);
        let start = Basis {
            col_status: vec![BASIC, AT_LOWER],
            basic_vars: vec![0],
            dse: None,
        };
        let opts = SimplexOptions::default();
        let sol = solve_lp_warm_csc(
            sp,
            1,
            2,
            &[0.0, 0.0],
            &[0.1, 0.0],
            &[1.0, 5e-10],
            &[0.0],
            Some(&start),
            &opts,
        );
        assert_eq!(sol.status, LpStatus::Infeasible);
    }

    /// #2911: a start whose basis is singular in this LP (a child whose envelope rows have
    /// other coefficients than its parent's) is completed with a logical and stays warm; it
    /// went to a cold solve. The columns are those of 12 rows `x_i + t x_{i+1} + s_i = b_i`,
    /// with `x_1` made a copy of `x_0`.
    #[test]
    fn dual_routes_complete_a_singular_start_2911() {
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let _guard = crate::profile::test_guard();
        let m = 12usize;
        let n = 2 * m;
        let mut a = vec![0.0; m * n];
        for i in 0..m {
            a[i * n + i] = 1.0;
            a[i * n + (i + 1) % m] = 0.25;
            a[i * n + m + i] = 1.0;
        }
        for i in 0..m {
            a[i * n + 1] = a[i * n];
        }
        let sp = SparseCols::from_dense(&a, m, n);
        let c: Vec<f64> = (0..n)
            .map(|j| if j < m { -1.0 - 0.1 * j as f64 } else { 0.0 })
            .collect();
        let l = vec![0.0; n];
        let u: Vec<f64> = (0..n).map(|j| if j < m { 4.0 } else { 50.0 }).collect();
        let b: Vec<f64> = (0..m).map(|i| 2.0 + (i % 3) as f64).collect();
        let start = Basis {
            col_status: (0..n)
                .map(|j| if j < m { BASIC } else { AT_LOWER })
                .collect(),
            basic_vars: (0..m).collect(),
            dse: None,
        };
        let opts = SimplexOptions::default();
        reset();
        set_enabled(true);
        let got = solve_lp_dual_routes_csc(&sp, m, n, &c, &l, &u, &b, Some(&start), &opts);
        let (completed, cold) = (
            counter(Ctr::WarmBasisCompletions),
            counter(Ctr::ColdDualAttempts),
        );
        let rejected = counter(Ctr::DualPrepRejectSingular);
        set_enabled(false);
        let got = got.expect("the routes decide this LP");
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let want = super::super::primal::solve_lp(&lp, &b, &opts);
        assert_eq!(got.status, LpStatus::Optimal);
        assert!(
            (got.obj - want.obj).abs() <= 1e-7,
            "{} {}",
            got.obj,
            want.obj
        );
        assert_eq!(got.basis.basic_vars.len(), m);
        assert_eq!(rejected, 1, "the start basis must be singular");
        assert_eq!((completed, cold), (1, 0), "completions, cold solves");
    }

    /// The cold stage's scaled optimum can miss the audit on the original data by the scaling
    /// alone; the routes finish it there instead of leaving the LP to the cold primal. The LP is
    /// a node LP of MINLPLib waterno2_03 (1,204 rows, 4.8 s in the cold primal) reduced row by
    /// row to the three that keep the failure.
    #[test]
    fn dual_routes_finish_a_scaled_optimum_on_the_original_lp() {
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let _guard = crate::profile::test_guard();
        let (m, n) = (3usize, 9usize);
        let (p, q, r) = (25.39911174, 58.31011875, 69.39622571);
        let sp = SparseCols::from_csc(
            vec![0, 1, 3, 5, 7, 10, 11, 12, 13, 14],
            vec![2, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 0, 1, 2],
            vec![
                -0.7224999999999999,
                1.0,
                -1.0,
                -p,
                p,
                q,
                -q,
                -r,
                r,
                -1.100000001e-8,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
        );
        let c = vec![0.0; n];
        let mut l = vec![0.0; n];
        l[1] = 50.138771827725286;
        l[4] = 0.7224999999999999;
        let u = vec![
            1.100000001e-8,
            50.138775627488265,
            3.673713679020501e-15,
            9.35000369156368e-9,
            0.7225000201450038,
            7.947503910481184e-9,
            2.6457373901591065e-6,
            3.097213452028133e-6,
            7.9475073342474e-9,
        ];
        let b = vec![0.0, 0.0, -7.947496454511321e-9];
        let opts = SimplexOptions {
            dual_dse_exact_start: false,
            ..SimplexOptions::default()
        };
        // The premise: the cold dual ends optimal and its point misses the original audit.
        let mut cold = opts.clone();
        milp_lp_members(&mut cold);
        let (scaled, accepted) = {
            let _own = NoColdFallback::enter();
            super::super::scaled_problem::cold_dual_csc_unchecked(&sp, m, n, &c, &l, &u, &b, &cold)
        };
        assert_eq!(scaled.status, LpStatus::Optimal);
        assert!(!accepted);

        reset();
        set_enabled(true);
        let got = solve_lp_dual_routes_csc(&sp, m, n, &c, &l, &u, &b, None, &opts);
        let decided = counter(Ctr::UnscaledCleanupsDecided);
        set_enabled(false);
        let got = got.expect("the routes decide this LP");
        assert_eq!(got.status, LpStatus::Optimal);
        assert_eq!(decided, 1);
        assert_eq!(got.basis.basic_vars.len(), m);
        assert!(super::super::primal::point_passes_original_audit(
            &got.x, &sp, m, n, &b, &l, &u
        ));
    }

    /// An LP without a start basis whose solves at the first tolerance all break down has one
    /// more at the looser one, and is not left to the cold primal.
    #[test]
    fn dual_routes_solve_a_first_lp_again_at_the_looser_tolerance() {
        let (m, k) = (5usize, 6usize);
        let n = k + m;
        let mut a = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..k {
                a[i * n + j] = ((3 * i + 5 * j) % 7) as f64 - 2.0;
            }
            a[i * n + k + i] = 1.0;
        }
        let c: Vec<f64> = (0..n)
            .map(|j| if j < k { 1.5 - j as f64 } else { 0.0 })
            .collect();
        let (l, b) = (vec![0.0; n], [4.0, 7.0, 3.0, 6.0, 5.0]);
        let u: Vec<f64> = (0..n).map(|j| if j < k { 3.0 } else { 40.0 }).collect();
        let sp = SparseCols::from_dense(&a, m, n);
        let opts = SimplexOptions::default();
        let mut cold = opts.clone();
        milp_lp_members(&mut cold);
        cold.max_iter = cold.max_iter.min(2 * m + 200);
        // As many breakdowns as the stages at the first tolerance have loops.
        let loops = (1..50u32).find(|&k| {
            FORCE_BREAKDOWNS.set(k);
            let _own = NoColdFallback::enter();
            let of = (&sp, m, n, &c[..], &l[..], &u[..], &b[..]);
            let presolved = super::super::lp_presolve::solve_equality_presolved(
                of.0, of.1, of.2, of.3, of.4, of.5, of.6, &cold, &cold,
            );
            let left_over = !presolved.is_some_and(|s| s.0.status == LpStatus::Optimal);
            let (_, accepted) = super::super::scaled_problem::cold_dual_csc_unchecked(
                of.0, of.1, of.2, of.3, of.4, of.5, of.6, &cold,
            );
            left_over && !accepted && FORCE_BREAKDOWNS.get() == 0
        });
        let loops = loops.expect("a number of loops");
        FORCE_BREAKDOWNS.set(loops);
        let got = solve_lp_dual_routes_csc(&sp, m, n, &c, &l, &u, &b, None, &opts);
        let left = FORCE_BREAKDOWNS.replace(0);
        let got = got.expect("the routes decide this LP");
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let want = super::super::primal::solve_lp(&lp, &b, &opts);
        assert_eq!((got.status, left), (LpStatus::Optimal, 0));
        assert!((got.obj - want.obj).abs() < 1e-6 && want.obj < -1.0);
    }

    /// The dual routes (#2858) end where the primal does, on random bounded LPs warm-started
    /// from a slack basis, from an arbitrary one and from none, and leave a complete basis
    /// for the children.
    #[test]
    fn dual_routes_agree_with_the_primal_2858() {
        let mut s = 0x1234_5678_9abc_def1u64;
        let mut unit = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 1_000_000) as f64 / 1_000_000.0
        };
        let (m, k) = (6usize, 8usize);
        let n = k + m;
        let (mut optimal, mut infeasible) = (0usize, 0usize);
        for trial in 0..300 {
            let mut a = vec![0.0; m * n];
            for i in 0..m {
                for j in 0..k {
                    if unit() < 0.6 {
                        a[i * n + j] = (unit() * 10.0 - 5.0).round();
                    }
                }
                a[i * n + k + i] = 1.0;
            }
            let c: Vec<f64> = (0..n)
                .map(|j| if j < k { unit() * 4.0 - 2.0 } else { 0.0 })
                .collect();
            let l = vec![0.0; n];
            let u: Vec<f64> = (0..n).map(|j| if j < k { 3.0 } else { 20.0 }).collect();
            let b: Vec<f64> = (0..m).map(|_| unit() * 30.0 - 6.0).collect();
            let sp = SparseCols::from_dense(&a, m, n);
            let lp = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u,
            };
            let opts = SimplexOptions::default();
            let want = super::super::primal::solve_lp(&lp, &b, &opts);
            let slack = Basis {
                col_status: (0..n)
                    .map(|j| if j < k { AT_LOWER } else { BASIC })
                    .collect(),
                basic_vars: (k..n).collect(),
                dse: None,
            };
            let other = Basis {
                col_status: (0..n)
                    .map(|j| if j < m { BASIC } else { AT_LOWER })
                    .collect(),
                basic_vars: (0..m).collect(),
                dse: None,
            };
            for start in [None, Some(&slack), Some(&other)] {
                let got = solve_lp_dual_routes_csc(&sp, m, n, &c, &l, &u, &b, start, &opts)
                    .unwrap_or_else(|| panic!("trial {trial}: undecided"));
                assert_eq!(got.status, want.status, "trial {trial}");
                if got.status == LpStatus::Optimal {
                    assert!((got.obj - want.obj).abs() < 1e-6, "trial {trial}");
                    assert_eq!((got.basis.basic_vars.len(), got.dual.len()), (m, m));
                    optimal += 1;
                } else {
                    infeasible += 1;
                }
            }
        }
        assert!(optimal > 100 && infeasible > 100, "{optimal} {infeasible}");
    }

    /// `bfrt_walk` must give exactly what the full stable sort followed by the walk gave
    /// (the code it replaced): same entering column, same flips in the same order.
    /// Coarse ratios force ties and some gaps are infinite.
    #[test]
    fn bfrt_walk_matches_the_full_sort() {
        let rng = std::cell::Cell::new(0x2545_f491_4f6c_dd1du64);
        let next = || {
            let mut s = rng.get();
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            rng.set(s);
            s
        };
        let unit = || (next() % 1_000_000) as f64 / 1_000_000.0;
        let reference = |cand: &[(usize, f64, f64)], l: &[f64], u: &[f64], delta: f64, tol: f64| {
            let mut c = cand.to_vec();
            c.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap_or(std::cmp::Ordering::Equal));
            let (mut slope, last) = (0.0f64, c.len() - 1);
            let mut stop = last;
            for (idx, &(j, _, aj)) in c.iter().enumerate() {
                let gap = u[j] - l[j];
                slope += aj * gap;
                if idx == last || gap >= INF || slope >= delta - tol {
                    stop = idx;
                    break;
                }
            }
            (
                c[stop].0,
                c[..stop].iter().map(|&(j, _, _)| j).collect::<Vec<_>>(),
            )
        };
        let n = 60;
        let (mut checks, mut long_walks) = (0usize, 0usize);
        for trial in 0..2000 {
            let l: Vec<f64> = (0..n).map(|_| 0.0).collect();
            let u: Vec<f64> = (0..n)
                .map(|_| {
                    if unit() < 0.1 {
                        INF
                    } else {
                        (unit() * 4.0).floor() * 0.25 + 0.01
                    }
                })
                .collect();
            let k = 1 + (next() % n as u64) as usize;
            let mut cols: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                cols.swap(i, (next() % (i as u64 + 1)) as usize);
            }
            let cand: Vec<(usize, f64, f64)> = cols[..k]
                .iter()
                .map(|&j| (j, (unit() * 6.0).floor() * 0.5, 0.1 + unit()))
                .collect();
            let delta = unit() * 3.0;
            let tol = 1e-9;
            let got = bfrt_walk(&cand, &l, &u, delta, tol);
            assert_eq!(got, reference(&cand, &l, &u, delta, tol), "trial {trial}");
            checks += 1;
            long_walks += (got.1.len() >= 2) as usize;
        }
        // The probe fired on the cases that matter (CLAUDE.md §6).
        assert_eq!(checks, 2000);
        assert!(
            long_walks > 100,
            "only {long_walks} walks flipped two or more"
        );
        // A NaN ratio orders last and does not panic.
        let cand = [(0, f64::NAN, 1.0), (1, 0.5, 1.0), (2, 0.25, 1.0)];
        let (l, u) = ([0.0; 3], [1.0; 3]);
        assert_eq!(bfrt_walk(&cand, &l, &u, 10.0, 1e-9), (0, vec![2, 1]));
    }

    /// `LeavingRows` (the incremental CHUZR list) must choose exactly the row the full
    /// `select_leaving_slots` scan chooses, under any sequence of per-slot changes
    /// that are touched and wholesale changes that are invalidated. The second half
    /// checks the test can fail: a change applied without its `touch` is caught.
    #[test]
    fn leaving_rows_matches_full_scan() {
        let rng = std::cell::Cell::new(0x9e37_79b9_7f4a_7c15u64);
        let next = || {
            let mut s = rng.get();
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            rng.set(s);
            s
        };
        let unit = || (next() % 1_000_000) as f64 / 1_000_000.0;
        let m = 40;
        let tol = 1e-9;
        let mut checks = 0usize;
        let mut caught = 0usize;
        for trial in 0..200 {
            let basis: Vec<usize> = (0..m).map(|i| (i * 7 + trial) % (3 * m)).collect();
            let lb: Vec<f64> = (0..m)
                .map(|_| if unit() < 0.2 { -INF } else { -unit() })
                .collect();
            let ub: Vec<f64> = (0..m)
                .map(|_| if unit() < 0.2 { INF } else { unit() })
                .collect();
            let gamma: Vec<f64> = (0..m).map(|_| 0.5 + unit()).collect();
            // Coarse values so score ties occur.
            let mut xb: Vec<f64> = (0..m)
                .map(|_| ((unit() * 8.0).floor() - 4.0) * 0.5)
                .collect();
            let tolerated: Vec<bool> = (0..3 * m).map(|_| unit() < 0.1).collect();
            let bland = trial % 5 == 0;
            let tol_opt = if trial % 3 == 0 {
                Some(&tolerated[..])
            } else {
                None
            };
            let drop_touch = trial % 2 == 1;
            let mut rows = LeavingRows::new(m);
            let mut diverged = false;
            for step in 0..60 {
                if unit() < 0.05 {
                    for v in xb.iter_mut() {
                        *v = ((unit() * 8.0).floor() - 4.0) * 0.5;
                    }
                    rows.invalidate();
                } else {
                    for _ in 0..1 + (next() % 4) as usize {
                        let i = (next() % m as u64) as usize;
                        xb[i] = if unit() < 0.3 {
                            lb[i].max(-1.0) + 1e-12
                        } else {
                            ((unit() * 8.0).floor() - 4.0) * 0.5
                        };
                        // On the sensitivity trials, the first change of step 5 is
                        // applied without its touch.
                        if !(drop_touch && step == 5) {
                            rows.touch(i);
                        }
                    }
                }
                let want =
                    select_leaving_slots(m, &basis, &lb, &ub, &gamma, &xb, tol, bland, tol_opt);
                let got = rows.select(&basis, &lb, &ub, &gamma, &xb, tol, bland, tol_opt);
                if drop_touch {
                    diverged |= want != got;
                } else {
                    assert_eq!(want, got, "trial {trial} step {step}");
                    checks += 1;
                }
            }
            if diverged {
                caught += 1;
            }
        }
        assert!(checks > 5000, "only {checks} comparisons ran");
        // Dropping a touch must be visible on some trials (it is not on all: the
        // untouched slot may not be violated, or may be outscored).
        assert!(caught > 0, "a dropped touch was never caught");
    }

    /// #2236: on `min x1 s.t. x1 - x2 = 0, x1 free, x2 in [1, 2]` (optimum 1, exact dual
    /// y = 1), a dual carrying rounding noise leaves the free column's reduced cost
    /// 1 - y != 0, which puts the plain weak-duality bound at -inf. The projected
    /// certificate makes that reduced cost exactly 0 and proves the true value, and it
    /// still refuses a value above the optimum.
    #[test]
    fn projected_value_certificate_handles_a_free_column_2236() {
        let sp = SparseCols::from_csc(vec![0, 1, 2], vec![0, 0], vec![1.0, -1.0]);
        let (c, b) = (vec![1.0, 0.0], vec![0.0]);
        let (l, u) = (vec![-INF, 1.0], vec![INF, 2.0]);
        let y = vec![1.0 + 1e-13];
        assert!(
            !super::super::primal::dual_value_certifies_cols(
                &y, &sp, 2, 1, &c, &b, &l, &u, 1.0, 1e-6
            ),
            "premise: the plain check cannot certify through the free column's noise"
        );
        assert!(super::projected_value_certifies(
            &y, &sp, 1, 2, &c, &b, &l, &u, 1.0, 1e-6
        ));
        assert!(
            !super::projected_value_certifies(&y, &sp, 1, 2, &c, &b, &l, &u, 1.1, 1e-6),
            "a value above the optimum must not certify"
        );
    }

    #[test]
    fn an_empty_member_switch_counts_as_unset() {
        assert_eq!(parse_member("X", None), None);
        assert_eq!(parse_member("X", Some("")), None);
        assert_eq!(parse_member("X", Some("  ")), None);
        assert_eq!(parse_member("X", Some("1")), Some(true));
        assert_eq!(parse_member("X", Some("Off")), Some(false));
        assert!(std::panic::catch_unwind(|| parse_member("X", Some("maybe"))).is_err());
    }
    use super::super::primal::solve_lp;
    use super::*;

    /// #2674: the DSE weight carry defaults ON (graduated with the #2674 bundle).
    #[test]
    fn dse_carry_defaults_on_2674() {
        if std::env::var_os("DISCOPT_LP_DUAL_DSE_CARRY").is_none() {
            assert!(dual_dse_carry_enabled());
            assert!(SimplexOptions::default().dual_dse_carry);
        }
    }

    fn opts() -> SimplexOptions {
        SimplexOptions::default()
    }

    /// HiGHS's `objective_bound`: twelve rows `x_i - s_i = 1` (`x_i` in [0, 10] at cost
    /// 1, `s_i >= 0`) from the slack basis take one dual pivot each, the dual objective
    /// rising by 1 per pivot to the optimum 12. Under a bound of 5.5 the loop stops
    /// before the optimum and exports row duals whose box dual objective is above the
    /// bound (a valid lower bound for any duals); under 20, or none, it solves to 12.
    #[test]
    fn objective_bound_stops_the_dual_loop_with_a_proving_dual() {
        let k = 12usize;
        let (m, n) = (k, 2 * k);
        let mut a = vec![0.0; m * n];
        for i in 0..k {
            a[i * n + i] = 1.0;
            a[i * n + k + i] = -1.0;
        }
        let b = vec![1.0; m];
        let mut c = vec![1.0; k];
        c.extend(vec![0.0; k]);
        let l = vec![0.0; n];
        let mut u = vec![10.0; k];
        u.extend(vec![INF; k]);
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let start = Basis::from_basic(n, (k..n).collect());
        let run = |bound: Option<f64>| {
            let o = SimplexOptions {
                objective_bound: bound,
                cold_dual_start: false,
                ..opts()
            };
            solve_lp_warm(&lp, &b, &start, &o)
        };
        let free = run(None);
        assert_eq!(free.status, LpStatus::Optimal);
        assert!((free.obj - 12.0).abs() <= 1e-9, "{}", free.obj);
        assert!(!free.obj_bound_exit);
        let above = run(Some(20.0));
        assert_eq!(above.status, LpStatus::Optimal);
        assert!(!above.obj_bound_exit);
        let cut = run(Some(5.5));
        assert!(cut.obj_bound_exit, "{cut:?}");
        assert_eq!(cut.status, LpStatus::IterLimit);
        assert!(cut.iters < k, "stopped before the optimum: {}", cut.iters);
        assert_eq!(cut.dual.len(), m);
        // b.y + sum_j min(d_j l_j, d_j u_j), d = c - A^T y: a lower bound for any y.
        let y = &cut.dual;
        let mut lb: f64 = b.iter().zip(y).map(|(bi, yi)| bi * yi).sum();
        for j in 0..n {
            let d = c[j] - (0..m).map(|i| a[i * n + j] * y[i]).sum::<f64>();
            lb += if d >= 0.0 { d * l[j] } else { d * u[j] };
        }
        assert!(lb > 5.5 && lb <= 12.0 + 1e-9, "box dual objective {lb}");
    }

    /// The LP-level members of the HiGHS configuration (`DISCOPT_HIGHS_CONFIG`) on,
    /// whatever the environment says: tests that pin the configuration's (graduated)
    /// warm path, or the legacy one via [`legacy_lp_opts`], name the options instead of
    /// inheriting the env-dependent defaults, so they hold under `DISCOPT_HIGHS_CONFIG`
    /// set either way.
    fn config_lp_opts() -> SimplexOptions {
        SimplexOptions {
            warm_flip_boxed: true,
            dual_noise_rows: true,
            dual_perturb_first: true,
            subtol_ladder: true,
            dual_phase1: true,
            dual_iter_limit_exit: true,
            ..SimplexOptions::default()
        }
    }

    /// See [`config_lp_opts`]: the same four members off.
    fn legacy_lp_opts() -> SimplexOptions {
        SimplexOptions {
            warm_flip_boxed: false,
            dual_noise_rows: false,
            dual_perturb_first: false,
            subtol_ladder: false,
            dual_phase1: false,
            dual_iter_limit_exit: false,
            ..SimplexOptions::default()
        }
    }

    /// `perturb_cleanup_primal` is warm-only. From a primal-infeasible basis it
    /// refuses with no cold re-solve, where `solve_lp_cols_warm` (the route it
    /// replaced) goes cold and spends phase-1 pivots. From a primal-feasible basis
    /// it returns exactly what the old route returned. LP:
    /// `min -x1 - 0.5 x2 s.t. x1 - x2 + s = b`, `0 <= x1 <= 4`, `0 <= x2 <= 10`, `s >= 0`
    /// (optimum `x = (4, 10)`, objective -9). The slack basis
    /// with both x at lower is dual infeasible for `c` (that is why the clean-up is
    /// primal). It is primal infeasible at `b = -1.5` and feasible at `b = 1.5`.
    #[test]
    fn perturb_cleanup_primal_never_goes_cold() {
        let sp = SparseCols::from_dense(&[1.0, -1.0, 1.0], 1, 3);
        let (c, l, u) = (
            vec![-1.0, -0.5, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![4.0, 10.0, INF],
        );
        let start = Basis {
            dse: None,
            col_status: vec![AT_LOWER, AT_LOWER, BASIC],
            basic_vars: vec![2],
        };
        let _guard = crate::profile::test_guard();
        let mut checked = 0usize;

        // Primal-infeasible start (s = -1.5): refused, no phase-1 pivot.
        let b = vec![-1.5];
        crate::profile::reset();
        crate::profile::set_enabled(true);
        assert!(perturb_cleanup_primal(&sp, 1, 3, &c, &l, &u, &b, &start, &opts()).is_none());
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::Phase1Pivots),
            0
        );
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::Phase2Pivots),
            0
        );
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::DualCostPerturbCleanupRefused),
            1
        );
        checked += 4;
        // The route it replaced re-solves the same start cold, to the optimum
        // x = (4, 10) (the cold path's own work, which the clean-up now leaves to
        // the caller's unperturbed solve).
        let old = super::super::primal::solve_lp_cols_warm(
            sp.clone(),
            1,
            3,
            &c,
            &l,
            &u,
            &b,
            &start,
            &opts(),
        );
        assert_eq!(old.status, LpStatus::Optimal);
        assert!(
            (old.obj - (-4.0 - 0.5 * 10.0)).abs() < 1e-9,
            "obj {}",
            old.obj
        );
        checked += 2;

        // Primal-feasible start: identical to the old route.
        let b = vec![1.5];
        let new = perturb_cleanup_primal(&sp, 1, 3, &c, &l, &u, &b, &start, &opts())
            .expect("a feasible start is cleaned up warm");
        let old = super::super::primal::solve_lp_cols_warm(
            sp.clone(),
            1,
            3,
            &c,
            &l,
            &u,
            &b,
            &start,
            &opts(),
        );
        assert_eq!(new.status, LpStatus::Optimal);
        assert_eq!(new.x, old.x);
        assert_eq!(new.iters, old.iters);
        assert_eq!(new.basis.col_status, old.basis.col_status);
        assert!(
            (new.obj - (-4.0 - 0.5 * 10.0)).abs() < 1e-9,
            "obj {}",
            new.obj
        );
        checked += 5;
        crate::profile::set_enabled(false);
        assert_eq!(checked, 11);
    }

    /// #2722 `NoColdFallback`: inside the scope a dual breakdown returns `Numerical`
    /// with no dual and the scope reports it; outside, the same breakdown is rescued by
    /// the cold primal and the LP is solved. Nested scopes and drops restore the state.
    #[test]
    fn no_cold_fallback_returns_no_answer_on_a_breakdown_2722() {
        let sp = SparseCols::from_dense(&[1.0, 1.0, 1.0], 1, 3);
        let (c, l, u, b) = (
            vec![-1.0, -2.0, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, 1.0, INF],
            vec![1.5],
        );
        let start = Basis {
            col_status: vec![AT_LOWER, AT_LOWER, BASIC],
            basic_vars: vec![2],
            dse: None,
        };
        let o = SimplexOptions {
            warm_flip_boxed: true,
            ..opts()
        };
        let prepared = PreparedDual::prepare_cols(&sp, 1, 3, &c, &l, &u, &start, &o)
            .expect("a repairable start");
        let mut checked = 0usize;
        // Outside the scope: rescued.
        FORCE_BREAKDOWNS.with(|f| f.set(1));
        let rescued = prepared.reoptimize(&l, &u, &b, &o);
        assert_eq!(rescued.status, LpStatus::Optimal);
        assert!((rescued.obj - (-2.5)).abs() < 1e-9, "obj {}", rescued.obj);
        checked += 2;
        // Inside: no answer, and the scope saw it.
        {
            let scope = NoColdFallback::enter();
            assert!(!scope.skipped());
            FORCE_BREAKDOWNS.with(|f| f.set(1));
            let none = prepared.reoptimize(&l, &u, &b, &o);
            assert_eq!(none.status, LpStatus::Numerical);
            assert!(none.dual.is_empty() && none.basis.basic_vars.is_empty());
            assert!(scope.skipped());
            // A nested scope entered after the skip has not seen one.
            let inner = NoColdFallback::enter();
            assert!(!inner.skipped());
            drop(inner);
            // Without a breakdown the scope changes nothing.
            let solved = prepared.reoptimize(&l, &u, &b, &o);
            assert_eq!(solved.status, LpStatus::Optimal);
            checked += 6;
        }
        // Dropped: rescued again.
        FORCE_BREAKDOWNS.with(|f| f.set(1));
        assert_eq!(
            prepared.reoptimize(&l, &u, &b, &o).status,
            LpStatus::Optimal
        );
        assert_eq!(
            FORCE_BREAKDOWNS.with(|f| f.get()),
            0,
            "the forced breakdowns ran"
        );
        checked += 2;
        assert_eq!(checked, 10);
    }

    /// #1935 `warm_flip_boxed`: a warm start whose only dual infeasibilities sit on
    /// BOXED nonbasic columns is repaired by moving them to their other bound, and
    /// reaches the cold optimum; with the option off the same start is refused, as
    /// before. `min -x1 - x2 s.t. x1 + x2 + s = 1.5, x in [0,1]^2, s >= 0` from the
    /// slack basis with both x at their lower bound: `y = 0`, `d = (-1, -1)`, so
    /// both are wrong-signed at lower and right-signed at upper.
    #[test]
    fn warm_flip_boxed_repairs_a_dual_infeasible_boxed_start() {
        let sp = SparseCols::from_dense(&[1.0, 1.0, 1.0], 1, 3);
        let (c, l, u, b) = (
            vec![-1.0, -1.0, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, 1.0, INF],
            vec![1.5],
        );
        let start = Basis {
            dse: None,
            col_status: vec![AT_LOWER, AT_LOWER, BASIC],
            basic_vars: vec![2],
        };
        let mut checked = 0usize;
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);

        let off = SimplexOptions {
            warm_flip_boxed: false,
            ..opts()
        };
        assert!(PreparedDual::prepare_cols(&sp, 1, 3, &c, &l, &u, &start, &off).is_none());
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::DualPrepRejectDualInf),
            1
        );
        checked += 2;

        let on = SimplexOptions {
            warm_flip_boxed: true,
            ..opts()
        };
        let prepared = PreparedDual::prepare_cols(&sp, 1, 3, &c, &l, &u, &start, &on);
        assert!(
            prepared.is_some(),
            "boxed dual infeasibilities must be repaired"
        );
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::DualPrepFlipColumns),
            2
        );
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::DualPrepFlipAccepts),
            1
        );
        checked += 3;
        let warm = prepared.unwrap().reoptimize(&l, &u, &b, &on);
        crate::profile::set_enabled(false);
        let cold = solve_lp_warm_csc(sp.clone(), 1, 3, &c, &l, &u, &b, None, &off);
        assert_eq!(warm.status, LpStatus::Optimal);
        assert_eq!(cold.status, LpStatus::Optimal);
        assert!((warm.obj - (-1.5)).abs() < 1e-9, "warm obj {}", warm.obj);
        assert!((cold.obj - warm.obj).abs() < 1e-9);
        checked += 4;

        // A wrong-signed column with an INFINITE side cannot be flipped: refused.
        let u_open = vec![1.0, INF, INF];
        assert!(PreparedDual::prepare_cols(&sp, 1, 3, &c, &l, &u_open, &start, &on).is_none());
        checked += 1;
        assert_eq!(checked, 10, "flip-repair probe did not run every assertion");
    }

    /// `dual_phase1`: a warm start the dual refuses as dual infeasible on a
    /// ONE-SIDED column (no flip repairs it) is solved by dual phase 1 + phase 2,
    /// as HiGHS's `HEkkDual::solve` does, instead of by the primal warm solve
    /// (which runs primal phase 1 from the primal-infeasible start). LP:
    /// `min x1 - x2` s.t. `x1 + x2 - s1 = 2`, `x2 + s2 = 5`, all `>= 0`; optimum
    /// `x2 = 5`, `-5`. Start: slack basis, `s1 = -2` (primal infeasible) and
    /// `d_x2 = -1` at its lower bound with `u = +inf` (dual infeasible).
    #[test]
    fn dual_phase1_solves_a_dual_infeasible_one_sided_start() {
        let sp = SparseCols::from_dense(&[1.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0], 2, 4);
        let (c, l, u, b) = (
            vec![1.0, -1.0, 0.0, 0.0],
            vec![0.0; 4],
            vec![INF; 4],
            vec![2.0, 5.0],
        );
        let start = Basis {
            dse: None,
            col_status: vec![AT_LOWER, AT_LOWER, BASIC, BASIC],
            basic_vars: vec![2, 3],
        };
        let mut checked = 0usize;
        let _guard = crate::profile::test_guard();
        let run = |dual_phase1: bool| {
            crate::profile::reset();
            crate::profile::set_enabled(true);
            let o = SimplexOptions {
                dual_phase1,
                ..config_lp_opts()
            };
            let sol = solve_lp_warm_csc(sp.clone(), 2, 4, &c, &l, &u, &b, Some(&start), &o);
            let p1 = crate::profile::counter(crate::profile::Ctr::Phase1Pivots);
            let ok = crate::profile::counter(crate::profile::Ctr::DualInfStartPhase1Ok);
            let legacy = crate::profile::counter(crate::profile::Ctr::DualInfStartLegacy);
            let entered = crate::profile::counter(crate::profile::Ctr::DualInfStart);
            crate::profile::set_enabled(false);
            (sol, p1, ok, legacy, entered)
        };
        let (on, p1_on, ok_on, legacy_on, _) = run(true);
        let (off, _, ok_off, _, entered_off) = run(false);
        assert_eq!(on.status, LpStatus::Optimal);
        assert_eq!(off.status, LpStatus::Optimal);
        assert!((on.obj + 5.0).abs() < 1e-9, "on obj {}", on.obj);
        assert!((off.obj - on.obj).abs() < 1e-9);
        checked += 4;
        assert_eq!(ok_on, 1, "dual phase 1 must reach a dual-feasible basis");
        assert_eq!(legacy_on, 0);
        assert_eq!(p1_on, 0, "no primal phase-1 pivot with dual_phase1");
        checked += 3;
        assert_eq!(ok_off, 0);
        assert_eq!(entered_off, 0, "off: the legacy primal warm route only");
        checked += 2;
        assert_eq!(checked, 9, "dual phase-1 probe did not run every assertion");
    }

    /// `dual_phase1`'s shift path (`force_phase2`): a start whose only dual
    /// infeasibility is tiny (`δ² < 1e-7`) on a one-sided column is solved on
    /// shifted costs and cleaned up on the true ones, reaching the cold optimum.
    #[test]
    fn dual_phase1_shifts_a_tiny_dual_infeasibility() {
        let sp = SparseCols::from_dense(&[1.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0], 2, 4);
        let (c, l, u, b) = (
            vec![1.0, -1e-5, 0.0, 0.0],
            vec![0.0; 4],
            vec![INF; 4],
            vec![2.0, 5.0],
        );
        let start = Basis {
            dse: None,
            col_status: vec![AT_LOWER, AT_LOWER, BASIC, BASIC],
            basic_vars: vec![2, 3],
        };
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        let o = config_lp_opts();
        let warm = solve_lp_warm_csc(sp.clone(), 2, 4, &c, &l, &u, &b, Some(&start), &o);
        let shift = crate::profile::counter(crate::profile::Ctr::DualInfStartShift);
        let shift_ok = crate::profile::counter(crate::profile::Ctr::DualInfStartShiftOk);
        crate::profile::set_enabled(false);
        let cold = solve_lp_warm_csc(sp.clone(), 2, 4, &c, &l, &u, &b, None, &legacy_lp_opts());
        assert_eq!(warm.status, LpStatus::Optimal);
        assert_eq!(cold.status, LpStatus::Optimal);
        assert!(
            (warm.obj - cold.obj).abs() < 1e-9,
            "{} vs {}",
            warm.obj,
            cold.obj
        );
        assert_eq!((shift, shift_ok), (1, 1));
    }

    /// `dual_iter_limit_exit`: a warm dual that spends its whole pivot budget ends
    /// `IterLimit` (HiGHS `HEkk::bailout` → `kIterationLimit`) instead of handing
    /// the LP to a cold re-solve. `min Σx` s.t. `x_i - s_i = 1` (i = 1..3) from the
    /// slack basis needs 3 dual pivots; the budget is 1.
    #[test]
    fn dual_iter_limit_exit_ends_iter_limit_without_a_cold_resolve() {
        let mut a = vec![0.0; 3 * 6];
        for i in 0..3 {
            a[i * 6 + i] = 1.0;
            a[i * 6 + 3 + i] = -1.0;
        }
        let sp = SparseCols::from_dense(&a, 3, 6);
        let (c, l, u, b) = (
            vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            vec![INF; 6],
            vec![1.0; 3],
        );
        let start = Basis {
            dse: None,
            col_status: vec![AT_LOWER, AT_LOWER, AT_LOWER, BASIC, BASIC, BASIC],
            basic_vars: vec![3, 4, 5],
        };
        let _guard = crate::profile::test_guard();
        let run = |exit: bool| {
            crate::profile::reset();
            crate::profile::set_enabled(true);
            let o = SimplexOptions {
                dual_iter_limit_exit: exit,
                dual_perturb_first: false,
                dual_cost_perturb: 0.0,
                max_iter: 1,
                ..config_lp_opts()
            };
            let sol = solve_lp_warm_csc(sp.clone(), 3, 6, &c, &l, &u, &b, Some(&start), &o);
            let exits = crate::profile::counter(crate::profile::Ctr::DualIterLimitExit);
            crate::profile::set_enabled(false);
            (sol, exits)
        };
        let (on, exits_on) = run(true);
        let (_, exits_off) = run(false);
        assert_eq!(on.status, LpStatus::IterLimit);
        assert_eq!(exits_on, 1);
        assert!(on.iters <= 1, "no pivots beyond the budget: {}", on.iters);
        assert_eq!(exits_off, 0);
    }

    /// The κ₁ recovery must be *off* when unset, must accept an explicit sweep
    /// threshold (the panel needs that), and must refuse anything else rather than
    /// silently reading as a valid setting — the `parse_stall_patience` lesson:
    /// a typo in an A/B harness's arm otherwise makes it measure one arm twice.
    #[test]
    fn kappa_recovery_parse_table() {
        // Default and every off spelling: no line, so the trigger is unreachable.
        for off in ["", "  ", "0", "false", "False", "off", "OFF"] {
            assert_eq!(
                parse_kappa_recovery(off).unwrap(),
                None,
                "{off:?} must disable the κ₁ check"
            );
        }
        for on in ["1", "true", "True", "on", "ON"] {
            assert_eq!(
                parse_kappa_recovery(on).unwrap(),
                Some(KAPPA_REFINE_TRIGGER),
                "{on:?} must select the default line"
            );
        }
        // An explicit threshold overrides, so the graduation panel can sweep it.
        assert_eq!(parse_kappa_recovery("1e10").unwrap(), Some(1e10));
        assert_eq!(parse_kappa_recovery(" 2.5e9 ").unwrap(), Some(2.5e9));

        // κ₁ ≥ 1 by definition, so a line at or below 1 would fire on every basis
        // — that is a mistake, not a configuration.
        for bad in ["1.0", "0.5", "-3", "nan", "inf", "yes", "1e", "on!"] {
            assert!(
                parse_kappa_recovery(bad).is_err(),
                "{bad:?} must be refused, not defaulted"
            );
        }
    }

    /// [`opts`] with the #1013 cost perturbation OFF.
    ///
    /// The perturbation is default-ON since its graduation, and on a captured
    /// stall fixture it resolves the degeneracy before any of the *older* warm-path
    /// mechanisms can engage — so a test of the stall bail, the unstable-pivot
    /// recovery or the warm stall guard would silently stop exercising the thing it
    /// names (its counters read 0 and the assertions fail, which is how this was
    /// found). Those tests pin the legacy path deliberately; they are not weakened
    /// by it, since each still asserts its own mechanism fires by counter.
    fn legacy_warm_opts() -> SimplexOptions {
        SimplexOptions {
            dual_cost_perturb: 0.0,
            ..SimplexOptions::default()
        }
    }

    /// #1013 D2: an *off* spelling must actually disable the bail, and anything
    /// unrecognized must be refused rather than silently read as the default-ON
    /// patience. Before this test's fix, `"False"` (Python's `str(False)`) parsed
    /// as neither `"false"` nor an integer and fell through to `STALL_PATIENCE`,
    /// so an A/B harness's off arm ran the on path and the two arms measured the
    /// same thing.
    #[test]
    fn stall_patience_off_spellings_disable_and_junk_is_refused() {
        let mut checked = 0usize;

        for on in ["1", "true", "True", "on", "ON"] {
            assert_eq!(
                parse_stall_patience(on),
                Ok(STALL_PATIENCE),
                "{on:?} should opt in to the standard patience"
            );
            checked += 1;
        }
        // #1008: unset belongs with the *off* spellings. It sat with the on arm
        // while the bail was default-ON; that default cost a bound on an LP whose
        // cold fallback fails, so the flag is opt-in again. Pinned here because a
        // default is exactly the kind of thing that flips back by accident.
        for off in ["", "0", "false", "False", "off", "OFF", "  false  "] {
            assert_eq!(
                parse_stall_patience(off),
                Ok(0),
                "{off:?} must DISABLE the bail, not fall through to a patience"
            );
            checked += 1;
        }
        for (raw, want) in [("2", 2usize), ("4096", 4096)] {
            assert_eq!(parse_stall_patience(raw), Ok(want));
            checked += 1;
        }
        // Rejected: a bare 1 is "on" (handled above), so the only integer that
        // can reach the error arm is one that is neither on/off nor >= 2.
        for bad in ["yes", "no", "-1", "1.5", "None", "tru", "2048x"] {
            assert!(
                parse_stall_patience(bad).is_err(),
                "{bad:?} must be refused loudly, not silently defaulted"
            );
            checked += 1;
        }

        assert_eq!(checked, 21, "probe did not run every case it claims to");
    }

    /// `DISCOPT_LP_REFAC_INTERVAL` (#1008 D3). Unset must be exactly the constant
    /// both loops hardcoded before the gate existed, so an unset environment is
    /// byte-identical to the previous engine; anything unparseable must be refused
    /// rather than silently read as that default, which would make an A/B harness
    /// measure the baseline twice and report "no difference".
    #[test]
    fn refresh_at_refactor_parses_or_refuses() {
        assert_eq!(parse_refresh_at_refactor(""), Ok(true), "default is on");
        assert_eq!(parse_refresh_at_refactor("0"), Ok(false));
        assert_eq!(parse_refresh_at_refactor(" 1 "), Ok(true));
        for bad in ["yes", "2", "on"] {
            assert!(parse_refresh_at_refactor(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn refac_interval_parses_or_refuses() {
        let mut checked = 0;
        assert_eq!(parse_refac_interval(""), Ok(48), "unset must be the old 48");
        assert_eq!(parse_refac_interval("  "), Ok(48));
        checked += 2;
        for (raw, want) in [("48", 48usize), ("100", 100), (" 500 ", 500), ("1", 1)] {
            assert_eq!(parse_refac_interval(raw), Ok(want));
            checked += 1;
        }
        // 0 would refactorize on every pivot — not a cap anyone means to ask for.
        for bad in ["0", "-1", "1.5", "on", "true", "48x", "None"] {
            assert!(
                parse_refac_interval(bad).is_err(),
                "{bad:?} must be refused loudly, not silently defaulted"
            );
            checked += 1;
        }
        assert_eq!(checked, 13, "probe did not run every case it claims to");
    }

    /// `DISCOPT_LP_REFAC_SYNTHETIC_CLOCK` (#2705): unset is on (HiGHS's clock),
    /// and anything that is neither on nor off is refused rather than read as off.
    #[test]
    fn refac_synthetic_clock_parses_or_refuses() {
        let mut checked = 0;
        for (raw, want) in [
            ("", true),
            ("0", false),
            (" off ", false),
            ("false", false),
            ("1", true),
            ("ON", true),
            ("true", true),
        ] {
            assert_eq!(parse_refac_synthetic_clock(raw), Ok(want), "{raw:?}");
            checked += 1;
        }
        for bad in ["2", "yes", "48", "clock"] {
            assert!(
                parse_refac_synthetic_clock(bad).is_err(),
                "{bad:?} must be refused"
            );
            checked += 1;
        }
        assert_eq!(checked, 11, "probe did not run every case it claims to");
    }

    /// The #2705 rule on a real `HFactor`-route factor: the clock starts at zero at
    /// each build and counts only what is charged; it calls for a refactorization once
    /// the charged ticks reach the build's, but not before
    /// [`SYNTHETIC_CLOCK_MIN_UPDATES`] updates, and at [`SIMPLEX_UPDATE_LIMIT`] updates
    /// whatever the ticks; with the clock off, or on a route without ticks (feral), the
    /// fixed interval decides.
    #[test]
    fn refac_due_follows_the_synthetic_clock() {
        // A sparse, non-triangular 40x40 basis (diagonal plus a few off-diagonals), so
        // the build and the solves both do some work.
        let m = 40usize;
        let mut a = vec![0.0f64; m * m];
        for j in 0..m {
            a[j * m + j] = 2.0 + j as f64 * 0.1;
            a[j * m + (j * 7 + 3) % m] += 1.0;
            a[j * m + (j * 13 + 5) % m] -= 0.5;
        }
        let sp = SparseCols::from_dense(&a, m, m);
        let basis: Vec<usize> = (0..m).collect();
        let mut checked = 0usize;

        let mut lu = FeralLU::new();
        lu.factorize_basis(m, &sp, &basis).expect("factor");
        assert!(
            super::super::linsolve::hfactor_active(),
            "test needs the default HFactor route"
        );
        let (charged, build) = lu.synthetic_clock().expect("HFactor route keeps a clock");
        assert_eq!(charged, 0.0);
        assert!(build > 0.0, "build tick {build}");
        checked += 2;

        // HiGHS's solve tick prices the work the updates add (the U columns past `m`
        // and the row etas), so a solve through a fresh factor's sparse path costs 0
        // and one after an update costs more; solving never charges the clock itself.
        let mut rhs = vec![1.0f64; m];
        lu.ftran(&mut rhs).expect("ftran");
        let fresh = lu.last_solve_tick();
        let mut col = vec![0.0f64; m];
        let (rows, vals) = sp.col(0);
        for (k, &i) in rows.iter().enumerate() {
            col[i] = 2.0 * vals[k];
        }
        col[(m / 2) % m] += 0.75;
        lu.update(0, &col).expect("update");
        let mut rhs = vec![1.0f64; m];
        lu.ftran(&mut rhs).expect("ftran");
        let updated = lu.last_solve_tick();
        assert!(
            updated > fresh,
            "solve tick after an update {updated} vs fresh {fresh}"
        );
        assert_eq!(lu.synthetic_clock().unwrap().0, 0.0);
        checked += 2;

        // Clock off: the fixed interval.
        assert_eq!(refac_due(&lu, 47, 48, false), RefacDue::No);
        assert_eq!(refac_due(&lu, 48, 48, false), RefacDue::Interval);
        // Clock on, nothing charged: no refactorization until the update limit.
        assert_eq!(refac_due(&lu, 48, 48, true), RefacDue::No);
        assert_eq!(
            refac_due(&lu, SIMPLEX_UPDATE_LIMIT - 1, 48, true),
            RefacDue::No
        );
        assert_eq!(
            refac_due(&lu, SIMPLEX_UPDATE_LIMIT, 48, true),
            RefacDue::UpdateLimit
        );
        checked += 5;

        // Charged just below the build's ticks: not yet; at them: due, after the floor.
        lu.charge_solve_ticks(build * 0.5);
        lu.charge_solve_ticks(build * 0.5 - build * 1e-9);
        assert_eq!(refac_due(&lu, 100, 48, true), RefacDue::No);
        lu.charge_solve_ticks(build * 1e-9);
        assert_eq!(
            refac_due(&lu, SYNTHETIC_CLOCK_MIN_UPDATES - 1, 48, true),
            RefacDue::No,
            "the clock waits for HiGHS's minimum update count"
        );
        assert_eq!(
            refac_due(&lu, SYNTHETIC_CLOCK_MIN_UPDATES, 48, true),
            RefacDue::Clock
        );
        checked += 3;

        // A new build resets the clock.
        lu.factorize_basis(m, &sp, &basis).expect("refactor");
        assert_eq!(lu.synthetic_clock().unwrap().0, 0.0);
        assert_eq!(refac_due(&lu, 100, 48, true), RefacDue::No);
        checked += 2;

        // feral keeps no ticks: the interval applies even with the clock on.
        let mut fl = FeralLU::new().feral_only();
        fl.factorize_basis(m, &sp, &basis).expect("feral factor");
        assert!(fl.synthetic_clock().is_none());
        fl.charge_solve_ticks(1e30);
        assert_eq!(refac_due(&fl, 47, 48, true), RefacDue::No);
        assert_eq!(refac_due(&fl, 48, 48, true), RefacDue::Interval);
        checked += 3;

        assert_eq!(checked, 17, "probe did not run every case it claims to");
    }

    #[test]
    fn bland_leaving_selects_smallest_variable_index() {
        // Two primal-infeasible basic rows with equal Devex scores: slot 0 holds
        // variable 5, slot 1 holds variable 2, both 1 below their lower bound.
        let m = 2;
        let basis = [5usize, 2usize];
        let l = vec![0.0; 6];
        let u = vec![10.0; 6];
        let gamma = [1.0, 1.0];
        let xb = [-1.0, -1.0];

        // Devex: equal scores, so the first infeasible slot (0) wins.
        let dev = select_leaving(m, &basis, &l, &u, &gamma, &xb, 1e-7, false, None).unwrap();
        assert_eq!(dev.0, 0, "Devex should take the first equal-score slot");
        assert!(dev.1, "both violate the lower bound → leave toward lower");

        // Bland: the smallest *variable* index wins — variable 2 sits in slot 1.
        let bl = select_leaving(m, &basis, &l, &u, &gamma, &xb, 1e-7, true, None).unwrap();
        assert_eq!(bl.0, 1, "Bland must pick slot 1 (variable 2 < variable 5)");

        // Both modes agree there is no leaving row once feasible.
        let feasible = [1.0, 1.0];
        assert!(select_leaving(m, &basis, &l, &u, &gamma, &feasible, 1e-7, false, None).is_none());
        assert!(select_leaving(m, &basis, &l, &u, &gamma, &feasible, 1e-7, true, None).is_none());
    }

    // #928: a deadline that is already spent when the warm re-solve starts must
    // return `IterLimit` WITH the start basis's row-dual candidate, not `None`
    // into a cold fallback that discards it. The start basis here is the parent's
    // OPTIMAL basis, so the banked `y = B⁻ᵀc_B` is the parent's exact duals — the
    // caller's Neumaier–Shcherbina evaluation recovers the parent bound instead
    // of the trivial `g(0)` box floor the cold fallback's initial basis yields.
    #[test]
    fn expired_deadline_banks_the_start_basis_duals() {
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let (m, n) = (2, 4);
        let b = [4.0, 6.0];
        let c = [-1.0, -2.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [5.0, 5.0, INF, INF];
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let cold = solve_lp(&lp, &b, &opts());
        assert_eq!(cold.status, LpStatus::Optimal);

        // Tighten x1 ≤ 0.5 so the warm re-solve has real dual work to do, then
        // hand it a deadline that has already passed.
        let u2 = [5.0, 0.5, INF, INF];
        let lp2 = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u2,
        };
        let expired = SimplexOptions {
            deadline: Some(crate::clock::Instant::now() - std::time::Duration::from_millis(1)),
            bank_deadline_duals: true,
            cold_dual_start: false,
            ..opts()
        };
        let cut = solve_lp_warm(&lp2, &b, &cold.basis, &expired);
        assert_eq!(cut.status, LpStatus::IterLimit, "a spent budget must yield");
        assert_eq!(cut.iters, 0, "no pivot may run past an expired deadline");
        assert_eq!(
            cut.dual.len(),
            m,
            "the deadline exit must bank the current basis's dual candidate"
        );
        // The banked duals are the start (= parent-optimal) basis's y, so they
        // must satisfy the same safe-bound identity the optimal export does,
        // evaluated on the PARENT's LP (the basis is optimal there):
        // bᵀy + Σ_j min_box (c − Aᵀy)_j z_j ≈ parent objective.
        let y = &cut.dual;
        let mut g = b[0] * y[0] + b[1] * y[1];
        for j in 0..n {
            let aj = [a[j], a[4 + j]];
            let rc = c[j] - (aj[0] * y[0] + aj[1] * y[1]);
            g += if rc > 0.0 {
                rc * l[j]
            } else if rc < 0.0 {
                rc * u[j]
            } else {
                0.0
            };
        }
        assert!(
            (g - cold.obj).abs() < 1e-7,
            "banked duals must recover the parent bound: g={} parent obj={}",
            g,
            cold.obj
        );
    }

    // Solve cold, then perturb one bound and re-solve warm from the cold basis;
    // assert same objective as a fresh cold solve of the perturbed LP.
    #[test]
    fn warm_matches_cold_after_bound_change() {
        // 2 constraints with slacks: x0+x1+s0=4, x0+3x1+s1=6, x∈[0,5], s∈[0,inf].
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let (m, n) = (2, 4);
        let b = [4.0, 6.0];
        let c = [-1.0, -2.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [5.0, 5.0, INF, INF];
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let cold = solve_lp(&lp, &b, &opts());
        assert_eq!(cold.status, LpStatus::Optimal);

        // Tighten x1's upper bound to 0.5 (a B&B "branch x1 ≤ 0").
        let u2 = [5.0, 0.5, INF, INF];
        let lp2 = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u2,
        };
        let warm = solve_lp_warm(&lp2, &b, &cold.basis, &opts());
        let cold2 = solve_lp(&lp2, &b, &opts());
        assert_eq!(cold2.status, LpStatus::Optimal);
        assert_eq!(warm.status, LpStatus::Optimal);
        assert!(
            (warm.obj - cold2.obj).abs() < 1e-7,
            "warm {} vs cold {}",
            warm.obj,
            cold2.obj
        );
        // The tightened bound made the parent basis primal-infeasible, so the
        // dual path must have taken ≥1 pivot (i.e. it ran, not silently fell
        // back to a cold solve).
        assert!(
            warm.iters >= 1,
            "dual warm-start did not run (fell back to cold)"
        );
    }

    // After a warm dual re-optimization the exported row duals must still satisfy
    // the safe-bound identity `bᵀy + Σ min_box((c−Aᵀy)z) ≈ obj` — i.e. the dual
    // path populates `LpSolve::dual` correctly, not just the primal cold path.
    #[test]
    fn warm_optimal_exports_duals_matching_objective() {
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let (m, n) = (2, 4);
        let b = [4.0, 6.0];
        let c = [-1.0, -2.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [5.0, 5.0, INF, INF];
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let cold = solve_lp(&lp, &b, &opts());
        assert_eq!(cold.status, LpStatus::Optimal);

        // Tighten x1 ≤ 0.5 and re-solve warm from the cold basis (dual pivots run).
        let u2 = [5.0, 0.5, INF, INF];
        let lp2 = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u2,
        };
        let warm = solve_lp_warm(&lp2, &b, &cold.basis, &opts());
        assert_eq!(warm.status, LpStatus::Optimal);
        assert_eq!(warm.dual.len(), m);
        // Safe bound from the warm-path duals reproduces the warm objective.
        let mut g = b
            .iter()
            .zip(&warm.dual)
            .map(|(bi, yi)| bi * yi)
            .sum::<f64>();
        for j in 0..n {
            let aty: f64 = (0..m).map(|i| a[i * n + j] * warm.dual[i]).sum();
            let rc = c[j] - aty;
            if rc > 0.0 {
                g += rc * l[j];
            } else if rc < 0.0 && u2[j] < INF {
                g += rc * u2[j];
            }
        }
        assert!(
            (g - warm.obj).abs() < 1e-7,
            "safe bound {g} vs warm obj {}",
            warm.obj
        );
    }

    // The batch-cached-CSC entry point must be bit-identical to rebuilding the CSC
    // per solve: it is the same math, only sharing the constant matrix's CSC across
    // a B&B batch. A mismatch would mean the cache desynced from `lp.a`.
    #[test]
    fn csc_path_matches_rebuild_path() {
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let (m, n) = (2, 4);
        let b = [4.0, 6.0];
        let c = [-1.0, -2.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [5.0, 5.0, INF, INF];
        let lp0 = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let cold = solve_lp(&lp0, &b, &opts());
        assert_eq!(cold.status, LpStatus::Optimal);

        // A handful of distinct bound perturbations (like sibling B&B nodes sharing
        // one batch matrix); each must agree between the two warm entry points.
        let sp = SparseCols::from_dense(&a, m, n);
        for ub1 in [0.0, 0.5, 1.0, 2.0, 5.0] {
            let u2 = [5.0, ub1, INF, INF];
            let lp = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u2,
            };
            let rebuilt = solve_lp_warm_scaled(&lp, &b, &cold.basis, &opts());
            let cached = solve_lp_warm_scaled_csc(&lp, &b, &cold.basis, &opts(), &sp);
            assert_eq!(rebuilt.status, cached.status);
            assert_eq!(rebuilt.iters, cached.iters);
            assert!(
                (rebuilt.obj - cached.obj).abs() < 1e-12,
                "ub1={ub1}: rebuilt {} vs cached {}",
                rebuilt.obj,
                cached.obj
            );
        }
    }

    #[test]
    fn warm_random_lps_match_cold() {
        // Deterministic LCG; perturb one upper bound and compare.
        let mut state: u64 = 0xDEAD_BEEF_CAFE_1234;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..40 {
            let (m, n) = (3, 6);
            let a: Vec<f64> = (0..m * n).map(|_| (next() * 6.0 - 3.0).round()).collect();
            let x0: Vec<f64> = (0..n).map(|_| 0.5 + 4.0 * next()).collect();
            let b: Vec<f64> = (0..m)
                .map(|i| (0..n).map(|j| a[i * n + j] * x0[j]).sum())
                .collect();
            let c: Vec<f64> = (0..n).map(|_| (next() * 10.0 - 5.0).round()).collect();
            let l = vec![0.0; n];
            let u = vec![5.0; n];
            let lp = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u,
            };
            let cold = solve_lp(&lp, &b, &opts());
            if cold.status != LpStatus::Optimal {
                continue;
            }
            // tighten one variable's upper bound below its current value
            let k = (next() * n as f64) as usize % n;
            let mut u2 = u.clone();
            u2[k] = (cold.x[k] - 1.0).max(0.0);
            let lp2 = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u2,
            };
            let warm = solve_lp_warm(&lp2, &b, &cold.basis, &opts());
            let cold2 = solve_lp(&lp2, &b, &opts());
            if cold2.status == LpStatus::Optimal {
                assert_eq!(warm.status, LpStatus::Optimal);
                assert!(
                    (warm.obj - cold2.obj).abs() < 1e-6,
                    "warm {} vs cold {}",
                    warm.obj,
                    cold2.obj
                );
            }
        }
    }

    // Stress the incremental dual loop: larger LPs with finite bounds (so the
    // bound-flipping ratio test fires) and perturbations heavy enough to drive
    // many pivots — crossing the exact-refresh cadence and the LU refactor — so
    // the maintained `xb`/`dvec` are genuinely exercised, not just seeded. Every
    // warm re-solve must still reach the cold optimum, and at least some must
    // actually run the warm dual path (iters > 0), proving it isn't silently
    // cold-falling-back and hiding increment bugs behind the safe fallback.
    #[test]
    fn warm_incremental_matches_cold_under_many_pivots() {
        let mut state: u64 = 0x0123_4567_89AB_CDEF;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut warm_ran = 0;
        for _ in 0..60 {
            let (m, n) = (8, 22);
            let a: Vec<f64> = (0..m * n).map(|_| (next() * 6.0 - 3.0).round()).collect();
            let x0: Vec<f64> = (0..n).map(|_| 0.3 + 3.4 * next()).collect();
            let b: Vec<f64> = (0..m)
                .map(|i| (0..n).map(|j| a[i * n + j] * x0[j]).sum())
                .collect();
            let c: Vec<f64> = (0..n).map(|_| (next() * 10.0 - 5.0).round()).collect();
            let l = vec![0.0; n];
            let u = vec![4.0; n];
            let lp = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u,
            };
            let cold = solve_lp(&lp, &b, &opts());
            if cold.status != LpStatus::Optimal {
                continue;
            }
            // Tighten MANY upper bounds well below their current values at once, so
            // the warm re-solve takes a long sequence of dual pivots + bound flips.
            let mut u2 = u.clone();
            for j in 0..n {
                if next() < 0.6 {
                    u2[j] = (cold.x[j] - 1.5).max(0.0);
                }
            }
            let lp2 = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u2,
            };
            let warm = solve_lp_warm(&lp2, &b, &cold.basis, &opts());
            let cold2 = solve_lp(&lp2, &b, &opts());
            assert_eq!(
                warm.status, cold2.status,
                "status mismatch warm {:?} vs cold {:?}",
                warm.status, cold2.status
            );
            if cold2.status == LpStatus::Optimal {
                assert!(
                    (warm.obj - cold2.obj).abs() <= 1e-6 * (1.0 + cold2.obj.abs()),
                    "warm {} vs cold {}",
                    warm.obj,
                    cold2.obj
                );
                if warm.iters > 0 {
                    warm_ran += 1;
                }
            }
        }
        assert!(
            warm_ran >= 5,
            "warm dual path almost never ran ({warm_ran}) — incremental path not exercised"
        );
    }

    // A dual-INFEASIBLE warm start must be rejected by the precondition check
    // and fall back to a cold solve — not silently declared "Optimal" at the
    // wrong point. The all-slack basis for `min -x0 -2x1` has reduced costs
    // d_x0=-1, d_x1=-2 < 0 at their lower bounds (dual-infeasible) yet is
    // primal-feasible, so without the check the dual simplex would see no primal
    // infeasibility and return the origin (obj 0) as optimal.
    #[test]
    fn dual_infeasible_warm_start_falls_back_to_cold() {
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let (m, n) = (2, 4);
        let b = [4.0, 6.0];
        let c = [-1.0, -2.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [5.0, 5.0, INF, INF];
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };

        // All-slack basis: slacks (cols 2,3) basic; structurals at their lower
        // bound. Primal-feasible (x=0, s=b) but dual-infeasible.
        let bad = Basis {
            dse: None,
            basic_vars: vec![2, 3],
            col_status: vec![AT_LOWER, AT_LOWER, BASIC, BASIC],
        };

        // Arm the counters so the fallback can be observed directly. `iters == 0`
        // used to stand in for "the cold primal ran", but only because the primal
        // hardcoded `iters: 0` for every solve -- a broken instrument doubling as a
        // test oracle (CLAUDE.md §6). Now that it reports its real pivot count, the
        // mechanism is asserted by name instead.
        let _g = crate::profile::test_guard();
        // `set_enabled` (not the env var) is what arms the counters here: nothing on
        // this path calls `init_from_env`, so exporting `DISCOPT_PROFILE` would leave
        // `ENABLED` false and the assertion below would read 0 for the wrong reason.
        crate::profile::set_enabled(true);
        crate::profile::reset();
        // The refusal path is the legacy one: with `warm_flip_boxed` (graduated) a
        // boxed-only dual infeasibility is repaired instead, checked below.
        let warm = solve_lp_warm(&lp, &b, &bad, &legacy_lp_opts());
        let rejects = crate::profile::counter(crate::profile::Ctr::DualPrepRejectDualInf);
        crate::profile::set_enabled(false);
        let cold = solve_lp(&lp, &b, &opts());
        let graduated = solve_lp_warm(&lp, &b, &bad, &config_lp_opts());
        assert_eq!(graduated.status, LpStatus::Optimal);
        assert!(
            (graduated.obj - cold.obj).abs() < 1e-7,
            "graduated warm {} vs cold {}",
            graduated.obj,
            cold.obj
        );
        assert_eq!(cold.status, LpStatus::Optimal);
        assert_eq!(warm.status, LpStatus::Optimal);
        // Correct optimum, not the origin the dual-infeasible basis sits at.
        assert!(cold.obj < -1.0, "sanity: true optimum is negative");
        assert!(
            (warm.obj - cold.obj).abs() < 1e-7,
            "warm {} vs cold {} (should match the true optimum, not 0)",
            warm.obj,
            cold.obj
        );
        // The dual-infeasible warm basis must have been REFUSED by
        // `PreparedDual::prepare`, which is what routes the solve to the cold
        // primal. Asserting the refusal directly (rather than inferring it from an
        // iteration count) also proves the probe fired.
        assert_eq!(
            rejects, 1,
            "precondition should have forced cold fallback: prepare refused \
             {rejects} dual-infeasible warm starts, expected 1"
        );
    }

    // ----- #2125: huge-but-finite bounds ------------------------------------

    /// Standard form of the #2125 active-bound witness, for an upper bound `big`
    /// on `x0`. Columns `x0, x1, x2, s0, s1`; rows
    /// `−2·x0 + x1 + s0 = 0.5`, `x1 + x2 + s1 = 1`, `x2 − x1 = 0.3`;
    /// `min −x0 + x1 + 0.5·x2`. The optimum puts `x0` at `big` (its only row is a
    /// `≤` with a slack), `x1 = −5`, `x2 = −4.7`: objective `−big − 7.35`.
    fn active_bound_witness(big: f64) -> (SparseCols, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let sp = SparseCols::from_csc(
            vec![0, 1, 4, 6, 7, 8],
            vec![0, 0, 1, 2, 1, 2, 0, 1],
            vec![-2.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        );
        let c = vec![-1.0, 1.0, 0.5, 0.0, 0.0];
        let l = vec![-5.0, -5.0, -5.0, 0.0, 0.0];
        let u = vec![big, 5.0, 5.0, INF, INF];
        let b = vec![0.5, 1.0, 0.3];
        (sp, c, l, u, b)
    }

    /// #2125: an ACTIVE huge bound is certified by fixing the column and removing
    /// the row it makes slack, across the band, with a certificate that holds for
    /// the original LP: the point passes the original audit, the duals vanish on
    /// the removed row, the fixed column's reduced cost has its bound's sign, and
    /// the basis is a full one of the original (removed slack basic).
    #[test]
    fn active_huge_bound_is_fixed_and_certified_2125() {
        let mut checked = 0usize;
        for big in [1e10, 1e12, 1e16, 1e17, 1e19, 9.999e19] {
            let (sp, c, l, u, b) = active_bound_witness(big);
            let sol = solve_huge_active_fixed(&sp, 3, 5, &c, &l, &u, &b, &opts())
                .unwrap_or_else(|| panic!("big={big:e}: the active bound must certify"));
            assert_eq!(sol.status, LpStatus::Optimal);
            assert_eq!(sol.x[0], big, "x0 sits exactly at its bound");
            assert!((sol.x[1] + 5.0).abs() < 1e-9 && (sol.x[2] + 4.7).abs() < 1e-9);
            assert!(
                (sol.obj - (-big - 7.35)).abs() <= 1e-12 * big,
                "big={big:e}: obj {}",
                sol.obj
            );
            assert!(!super::super::primal::point_fails_original_audit(
                &sol.x, &sp, 3, 5, &b, &l, &u
            ));
            assert_eq!(sol.dual[0], 0.0, "the removed row carries no dual");
            let d0 = c[0] - sp.dot(0, &sol.dual);
            assert!(d0 < 0.0, "x0 at its upper bound needs d0 < 0, got {d0}");
            assert_eq!(sol.basis.basic_vars.len(), 3);
            assert_eq!(sol.basis.col_status[3], BASIC, "the removed slack is basic");
            assert_eq!(sol.basis.col_status[0], AT_UPPER);
            checked += 1;
        }
        assert_eq!(checked, 6, "band probe must have run every point");
    }

    /// The refusal side: when the probe's candidate is NOT optimal at its huge
    /// bound (a row caps `x0` at `2e10`, between the probe's clamp and `u`), fixing
    /// it there breaks that row, the original audit refuses the point, and the
    /// construction returns `None`. The public entry still certifies the true
    /// optimum `x0 = 2e10` (through the relaxation rounds).
    #[test]
    fn active_fix_refuses_a_candidate_not_at_its_bound_2125() {
        // Columns x0, s0; row x0 + s0 = 2e10; min −x0; x0 ∈ [−5, 1e19].
        let sp = SparseCols::from_csc(vec![0, 1, 2], vec![0, 0], vec![1.0, 1.0]);
        let (c, l, u, b) = (
            vec![-1.0, 0.0],
            vec![-5.0, 0.0],
            vec![1e19, INF],
            vec![2e10],
        );
        assert!(
            solve_huge_active_fixed(&sp, 1, 2, &c, &l, &u, &b, &opts()).is_none(),
            "x0 = 1e19 violates x0 <= 2e10: the fix must be refused"
        );
        let sol = solve_lp_warm_csc(sp, 1, 2, &c, &l, &u, &b, None, &opts());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.x[0] - 2e10).abs() <= 1e-6 * 2e10, "x0 = {}", sol.x[0]);
    }

    /// Through the public CSC entry, the active-bound witness at `9.999e19` (the
    /// default box) certifies, and the counters show which route decided it.
    #[test]
    fn active_huge_bound_through_public_entry_2125() {
        let _g = crate::profile::test_guard();
        crate::profile::set_enabled(true);
        crate::profile::reset();
        let (sp, c, l, u, b) = active_bound_witness(9.999e19);
        let sol = solve_lp_warm_csc(sp, 3, 5, &c, &l, &u, &b, None, &opts());
        let armed = crate::profile::counter(crate::profile::Ctr::HugeBoxRelaxArmed);
        let decided = crate::profile::counter(crate::profile::Ctr::HugeBoxRelaxDecided);
        crate::profile::set_enabled(false);
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.obj - (-9.999e19 - 7.35)).abs() <= 1e-12 * 9.999e19);
        assert_eq!(
            (armed, decided),
            (1, 1),
            "the huge-box route must have decided it"
        );
    }

    /// #1287's infeasible default-box model, as the LP the MILP layer solves:
    /// `x + y + w − z + s₁ = 1`, `−y − w + s₂ = 1`, `x ≥ 3.5`, `y, w ∈ ±9.999e19`,
    /// `z ∈ [0, 1]`. Infeasible (`x ≤ 1 + z − (y + w) ≤ 3`). The #2125 dual cleanup
    /// used to accept the warm re-solve's `Optimal` at `y = 9.999e19, w = −9.999e19`
    /// — row 0 off by `2.5`, because the warm path never audits its point — and the
    /// MILP layer reported the model `feasible`. FAILS before the fix (`Optimal`).
    #[test]
    fn warm_cleanup_never_returns_an_unaudited_optimal_1287_2125() {
        let big = 9.999e19;
        // Columns x, y, w, z, s1, s2.
        let sp = SparseCols::from_csc(
            vec![0, 1, 3, 5, 6, 7, 8],
            vec![0, 0, 1, 0, 1, 0, 0, 1],
            vec![1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0],
        );
        let c = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let l = [3.5, -big, -big, 0.0, 0.0, 0.0];
        let u = [big, big, big, 1.0, INF, INF];
        let b = [1.0, 1.0];
        let sol = solve_lp_warm_csc(sp.clone(), 2, 6, &c, &l, &u, &b, None, &opts());
        assert_ne!(
            sol.status,
            LpStatus::Optimal,
            "an infeasible LP was certified optimal at x = {:?}",
            sol.x
        );
        let cleaned = cold_with_dual_cleanup(&sp, 2, 6, &c, &l, &u, &b, &opts());
        assert_ne!(
            cleaned.status,
            LpStatus::Optimal,
            "cleanup at x = {:?}",
            cleaned.x
        );
    }

    /// `DISCOPT_LP_HUGE_BOUND_RELAX`: unset is on, the off spellings are off, and a
    /// typo is refused instead of silently picking an arm.
    #[test]
    fn huge_bound_relax_parse_table_2125() {
        use super::super::primal::parse_huge_bound_relax as p;
        for on in ["", "1", "true", "True", "on", "ON", " 1 "] {
            assert_eq!(p(on), Ok(true), "{on:?}");
        }
        for off in ["0", "false", "False", "off", "OFF"] {
            assert_eq!(p(off), Ok(false), "{off:?}");
        }
        for bad in ["2", "yes", "of", "-1"] {
            assert!(p(bad).is_err(), "{bad:?} must be refused");
        }
    }

    // ----- F2: warm dual-simplex stall guard --------------------------------

    /// Minimal parser for the captured stall fixture (a flat JSON of number
    /// arrays produced by the F2 capture hook). Returns the CSC + LP data + basis.
    #[allow(clippy::type_complexity)]
    /// Max violation of `l <= x <= u` and `Ax = b` in the ORIGINAL (unscaled) LP,
    /// each relative to the magnitude it is measured against.
    fn original_space_violation(
        sp: &SparseCols,
        m: usize,
        n: usize,
        b: &[f64],
        l: &[f64],
        u: &[f64],
        x: &[f64],
    ) -> (f64, f64) {
        let mut bound = 0.0f64;
        for j in 0..n {
            if l[j] > -INF {
                bound = bound.max((l[j] - x[j]) / (1.0 + l[j].abs()));
            }
            if u[j] < INF {
                bound = bound.max((x[j] - u[j]) / (1.0 + u[j].abs()));
            }
        }
        let mut ax = vec![0.0; m];
        for j in 0..n {
            let (rows, vals) = sp.col(j);
            for (&r, &v) in rows.iter().zip(vals) {
                ax[r] += v * x[j];
            }
        }
        let row = (0..m)
            .map(|i| (ax[i] - b[i]).abs() / (1.0 + b[i].abs()))
            .fold(0.0, f64::max);
        (bound, row)
    }

    /// #1935 (captured MINLPLib `pooling_adhya1stp` native-kernel node LP): column 0
    /// mixes entries of 7.1e-14 and 1.7e-9 with O(1) ones, so geometric-mean
    /// equilibration scales it by ~1e6 and a 0.0179 violation of its lower bound
    /// passes the 1e-6 feasibility audit in SCALED space. The engine returned
    /// `Optimal` (-538.904) on an LP that is infeasible (a Farkas-certified
    /// `Infeasible` under another pricing rule; HiGHS agrees; dropping the 20
    /// entries with |a| <= 1e-12 makes this engine say `Infeasible` too). Whatever
    /// the verdict, an `Optimal` must hold on the original LP.
    #[test]
    fn scaled_optimal_is_audited_against_the_original_lp() {
        let json = include_str!("testdata/adhya1stp_tiny_coef_false_optimal_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let mut checked = 0usize;

        // The mechanism: column 0 is scaled so hard that its lower bound, and any
        // violation of it, shrinks below the audit's absolute floor.
        let scaling = super::super::scaling::Scaling::from_sparse(&sp, m, n).expect("scaled");
        let l_scaled = scaling.scale_lower(&l);
        let factor = l[0] / l_scaled[0];
        assert!(factor > 1e5, "column 0 scale factor {factor:e}");
        assert!(l_scaled[0].abs() < 1e-4, "scaled bound {:e}", l_scaled[0]);
        checked += 2;

        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };
        let _guard = crate::profile::test_guard();
        // The audit is exercised with the warm cost perturbation off: with it on,
        // the perturbed warm solve proves this LP infeasible by a certified Farkas
        // ray before any scaled `Optimal` forms (asserted after the loop), so the
        // audit would never be reached on the warm arm.
        let mut no_perturb = opts();
        no_perturb.dual_cost_perturb = 0.0;
        // And with the 32-pivot refresh, the path this fixture was captured on: with
        // refresh-at-refactor (graduated 2026-12-03) the warm solve never forms the
        // scaled `Optimal` the audit must refuse.
        no_perturb.dual_refresh_at_refactor = false;
        for warm in [None, Some(&start)] {
            crate::profile::reset_totals();
            crate::profile::set_enabled(true);
            let sol = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, warm, &no_perturb);
            let refused = crate::profile::counter_snapshot()
                .into_iter()
                .find(|(k, _)| *k == "ScaledOptimalOriginalAuditFail")
                .map_or(0, |(_, v)| v);
            crate::profile::set_enabled(false);
            // The check fired: the scaled solve's `Optimal` was refused...
            assert!(
                refused >= 1,
                "warm={}: original-space audit never fired",
                warm.is_some()
            );
            // ...and the LP, which is infeasible, is not reported `Optimal`.
            assert_ne!(sol.status, LpStatus::Optimal, "warm={}", warm.is_some());
            checked += 2;
            if sol.status == LpStatus::Optimal {
                let (bound, row) = original_space_violation(&sp, m, n, &b, &l, &u, &sol.x);
                assert!(
                    bound <= 1e-6 && row <= 1e-6,
                    "warm={}: Optimal {} violates the original LP (bound {bound:e}, row {row:e})",
                    warm.is_some(),
                    sol.obj
                );
            }
            checked += 1;
        }
        // The default warm path settles it `Infeasible` with a certified Farkas ray: on
        // the 32-pivot refresh through the perturbed solve's ray, on refresh-at-refactor
        // (the default since 2026-12-03) through the warm dual's own ray.
        for (refresh_at_refactor, counter_name) in [
            (false, "DualCostPerturbInfeasible"),
            (true, "WarmVerdictInfeasible"),
        ] {
            let o = SimplexOptions {
                dual_refresh_at_refactor: refresh_at_refactor,
                ..opts()
            };
            crate::profile::reset_totals();
            crate::profile::set_enabled(true);
            let sol = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &o);
            let settled = crate::profile::counter_snapshot()
                .into_iter()
                .find(|(k, _)| *k == counter_name)
                .map_or(0, |(_, v)| v);
            crate::profile::set_enabled(false);
            assert_eq!(sol.status, LpStatus::Infeasible);
            assert!(settled >= 1, "{counter_name} did not fire");
            assert!(super::super::primal::farkas_ray_certifies_cols(
                None, &sol.dual, &sp, n, m, &b, &l, &u
            ));
            checked += 3;
        }
        assert_eq!(
            checked, 14,
            "false-Optimal probe did not run every assertion"
        );
    }

    /// neos17 under the step-2 search cut LP (`DISCOPT_HIGHS_SEARCH_CUT_LP=1` with
    /// node separation): a warm dual solve from this start basis picks a leaving row
    /// violated by 1.96e-9 (a basic column at 1.96e-9 above its bound of 0), finds no
    /// entering column and a ray that cannot certify -- yet the LP is feasible: HiGHS
    /// solves it to 0.14346408641211014 with primal infeasibility 6e-17, at 1e-7 and
    /// 1e-9 tolerances alike. Without `dual_noise_rows` the loop exits uncertified
    /// (and the caller went cold; on neos17 those cold solves ran to the iteration
    /// limit, ~90 % of a 5,000-node run). With it the row is tolerated and the loop
    /// reaches HiGHS's optimum.
    #[test]
    fn noise_level_leaving_row_is_tolerated_not_sent_cold() {
        let json = include_str!("testdata/neos17_cut_lp_noise_row_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };
        let highs = 0.14346408641211014f64;
        let _guard = crate::profile::test_guard();
        let count = |name: &str| {
            crate::profile::counter_snapshot()
                .into_iter()
                .find(|(k, _)| *k == name)
                .map_or(0, |(_, v)| v)
        };
        let mut checked = 0usize;
        // The noisy row is also repairable by a sliver column (#2858), which would reach the
        // optimum before the noise rule is asked. Kept off here; checked at the end.
        SLIVER_COLUMNS_TEST.with(|k| k.set(Some(false)));
        // The last arm leaves out the other noise-level rows at the first one (#2795).
        for (noise, run) in [(false, 0), (true, 0), (true, 1)] {
            NOISE_ROW_RUN_TEST.with(|k| k.set(Some(run)));
            let mut o = opts();
            o.dual_noise_rows = noise;
            o.dual_cost_perturb = 0.0;
            crate::profile::reset_totals();
            crate::profile::set_enabled(true);
            let p = PreparedDual::prepare_cols(&sp, m, n, &c, &l, &u, &start, &o)
                .expect("the captured start basis is accepted");
            let mut banked = Vec::new();
            let sol = p.run_dual(p.lu.clone(), &l, &u, &b, &o, &mut banked);
            let (unc, tolerated) = (
                count("DualExitFarkasUncertified"),
                count("DualNoiseRowTolerated"),
            );
            let left_out = count("DualNoiseRowsLeftOut");
            crate::profile::set_enabled(false);
            NOISE_ROW_RUN_TEST.with(|k| k.set(None));
            assert_eq!(left_out > 0, run > 0, "left out {left_out} with run {run}");
            if !noise {
                // The mechanism reproduces: the warm loop gives up uncertified.
                assert!(sol.is_none(), "the fixture no longer reproduces the exit");
                assert!(unc >= 1, "uncertified exit not reached");
                checked += 2;
            } else {
                let sol = sol.expect("the tolerated loop finishes");
                assert!(tolerated >= 1, "no row was tolerated");
                assert_eq!(unc, 0);
                assert_eq!(sol.status, LpStatus::Optimal);
                assert!(
                    (sol.obj - highs).abs() <= 1e-9 * (1.0 + highs.abs()),
                    "objective {} vs HiGHS {highs}",
                    sol.obj
                );
                // Primal residual within the tolerated level, on rows and bounds.
                let mut ax = vec![0.0; m];
                for j in 0..n {
                    let (rows, v) = sp.col(j);
                    for (&r, &a) in rows.iter().zip(v) {
                        ax[r] += a * sol.x[j];
                    }
                    assert!(sol.x[j] >= l[j] - NOISE_ROW_TOL && sol.x[j] <= u[j] + NOISE_ROW_TOL);
                }
                let row = (0..m).map(|i| (ax[i] - b[i]).abs()).fold(0.0, f64::max);
                assert!(row <= 1e-9, "row residual {row:e}");
                checked += 5;
            }
        }
        SLIVER_COLUMNS_TEST.with(|k| k.set(Some(true)));
        let mut o = opts();
        o.dual_cost_perturb = 0.0;
        let p = PreparedDual::prepare_cols(&sp, m, n, &c, &l, &u, &start, &o)
            .expect("the captured start basis is accepted");
        let sol = p.run_dual(p.lu.clone(), &l, &u, &b, &o, &mut Vec::new());
        SLIVER_COLUMNS_TEST.with(|k| k.set(None));
        let sol = sol.expect("a sliver column repairs the row");
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.obj - highs).abs() <= 1e-9 * (1.0 + highs.abs()));
        checked += 2;
        assert_eq!(checked, 14, "probe did not run every assertion");
    }

    /// #2895: the same cycle on a node LP of rsyn0840m03m (violations of 1e-9 to 3e-8, 178
    /// columns at most 1e-9 wide). Four pivots and two flips repeated for up to 99,338
    /// iterations, against at most 710 on any other of that solve's 5,066 LPs.
    #[test]
    fn a_sliver_column_is_not_flipped_forever_2895() {
        let json = include_str!("testdata/rsyn0840m03m_sliver_flip_cycle_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };
        let mut o = opts();
        o.dual_noise_rows = true;
        o.warm_stall_guard = true;
        // Below the 517 iterations at which one column has flipped `u8::MAX` times.
        o.warm_stall_cap_override = Some(400);
        let run = |limit: Option<u8>| {
            SLIVER_FLIPS_TEST.with(|k| k.set(limit));
            let p = PreparedDual::prepare_cols(&sp, m, n, &c, &l, &u, &start, &o)
                .expect("the captured start basis is accepted");
            let sol = p.run_dual(p.lu.clone(), &l, &u, &b, &o, &mut Vec::new());
            SLIVER_FLIPS_TEST.with(|k| k.set(None));
            sol
        };
        assert!(run(Some(u8::MAX)).is_none(), "the cycle is gone");
        let sol = run(None).expect("the limited loop finishes");
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(sol.iters < 100, "{} iterations", sol.iters);
        let highs = -3108.9567984472305f64;
        assert!((sol.obj - highs).abs() <= 1e-6 * highs.abs(), "{}", sol.obj);
    }

    fn parse_stall_fixture(
        json: &str,
    ) -> (
        usize,
        usize,
        Vec<usize>,
        Vec<usize>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<usize>,
        Vec<i8>,
    ) {
        fn field<'a>(json: &'a str, key: &str) -> &'a str {
            let k = format!("\"{key}\":");
            let start = json.find(&k).expect("key present") + k.len();
            &json[start..]
        }
        fn scalar(json: &str, key: &str) -> usize {
            let s = field(json, key);
            let end = s.find([',', '}']).unwrap();
            s[..end].trim().parse().unwrap()
        }
        fn arr_f64(json: &str, key: &str) -> Vec<f64> {
            let s = field(json, key);
            let open = s.find('[').unwrap() + 1;
            let close = s[open..].find(']').unwrap() + open;
            s[open..close]
                .split(',')
                .filter(|t| !t.trim().is_empty())
                .map(|t| t.trim().parse().unwrap())
                .collect()
        }
        fn arr_usize(json: &str, key: &str) -> Vec<usize> {
            arr_f64(json, key).into_iter().map(|x| x as usize).collect()
        }
        fn arr_i8(json: &str, key: &str) -> Vec<i8> {
            arr_f64(json, key).into_iter().map(|x| x as i8).collect()
        }
        (
            scalar(json, "m"),
            scalar(json, "n"),
            arr_usize(json, "col_ptr"),
            arr_usize(json, "row_idx"),
            arr_f64(json, "vals"),
            arr_f64(json, "c"),
            arr_f64(json, "l"),
            arr_f64(json, "u"),
            arr_f64(json, "b"),
            arr_usize(json, "basic_vars"),
            arr_i8(json, "col_status"),
        )
    }

    // The captured nvs01 warm re-solve (117×142, tangent-augmented) is the LP+basis
    // that, in the production release solve, grinds to `max_iter` = 100 000 pivots
    // (~8.7 s, twice — F2 entry experiment) before cold-falling-back, while a cold
    // solve of the same LP is optimal in ~5 ms. This replay asserts the invariant
    // the guard relies on: **a warm re-solve from this exact basis returns the same
    // optimum as a cold solve of the same LP** — so cold-falling-back on a stall
    // (whatever the trigger) never changes the value a caller consumes. Both the
    // default (guarded) and guard-off options are checked; both must agree with the
    // cold optimum, since the only thing the guard changes is *who* computes it.
    #[test]
    fn warm_stall_guard_recovers_captured_nvs01_optimum() {
        let json = include_str!("testdata/nvs01_warm_stall_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };

        // Ground truth: a cold solve of exactly this LP.
        let cold = solve_lp_cols(sp.clone(), m, n, &c, &l, &u, &b, &opts());
        assert_eq!(
            cold.status,
            LpStatus::Optimal,
            "cold solve of the captured LP should be optimal"
        );

        // The guard's size-derived cap is well below `max_iter` for this LP (so a
        // real stall would trip it rather than grind the full 100 000 pivots).
        let guarded = opts();
        assert!(guarded.warm_stall_guard, "guard on by default");
        let cap = guarded.warm_stall_cap(m, n);
        assert!(
            cap < guarded.max_iter,
            "stall cap {cap} must be below max_iter {} to bound the tail",
            guarded.max_iter
        );

        // Guarded and unguarded warm re-solves from the captured basis must BOTH
        // return the cold optimum (either the warm loop converges, or it falls back
        // to cold — the guard only affects which, never the value).
        let mut unguarded = guarded.clone();
        unguarded.warm_stall_guard = false;
        for (label, o) in [("guarded", &guarded), ("unguarded", &unguarded)] {
            let prep = PreparedDual::prepare_cols(&sp, m, n, &c, &l, &u, &start, o)
                .expect("captured basis is dual-feasible (it was a real warm start)");
            let warm = prep.reoptimize(&l, &u, &b, o);
            assert_eq!(
                warm.status,
                LpStatus::Optimal,
                "{label} warm re-solve of the captured LP must be optimal"
            );
            assert!(
                (warm.obj - cold.obj).abs() <= 1e-6 * (1.0 + cold.obj.abs()),
                "{label} obj {} must equal cold obj {} (bound-neutral)",
                warm.obj,
                cold.obj
            );
        }
    }

    /// #2212: a start whose `col_status` marks a column BASIC that `basic_vars`
    /// does not list must be refused, not run. `ex1221`'s root relaxation from such
    /// a start (column 4 marked basic, 20 "basic" columns for 19 rows) reached
    /// `assemble` with `slot_of[4] == -1` and panicked on the index: through
    /// `solve_lp_warm_csc_py`, a public binding that passes `col_status` through,
    /// an exception out of an LP solve rather than a cold fallback. Found by a
    /// harness that built the start with the basis constants swapped.
    #[test]
    fn inconsistent_start_basis_is_refused_not_run_2212() {
        let json = include_str!("testdata/ex1221_inconsistent_start_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let extra: Vec<usize> = (0..n)
            .filter(|&j| col_status[j] == BASIC && !basic_vars.contains(&j))
            .collect();
        assert_eq!(extra, vec![4], "the fixture is the inconsistent start");
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        let sol = solve_lp_warm_csc(sp, m, n, &c, &l, &u, &b, Some(&start), &opts());
        let refused = crate::profile::counter(crate::profile::Ctr::DualPrepRejectInconsistent);
        crate::profile::set_enabled(false);
        assert!(refused >= 1, "the start must be refused at prepare");
        // HiGHS (presolve off, 1e-10): optimal 3.0960498941511863.
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(
            (sol.obj - 3.0960498941511863).abs() <= 1e-9 * 4.1,
            "obj {} vs HiGHS 3.0960498941511863",
            sol.obj
        );
    }

    /// #2708: the warm dual's optimal exit must not certify `Optimal` from a
    /// working factor its growth signal flags when a fresh factorization of the
    /// final basis is refused. Measured on the nous1 node LP with feral's
    /// `MarkowitzSuhl` pivot order (pinned here; the default rule never reaches
    /// this exit on it): growth 2.9e7, the final basis numerically singular (rank
    /// 367 of 368), and the exit returned `Optimal` at 1.21010, HiGHS 1.20608, with
    /// duals whose exact Lagrangian bound is -0.170. The exit now hands to the cold
    /// solve; whatever decides the LP after that must match HiGHS. The counter
    /// proves the refused-factor branch ran (CLAUDE.md §6).
    #[test]
    fn flagged_factor_without_fresh_refactor_is_not_certified_2708() {
        super::super::linsolve::pin_feral_for_this_thread();
        super::super::linsolve::pin_pivoting_for_this_thread(feral::LuPivoting::MarkowitzSuhl);
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let o = SimplexOptions {
            warm_flip_boxed: true,
            ..legacy_lp_opts()
        };
        let json = include_str!("../../bnb/testdata/nous1_inherited_basis_numerical_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            col_status,
            basic_vars,
            dse: None,
        };
        reset();
        set_enabled(true);
        let sol = solve_lp_warm_csc_counted(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &o);
        let refused = counter(Ctr::RefinedRecoveryFactorFailDual);
        set_enabled(false);
        assert!(
            refused >= 1,
            "the flagged exit with a refused fresh factor must have been reached"
        );
        let highs = 1.2060754564327338;
        if sol.status == LpStatus::Optimal {
            assert!(
                (sol.obj - highs).abs() <= 1e-6 * (1.0 + highs),
                "obj {} vs HiGHS {highs}",
                sol.obj
            );
        } else {
            // Undecided is sound; the engine's rescue stage then decides it.
            let after = logical_dual_rescue(sol, &sp, m, n, &c, &l, &u, &b, &o);
            assert_eq!(after.status, LpStatus::Optimal);
            assert!(
                (after.obj - highs).abs() <= 1e-6 * (1.0 + highs),
                "obj {} vs HiGHS {highs}",
                after.obj
            );
        }
    }

    /// #2142: a GDPlib cstr big-M node LP the warm dual cannot decide. From the
    /// capture's start basis (the kernel's: `warm_flip_boxed`) the dual reaches the
    /// empty-ratio-test exit with the leaving row off its bound by ~1e-8, a fresh
    /// factorization reproduces that residual, the Farkas ray does not certify, and
    /// the cold primal does not return `Optimal`; HiGHS (presolve off, entries
    /// kept) solves it to `highs_obj`. `DISCOPT_LP_DUAL_REBUILD` (tolerate such a
    /// row within `1e-7(1+|bound|)`) decided it and was RETIRED by its section 5
    /// panel (not net-positive; `docs/dev/flag-retirement-audit.md`). This pins the
    /// defect: a future fix that decides the LP must also match `highs_obj`, and
    /// then updates this test.
    /// #2212: the engine's last-resort stage decides the pinned LPs the warm dual and
    /// the cold primal both leave `Numerical`. Each fixture is first asserted undecided
    /// from its captured start (the defect), then the stage
    /// ([`logical_dual_rescue`], what the public entries apply under
    /// `DISCOPT_LP_LOGICAL_DUAL_RESCUE`) must decide it with HiGHS's verdict and a
    /// certificate checked on the original LP. `cstr` (#2142) is not in this list: the
    /// stage leaves it undecided, and `captured_cstr_bigm_node_lp_stays_undecided_2142`
    /// keeps pinning that.
    #[test]
    fn logical_dual_rescue_decides_the_numerical_fixtures_2212() {
        let _guard = crate::profile::test_guard();
        crate::profile::set_enabled(true);
        crate::profile::reset();
        // The captured defect is the legacy warm path's (before the HiGHS
        // configuration graduated); the graduated defaults are checked per fixture
        // below to reach the same answers, directly or through the rescue.
        let o = SimplexOptions {
            warm_flip_boxed: true,
            ..legacy_lp_opts()
        };
        let mut checked = 0usize;
        let mut rescues = 0u64;
        let mut graduated_checked = 0usize;
        let fixtures = [
            (
                include_str!("../../bnb/testdata/nous1_inherited_basis_numerical_lp.json"),
                Some(1.2060754564327338),
            ),
            (
                include_str!(
                    "../../bnb/testdata/nous1_inherited_basis_numerical_infeasible_lp.json"
                ),
                None,
            ),
            (
                include_str!("testdata/relu_anderson_cuts_numerical_lp.json"),
                Some(-254.27360315225872),
            ),
            (
                include_str!("testdata/relu_anderson_cuts_false_optimal_lp.json"),
                Some(22.36816528521379),
            ),
        ];
        for &(json, want) in fixtures.iter() {
            let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
                parse_stall_fixture(json);
            let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
            let start = Basis {
                dse: None,
                col_status,
                basic_vars,
            };
            let before =
                solve_lp_warm_csc_counted(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &o);
            // Under `DISCOPT_LP_PRIMAL_INCR_PRICING=1` the legacy warm path can decide
            // a fixture by itself; then the premise is that it decided it CORRECTLY
            // (checked below on that solve) and the rescue has nothing to do. The
            // default arm must still reproduce the captured defect.
            let rescued = before.status == LpStatus::Numerical;
            if !rescued {
                assert!(
                    crate::lp::simplex::primal::incr_pricing_enabled(),
                    "the captured defect: the default arm must end Numerical, got {:?}",
                    before.status
                );
            }
            let after = if rescued {
                logical_dual_rescue(before, &sp, m, n, &c, &l, &u, &b, &o)
            } else {
                before
            };
            rescues += rescued as u64;
            match want {
                Some(h) => {
                    assert_eq!(after.status, LpStatus::Optimal);
                    assert!(
                        (after.obj - h).abs() <= 1e-6 * (1.0 + h.abs()),
                        "obj {} vs HiGHS {h}",
                        after.obj
                    );
                }
                None => assert_eq!(after.status, LpStatus::Infeasible),
            }
            checked += 1;
        }
        assert_eq!(checked, 4);
        if !crate::lp::simplex::primal::incr_pricing_enabled() {
            assert_eq!(rescues, 4, "the default arm rescues every fixture");
        }
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::LpLogicalRescueAttempts),
            rescues
        );
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::LpLogicalRescueDecided),
            rescues,
            "the stage decided them"
        );
        crate::profile::set_enabled(false);
        // The graduated defaults reach the same answers, directly or via the rescue.
        for &(json, want) in fixtures.iter() {
            let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
                parse_stall_fixture(json);
            let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
            let start = Basis {
                dse: None,
                col_status,
                basic_vars,
            };
            let g_opts = config_lp_opts();
            let g = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &g_opts);
            let g = if g.status == LpStatus::Numerical {
                logical_dual_rescue(g, &sp, m, n, &c, &l, &u, &b, &g_opts)
            } else {
                g
            };
            match want {
                Some(h) => {
                    assert_eq!(g.status, LpStatus::Optimal, "graduated defaults");
                    assert!(
                        (g.obj - h).abs() <= 1e-6 * (1.0 + h.abs()),
                        "graduated obj {} vs HiGHS {h}",
                        g.obj
                    );
                }
                None => assert_eq!(g.status, LpStatus::Infeasible, "graduated defaults"),
            }
            graduated_checked += 1;
        }
        assert_eq!(graduated_checked, 4);
    }

    /// #2212 entry experiment (ignored; run with `--ignored --nocapture`): on every
    /// pinned "warm dual and cold primal end Numerical" fixture, the engine from the
    /// captured start vs the cold primal vs the dual from the sign-matched logical
    /// basis (slacks basic, each structural at the bound its cost sign selects).
    #[test]
    #[ignore]
    fn entry_2212_logical_basis_dual_on_pinned_fixtures() {
        const INF_: f64 = 1e20;
        let fixtures: [(&str, &str, Option<f64>); 7] = [
            (
                "nous1_opt",
                include_str!("../../bnb/testdata/nous1_inherited_basis_numerical_lp.json"),
                Some(1.2060754564327338),
            ),
            (
                "nous1_inf",
                include_str!(
                    "../../bnb/testdata/nous1_inherited_basis_numerical_infeasible_lp.json"
                ),
                None,
            ),
            (
                "cstr",
                include_str!("testdata/cstr_bigm_dual_rebuild_lp.json"),
                Some(0.23970172015135233),
            ),
            (
                "relu_opt",
                include_str!("testdata/relu_bigm_scaled_numerical_optimal_lp.json"),
                Some(-6.806923340932464),
            ),
            (
                "relu_inf",
                include_str!("testdata/relu_bigm_scaled_numerical_infeasible_lp.json"),
                None,
            ),
            (
                "anderson_num",
                include_str!("testdata/relu_anderson_cuts_numerical_lp.json"),
                Some(-254.27360315225872),
            ),
            (
                "anderson_fopt",
                include_str!("testdata/relu_anderson_cuts_false_optimal_lp.json"),
                Some(22.36816528521379),
            ),
        ];
        let verdict = |sol: &LpSolve, want: Option<f64>| -> &'static str {
            match (sol.status, want) {
                (LpStatus::Optimal, Some(h)) if (sol.obj - h).abs() <= 1e-6 * (1.0 + h.abs()) => {
                    "OK"
                }
                (LpStatus::Infeasible, None) => "OK",
                (LpStatus::Optimal, _) | (LpStatus::Infeasible, _) => "WRONG",
                _ => "undecided",
            }
        };
        let mut compared = 0usize;
        let mut decided = [0usize; 4];
        for warm_flip in [false, true] {
            let o = SimplexOptions {
                warm_flip_boxed: warm_flip,
                ..opts()
            };
            for (name, json, want) in fixtures.iter() {
                let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
                    parse_stall_fixture(json);
                let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
                let start = Basis {
                    dse: None,
                    col_status,
                    basic_vars,
                };
                let a = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &o);
                let p = solve_lp_cols(sp.clone(), m, n, &c, &l, &u, &b, &o);
                // the sign-matched logical basis (slacks = last m columns)
                let ns = n - m;
                let mut st = vec![AT_LOWER; n];
                let mut ok = true;
                for j in 0..ns {
                    if c[j] < 0.0 {
                        if u[j] >= INF_ {
                            ok = false;
                        }
                        st[j] = AT_UPPER;
                    } else if l[j] <= -INF_ {
                        ok = false;
                    }
                }
                for s_ in st.iter_mut().skip(ns) {
                    *s_ = BASIC;
                }
                let lg = if ok {
                    let lb = Basis {
                        dse: None,
                        col_status: st,
                        basic_vars: (ns..n).collect(),
                    };
                    Some(solve_lp_warm_csc(
                        sp.clone(),
                        m,
                        n,
                        &c,
                        &l,
                        &u,
                        &b,
                        Some(&lb),
                        &o,
                    ))
                } else {
                    None
                };
                let (va, vp) = (verdict(&a, *want), verdict(&p, *want));
                let vl = lg.as_ref().map_or("no-basis", |s| verdict(s, *want));
                let aug = super::super::scaled_problem::logical_basis_dual_csc(
                    &sp, m, n, &c, &l, &u, &b, &o,
                );
                let vg = aug.as_ref().map_or("refused", |s| verdict(s, *want));
                println!(
                    "      augmented_logical_dual={}",
                    aug.as_ref().map_or("None".to_string(), |s| format!(
                        "{:?}/{vg} ({} it, obj {:.10})",
                        s.status, s.iters, s.obj
                    ))
                );
                for (k, v) in [va, vp, vl, vg].iter().enumerate() {
                    if *v == "OK" {
                        decided[k] += 1;
                    }
                }
                compared += 1;
                println!(
                    "flip={warm_flip} {name:14} engine={:?}/{va} ({} it)  cold_primal={:?}/{vp} ({} it)  logical_dual={}",
                    a.status, a.iters, p.status, p.iters,
                    lg.as_ref().map_or("n/a".to_string(), |s| format!("{:?}/{vl} ({} it, obj {:.10})", s.status, s.iters, s.obj)),
                );
            }
        }
        println!("compared {compared}; decided-and-correct: engine {}, cold primal {}, slack-logical dual {}, augmented logical dual {}", decided[0], decided[1], decided[2], decided[3]);
        assert!(compared > 0);
    }

    #[test]
    fn captured_cstr_bigm_node_lp_stays_undecided_2142() {
        let json = include_str!("testdata/cstr_bigm_dual_rebuild_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };
        // The legacy warm path (before the HiGHS configuration graduated) leaves it
        // undecided, never infeasible.
        let o = SimplexOptions {
            warm_flip_boxed: true,
            ..legacy_lp_opts()
        };
        let sol = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &o);
        // The graduated HiGHS configuration decides it, at HiGHS's optimum
        // (0.2397017272 vs 0.2397017202, measured 2026-11-12).
        let highs_obj = 0.239_701_720_151_352_33;
        // The legacy warm path left it undecided until primal pricing stopped pricing
        // fixed columns (`DISCOPT_LP_PRIMAL_SKIP_FIXED`). It may now decide it, and a
        // decision must be HiGHS's optimum.
        if sol.status == LpStatus::Optimal {
            assert!(
                (sol.obj - highs_obj).abs() <= 1e-6 * (1.0 + highs_obj.abs()),
                "legacy obj {} vs HiGHS {highs_obj}",
                sol.obj
            );
        }
        assert_ne!(
            sol.status,
            LpStatus::Infeasible,
            "HiGHS solves it: never infeasible"
        );
        let g = solve_lp_warm_csc(sp, m, n, &c, &l, &u, &b, Some(&start), &config_lp_opts());
        assert_eq!(g.status, LpStatus::Optimal);
        assert!(
            (g.obj - highs_obj).abs() <= 1e-6 * (1.0 + highs_obj.abs()),
            "obj {} vs HiGHS {highs_obj}",
            g.obj
        );
    }

    // #1013: the degeneracy-stall DETECTOR fires where `DualStallTrips` is blind.
    //
    // `DualStallTrips` increments only when the F2 size-derived cap is reached, so
    // an LP that grinds *below* the cap reports 0 — "no stall" — however degenerate
    // it is. Measured over the 100-LP in-repo relaxation panel, that is every LP in
    // the corpus: `DualStallTrips = 0` everywhere, including cells with 98% of
    // pivots degenerate and runs of thousands. The captured `st_testgr3` root
    // relaxation replayed here is the small end of that class (103×144, 208 warm
    // pivots): the trip counter stays 0 while the run-length counters show a
    // degenerate run two orders of magnitude past the arming threshold. That gap is
    // the CLAUDE.md §6 failure mode this counter pair removes.
    #[test]
    fn degenerate_run_detector_sees_what_the_stall_trip_counter_cannot() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);

        let json = include_str!("testdata/st_testgr3_degenerate_stall_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };
        let o = opts();
        let prep = PreparedDual::prepare_cols(&sp, m, n, &c, &l, &u, &start, &o)
            .expect("the captured slack start is dual-feasible");
        let warm = prep.reoptimize(&l, &u, &b, &o);
        assert_eq!(warm.status, LpStatus::Optimal);

        let trips = crate::profile::counter(crate::profile::Ctr::DualStallTrips);
        let degen = crate::profile::counter(crate::profile::Ctr::DualDegeneratePivots);
        let run_max = crate::profile::counter(crate::profile::Ctr::DualDegenerateRunMax);
        let arms = crate::profile::counter(crate::profile::Ctr::DualDegenerateRunArms);
        crate::profile::set_enabled(false);

        assert_eq!(
            trips, 0,
            "this LP never reaches the size-derived cap, so the old counter is blind"
        );
        assert!(
            degen > 100,
            "the captured re-solve is heavily degenerate; got {degen} degenerate pivots"
        );
        assert!(
            run_max as usize >= DEGEN_ARM_RUN,
            "a degenerate RUN past the arming threshold must be recorded; got \
             run_max={run_max} (threshold {DEGEN_ARM_RUN})"
        );
        assert!(arms >= 1, "the arming episode must be counted; got {arms}");
    }

    // #1941 (ex1252a): `drive_out_basic_artificials` cycled on a captured node LP.
    //
    // The fixture is an ex1252a node LP (198×270, |A| from 1.9e-11 to 1, bounds up
    // to 2.5e10) with the warm basis the B&B handed it. HiGHS calls it infeasible;
    // ours ends `Numerical` either way. On the way there the unscaled cold phase 1
    // calls the drive-out pass, which on this LP rotated four NON-degenerate pivots
    // between two target slots (artificial sum 0.3447 → 0.3485 → 0.4054 → 0.3485 →
    // 0.3447) until the full `8(m+n)+200` budget ran out: 7 888 pivots and ~300 ms
    // for one node LP whose verdict never changed. The monotone rule only admits a
    // replacement that does not raise the phase-1 objective and stops after
    // `2m+20` pivots without progress, so the pass ends in a handful of pivots with
    // the same verdict.
    //
    // Fails with `DISCOPT_DRIVE_OUT_MONOTONE=0` (budget exhausted twice).
    #[test]
    fn drive_out_does_not_cycle_on_the_captured_ex1252a_node_lp() {
        let json = include_str!("testdata/ex1252a_drive_out_cycle_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, mut col_status) =
            parse_stall_fixture(json);
        for &v in &basic_vars {
            col_status[v] = BASIC;
        }
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        // The engine WITHOUT its #2212 logical-basis dual stage: this test is about the
        // drive-out pass on the engine's own path. With the stage (default ON) the LP is
        // decided `Optimal` at a point feasible within discopt's 1e-6(1+|b|) audit (rows
        // off by 3.5e-7, bounds by 3e-8, |x| up to 5.6e9); HiGHS, at its 1e-7 absolute
        // primal tolerance, calls it infeasible. A tolerance disagreement, not a false
        // answer: "feasible" can only keep a node open, never prune one.
        let sol = solve_lp_warm_csc_counted(sp, m, n, &c, &l, &u, &b, Some(&start), &opts());
        let calls = crate::profile::counter(crate::profile::Ctr::DriveOutCalls);
        let pivots = crate::profile::counter(crate::profile::Ctr::DriveOutPivots);
        let exhausted = crate::profile::counter(crate::profile::Ctr::DriveOutBudgetExhausted);
        let rejects = crate::profile::counter(crate::profile::Ctr::DriveOutRateRejects);
        crate::profile::set_enabled(false);

        assert!(calls >= 1, "the captured LP must reach the drive-out pass");
        assert_eq!(
            sol.status,
            LpStatus::Numerical,
            "the verdict is the one the cycling pass reached too"
        );
        assert_eq!(
            exhausted, 0,
            "the pass ran its whole budget ({pivots} pivots)"
        );
        assert!(
            pivots < 100,
            "{pivots} drive-out pivots (7 888 before the rule)"
        );
        assert!(
            rejects >= 1,
            "the cycling replacement must be the one refused"
        );
    }

    // #1013: the no-progress bail fires on a captured STALL and returns the cold
    // optimum, and the LP it fires on is one neither existing escape can see.
    //
    // The fixture is the captured `tspn12` root relaxation (1345×1801), whose warm
    // re-solve runs 620 consecutive degenerate pivots. With the bail off the loop
    // grinds through them and converges; with a patience below that run the loop
    // hands the LP to the cold solve instead and the caller gets the SAME optimum
    // — the guarantee that makes this sound: the bail only changes *which* engine
    // finishes the solve, never the value.
    #[test]
    fn dual_stall_bail_fires_on_a_captured_stall_and_is_bound_neutral() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);

        let json = include_str!("testdata/tspn12_dual_stall_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };

        // Through the production entry point (`solve_lp_warm_csc`), so the replay
        // sees the same equilibration — and therefore the same pivot path — as the
        // panel that measured this LP's 1242-pivot no-progress window.
        let mut off = legacy_warm_opts();
        off.dual_stall_patience = 0;
        let ground = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &off);
        assert_eq!(ground.status, LpStatus::Optimal, "bail off: warm converges");
        assert!(
            ground.iters > 0,
            "bail off: the warm loop is what solved it"
        );
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::DualDegenerateStallBails),
            0,
            "bail off must not bail"
        );

        // Patience set explicitly (below this LP's 620-pivot run): the shipped
        // default is 2048, derived from a panel whose stalling cells are far too
        // large to vendor as a fixture. The mechanism under test is the same one.
        let mut on = legacy_warm_opts();
        on.dual_stall_patience = 256;
        let bailed = solve_lp_warm_csc(sp, m, n, &c, &l, &u, &b, Some(&start), &on);
        let bails = crate::profile::counter(crate::profile::Ctr::DualDegenerateStallBails);
        crate::profile::set_enabled(false);

        assert_eq!(
            bails, 1,
            "the captured stall must trip the bail exactly once"
        );
        assert_eq!(
            bailed.status,
            LpStatus::Optimal,
            "the cold solve the bail hands off to must still be optimal"
        );
        assert!(
            (bailed.obj - ground.obj).abs() <= 1e-6 * (1.0 + ground.obj.abs()),
            "bailed obj {} must equal the warm-converged obj {} (bound-neutral)",
            bailed.obj,
            ground.obj
        );
    }

    // #1229: a basic column whose sentinel side is no bound must never be selected
    // as leaving for "violating" it.
    //
    // The captured QPLIB_2170 relaxation starts with 351 free zero-cost columns
    // basic. `select_leaving` used to test `x_B < l - tol` and `x_B > u + tol`
    // against the raw bound arrays, so a free column that drifted past ±1e20 was
    // priced as a bound violation and pivoted out *onto the sentinel*: x=±1e20 as
    // if that were a real bound. Measured on this fixture and starting basis
    // (legacy warm options, no deadline): recovery off → one near-zero pivot, the
    // cold hand-off fails, `Numerical` with 172 columns at |x| ≥ 1e19; recovery on →
    // `optimal 0`, but after 17 794 pivots with 44 columns parked at 1e20. With
    // the sentinel side skipped both arms are `optimal 0` in 613 pivots, max |x| 2.
    //
    // This fixture was #1008 R1's evidence that the unstable-pivot recovery must
    // not ride on `bank_deadline_duals`. The option split stands (the two arms
    // below still differ only in `recover_unstable_pivot`, neither has a deadline),
    // but the near-zero pivot it recovered from was this defect: after the fix this
    // fixture reaches neither the recovery nor the bail, so this test pins the verdict
    // and `unstable_pivot_recovery_is_not_gated_on_a_deadline` (a real bchoco06 node
    // LP) now carries the mechanism.
    #[test]
    fn free_basic_column_is_never_pivoted_onto_the_sentinel() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);

        let json = include_str!("testdata/qplib2170_cold_fail_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };

        let mut off = legacy_warm_opts();
        off.bank_deadline_duals = true;
        off.recover_unstable_pivot = false;
        assert!(off.deadline.is_none(), "no arm may carry a deadline");
        let without = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &off);
        let bails = crate::profile::counter(crate::profile::Ctr::DualUnstablePivotBails);

        crate::profile::reset();
        let mut on = off.clone();
        on.recover_unstable_pivot = true;
        let with = solve_lp_warm_csc(sp, m, n, &c, &l, &u, &b, Some(&start), &on);
        let recoveries = crate::profile::counter(crate::profile::Ctr::DualUnstablePivotRecoveries);
        crate::profile::set_enabled(false);

        // Both verdicts are the HiGHS optimum 0 regardless of the recovery option,
        // and no pivot was near-zero: before the fix the OFF arm was `Numerical`
        // (bails=1) and the ON arm needed the recovery (recoveries=1).
        for (label, r) in [("recovery off", &without), ("recovery on", &with)] {
            assert_eq!(
                r.status,
                LpStatus::Optimal,
                "{label}: HiGHS certifies optimal 0"
            );
            assert!(r.obj.abs() <= 1e-6, "{label}: obj {} must be 0", r.obj);
            let parked = r.x.iter().filter(|v| v.abs() >= INF * 0.1).count();
            assert_eq!(
                parked, 0,
                "{label}: {parked} columns at the 1e20 sentinel — a free basic column was \
                 pivoted out onto a bound it does not have"
            );
        }
        assert_eq!(
            bails, 0,
            "no unstable pivot may occur once the sentinel is not a bound"
        );
        assert_eq!(recoveries, 0, "and so nothing to recover from");
        assert!(
            with.iters < 2_000,
            "the sentinel path cost 17 794 pivots; got {}",
            with.iters
        );
    }

    // #1008 R1: the near-zero-pivot recovery is its own option, not a rider on
    // `bank_deadline_duals`, and it is reachable with no deadline.
    //
    // Fixture: a `bchoco06` node LP (1002×1323, |a_ij| up to 1e8) captured with its
    // real warm basis from `solve_lp_warm_csc_py` in a default MINLP solve, selected
    // because `DualUnstablePivotRecoveries` rose across that call — the only
    // corpus solve in the #1229 guard that still reaches the recovery once free
    // basic columns stop being pivoted onto the sentinel (the QPLIB_2170 fixture
    // this test used to read reached it only through that defect; see
    // `free_basic_column_is_never_pivoted_onto_the_sentinel`). Measured under both
    // the pre- and post-#1229 `select_leaving`, identically.
    //
    // The two arms differ only in `recover_unstable_pivot`; neither has a deadline.
    // Only reach and verdict-neutrality are asserted: on this LP the recovery does
    // not change the verdict under either option set (legacy: Numerical both ways;
    // shipped: Optimal both ways), so claiming it retains a bound here would be
    // pinning something this fixture does not show.
    #[test]
    fn unstable_pivot_recovery_is_not_gated_on_a_deadline() {
        // Measured on feral's pivot path: exactly one near-zero pivot to recover.
        super::super::linsolve::pin_feral_for_this_thread();
        // ... under feral's `Markowitz` pivot order, whatever `DISCOPT_LU_PIVOTING`
        // says: `MarkowitzSuhl` (#2708) moves the dual path; measured, the legacy arm
        // then bails on two unstable pivots, not one. This test pins the recovery
        // option, not the LU rule, so it keeps the rule its fixture was measured on.
        super::super::linsolve::pin_pivoting_for_this_thread(feral::LuPivoting::Markowitz);
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};

        let json = include_str!("testdata/bchoco06_unstable_pivot_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };

        // #2236: the legacy arm's bail hands the LP to the cold primal, whose bounds
        // refusal the dual clean-up would re-optimize warm, hitting the same unstable
        // pivot a second time. This test pins the warm dual's own pivot, so it runs with
        // the clean-up suppressed.
        // #2894: likewise the primal's pivot refusal, with which the shipped arm meets no
        // unstable pivot at all.
        let pinned = |f: &dyn Fn()| {
            super::super::primal::without_primal_dual_cleanup(|| {
                super::super::primal::with_pivot_refusal(false, f)
            })
        };
        pinned(&|| {
            let mut compared = 0usize;
            for (label, base) in [("legacy", legacy_warm_opts()), ("shipped", opts())] {
                // The unstable pivot is on Devex's path (DSE graduated 2026-12-02), with
                // the 32-pivot refresh (refresh-at-refactor graduated 2026-12-03 moves the
                // path: measured, the legacy arm then bails on two unstable pivots).
                let base = SimplexOptions {
                    dual_dse: false,
                    dual_refresh_at_refactor: false,
                    ..base
                };
                let mut off = base.clone();
                off.bank_deadline_duals = true;
                off.recover_unstable_pivot = false;
                assert!(off.deadline.is_none(), "no arm may carry a deadline");
                reset();
                set_enabled(true);
                let without =
                    solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &off);
                let (bails_off, recov_off) = (
                    counter(Ctr::DualUnstablePivotBails),
                    counter(Ctr::DualUnstablePivotRecoveries),
                );

                let mut on = off.clone();
                on.recover_unstable_pivot = true;
                reset();
                let with = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &on);
                let (bails_on, recov_on) = (
                    counter(Ctr::DualUnstablePivotBails),
                    counter(Ctr::DualUnstablePivotRecoveries),
                );
                set_enabled(false);

                // The same pivot goes one way or the other, proven by counter (§6).
                assert_eq!(
                    (bails_off, recov_off),
                    (1, 0),
                    "{label}: OFF must bail on exactly one unstable pivot"
                );
                assert_eq!(
                    (bails_on, recov_on),
                    (0, 1),
                    "{label}: ON must recover from exactly one unstable pivot"
                );
                assert_eq!(
                    without.status, with.status,
                    "{label}: the recovery must not change the verdict on this LP"
                );
                if with.status == LpStatus::Optimal {
                    assert!(
                        (with.obj - without.obj).abs() <= 1e-6 * (1.0 + with.obj.abs()),
                        "{label}: obj {} vs {}",
                        with.obj,
                        without.obj
                    );
                }
                compared += 1;
            }
            assert_eq!(compared, 2, "both option sets must have been exercised");
        });
    }

    // #1008: the cold primal must not CLAIM `Unbounded` on a bounded LP.
    //
    // Same captured QPLIB_2170 relaxation, entered through the cold path (no warm
    // basis) — the route the stall bail hands off to. Before the ray certifier the
    // cold solve returned `Unbounded` on an LP HiGHS certifies optimal at 0: every
    // basic `α = B⁻¹A_q` came back zero for a column that is not zero, so the ratio
    // test found no blocking row and the breakdown was read as a verdict. The
    // captured ray had one nonzero, `|A d| = 1.0` and `cᵀd = 0` — it satisfies none
    // of the three conditions an unbounded ray must satisfy.
    //
    // `Unbounded` on a minimization relaxation means a node bound of −∞, so a false
    // one is a bound loss, not a slowdown. The certifier turns it into `Numerical`,
    // an honest refusal that also routes into `dense_retry`'s dense-LU path.
    #[test]
    fn cold_primal_does_not_claim_unbounded_on_a_bounded_lp() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        let json = include_str!("testdata/qplib2170_cold_fail_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, _basic_vars, _col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let mut o = opts();
        o.bank_deadline_duals = true;

        let cold = solve_csc_core(&sp, m, n, &c, &l, &u, &b, None, &o);
        let rejects = crate::profile::counter(crate::profile::Ctr::UnboundedRejectRowResidual)
            + crate::profile::counter(crate::profile::Ctr::UnboundedRejectObjective)
            + crate::profile::counter(crate::profile::Ctr::UnboundedRejectBox);
        crate::profile::set_enabled(false);

        // The defect itself, asserted first so removing the guard reports the wrong
        // *verdict* rather than a bookkeeping count.
        assert_ne!(
            cold.status,
            LpStatus::Unbounded,
            "cold solve claims Unbounded on an LP HiGHS certifies optimal at 0 \
             (obj={})",
            cold.obj
        );
        // And the probe fired: the certifier actually rejected a ray here, so the
        // assertion above is exercising the guard and not an unrelated path where
        // the fixture stopped reaching the ratio test's unbounded exit at all (§6).
        assert!(
            rejects > 0,
            "the ray certifier never rejected anything on the LP that motivated it; \
             this fixture no longer reaches the guard (rejects={rejects})"
        );
    }

    // #1008: the bound-neutrality the test above asserts is a property of THAT
    // fixture, not of the bail. It holds on `tspn12` because the cold solve the
    // bail hands off to happens to succeed. When the cold solve does *not* succeed,
    // the bail does not change which engine finishes the solve — it changes a
    // certified optimum into no bound at all, which is the one outcome a
    // performance guard may never produce (CLAUDE.md §1).
    //
    // The fixture is the captured QPLIB_2170 root relaxation (1755x3193), selected
    // by measured outcome — its cold fallback fails — and not by name (§2). HiGHS
    // solves it to optimal 0 in 81 pivots, so the true status is known from outside
    // this engine. The warm loop reaches that same optimum after ~22.8k degenerate
    // pivots driven by Bland's rule: it is stalling by the detector's measure and
    // converging all the same, which is precisely the case the 2048-pivot patience
    // cannot distinguish.
    //
    // Both arms set `bank_deadline_duals` and `recover_unstable_pivot` so the only
    // variable is the bail. The second one is what this LP actually needs: it hits
    // one near-zero pivot, and without the in-place refactorize+recompute recovery
    // both arms fail and the bail's effect is invisible. Until #1008 R1 split them,
    // setting `bank_deadline_duals` alone was enough — which is precisely the
    // coupling R1 removes, and this test failing on that split is the coupling
    // showing up in a unit test rather than only on a QPLIB relaxation.
    #[test]
    fn dual_stall_bail_can_cost_a_bound_when_the_cold_solve_fails() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);

        let json = include_str!("testdata/qplib2170_cold_fail_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };

        // Arm 1 is the guarantee: the SHIPPED options must retain the bound. It
        // reads `legacy_warm_opts()` rather than setting the patience by hand, so the default
        // itself is what is under test — this arm returned `Unbounded` while the
        // bail was default-ON.
        let mut shipped = legacy_warm_opts();
        shipped.bank_deadline_duals = true;
        shipped.recover_unstable_pivot = true;
        let ground = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &shipped);
        let bails_default = crate::profile::counter(crate::profile::Ctr::DualDegenerateStallBails);
        assert_eq!(
            ground.status,
            LpStatus::Optimal,
            "shipped defaults must solve this LP; HiGHS certifies optimal 0"
        );
        assert!(
            ground.obj.abs() <= 1e-6,
            "obj {} must match the HiGHS optimum 0",
            ground.obj
        );
        assert!(
            ground.iters > 0,
            "the warm loop is what solved it, not a fallback"
        );
        assert_eq!(bails_default, 0, "the shipped default must not bail");

        // Arm 2 proves the fixture actually reaches the mechanism (§6) — without it
        // arm 1 could pass on an LP that never stalls, and would then be guarding
        // nothing. Only the firing is asserted: what the handoff *returns* here
        // (`Unbounded`, against a true optimum of 0) is the defect that motivates
        // the default, and pinning it would cement a bug rather than a guarantee.
        // Patience below this LP's degenerate run. It was `STALL_PATIENCE` (2048)
        // while the #1229 sentinel defect made this a 17 794-pivot stall; the warm
        // loop now converges in 613 pivots, all degenerate, so the shipped patience
        // can no longer trip on it and the fixture would stop reaching the bail.
        let mut forced = legacy_warm_opts();
        forced.dual_stall_patience = 256;
        forced.bank_deadline_duals = true;
        forced.recover_unstable_pivot = true;
        let bailed = solve_lp_warm_csc(sp, m, n, &c, &l, &u, &b, Some(&start), &forced);
        let bails = crate::profile::counter(crate::profile::Ctr::DualDegenerateStallBails);
        crate::profile::set_enabled(false);

        assert_eq!(
            bails, 1,
            "the forced patience must trip the bail exactly once"
        );
        assert_ne!(
            bailed.iters, ground.iters,
            "the bailed arm must take a different path than the converging one, \
             otherwise this fixture is not exercising the bail at all"
        );
    }

    // A healthy warm re-solve (a one-bound branch from a clean optimum) converges in
    // a handful of pivots — far below the stall cap — so the guard is inert: same
    // optimum, dual path actually runs (iters > 0, not a fallback), and the guarded
    // and unguarded results are bit-identical.
    #[test]
    fn warm_stall_guard_inert_on_healthy_lp() {
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let (m, n) = (2, 4);
        let b = [4.0, 6.0];
        let c = [-1.0, -2.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [5.0, 5.0, INF, INF];
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let cold = solve_lp(&lp, &b, &opts());
        assert_eq!(cold.status, LpStatus::Optimal);

        let u2 = [5.0, 0.5, INF, INF];
        let lp2 = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u2,
        };
        let mut unguarded = opts();
        unguarded.warm_stall_guard = false;
        let bare = solve_lp_warm(&lp2, &b, &cold.basis, &unguarded);
        let guarded = solve_lp_warm(&lp2, &b, &cold.basis, &opts());
        assert_eq!(guarded.status, LpStatus::Optimal);
        assert!(
            guarded.iters >= 1,
            "healthy warm dual should run its pivots (not fall back)"
        );
        // The guard changed nothing: same status, same pivot count, same objective.
        assert_eq!(bare.status, guarded.status);
        assert_eq!(
            bare.iters, guarded.iters,
            "guard must be inert on a healthy solve (identical pivots)"
        );
        assert_eq!(
            bare.obj, guarded.obj,
            "guard must be bit-identical on a healthy solve"
        );
    }

    // Auditability: the `DualStallTrips` LP-stats counter increments exactly when
    // the warm loop exhausts its (capped) pivot budget and cold-falls-back, and NOT
    // when it converges normally — so a benchmark run can verify the guard fired on
    // the pathological class and stayed inert elsewhere. Profiling is a
    // process-global flag, so the test drives the counter directly and only reads
    // deltas it caused (robust to parallel tests: no other test provokes a trip).
    //
    // The trip is forced with a tiny explicit `warm_stall_cap_override` on a warm
    // re-solve that genuinely needs several pivots — a deterministic stand-in for
    // the production stall (whose 100 000-pivot grind is instance-specific), while
    // the *value* returned is still asserted equal to a cold solve (bound-neutral).
    #[test]
    fn warm_stall_guard_trip_counter_fires_only_on_stall() {
        let _guard = crate::profile::test_guard();
        crate::profile::set_enabled(true);

        // A warm re-solve that takes several dual pivots (many bounds tightened at
        // once), so a cap of 1 pivot is hit while a cold solve of the same LP is
        // trivially optimal — exactly the guard's stall→cold-fallback contract.
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let hb = [4.0, 6.0];
        let hc = [-1.0, -2.0, 0.0, 0.0];
        let hl = [0.0; 4];
        let hu = [5.0, 5.0, INF, INF];
        let lp = LpView {
            a: &a,
            m: 2,
            n: 4,
            c: &hc,
            l: &hl,
            u: &hu,
        };
        let cold0 = solve_lp(&lp, &hb, &legacy_warm_opts());
        assert_eq!(cold0.status, LpStatus::Optimal);
        let u2 = [0.5, 0.5, INF, INF];
        let lp2 = LpView {
            a: &a,
            m: 2,
            n: 4,
            c: &hc,
            l: &hl,
            u: &u2,
        };
        let cold_ref = solve_lp(&lp2, &hb, &legacy_warm_opts());
        assert_eq!(cold_ref.status, LpStatus::Optimal);

        // Guarded with a 1-pivot cap: the warm loop can't converge in one pivot, so
        // it trips and cold-falls-back to the SAME optimum.
        let mut capped = legacy_warm_opts();
        capped.warm_stall_cap_override = Some(1);
        assert_eq!(capped.warm_stall_cap(2, 4), 1, "override honored");
        let before = crate::profile::counter(crate::profile::Ctr::DualStallTrips);
        let trip = solve_lp_warm(&lp2, &hb, &cold0.basis, &capped);
        let after_stall = crate::profile::counter(crate::profile::Ctr::DualStallTrips);
        assert_eq!(
            after_stall - before,
            1,
            "the 1-pivot-capped warm re-solve must trip the guard exactly once"
        );
        assert_eq!(trip.status, LpStatus::Optimal);
        assert!(
            (trip.obj - cold_ref.obj).abs() <= 1e-9,
            "tripped warm obj {} must equal cold obj {} (bound-neutral)",
            trip.obj,
            cold_ref.obj
        );

        // Default cap (size-derived, ~600 pivots here): the same re-solve converges
        // in a few pivots, far below the cap — no trip.
        let _ = solve_lp_warm(&lp2, &hb, &cold0.basis, &legacy_warm_opts());
        let after_healthy = crate::profile::counter(crate::profile::Ctr::DualStallTrips);
        assert_eq!(
            after_healthy, after_stall,
            "a healthy warm solve under the default cap must not trip the guard"
        );

        crate::profile::set_enabled(false);
    }
    /// #1013: the flag's spellings, and the refusal of anything else.
    ///
    /// Same footgun as [`parse_stall_patience`]: a typo in an A/B harness's arm
    /// that silently reads as a valid setting makes the harness measure one arm
    /// twice. Counts its own assertions (CLAUDE.md §6).
    #[test]
    fn cost_perturb_parses_or_refuses() {
        let mut checked = 0usize;
        for off in ["0", "false", "False", "off", "OFF"] {
            assert_eq!(parse_cost_perturb(off), Ok(0.0), "{off:?} must disable");
            checked += 1;
        }
        for on in ["", "  ", "1", "true", "True", "on", "ON"] {
            assert_eq!(
                parse_cost_perturb(on),
                Ok(COST_PERTURB_EPS),
                "{on:?} must read as the measured default (unset is ON since \
                 the #1013 graduation)"
            );
            checked += 1;
        }
        for (raw, want) in [("1e-7", 1e-7), ("0.001", 1e-3)] {
            assert_eq!(parse_cost_perturb(raw), Ok(want));
            checked += 1;
        }
        for bad in ["-1e-5", "0.0", "nan", "inf", "yes", "1e-5x"] {
            assert!(
                parse_cost_perturb(bad).is_err(),
                "{bad:?} must be refused, not defaulted"
            );
            checked += 1;
        }
        assert_eq!(checked, 20, "the parse table must be exercised in full");
    }

    /// #1013: the perturbation moves only what it is allowed to move.
    ///
    /// The soundness of the whole mechanism rests on the start staying dual
    /// feasible: basic costs fixed (so `y` and every basic reduced cost are
    /// untouched), nonbasic costs moved in the dual-feasible direction, and
    /// nonbasic FREE columns — which are dual feasible only at `d_j = 0` — not
    /// moved at all. Asserted directly on the vector rather than inferred from a
    /// solve.
    #[test]
    fn perturbed_costs_moves_only_dual_feasible_directions() {
        let c = [1.0, -2.0, 3.0, 4.0, 5.0];
        let l = [0.0, 0.0, 0.0, -1e30, 0.0];
        let u = [1.0, 1.0, 1.0, 1e30, 1.0];
        let basis = Basis {
            dse: None,
            col_status: vec![AT_LOWER, AT_UPPER, BASIC, AT_LOWER, AT_UPPER],
            basic_vars: vec![2],
        };
        let cp = perturbed_costs(&c, &l, &u, &basis, 1e-5);

        assert!(cp[0] > c[0], "at lower: d_j >= 0, so the cost must go UP");
        assert!(cp[1] < c[1], "at upper: d_j <= 0, so the cost must go DOWN");
        assert_eq!(cp[2], c[2], "a basic cost must not move (y stays fixed)");
        assert_eq!(cp[3], c[3], "a nonbasic FREE column must not move");
        assert!(cp[4] < c[4], "at upper: the cost must go DOWN");
        for j in 0..c.len() {
            assert!(
                (cp[j] - c[j]).abs() <= 1e-5 * 1.5 * (1.0 + c[j].abs()),
                "column {j} moved by more than eps·1.5·(1+|c_j|)"
            );
        }
        // Deterministic: the same LP must perturb identically every call, or two
        // runs of one solve take different pivot paths.
        assert_eq!(cp, perturbed_costs(&c, &l, &u, &basis, 1e-5));
    }

    /// #1013 (the issue's anchor cell): cost perturbation breaks the dual
    /// degeneracy that neither existing escape can, and returns the same optimum.
    ///
    /// Fixture: the captured `tspn12` root relaxation, 1573 of 1727 warm pivots
    /// degenerate unperturbed and 64 of 906 perturbed (measured after #1229).
    /// Perturbing the nonbasic costs removes the ties, and the clean-up on the true
    /// costs returns the same objective.
    ///
    /// This test used QPLIB_2170, whose ~17.8k degenerate pivots turned out to be
    /// the #1229 sentinel defect (free basic columns pivoted onto ±1e20), not cost
    /// ties: with that fixed it converges unperturbed in 613 pivots, and perturbing
    /// it costs more (912) than it saves.
    #[test]
    fn cost_perturbation_breaks_the_degeneracy_on_the_captured_stall() {
        let json = include_str!("testdata/tspn12_dual_stall_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };

        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);

        let mut off = opts();
        off.recover_unstable_pivot = true;
        off.dual_cost_perturb = 0.0;
        let base = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &off);
        let base_degen = crate::profile::counter(crate::profile::Ctr::DualDegeneratePivots);

        crate::profile::reset();
        let mut on = off.clone();
        on.dual_cost_perturb = COST_PERTURB_EPS;
        let pert = solve_lp_warm_csc(sp, m, n, &c, &l, &u, &b, Some(&start), &on);
        let attempts = crate::profile::counter(crate::profile::Ctr::DualCostPerturbAttempts);
        let accepted = crate::profile::counter(crate::profile::Ctr::DualCostPerturbAccepted);
        let pert_degen = crate::profile::counter(crate::profile::Ctr::DualDegeneratePivots);
        crate::profile::set_enabled(false);

        // The mechanism fired, proven by counter rather than inferred from the
        // outcome (CLAUDE.md §6).
        assert_eq!(attempts, 1, "exactly one perturbed attempt must be made");
        assert_eq!(accepted, 1, "the clean-up must have carried the answer");

        assert_eq!(base.status, LpStatus::Optimal);
        assert_eq!(pert.status, LpStatus::Optimal);
        assert!(
            (pert.obj - base.obj).abs() <= 1e-6 * (1.0 + base.obj.abs()),
            "perturbed obj {} must equal the unperturbed obj {}",
            pert.obj,
            base.obj
        );

        // The stall is what changed. Both numbers are deterministic.
        assert!(
            base_degen > 1_000,
            "the baseline cell must still be the ~1.6k-degenerate-pivot stall; got {base_degen}"
        );
        assert!(
            pert_degen * 10 < base_degen,
            "the perturbation must remove the degeneracy: {pert_degen} vs {base_degen}"
        );
        assert!(
            pert.iters < base.iters,
            "total pivots (perturbed + clean-up) {} must be below the unperturbed {}",
            pert.iters,
            base.iters
        );
    }

    /// #1013: on every captured LP in the suite the perturbed path returns the
    /// SAME verdict and the same objective as the unperturbed one.
    ///
    /// This is the bound-neutrality claim the mechanism rests on (CLAUDE.md §5,
    /// bound-neutral regime): the perturbed solve only chooses a starting basis,
    /// and the answer is produced by an ordinary solve on the true costs.
    /// Perturb-first's in-loop clean-up (`PreparedDual::with_clean_costs`) must
    /// return exactly what the two-factorization clean-up returned: the perturbed
    /// solve's final basis, re-priced on the true costs, optimal for the true LP
    /// (same objective as a cold solve), with a second prepare + re-solve of that
    /// basis taking zero pivots. Counts the LPs where the in-loop path actually
    /// fired (CLAUDE.md §6).
    #[test]
    fn in_loop_clean_up_matches_the_two_factor_clean_up() {
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let (mut fired, mut declined, mut repriced) = (0usize, 0usize, 0usize);
        for _ in 0..200 {
            let (m, n) = (3, 7);
            let a: Vec<f64> = (0..m * n).map(|_| (next() * 6.0 - 3.0).round()).collect();
            let x0: Vec<f64> = (0..n).map(|_| 0.5 + 4.0 * next()).collect();
            let b: Vec<f64> = (0..m)
                .map(|i| (0..n).map(|j| a[i * n + j] * x0[j]).sum())
                .collect();
            let c: Vec<f64> = (0..n).map(|_| (next() * 10.0 - 5.0).round()).collect();
            let l = vec![0.0; n];
            let u = vec![5.0; n];
            let lp = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u,
            };
            let cold = solve_lp(&lp, &b, &opts());
            if cold.status != LpStatus::Optimal {
                continue;
            }
            let k = (next() * n as f64) as usize % n;
            let mut u2 = u.clone();
            u2[k] = (cold.x[k] - 1.0).max(0.0);
            let lp2 = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u2,
            };
            let cold2 = solve_lp(&lp2, &b, &opts());
            let mut col_ptr = vec![0usize];
            let (mut ri, mut vs) = (Vec::new(), Vec::new());
            for j in 0..n {
                for i in 0..m {
                    if a[i * n + j] != 0.0 {
                        ri.push(i);
                        vs.push(a[i * n + j]);
                    }
                }
                col_ptr.push(ri.len());
            }
            let sp = SparseCols::from_csc(col_ptr, ri, vs);
            let cp = perturbed_costs(&c, &l, &u2, &cold.basis, COST_PERTURB_EPS);
            let Some(p) = PreparedDual::prepare_cols(&sp, m, n, &cp, &l, &u2, &cold.basis, &opts())
            else {
                continue;
            };
            // Re-pricing a factor prepared on the true costs must be the same
            // start as preparing the perturbed costs from scratch.
            if let Some(p_true) =
                PreparedDual::prepare_cols(&sp, m, n, &c, &l, &u2, &cold.basis, &opts())
            {
                let r = p_true
                    .repriced(&cp, &l, &u2, &opts())
                    .expect("perturbed costs keep the prepared start dual feasible");
                assert_eq!(r.prepared_basis().col_status, p.prepared_basis().col_status);
                let (sa, sb) = (
                    r.reoptimize(&l, &u2, &b, &opts()),
                    p.reoptimize(&l, &u2, &b, &opts()),
                );
                assert_eq!(sa.status, sb.status);
                assert_eq!(sa.basis.basic_vars, sb.basis.basic_vars);
                assert!((sa.obj - sb.obj).abs() <= 1e-9 * (1.0 + sb.obj.abs()));
                repriced += 1;
            }
            let p = p.with_clean_costs(&c);
            let sol = p.reoptimize(&l, &u2, &b, &opts());
            if !p.cleaned() {
                declined += 1;
                continue;
            }
            fired += 1;
            assert_eq!(sol.status, LpStatus::Optimal);
            assert_eq!(cold2.status, LpStatus::Optimal);
            assert!(
                (sol.obj - cold2.obj).abs() <= 1e-7 * (1.0 + cold2.obj.abs()),
                "in-loop clean obj {} vs cold {}",
                sol.obj,
                cold2.obj
            );
            let priced: f64 = c.iter().zip(&sol.x).map(|(cj, xj)| cj * xj).sum();
            assert!((priced - sol.obj).abs() <= 1e-9 * (1.0 + priced.abs()));
            // The reference clean-up: a fresh factor of the final basis, true costs.
            let q = PreparedDual::prepare_cols(&sp, m, n, &c, &l, &u2, &sol.basis, &opts())
                .expect("the in-loop clean basis is dual feasible for the true costs");
            let refsol = q.reoptimize(&l, &u2, &b, &opts());
            assert_eq!(refsol.status, LpStatus::Optimal);
            assert_eq!(
                refsol.iters, 0,
                "the reference clean-up must need no pivots"
            );
            assert!((refsol.obj - sol.obj).abs() <= 1e-9 * (1.0 + sol.obj.abs()));
            assert_eq!(refsol.basis.basic_vars, sol.basis.basic_vars);
            for (ya, yb) in refsol.dual.iter().zip(&sol.dual) {
                assert!((ya - yb).abs() <= 1e-8 * (1.0 + ya.abs()));
            }
        }
        eprintln!("in-loop clean-up: fired {fired}, declined {declined}, repriced {repriced}");
        assert!(fired >= 20, "the in-loop clean-up fired only {fired} times");
        assert!(repriced >= 20, "re-pricing compared only {repriced} times");
    }

    #[test]
    fn cost_perturbation_is_verdict_neutral_on_every_captured_lp() {
        let mut compared = 0usize;
        for (name, json) in [
            (
                "qplib2170",
                include_str!("testdata/qplib2170_cold_fail_lp.json") as &str,
            ),
            (
                "tspn12",
                include_str!("testdata/tspn12_dual_stall_lp.json") as &str,
            ),
            (
                "st_testgr3",
                include_str!("testdata/st_testgr3_degenerate_stall_lp.json") as &str,
            ),
            (
                "nvs01",
                include_str!("testdata/nvs01_warm_stall_lp.json") as &str,
            ),
        ] {
            let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
                parse_stall_fixture(json);
            let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
            let start = Basis {
                dse: None,
                col_status,
                basic_vars,
            };
            let mut off = opts();
            off.recover_unstable_pivot = true;
            off.dual_cost_perturb = 0.0;
            let mut on = off.clone();
            on.dual_cost_perturb = COST_PERTURB_EPS;

            let base = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &off);
            let pert = solve_lp_warm_csc(sp, m, n, &c, &l, &u, &b, Some(&start), &on);
            assert_eq!(
                base.status, pert.status,
                "{name}: the perturbation must not change the verdict"
            );
            if base.status == LpStatus::Optimal {
                assert!(
                    (pert.obj - base.obj).abs() <= 1e-6 * (1.0 + base.obj.abs()),
                    "{name}: obj {} vs {}",
                    pert.obj,
                    base.obj
                );
            }
            compared += 1;
        }
        assert_eq!(compared, 4, "every captured LP must have been compared");
    }
    /// The sparse-solve route (`dual_sparse_solves`) against the dense one on
    /// every captured warm LP: same verdict, same optimum to 1e-9 relative. feral
    /// does not promise the sparse solves are bit-identical to the dense ones
    /// (same terms, other order), so this pins the verdict, not the bits; the
    /// counter proves the sparse route ran (CLAUDE.md §6).
    #[test]
    fn sparse_dual_solves_agree_with_the_dense_solves_on_every_captured_lp() {
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let mut compared = 0usize;
        let mut sparse_pivots = 0u64;
        for (name, json) in [
            (
                "qplib2170",
                include_str!("testdata/qplib2170_cold_fail_lp.json") as &str,
            ),
            (
                "tspn12",
                include_str!("testdata/tspn12_dual_stall_lp.json") as &str,
            ),
            (
                "st_testgr3",
                include_str!("testdata/st_testgr3_degenerate_stall_lp.json") as &str,
            ),
            (
                "nvs01",
                include_str!("testdata/nvs01_warm_stall_lp.json") as &str,
            ),
            (
                "bchoco06",
                include_str!("testdata/bchoco06_unstable_pivot_lp.json") as &str,
            ),
        ] {
            let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
                parse_stall_fixture(json);
            let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
            let start = Basis {
                dse: None,
                col_status,
                basic_vars,
            };
            for base in [opts(), legacy_warm_opts()] {
                // The routes are compared along one pivot path, recorded under Devex. Under
                // DSE (graduated 2026-12-02) the dense and sparse BTRANs' rounding moves the
                // weights and with them the path: measured on bchoco06, both optimal,
                // objectives -0.99998894 vs -0.99998878 (1.6e-7 relative).
                // Likewise with the 32-pivot refresh: under refresh-at-refactor (graduated
                // 2026-12-03) the two routes leave this path on bchoco06's legacy-warm arm.
                // Measured, Devex: dense Numerical -> Optimal, sparse Numerical both ways,
                // so the default is no worse there; the paths simply part.
                let base = SimplexOptions {
                    dual_dse: false,
                    dual_refresh_at_refactor: false,
                    ..base
                };
                let mut dense = base.clone();
                dense.dual_sparse_solves = false;
                let mut sparse = base;
                sparse.dual_sparse_solves = true;
                reset();
                set_enabled(true);
                let d = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &dense);
                assert_eq!(counter(Ctr::DualSparseSolvePivots), 0, "{name}: dense arm");
                reset();
                let s = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &sparse);
                sparse_pivots += counter(Ctr::DualSparseSolvePivots);
                set_enabled(false);
                assert_eq!(
                    d.status, s.status,
                    "{name}: the solve route changed the verdict"
                );
                if d.status == LpStatus::Optimal {
                    assert!(
                        (d.obj - s.obj).abs() <= 1e-9 * (1.0 + d.obj.abs()),
                        "{name}: obj {} (dense) vs {} (sparse)",
                        d.obj,
                        s.obj
                    );
                }
                compared += 1;
            }
        }
        assert_eq!(compared, 10, "every captured LP must have been compared");
        assert!(sparse_pivots > 0, "the sparse route never ran");
    }

    /// One random bounded LP with a slack starting basis, for the DSE tests.
    struct SlackBasisLp {
        sp: SparseCols,
        m: usize,
        n: usize,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
        b: Vec<f64>,
        start: Basis,
    }

    /// `count` random bounded LPs `A x + s = b` with the slacks basic, `c >= 0` on the
    /// structurals at their lower bound (so the start is dual feasible) and mostly negative
    /// `b` (so it is primal infeasible and the dual loop runs). Deterministic.
    fn slack_basis_lps(count: usize) -> Vec<SlackBasisLp> {
        let mut seed = 0x5eed_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / ((1u64 << 31) as f64)
        };
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let (m, k) = (6 + (next() * 10.0) as usize, 8 + (next() * 12.0) as usize);
            let n = k + m;
            let mut cols: Vec<Vec<(usize, f64)>> = Vec::new();
            for _ in 0..k {
                let mut col = Vec::new();
                for i in 0..m {
                    if next() < 0.4 {
                        col.push((i, (next() * 10.0 - 5.0).round()));
                    }
                }
                col.retain(|e| e.1 != 0.0);
                cols.push(col);
            }
            for i in 0..m {
                cols.push(vec![(i, 1.0)]);
            }
            let mut col_ptr = vec![0usize];
            let (mut row_idx, mut vals) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    row_idx.push(i);
                    vals.push(v);
                }
                col_ptr.push(row_idx.len());
            }
            let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
            let c: Vec<f64> = (0..n)
                .map(|j| if j < k { (next() * 10.0).round() } else { 0.0 })
                .collect();
            let l = vec![0.0; n];
            let mut u: Vec<f64> = (0..n).map(|_| (1.0 + next() * 5.0).round()).collect();
            for uj in u.iter_mut().skip(k) {
                *uj = INF;
            }
            let b: Vec<f64> = (0..m).map(|_| (next() * 14.0 - 6.0).round()).collect();
            let start = Basis {
                dse: None,
                basic_vars: (k..n).collect(),
                col_status: (0..n)
                    .map(|j| if j < k { AT_LOWER } else { BASIC })
                    .collect(),
            };
            out.push(SlackBasisLp {
                sp,
                m,
                n,
                c,
                l,
                u,
                b,
                start,
            });
        }
        out
    }

    fn dse_test_base() -> SimplexOptions {
        SimplexOptions {
            dual_perturb_first: false,
            dual_cost_perturb: 0.0,
            ..SimplexOptions::default()
        }
    }

    fn solve_slack_lp(p: &SlackBasisLp, opts: &SimplexOptions) -> LpSolve {
        solve_lp_warm_csc(
            p.sp.clone(),
            p.m,
            p.n,
            &p.c,
            &p.l,
            &p.u,
            &p.b,
            Some(&p.start),
            opts,
        )
    }

    /// `DISCOPT_LP_DUAL_DSE`: steepest-edge pricing from a slack basis reaches the same
    /// verdict and optimum as Devex on random bounded LPs (`slack_basis_lps`), with the
    /// DSE counter proving the steepest-edge loop ran.
    #[test]
    fn kernel_warm_starts_price_by_devex_by_default_2430() {
        // #2430: graduated default; `DISCOPT_KERNEL_DEVEX_WARM=0` is the opt-out.
        if std::env::var_os("DISCOPT_KERNEL_DEVEX_WARM").is_none()
            && std::env::var_os("DISCOPT_LP_DUAL_DSE_EXACT_START").is_none()
        {
            assert!(!kernel_dse_exact_start());
        }
        // The general LP default keeps HiGHS's exact start.
        if std::env::var_os("DISCOPT_LP_DUAL_DSE_EXACT_START").is_none() {
            assert!(dual_dse_exact_start_enabled());
        }
    }

    #[test]
    fn dual_steepest_edge_matches_devex_from_a_slack_basis() {
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let (mut compared, mut optimal, mut dse_loops) = (0usize, 0usize, 0u64);
        for p in slack_basis_lps(60) {
            let mut devex = dse_test_base();
            devex.dual_dse = false;
            let mut dse = dse_test_base();
            dse.dual_dse = true;
            dse.dual_dse_devex_switch = false;
            reset();
            set_enabled(true);
            let a = solve_slack_lp(&p, &devex);
            assert_eq!(counter(Ctr::DualDseSolves), 0);
            reset();
            let d = solve_slack_lp(&p, &dse);
            dse_loops += counter(Ctr::DualDseSolves);
            set_enabled(false);
            assert_eq!(a.status, d.status, "DSE changed the verdict");
            if a.status == LpStatus::Optimal {
                assert!(
                    (a.obj - d.obj).abs() <= 1e-7 * (1.0 + a.obj.abs()),
                    "obj {} (Devex) vs {} (DSE)",
                    a.obj,
                    d.obj
                );
                optimal += 1;
            }
            compared += 1;
        }
        assert_eq!(compared, 60);
        assert!(optimal >= 20, "only {optimal} optimal LPs compared");
        assert!(dse_loops > 0, "the steepest-edge loop never ran");
    }

    /// `exact_dse_weights` computes `||e_iᵀB⁻¹||²` for every slot: checked against the
    /// weights from an independent dense solve `Bᵀ y = e_i` (Gaussian elimination with
    /// partial pivoting on the explicit basis matrix), on non-logical bases of the
    /// random LPs, by both the sparse and the dense solve routes.
    #[test]
    fn exact_dse_weights_match_an_independent_inverse() {
        let mut checked = 0usize;
        for p in slack_basis_lps(20) {
            let (m, k) = (p.m, p.n - p.m);
            // A non-logical basis: swap structural columns in for slacks wherever the
            // resulting matrix stays nonsingular (checked by the dense elimination).
            let mut basis: Vec<usize> = (k..p.n).collect();
            for j in 0..k.min(m) {
                let mut trial = basis.clone();
                trial[j] = j;
                if dense_solve_t(&p.sp, &trial, m, 0).is_some() {
                    basis = trial;
                }
            }
            assert!(basis.iter().any(|&j| j < k), "the basis stayed logical");
            for sparse in [true, false] {
                let mut lu = node_feral_lu();
                lu.factorize_basis(m, &p.sp, &basis).expect("factorize");
                let mut gamma = vec![0.0; m];
                let mut sw = super::super::dse_switch::DseSwitch::new();
                assert!(exact_dse_weights(&mut lu, m, sparse, &mut gamma, &mut sw));
                for (i, &g) in gamma.iter().enumerate() {
                    let y = dense_solve_t(&p.sp, &basis, m, i).expect("nonsingular");
                    let want = y.iter().map(|v| v * v).sum::<f64>().max(1e-4);
                    assert!(
                        (g - want).abs() <= 1e-9 * (1.0 + want),
                        "slot {i}: weight {g} vs {want}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 300, "only {checked} weights checked");
    }

    /// Solve `Bᵀ y = e_r` densely by Gaussian elimination with partial pivoting, `B`
    /// the columns `basis` of `sp`; `None` when singular.
    fn dense_solve_t(sp: &SparseCols, basis: &[usize], m: usize, r: usize) -> Option<Vec<f64>> {
        // Row i of Bᵀ is column basis[i] of A.
        let mut a = vec![vec![0.0f64; m + 1]; m];
        for (i, &j) in basis.iter().enumerate() {
            let (rows, vals) = sp.col(j);
            for (t, &row) in rows.iter().enumerate() {
                a[i][row] = vals[t];
            }
            a[i][m] = if i == r { 1.0 } else { 0.0 };
        }
        for col in 0..m {
            let piv = (col..m).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
            if a[piv][col].abs() < 1e-9 {
                return None;
            }
            a.swap(col, piv);
            for row in 0..m {
                if row != col {
                    let f = a[row][col] / a[col][col];
                    if f != 0.0 {
                        for t in col..=m {
                            a[row][t] -= f * a[col][t];
                        }
                    }
                }
            }
        }
        Some((0..m).map(|i| a[i][m] / a[i][i]).collect())
    }

    /// `DISCOPT_LP_DUAL_DSE_EXACT_START` on warm starts made the way branching makes
    /// them: solve each random LP, then move a basic structural's bound past its
    /// optimal value (by at least 0.5, so the start is not near optimal) and re-solve
    /// from the optimal basis. DSE with exact start weights reaches Devex's verdict and
    /// optimum; the counters prove the exact-weight start ran, and the unmodified
    /// optimal basis (0 primal infeasibilities) is left to Devex as near optimal.
    #[test]
    fn exact_start_weights_match_devex_on_branching_warm_starts() {
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let (mut compared, mut optimal, mut exact_starts, mut near_opt) = (0, 0, 0u64, 0u64);
        for p in slack_basis_lps(60) {
            let base = dse_test_base();
            let first = solve_slack_lp(&p, &base);
            if first.status != LpStatus::Optimal {
                continue;
            }
            let k = p.n - p.m;
            let Some(&j) = first
                .basis
                .basic_vars
                .iter()
                .find(|&&j| j < k && first.x[j] - p.l[j] >= 0.5)
            else {
                continue;
            };
            let u_orig = p.u.clone();
            let mut u2 = p.u.clone();
            u2[j] = (first.x[j] - 0.5).floor().max(p.l[j]);
            let warm = SlackBasisLp {
                u: u2,
                start: first.basis.clone(),
                sp: p.sp.clone(),
                c: p.c.clone(),
                l: p.l.clone(),
                b: p.b.clone(),
                ..p
            };
            let mut devex = dse_test_base();
            devex.dual_dse = false;
            let mut exact = dse_test_base();
            exact.dual_dse = true;
            exact.dual_dse_devex_switch = false;
            exact.dual_dse_exact_start = true;
            exact.dual_dse_carry = false; // the exact path itself, not the carry
            let a = solve_slack_lp(&warm, &devex);
            reset();
            set_enabled(true);
            let d = solve_slack_lp(&warm, &exact);
            exact_starts += counter(Ctr::DualDseExactWeightStarts);
            set_enabled(false);
            assert_eq!(a.status, d.status, "exact DSE starts changed the verdict");
            if a.status == LpStatus::Optimal {
                assert!(
                    (a.obj - d.obj).abs() <= 1e-7 * (1.0 + a.obj.abs()),
                    "obj {} (Devex) vs {} (DSE, exact start)",
                    a.obj,
                    d.obj
                );
                optimal += 1;
            }
            compared += 1;
            // The optimal basis itself: primal feasible, dual feasible -> near optimal.
            let again = SlackBasisLp {
                sp: warm.sp.clone(),
                m: warm.m,
                n: warm.n,
                c: warm.c.clone(),
                l: warm.l.clone(),
                u: u_orig,
                b: warm.b.clone(),
                start: first.basis.clone(),
            };
            reset();
            set_enabled(true);
            let e = solve_slack_lp(&again, &exact);
            near_opt += counter(Ctr::DualDseNearOptimalDevex);
            set_enabled(false);
            assert_eq!(e.status, LpStatus::Optimal);
            assert!((e.obj - first.obj).abs() <= 1e-7 * (1.0 + first.obj.abs()));
        }
        assert!(compared >= 20, "only {compared} warm starts compared");
        assert!(
            optimal >= 10,
            "only {optimal} optimal warm re-solves compared"
        );
        assert!(exact_starts > 0, "the exact-weight start never ran");
        assert!(near_opt > 0, "no start was classified near optimal");
    }

    /// `DISCOPT_LP_DUAL_DSE_CARRY`: the DSE solve of a slack-basis LP stores its final
    /// weights; a child that changes one bound and warm-starts from the optimal basis
    /// (same basis matrix) takes them instead of the exact BTRANs, and reaches Devex's
    /// verdict and optimum. The counters prove the carry hit and the exact path was
    /// skipped for those starts.
    #[test]
    fn carried_dse_weights_match_devex_on_branching_warm_starts() {
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let mut carry = dse_test_base();
        carry.dual_dse = true;
        carry.dual_dse_devex_switch = false;
        carry.dual_dse_exact_start = true;
        carry.dual_dse_carry = true;
        let mut devex = dse_test_base();
        devex.dual_dse = false;
        let (mut compared, mut optimal, mut hits, mut exact) = (0, 0, 0u64, 0u64);
        for p in slack_basis_lps(60) {
            let first = solve_slack_lp(&p, &carry);
            if first.status != LpStatus::Optimal {
                continue;
            }
            assert!(
                first.basis.dse.is_some(),
                "an optimal DSE solve returned no weights on its basis"
            );
            let k = p.n - p.m;
            let Some(&j) = first
                .basis
                .basic_vars
                .iter()
                .find(|&&j| j < k && first.x[j] - p.l[j] >= 0.5)
            else {
                continue;
            };
            let mut u2 = p.u.clone();
            u2[j] = (first.x[j] - 0.5).floor().max(p.l[j]);
            let warm = SlackBasisLp {
                u: u2,
                start: first.basis.clone(),
                sp: p.sp.clone(),
                c: p.c.clone(),
                l: p.l.clone(),
                b: p.b.clone(),
                ..p
            };
            let a = solve_slack_lp(&warm, &devex);
            reset();
            set_enabled(true);
            let d = solve_slack_lp(&warm, &carry);
            hits += counter(Ctr::DualDseCarryHits);
            exact += counter(Ctr::DualDseExactWeightStarts);
            set_enabled(false);
            assert_eq!(
                a.status, d.status,
                "carried DSE weights changed the verdict"
            );
            if a.status == LpStatus::Optimal {
                assert!(
                    (a.obj - d.obj).abs() <= 1e-7 * (1.0 + a.obj.abs()),
                    "obj {} (Devex) vs {} (DSE, carried weights)",
                    a.obj,
                    d.obj
                );
                optimal += 1;
            }
            compared += 1;
        }
        assert!(compared >= 20, "only {compared} warm starts compared");
        assert!(
            optimal >= 10,
            "only {optimal} optimal warm re-solves compared"
        );
        assert!(
            hits >= compared as u64 / 2,
            "carry hit {hits} of {compared} warm starts"
        );
        assert_eq!(exact, 0, "a carried start also paid for exact weights");
    }

    /// The carry's fingerprints are of the basis matrix: invariant to the slot order of the
    /// basic columns, and changed by any value in them or by a different basic set.
    #[test]
    fn dse_carry_is_keyed_by_the_basis_matrix() {
        let a = [1.0, 2.0, 5.0, 0.5, 3.0, 4.0]; // 2 x 3, row-major
        let sp = SparseCols::from_dense(&a, 2, 3);
        let mut b2 = a;
        b2[4] = 3.5; // column 1's second entry
        let sp2 = SparseCols::from_dense(&b2, 2, 3);
        // Weights travel with their column, whatever the slot order.
        let w = DseCarry::store(&sp, &[0, 1], &[2.0, 5.0]);
        let mut g = [0.0; 2];
        let mut load = |sp: &SparseCols, basis: &[usize]| {
            let sig = DseCarry::sign(sp, 2, basis);
            (DseCarry::load(Some(&w), &sig, basis, &mut g), g)
        };
        assert_eq!(load(&sp, &[1, 0]), (Some(vec![]), [5.0, 2.0]));
        assert_eq!(load(&sp2, &[0, 1]).0, None, "another value");
        assert_eq!(load(&sp, &[0, 2]).0, None, "another basic set");
        let sig = DseCarry::sign(&sp, 2, &[0, 1]);
        assert_eq!(DseCarry::load(None, &sig, &[0, 1], &mut g), None);
    }

    /// #2795: rows added or deleted with their slacks basic leave every other weight
    /// exact, and only an added row's is asked for. Checked against weights computed from
    /// scratch on the changed matrix.
    #[test]
    fn dse_carry_survives_rows_with_basic_slacks_2795() {
        // 3 structurals, then one slack per row. Rows 0 and 1 have structurals basic.
        let rows = [
            [2.0, 1.0, 0.0],
            [1.0, 3.0, 1.0],
            [1.0, -1.0, 2.0],
            [4.0, 1.0, 1.0],
        ];
        // The matrix over `keep`'s rows, its basis {x0, x1, the other rows' slacks}, and
        // the exact weights.
        let build = |keep: &[usize]| {
            let (m, n) = (keep.len(), 3 + keep.len());
            let mut a = vec![0.0; m * n];
            for (i, &r) in keep.iter().enumerate() {
                a[i * n..i * n + 3].copy_from_slice(&rows[r]);
                a[i * n + 3 + i] = 1.0;
            }
            let sp = SparseCols::from_dense(&a, m, n);
            let basis: Vec<usize> = [0, 1].into_iter().chain(5..n).collect();
            let mut lu = FeralLU::new();
            lu.factorize_basis(m, &sp, &basis).unwrap();
            let mut w = vec![0.0; m];
            let mut sw = super::super::dse_switch::DseSwitch::new();
            assert!(exact_dse_weights(&mut lu, m, false, &mut w, &mut sw));
            (sp, basis, w)
        };
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
        let (sp3, b3, w3) = build(&[0, 1, 2]);
        let carry = DseCarry::store(&sp3, &b3, &w3);

        // A row appended: its slot alone is missing.
        let (sp4, b4, w4) = build(&[0, 1, 2, 3]);
        let mut g = vec![0.0; 4];
        let sig = DseCarry::sign(&sp4, 4, &b4);
        assert_eq!(
            DseCarry::load(Some(&carry), &sig, &b4, &mut g),
            Some(vec![3])
        );
        assert!((0..3).all(|i| close(g[i], w4[i])), "{g:?} vs {w4:?}");

        // Row 2 deleted from the four-row basis: slack 5 goes and slack 6 becomes 5.
        let carry = DseCarry::store(&sp4, &b4, &w4).remap(|j| match j {
            5 => None,
            6 => Some(5),
            j => Some(j),
        });
        let (spd, bd, wd) = build(&[0, 1, 3]);
        let mut g = vec![0.0; 3];
        let sig = DseCarry::sign(&spd, 3, &bd);
        assert_eq!(
            DseCarry::load(Some(&carry), &sig, &bd, &mut g),
            Some(vec![])
        );
        assert!((0..3).all(|i| close(g[i], wd[i])), "{g:?} vs {wd:?}");

        // The same column over a different row is not that row's weight.
        let sig = DseCarry::sign(&sp3, 3, &b3);
        assert_eq!(
            DseCarry::load(Some(&carry), &sig, &b3, &mut g),
            Some(vec![2])
        );

        // A small LP recomputes its weights when its rows change.
        if dual_dse_carry_rows_enabled() {
            assert!(!dual_dse_carry_rows(DSE_CARRY_ROWS_MIN - 1));
            assert!(dual_dse_carry_rows(DSE_CARRY_ROWS_MIN));
        }
        let mut small = Basis::from_basic(b3.len() + 3, b3.clone());
        small.dse = Some(DseCarry::store(&sp3, &b3, &w3));
        assert!(dse_after_row_deletion(&small, Some).is_none());
    }

    /// The carry is a property of the start basis alone: the same warm start with its
    /// weights stripped misses and pays the exact BTRANs, so whether a solve reuses
    /// weights depends on the basis it is handed, never on what ran before it on the
    /// thread (the nondeterminism the thread-local cache had).
    #[test]
    fn dse_carry_follows_the_start_basis_only() {
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let mut carry = dse_test_base();
        carry.dual_dse = true;
        carry.dual_dse_devex_switch = false;
        carry.dual_dse_exact_start = true;
        carry.dual_dse_carry = true;
        let (mut tried, mut hit_with, mut hit_without) = (0, 0u64, 0u64);
        for p in slack_basis_lps(40) {
            let first = solve_slack_lp(&p, &carry);
            if first.status != LpStatus::Optimal || first.basis.dse.is_none() {
                continue;
            }
            let with = SlackBasisLp {
                start: first.basis.clone(),
                sp: p.sp.clone(),
                c: p.c.clone(),
                l: p.l.clone(),
                u: p.u.clone(),
                b: p.b.clone(),
                ..p
            };
            let mut stripped = first.basis.clone();
            stripped.dse = None;
            let without = SlackBasisLp {
                start: stripped,
                sp: with.sp.clone(),
                c: with.c.clone(),
                l: with.l.clone(),
                u: with.u.clone(),
                b: with.b.clone(),
                m: with.m,
                n: with.n,
            };
            reset();
            set_enabled(true);
            // Solve the carried start twice around the stripped one: thread history
            // must not matter.
            let _ = solve_slack_lp(&with, &carry);
            let h1 = counter(Ctr::DualDseCarryHits);
            let _ = solve_slack_lp(&without, &carry);
            let h2 = counter(Ctr::DualDseCarryHits);
            set_enabled(false);
            hit_with += h1;
            hit_without += h2 - h1;
            tried += 1;
        }
        assert!(tried >= 10, "only {tried} starts tried");
        assert_eq!(hit_with, tried as u64, "a carried start missed");
        assert_eq!(hit_without, 0, "a stripped start found weights");
    }

    /// `dual_lu_carry` (#2700): a carried factor brings its update count with it, so a
    /// factor carried in at its refactorization limit is refactorized on the child's first
    /// update, not run on past the limit, and the child's answer is the fresh-start one.
    #[test]
    fn lu_carry_seeds_the_update_count_2700() {
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let mut carry = dse_test_base();
        carry.dual_lu_carry = true;
        let limit = refac_interval_default().max(SIMPLEX_UPDATE_LIMIT);
        let (mut tried, mut refacs) = (0usize, 0u64);
        for p in slack_basis_lps(60) {
            let first = solve_slack_lp(&p, &carry);
            if first.status != LpStatus::Optimal {
                continue;
            }
            let Some(d) = first.basis.dse.as_ref() else {
                continue;
            };
            let Some(clu) = d.lu.as_ref() else { continue };
            // A stored node basis drops the factor and keeps the weights.
            let stored = first.basis.without_lu();
            assert!(stored
                .dse
                .as_ref()
                .is_none_or(|e| e.lu.is_none() && e.w == d.w));
            assert_eq!(stored.dse.is_some(), !d.w.is_empty());
            // A bound change the parent's basis violates: halve the room of a structural
            // above its lower bound, so the child must pivot.
            let Some(j) = (0..p.n).find(|&j| first.x[j] > p.l[j] + 1e-3) else {
                continue;
            };
            let mut u = p.u.clone();
            u[j] = 0.5 * (p.l[j] + first.x[j]);
            let child = |start: Basis| SlackBasisLp {
                start,
                sp: p.sp.clone(),
                c: p.c.clone(),
                l: p.l.clone(),
                u: u.clone(),
                b: p.b.clone(),
                m: p.m,
                n: p.n,
            };
            let mut seeded = first.basis.clone();
            seeded.dse = Some(std::sync::Arc::new(crate::lp::basis::DseWeights {
                core: d.core,
                w: d.w.clone(),
                lu: Some(crate::lp::basis::CarriedLu {
                    updates: limit - 1,
                    ..clu.clone()
                }),
            }));
            let mut fresh = first.basis.clone();
            fresh.dse = None;
            reset();
            set_enabled(true);
            let hits0 = LU_CARRY_HITS.with(|h| h.get());
            let r0 = counter(Ctr::DualRefactorizations);
            let s = solve_slack_lp(&child(seeded), &carry);
            let r1 = counter(Ctr::DualRefactorizations);
            let hit = LU_CARRY_HITS.with(|h| h.get()) - hits0;
            set_enabled(false);
            let f = solve_slack_lp(&child(fresh), &carry);
            assert_eq!(hit, 1, "the seeded factor was not reused");
            assert_eq!(
                s.status, f.status,
                "seeded {:?} vs fresh {:?}",
                s.status, f.status
            );
            if f.status == LpStatus::Optimal {
                let tol = 1e-9 * (1.0 + f.obj.abs());
                assert!(
                    (s.obj - f.obj).abs() <= tol,
                    "seeded {} vs fresh {}",
                    s.obj,
                    f.obj
                );
            }
            if s.iters > 0 {
                assert!(r1 > r0, "a factor carried at its limit was updated past it");
                refacs += r1 - r0;
                tried += 1;
            }
        }
        assert!(tried >= 10, "only {tried} children pivoted");
        assert!(refacs >= tried as u64);
    }

    /// `DISCOPT_LP_DUAL_DSE=choose` (HiGHS's `choose` strategy, `dse_switch.rs`):
    ///
    /// - with HiGHS's thresholds, none of these small LPs (m <= 15) can switch (the cost
    ///   measure is at most m² < 1000; exact-start weights never drift by e^10), so the
    ///   armed switch must be **bit-identical** to plain DSE: status, objective bits and
    ///   pivot count;
    /// - with the accuracy threshold forced below zero, every DSE loop switches to Devex
    ///   after its first completed iteration, and the verdict and optimum still match
    ///   Devex (the switch only changes pricing), with the switch counter proving it fired.
    #[test]
    fn dse_devex_switch_is_inert_when_untriggered_and_sound_when_forced() {
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let (mut identical, mut forced_switches, mut optimal) = (0usize, 0u64, 0usize);
        for p in slack_basis_lps(60) {
            let mut devex = dse_test_base();
            devex.dual_dse = false;
            let mut dse = dse_test_base();
            dse.dual_dse = true;
            dse.dual_dse_devex_switch = false;
            let mut choose = dse.clone();
            choose.dual_dse_devex_switch = true;

            let a = solve_slack_lp(&p, &devex);
            let d = solve_slack_lp(&p, &dse);
            reset();
            set_enabled(true);
            let ch = solve_slack_lp(&p, &choose);
            assert_eq!(counter(Ctr::DualDseDevexSwitchCost), 0);
            assert_eq!(counter(Ctr::DualDseDevexSwitchAccuracy), 0);
            set_enabled(false);
            assert_eq!(d.status, ch.status);
            assert_eq!(
                d.obj.to_bits(),
                ch.obj.to_bits(),
                "armed switch moved the optimum"
            );
            assert_eq!(d.iters, ch.iters, "armed switch moved the pivot path");
            identical += 1;

            reset();
            set_enabled(true);
            let forced = super::super::dse_switch::with_log_error_threshold(-1.0, || {
                solve_slack_lp(&p, &choose)
            });
            forced_switches += counter(Ctr::DualDseDevexSwitchAccuracy);
            set_enabled(false);
            assert_eq!(
                a.status, forced.status,
                "the forced switch changed the verdict"
            );
            if a.status == LpStatus::Optimal {
                assert!(
                    (a.obj - forced.obj).abs() <= 1e-7 * (1.0 + a.obj.abs()),
                    "obj {} (Devex) vs {} (DSE switched to Devex)",
                    a.obj,
                    forced.obj
                );
                optimal += 1;
            }
        }
        assert_eq!(identical, 60);
        assert!(optimal >= 20, "only {optimal} optimal LPs compared");
        assert!(forced_switches > 0, "the forced switch never fired");
    }

    /// `DISCOPT_LP_PERTURB_PRIMAL_CLEANUP`: cleaning a perturbed optimum up with the
    /// warm primal phase 2 gives the same verdict and optimum as the dual route on
    /// every captured stall LP, with the perturbed path forced (perturbation on,
    /// not perturb-first, so the second-stage clean-up runs), and the primal
    /// clean-up provably taken on at least one.
    #[test]
    fn perturbed_cleanup_by_primal_matches_the_dual_route_on_every_captured_lp() {
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let (mut compared, mut primal_cleanups, mut perturbed) = (0usize, 0u64, 0u64);
        for (name, json) in [
            (
                "qplib2170",
                include_str!("testdata/qplib2170_cold_fail_lp.json") as &str,
            ),
            (
                "tspn12",
                include_str!("testdata/tspn12_dual_stall_lp.json") as &str,
            ),
            (
                "st_testgr3",
                include_str!("testdata/st_testgr3_degenerate_stall_lp.json") as &str,
            ),
            (
                "nvs01",
                include_str!("testdata/nvs01_warm_stall_lp.json") as &str,
            ),
            (
                "bchoco06",
                include_str!("testdata/bchoco06_unstable_pivot_lp.json") as &str,
            ),
        ] {
            let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
                parse_stall_fixture(json);
            let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
            let start = Basis {
                dse: None,
                col_status,
                basic_vars,
            };
            let base = SimplexOptions {
                dual_cost_perturb: COST_PERTURB_EPS,
                dual_perturb_first: false,
                ..SimplexOptions::default()
            };
            let mut off = base.clone();
            off.perturb_primal_cleanup = false;
            let mut on = base;
            on.perturb_primal_cleanup = true;
            reset();
            set_enabled(true);
            let d = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &off);
            assert_eq!(
                counter(Ctr::DualCostPerturbPrimalCleanup),
                0,
                "{name}: off arm"
            );
            reset();
            let p = solve_lp_warm_csc(sp.clone(), m, n, &c, &l, &u, &b, Some(&start), &on);
            primal_cleanups += counter(Ctr::DualCostPerturbPrimalCleanup);
            perturbed += counter(Ctr::DualCostPerturbAttempts);
            set_enabled(false);
            assert_eq!(
                d.status, p.status,
                "{name}: the clean-up route changed the verdict"
            );
            if d.status == LpStatus::Optimal {
                assert!(
                    (d.obj - p.obj).abs() <= 1e-9 * (1.0 + d.obj.abs()),
                    "{name}: obj {} (dual clean-up) vs {} (primal clean-up)",
                    d.obj,
                    p.obj
                );
            }
            compared += 1;
        }
        assert_eq!(compared, 5);
        assert!(perturbed > 0, "the perturbed route never ran");
        assert!(primal_cleanups > 0, "the primal clean-up never ran");
    }

    /// #1013: the perturbation must be reachable from the entry the B&B driver
    /// actually uses for a node LP.
    ///
    /// Wiring only `solve_lp_warm_csc` left it unreachable from a real solve:
    /// `DISCOPT_LP_DUAL_COST_PERTURB=1` on `clay0303hfsg` gave
    /// `DualCostPerturbAttempts = 0` through a 307-node solve whose longest
    /// degenerate run was 4870 — while the tree-level panel dutifully reported
    /// 16/16 identical objectives, bounds and node counts and read as a clean
    /// bound-neutrality result. It was measuring a mechanism that never ran
    /// (CLAUDE.md §6). The per-node path is [`solve_lp_warm_scaled_csc`]; this
    /// pins it.
    #[test]
    fn cost_perturbation_is_reachable_from_the_per_node_warm_entry() {
        let json = include_str!("testdata/st_testgr3_degenerate_stall_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b, basic_vars, col_status) =
            parse_stall_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let start = Basis {
            dse: None,
            col_status,
            basic_vars,
        };
        // The dense row-major view this entry takes, rebuilt from the same CSC.
        let mut a = vec![0.0; m * n];
        for j in 0..n {
            let (rows, vs) = sp.col(j);
            for (&r, &v) in rows.iter().zip(vs) {
                a[r * n + j] = v;
            }
        }
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };

        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);

        let mut off = opts();
        off.dual_cost_perturb = 0.0;
        let base = solve_lp_warm_scaled_csc(&lp, &b, &start, &off, &sp);

        crate::profile::reset();
        let mut on = off.clone();
        on.dual_cost_perturb = COST_PERTURB_EPS;
        let pert = solve_lp_warm_scaled_csc(&lp, &b, &start, &on, &sp);
        let attempts = crate::profile::counter(crate::profile::Ctr::DualCostPerturbAttempts);
        let accepted = crate::profile::counter(crate::profile::Ctr::DualCostPerturbAccepted);
        crate::profile::set_enabled(false);

        assert_eq!(
            attempts, 1,
            "the per-node warm entry must arm the perturbation on this stall; \
             attempts=0 means the entry is not wired to it"
        );
        assert_eq!(accepted, 1, "and the clean-up must have carried the answer");
        assert_eq!(base.status, LpStatus::Optimal);
        assert_eq!(pert.status, LpStatus::Optimal);
        assert!(
            (pert.obj - base.obj).abs() <= 1e-6 * (1.0 + base.obj.abs()),
            "obj {} vs {}",
            pert.obj,
            base.obj
        );
    }

    /// #1510: `min y s.t. -x/2 - y + w + s = 0` (i.e. `y >= w - x/2`), `s >= 0`,
    /// with `w` open below. The optimum is `y`'s own lower bound -2.07 (take
    /// `w <= -2.07 + x/2`). Column order `[x, y, w, s]`.
    fn open_below_lp(w_ub: f64) -> (SparseCols, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let a = [-0.5, -1.0, 1.0, 1.0];
        let sp = SparseCols::from_dense(&a, 1, 4);
        let c = vec![0.0, 1.0, 0.0, 0.0];
        let l = vec![0.0, -2.07, -INF, 0.0];
        let u = vec![1.0, 10.0, w_ub, INF];
        (sp, c, l, u, vec![0.0])
    }

    /// #1510: a nonbasic column parked at an INFINITE bound (`AT_LOWER` with
    /// `l = -inf` but `u` finite, or `AT_UPPER` with `u = +inf`) has no vertex
    /// value — the engine reads it as sitting at 0 (or at the 1e20 sentinel), a
    /// point from which it can move both ways, yet the dual-feasibility test
    /// checks only one sign of its reduced cost. `prepare` accepted such a basis
    /// and the dual simplex returned `Optimal` at a non-optimal vertex (#1492:
    /// -0.5 vs -2.07).
    #[test]
    fn prepare_refuses_a_nonbasic_column_at_an_infinite_bound() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        let o = opts();
        let mut checked = 0;
        for w_ub in [0.0, 3.0] {
            let (sp, c, l, u, b) = open_below_lp(w_ub);
            let cold = solve_lp_cols(sp.clone(), 1, 4, &c, &l, &u, &b, &o);
            assert_eq!(cold.status, LpStatus::Optimal);
            assert!((cold.obj + 2.07).abs() < 1e-9, "cold obj {}", cold.obj);
            // `w` nonbasic AT_LOWER on its -inf side; `s` basic.
            let bad_lower = Basis {
                dse: None,
                col_status: vec![AT_LOWER, AT_LOWER, AT_LOWER, BASIC],
                basic_vars: vec![3],
            };
            // `s` nonbasic AT_UPPER on its +inf side; `w` basic.
            let bad_upper = Basis {
                dse: None,
                col_status: vec![AT_LOWER, AT_LOWER, BASIC, AT_UPPER],
                basic_vars: vec![2],
            };
            for (label, start) in [("at -inf", &bad_lower), ("at +inf", &bad_upper)] {
                assert!(
                    PreparedDual::prepare_cols(&sp, 1, 4, &c, &l, &u, start, &o).is_none(),
                    "w_ub={w_ub} {label}: a nonbasic column at an infinite bound must be refused"
                );
                // Every warm entry still returns the true optimum (primal/cold
                // fallback), never the vertex the malformed basis points at.
                let warm = solve_lp_warm_csc(sp.clone(), 1, 4, &c, &l, &u, &b, Some(start), &o);
                assert_eq!(warm.status, LpStatus::Optimal, "w_ub={w_ub} {label}");
                assert!(
                    (warm.obj + 2.07).abs() < 1e-9,
                    "w_ub={w_ub} {label}: warm obj {} != -2.07",
                    warm.obj
                );
                checked += 1;
            }
        }
        let rejects = crate::profile::counter(crate::profile::Ctr::DualPrepRejectInfBound);
        let primal = crate::profile::counter(crate::profile::Ctr::PrimalWarmRejectInfBound);
        crate::profile::set_enabled(false);
        assert_eq!(checked, 4);
        assert!(rejects >= 4, "refusals must be counted, got {rejects}");
        // The primal warm fallback refuses the same start (then solves cold).
        assert!(
            primal >= 4,
            "primal warm refusals must be counted, got {primal}"
        );
    }

    /// #1595 witness family in standard form `[a, -e, 1] z = 0`,
    /// `z = (x, y, s)`, `x ∈ [0, 1]`, `y, s ≥ 0`, `min −x`; the minimum is `−1`.
    fn subtol_witness(a: f64, e: f64) -> (SparseCols, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let sp = SparseCols::from_dense(&[a, -e, 1.0], 1, 3);
        (
            sp,
            vec![-1.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, INF, INF],
            vec![0.0],
        )
    }

    const SUBTOL_WITNESSES: [(f64, f64); 6] = [
        (7.5e9, 1.0),
        (1.5e10, 1e-6),
        (7.5e9, 5e-7),
        (7.5e9, 4.5e-10),
        (7.5e9, 7.5e9),
        (1e9, 1.0),
    ];

    // #1595 layer 1, cold: equilibration lands every scaled cost below the absolute
    // pricing `tol`, and the primal used to stop at `x = 0` (objective 0) with the
    // open column `y`'s wrong-signed reduced cost hidden under `tol`.
    #[test]
    fn cold_primal_refuses_a_subtol_dual_infeasible_vertex() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        let mut checked = 0;
        for &(a, e) in &SUBTOL_WITNESSES {
            let (sp, c, l, u, b) = subtol_witness(a, e);
            let sol = solve_lp_warm_csc(sp, 1, 3, &c, &l, &u, &b, None, &SimplexOptions::default());
            assert_eq!(sol.status, LpStatus::Optimal, "a={a} e={e}");
            assert!((sol.obj + 1.0).abs() < 1e-9, "a={a} e={e}: obj {}", sol.obj);
            checked += 1;
        }
        let pivots = crate::profile::counter(crate::profile::Ctr::SubtolPivots);
        crate::profile::set_enabled(false);
        assert_eq!(checked, SUBTOL_WITNESSES.len());
        assert!(
            pivots >= 1,
            "the sub-tol check must have fired, got {pivots}"
        );
    }

    // #1595 layer 1, warm dual: started from the exact basis main certified (`x`
    // basic, `y` and the slack at lower) — primal feasible and dual feasible to the
    // absolute `tol` — the dual loop stops at once; the post-check must hand the
    // solve to the primal, which reaches `−1`.
    #[test]
    fn warm_dual_hands_a_subtol_dual_infeasible_optimum_to_the_primal() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        let mut checked = 0;
        for &(a, e) in &SUBTOL_WITNESSES {
            let (sp, c, l, u, b) = subtol_witness(a, e);
            let start = Basis {
                dse: None,
                col_status: vec![BASIC, AT_LOWER, AT_LOWER],
                basic_vars: vec![0],
            };
            let sol = solve_lp_warm_csc(
                sp,
                1,
                3,
                &c,
                &l,
                &u,
                &b,
                Some(&start),
                &SimplexOptions::default(),
            );
            assert_eq!(sol.status, LpStatus::Optimal, "a={a} e={e}");
            assert!((sol.obj + 1.0).abs() < 1e-9, "a={a} e={e}: obj {}", sol.obj);
            checked += 1;
        }
        let repairs = crate::profile::counter(crate::profile::Ctr::WarmSubtolRepair);
        let failed = crate::profile::counter(crate::profile::Ctr::WarmSubtolRepairFailed);
        crate::profile::set_enabled(false);
        assert_eq!(checked, SUBTOL_WITNESSES.len());
        assert!(
            repairs >= 1,
            "the warm post-check must have fired, got {repairs}"
        );
        assert_eq!(failed, 0);
    }

    /// Gap plan P3: `SimplexOptions::subtol_repair = false` (used only by the MILP root
    /// cut loop, whose LP value is never a bound) skips the #1595 hand-off and returns
    /// the dual's own vertex; the default keeps it. Same witnesses as above.
    #[test]
    fn subtol_repair_off_returns_the_duals_vertex_and_on_is_the_default() {
        assert!(
            SimplexOptions::default().subtol_repair,
            "the repair must stay on by default"
        );
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        let mut checked = 0;
        for &(a, e) in &SUBTOL_WITNESSES {
            let (sp, c, l, u, b) = subtol_witness(a, e);
            let start = Basis {
                dse: None,
                col_status: vec![BASIC, AT_LOWER, AT_LOWER],
                basic_vars: vec![0],
            };
            let off = SimplexOptions {
                subtol_repair: false,
                ..SimplexOptions::default()
            };
            let sol = solve_lp_warm_csc(sp, 1, 3, &c, &l, &u, &b, Some(&start), &off);
            // The dual stops at its start (x basic, obj 0): the -1 optimum needs the
            // repair, so its absence shows the hand-off was skipped.
            assert!(
                sol.obj > -0.5,
                "a={a} e={e}: repair ran anyway (obj {})",
                sol.obj
            );
            checked += 1;
        }
        let repairs = crate::profile::counter(crate::profile::Ctr::WarmSubtolRepair);
        crate::profile::set_enabled(false);
        assert_eq!(checked, SUBTOL_WITNESSES.len());
        assert_eq!(
            repairs, 0,
            "subtol_repair = false still handed off {repairs} times"
        );
    }

    /// #1597 review (B1) mixed-cost witness in standard form: the #1595 row plus an
    /// unrelated column `z` with an O(1)-scale cost in its own row,
    /// `min −cx·x + cz·z` s.t. `a·x − e·y + s₁ = 0`, `z + s₂ = 1`,
    /// `x, z ∈ [0, 1]`, `y, s ≥ 0`; the minimum is `−cx`. A cost-scale-relative
    /// tolerance is inert here because `z` keeps `max|ĉ|` at O(1).
    #[allow(clippy::type_complexity)]
    fn mixed_subtol_witness(
        a: f64,
        e: f64,
        cx: f64,
        cz: f64,
    ) -> (SparseCols, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let sp = SparseCols::from_dense(&[a, -e, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0], 2, 5);
        (
            sp,
            vec![-cx, 0.0, cz, 0.0, 0.0],
            vec![0.0; 5],
            vec![1.0, INF, 1.0, INF, INF],
            vec![0.0, 1.0],
        )
    }

    // B1: every (a, e, cx, cz) of the reviewer's grid that main and the
    // cost-relative rule both certified wrongly, cold and warm from the basis they
    // certified (`x` and `s₂` basic, the rest at lower).
    #[test]
    fn mixed_cost_subtol_vertex_is_refused_cold_and_warm() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        let mut checked = 0;
        for &a in &[1e9, 3e9, 7.5e9] {
            for &e in &[1.0, 1e-6] {
                for &cx in &[1e-3, 1.0, 1e3] {
                    for &cz in &[1.0, 1e-3, 1e3] {
                        let (sp, c, l, u, b) = mixed_subtol_witness(a, e, cx, cz);
                        let tag = format!("a={a} e={e} cx={cx} cz={cz}");
                        let opts = SimplexOptions::default();
                        let cold = solve_lp_warm_csc(sp.clone(), 2, 5, &c, &l, &u, &b, None, &opts);
                        assert_eq!(cold.status, LpStatus::Optimal, "cold {tag}");
                        assert!(
                            (cold.obj + cx).abs() <= 1e-7 * (1.0 + cx),
                            "cold {tag}: obj {}",
                            cold.obj
                        );
                        let start = Basis {
                            dse: None,
                            col_status: vec![BASIC, AT_LOWER, AT_LOWER, AT_LOWER, BASIC],
                            basic_vars: vec![0, 4],
                        };
                        let warm = solve_lp_warm_csc(sp, 2, 5, &c, &l, &u, &b, Some(&start), &opts);
                        assert_eq!(warm.status, LpStatus::Optimal, "warm {tag}");
                        assert!(
                            (warm.obj + cx).abs() <= 1e-7 * (1.0 + cx),
                            "warm {tag}: obj {}",
                            warm.obj
                        );
                        checked += 1;
                    }
                }
            }
        }
        let pivots = crate::profile::counter(crate::profile::Ctr::SubtolPivots);
        crate::profile::set_enabled(false);
        assert_eq!(checked, 54);
        assert!(
            pivots >= 1,
            "the sub-tol step test must have fired, got {pivots}"
        );
    }

    // The candidate filter is an objective-impact bound, not a tolerance on `d_j`:
    // a sub-`tol` reduced cost on a column whose whole box cannot move the
    // objective past the floor is not a candidate (no FTRAN, no pivot), cancellation
    // noise is never one, and the same `d_j` on an open column is.
    #[test]
    fn subtol_candidates_bound_the_objective_impact() {
        use super::super::primal::{subtol_candidates, subtol_impact_floor};
        // min −x + d·w (w absent from the row), x ≤ 1 via the slack, w at lower.
        let sp = SparseCols::from_dense(&[1.0, 0.0, 1.0], 1, 3);
        let stat = [BASIC, AT_LOWER, AT_LOWER];
        let y = [-1.0];
        let floor = subtol_impact_floor(-1.0);
        let c = [-1.0, -1e-10, 0.0];
        // w ∈ [0, 1]: worth at most 1e-10 < floor = 2e-7.
        assert!(
            subtol_candidates(&sp, 3, &c, &[0.0; 3], &[INF, 1.0, INF], &stat, &y, floor).is_empty()
        );
        // w ∈ [0, 1e4]: worth up to 1e-6 > floor — a candidate, for the step test.
        assert_eq!(
            subtol_candidates(&sp, 3, &c, &[0.0; 3], &[INF, 1e4, INF], &stat, &y, floor)
                .iter()
                .map(|t| t.0)
                .collect::<Vec<_>>(),
            vec![1]
        );
        // w ≥ 0 open: a candidate.
        assert_eq!(
            subtol_candidates(&sp, 3, &c, &[0.0; 3], &[INF, INF, INF], &stat, &y, floor).len(),
            1
        );
        // Optimal-signed (d_w > 0 at lower) is never a candidate.
        let cpos = [-1.0, 1e-10, 0.0];
        assert!(
            subtol_candidates(&sp, 3, &cpos, &[0.0; 3], &[INF, INF, INF], &stat, &y, floor)
                .is_empty()
        );
        // Cancellation noise: d_w = -eps against |c_w| + |a·y| = 2 is not real.
        let spn = SparseCols::from_dense(&[1.0, 1.0, 1.0], 1, 3);
        let cn = [-1.0, -1.0 - f64::EPSILON, 0.0];
        assert!(
            subtol_candidates(&spn, 3, &cn, &[0.0; 3], &[INF, INF, INF], &stat, &y, floor)
                .is_empty()
        );
    }

    // Bound-neutral where nothing is wrong: an O(1)-cost LP whose sub-`tol`
    // reduced costs cannot move the objective takes no sub-tol step test at all.
    #[test]
    fn subtol_check_is_inert_on_a_negligible_reduced_cost() {
        let _guard = crate::profile::test_guard();
        crate::profile::reset();
        crate::profile::set_enabled(true);
        // min −x − 1e-12·w s.t. x + s = 1, w ∈ [0, 1e-3] (absent from the row).
        let sp = SparseCols::from_dense(&[1.0, 0.0, 1.0], 1, 3);
        let sol = solve_lp_warm_csc(
            sp,
            1,
            3,
            &[-1.0, -1e-12, 0.0],
            &[0.0; 3],
            &[INF, 1e-3, INF],
            &[1.0],
            None,
            &SimplexOptions::default(),
        );
        let tests = crate::profile::counter(crate::profile::Ctr::SubtolStepTests);
        let pivots = crate::profile::counter(crate::profile::Ctr::SubtolPivots);
        crate::profile::set_enabled(false);
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.obj + 1.0).abs() < 1e-9, "obj {}", sol.obj);
        assert_eq!((tests, pivots), (0, 0));
    }

    /// #2795: checking a ray over its support, with the slack bounds cached between rays,
    /// answers what the check over every row and column answers.
    #[test]
    fn farkas_check_over_the_support_answers_as_the_full_check() {
        use super::super::primal::{
            farkas_ray_certifies_cleaned, farkas_ray_certifies_raw, farkas_ray_certifies_support,
            FARKAS_RAY_NOISE_REL,
        };
        let mut seed = 2795u64;
        let mut next = move |k: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % k
        };
        let (mut yes, mut no, mut on_support) = (0usize, 0usize, 0usize);
        for _ in 0..300 {
            // m rows over ns structurals and a slack each, one column in 6 a row.
            let (m, ns) = (6 + next(10) as usize, 60usize);
            let n = ns + m;
            let mut a = vec![0.0; m * n];
            for i in 0..m {
                for j in 0..ns {
                    if next(12) == 0 {
                        a[i * n + j] = next(9) as f64 - 4.0;
                    }
                }
                a[i * n + ns + i] = 1.0;
            }
            let sp = SparseCols::from_dense(&a, m, n);
            let l = vec![0.0; n];
            let u: Vec<f64> = (0..n)
                .map(|j| if j < ns { 1.0 + next(3) as f64 } else { INF })
                .collect();
            let b: Vec<f64> = (0..m).map(|_| next(12) as f64 - 9.0).collect();
            let by_row = sp.transpose_rows(m);
            let mut cache = None;
            for _ in 0..12 {
                let mut y = vec![0.0; m];
                for _ in 0..1 + next(3) {
                    y[next(m as u64) as usize] = [1.0, -1.0, 0.5, 1e-17][next(4) as usize];
                }
                let nz: Vec<usize> = (0..m).filter(|&i| y[i] != 0.0).collect();
                let cols = ray_support(&by_row, &nz, n);
                on_support += cols.is_some() as usize;
                let support = cols.as_deref().map(|c| (&nz[..], c));
                let got =
                    farkas_ray_certifies_support(&y, support, &mut cache, &sp, n, m, &b, &l, &u);
                let want = farkas_ray_certifies_raw(&y, &sp, n, m, &b, &l, &u)
                    || farkas_ray_certifies_cleaned(
                        &y,
                        &sp,
                        n,
                        m,
                        &b,
                        &l,
                        &u,
                        FARKAS_RAY_NOISE_REL,
                    );
                assert_eq!(got, want, "y {y:?}");
                if got {
                    yes += 1;
                } else {
                    no += 1;
                }
            }
        }
        assert!(
            yes > 200 && no > 200 && on_support > 1000,
            "{yes} {no} {on_support}"
        );
    }
}
