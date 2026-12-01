//! Provenance: derived from HiGHS 1.15.1 (https://github.com/ERGO-Code/HiGHS, Copyright (c) HiGHS,
//! MIT License): a translation of the dual steepest-edge to Devex switch of the
//! `simplex_dual_edge_weight_strategy = choose` strategy -- `HEkk::switchToDevex`,
//! `HEkk::assessDSEWeightError` and `HEkk::updateOperationResultDensity`
//! (`highs/simplex/HEkkControl.cpp`), with the density records HiGHS keeps in
//! `HEkkDual::chooseRow`, `updateFtran`, `updateFtranDSE` (`HEkkDual.cpp`) and
//! `HEkk::tableauRowPrice` (`HEkk.cpp`). See `THIRD_PARTY_NOTICES.md` at the repository root
//! for the license text.
//!
//! HiGHS's default dual pricing starts with dual steepest edge (DSE) and drops to Devex for
//! the rest of the solve when DSE stops paying for itself, on either of two triggers,
//! evaluated after every iteration (`HEkkDual::iterationAnalysis`):
//!
//! 1. **Cost.** Running averages (multiplier `kRunningAverageMultiplier = 0.05`) of the
//!    result densities of the four per-iteration solves: `ρ = e_rᵀB⁻¹` (row_ep), the
//!    entering column `B⁻¹A_q` (col_aq), the pivot row `ρA` (row_ap) and the DSE update
//!    vector `τ = B⁻¹ρᵀ` (row_DSE). An iteration is *costly* when
//!    `(row_DSE / max(row_ep, col_aq, row_ap))² > 1000` and `row_DSE > 0.01`, i.e. the extra
//!    FTRAN DSE needs is far denser than the solves the loop needs anyway. Switch once more
//!    than 5 % of the iterations so far were costly and there have been more than
//!    `0.1 · (num_col + num_row)` of them.
//! 2. **Accuracy.** Running averages (multiplier 0.01) of `log(computed/updated)` over the
//!    weight checks where the updated weight was low, and of `log(updated/computed)` where it
//!    was high. Switch when their sum exceeds `dual_steepest_edge_weight_log_error_threshold`
//!    (HiGHS default 10).
//!
//! On a switch HiGHS sets up a fresh Devex framework (every weight 1); the caller does the
//! same. HiGHS's `costly_DSE_frequency` running average is computed there but never read by
//! the decision, so it is not carried here.
//!
//! Differences from HiGHS, both forced by the loop this runs in:
//! - row_ap is counted over every column of the standard form (structurals and the row
//!   slacks), where HiGHS counts the structurals only (it gets the slack part from row_ep).
//! - `num_col + num_row` is the standard form's column count `n`. The DSE path only runs from
//!   a start whose basis is all singleton columns (one per row), so there `n` is the
//!   structurals plus one column per row, which is HiGHS's `num_tot`.

/// HiGHS `kRunningAverageMultiplier` (`lp_data/HConst.h`).
const RUNNING_AVERAGE_MULTIPLIER: f64 = 0.05;
/// HiGHS `switchToDevex` parameters (`HEkkControl.cpp`).
const COSTLY_DSE_MEASURE_LIMIT: f64 = 1000.0;
const COSTLY_DSE_MINIMUM_DENSITY: f64 = 0.01;
const COSTLY_DSE_FRACTION_NUM_TOTAL_ITERATION_BEFORE_SWITCH: f64 = 0.1;
const COSTLY_DSE_FRACTION_NUM_COSTLY_DSE_ITERATION_BEFORE_SWITCH: f64 = 0.05;
/// HiGHS option `dual_steepest_edge_weight_log_error_threshold`, default value.
pub(crate) const DSE_WEIGHT_LOG_ERROR_THRESHOLD: f64 = 10.0;

/// Why [`DseSwitch::switch_to_devex`] chose Devex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SwitchReason {
    /// Trigger 1: too many iterations whose DSE FTRAN was far denser than the others.
    Cost,
    /// Trigger 2: the updated weights drifted too far from the exact ones.
    Accuracy,
}

/// The state HiGHS keeps in `HighsSimplexInfo` for the switch, initialised as
/// `HEkk::initialiseControl` does at the start of a solve.
#[derive(Clone, Debug, Default)]
pub(crate) struct DseSwitch {
    row_ep_density: f64,
    col_aq_density: f64,
    row_ap_density: f64,
    row_dse_density: f64,
    num_costly_dse_iteration: usize,
    average_log_low_dse_weight_error: f64,
    average_log_high_dse_weight_error: f64,
    log_error_threshold: f64,
}

#[cfg(test)]
thread_local! {
    static THRESHOLD_OVERRIDE: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

/// Test-only: run `f` with the accuracy threshold replaced on this thread, so a test can
/// force the switch inside a real dual loop (a threshold below 0 fires after the first
/// completed iteration, since the measure is a sum of non-negative averages).
#[cfg(test)]
pub(crate) fn with_log_error_threshold<T>(threshold: f64, f: impl FnOnce() -> T) -> T {
    let prev = THRESHOLD_OVERRIDE.with(|t| t.replace(Some(threshold)));
    let out = f();
    THRESHOLD_OVERRIDE.with(|t| t.set(prev));
    out
}

fn update_density(local: f64, density: &mut f64) {
    // `HEkk::updateOperationResultDensity`.
    *density = (1.0 - RUNNING_AVERAGE_MULTIPLIER) * *density + RUNNING_AVERAGE_MULTIPLIER * local;
}

impl DseSwitch {
    pub(crate) fn new() -> Self {
        #[cfg(test)]
        let log_error_threshold = THRESHOLD_OVERRIDE
            .with(|t| t.get())
            .unwrap_or(DSE_WEIGHT_LOG_ERROR_THRESHOLD);
        #[cfg(not(test))]
        let log_error_threshold = DSE_WEIGHT_LOG_ERROR_THRESHOLD;
        Self {
            log_error_threshold,
            ..Self::default()
        }
    }

    /// `HEkk::assessDSEWeightError`: record one weight check, where `computed` is the
    /// exact weight `||ρ||²` of the chosen row and `updated` the weight the update formula
    /// had for it. Called on every check, accepted or not, as HiGHS does.
    pub(crate) fn assess_weight_error(&mut self, computed: f64, updated: f64) {
        if !(computed > 0.0 && updated > 0.0) {
            // HiGHS divides unguarded; both are positive in its loop and in ours (the
            // weights are floored, and `ρ` has a nonzero in the chosen slot). Refuse to
            // record a meaningless log rather than poison the running average.
            return;
        }
        if updated < computed {
            self.average_log_low_dse_weight_error =
                0.99 * self.average_log_low_dse_weight_error + 0.01 * (computed / updated).ln();
        } else {
            self.average_log_high_dse_weight_error =
                0.99 * self.average_log_high_dse_weight_error + 0.01 * (updated / computed).ln();
        }
    }

    /// Record the result densities of one completed iteration (each already divided by its
    /// dimension: `m` for row_ep, col_aq and row_DSE, the column count for row_ap).
    pub(crate) fn record_densities(&mut self, row_ep: f64, col_aq: f64, row_ap: f64, row_dse: f64) {
        update_density(row_ep, &mut self.row_ep_density);
        update_density(col_aq, &mut self.col_aq_density);
        update_density(row_ap, &mut self.row_ap_density);
        update_density(row_dse, &mut self.row_dse_density);
    }

    /// One row_ep result density outside an iteration (the initial exact-weight
    /// BTRANs, `HEkk::computeDualSteepestEdgeWeight`).
    pub(crate) fn record_row_ep_density(&mut self, row_ep: f64) {
        update_density(row_ep, &mut self.row_ep_density);
    }

    /// `HEkk::switchToDevex`, after `iterations` completed iterations of this solve on a
    /// problem with `num_tot` columns (structurals plus row slacks).
    pub(crate) fn switch_to_devex(
        &mut self,
        iterations: usize,
        num_tot: usize,
    ) -> Option<SwitchReason> {
        let denominator = self
            .row_ep_density
            .max(self.col_aq_density)
            .max(self.row_ap_density);
        let measure = if denominator > 0.0 {
            let r = self.row_dse_density / denominator;
            r * r
        } else {
            0.0
        };
        let costly =
            measure > COSTLY_DSE_MEASURE_LIMIT && self.row_dse_density > COSTLY_DSE_MINIMUM_DENSITY;
        if costly {
            self.num_costly_dse_iteration += 1;
            let it = iterations as f64;
            if self.num_costly_dse_iteration as f64
                > it * COSTLY_DSE_FRACTION_NUM_COSTLY_DSE_ITERATION_BEFORE_SWITCH
                && it > COSTLY_DSE_FRACTION_NUM_TOTAL_ITERATION_BEFORE_SWITCH * num_tot as f64
            {
                return Some(SwitchReason::Cost);
            }
        }
        let local_measure =
            self.average_log_low_dse_weight_error + self.average_log_high_dse_weight_error;
        if local_measure > self.log_error_threshold {
            return Some(SwitchReason::Accuracy);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dense DSE solves against sparse others: costly every iteration, so the switch waits
    /// only for the iteration floor `0.1 * num_tot` and fires on the first iteration past it.
    #[test]
    fn cost_trigger_fires_after_the_iteration_floor() {
        let mut s = DseSwitch::new();
        let num_tot = 1000;
        let mut fired_at = None;
        for it in 1..=500 {
            s.record_densities(0.001, 0.001, 0.001, 0.5);
            if let Some(reason) = s.switch_to_devex(it, num_tot) {
                assert_eq!(reason, SwitchReason::Cost);
                fired_at = Some(it);
                break;
            }
        }
        // Costly from the first iteration on (0.025/0.00005 squared >> 1000, 0.025 > 0.01),
        // so the fraction test holds throughout and the floor `it > 100` decides.
        assert_eq!(fired_at, Some(101));
    }

    /// Comparable densities are never costly, and exact weights never drift: no switch.
    #[test]
    fn balanced_densities_and_exact_weights_never_switch() {
        let mut s = DseSwitch::new();
        for it in 1..=10_000 {
            s.record_densities(0.1, 0.1, 0.1, 0.2);
            s.assess_weight_error(3.0, 3.0);
            assert_eq!(s.switch_to_devex(it, 100), None);
        }
    }

    /// The costly test needs a dense DSE vector in absolute terms too: a measure over the
    /// limit with `row_DSE <= 0.01` is not costly.
    #[test]
    fn sparse_dse_vector_is_never_costly() {
        let mut s = DseSwitch::new();
        for it in 1..=10_000 {
            s.record_densities(1e-6, 1e-6, 1e-6, 0.009);
            assert_eq!(s.switch_to_devex(it, 10), None);
        }
        assert_eq!(s.num_costly_dse_iteration, 0);
    }

    /// Weight error: the running average of the log ratio converges to it, so a constant
    /// error of factor `e^11` (log 11 > the threshold 10) eventually switches, and one of
    /// `e^9` (log 9 < 10) never does.
    #[test]
    fn accuracy_trigger_matches_the_threshold() {
        let switches = |log_ratio: f64| {
            let mut s = DseSwitch::new();
            (1..=5_000).any(|it| {
                s.assess_weight_error(log_ratio.exp(), 1.0);
                s.switch_to_devex(it, 10) == Some(SwitchReason::Accuracy)
            })
        };
        assert!(switches(11.0));
        assert!(!switches(9.0));
        // Low and high errors add: 6 + 6 > 10 although neither alone exceeds it.
        let mut s = DseSwitch::new();
        let mut fired = false;
        for it in 1..=5_000 {
            s.assess_weight_error(6f64.exp(), 1.0);
            s.assess_weight_error(1.0, 6f64.exp());
            fired |= s.switch_to_devex(it, 10) == Some(SwitchReason::Accuracy);
        }
        assert!(fired);
    }

    /// Non-positive weights are not recorded (no NaN/inf in the running averages).
    #[test]
    fn non_positive_weights_are_ignored() {
        let mut s = DseSwitch::new();
        s.assess_weight_error(0.0, 1.0);
        s.assess_weight_error(1.0, 0.0);
        assert_eq!(s.average_log_low_dse_weight_error, 0.0);
        assert_eq!(s.average_log_high_dse_weight_error, 0.0);
    }
}
