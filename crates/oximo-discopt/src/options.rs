use crate::backend;
use discopt_solver::{Log, Model as Native, OptionValue};
use oximo_solver::{HasUniversal, SolverError, UniversalOptions};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

/// Options of a [`Discopt`](crate::Discopt) solve. The setters for `time_limit`, `threads`
/// and `verbose` are those of
/// [`UniversalOptionsExt`](oximo_solver::UniversalOptionsExt).
///
/// The time limit holds for the whole call: translation, solve, solution pool and duals.
/// With `verbose` the solver's log goes to the standard error stream.
#[derive(Clone, Debug, Default)]
pub struct DiscoptOptions {
    /// Options every oximo backend has.
    pub universal: UniversalOptions,
    /// Relative gap at which a solve is optimal, 1e-4 by default.
    pub rel_gap: Option<f64>,
    /// Absolute gap that is enough by itself, 1e-6 by default.
    pub abs_gap: Option<f64>,
    /// Most nodes of a solve.
    pub max_nodes: Option<u64>,
    /// How many solutions to look for.
    pub solutions: Option<usize>,
    /// Whether to compute duals and reduced costs.
    pub duals: Option<bool>,
    params: Vec<(String, OptionValue)>,
    interrupt: Option<Arc<AtomicBool>>,
}

impl DiscoptOptions {
    /// Relative gap at which a solve is optimal, 1e-4 by default.
    #[must_use]
    pub fn rel_gap(mut self, gap: f64) -> Self {
        self.rel_gap = Some(gap);
        self
    }

    /// Absolute gap that is enough by itself, 1e-6 by default.
    #[must_use]
    pub fn abs_gap(mut self, gap: f64) -> Self {
        self.abs_gap = Some(gap);
        self
    }

    /// Most nodes of a solve.
    #[must_use]
    pub fn max_nodes(mut self, nodes: u64) -> Self {
        self.max_nodes = Some(nodes);
        self
    }

    /// Look for the `count` best solutions, any two of which differ in an integer variable.
    /// Each is a global optimum among the points that remain, from a solve of its own.
    #[must_use]
    pub fn solutions(mut self, count: usize) -> Self {
        self.solutions = Some(count);
        self
    }

    /// Whether to compute duals and reduced costs. By default a model without integers,
    /// semi-variables, ordered sets and indicators gets them. For any other they are those
    /// of the problem left with every choice fixed as in the solution.
    #[must_use]
    pub fn duals(mut self, on: bool) -> Self {
        self.duals = Some(on);
        self
    }

    /// Set an option of [`discopt_solver::Model::set_option`] by its name, as `relaxation` or
    /// `nlp.max_iter`. It goes after the ones above, so it wins over them.
    #[must_use]
    pub fn param(mut self, name: impl Into<String>, value: impl Into<OptionValue>) -> Self {
        self.params.push((name.into(), value.into()));
        self
    }

    /// End the solve once `flag` is `true`, with the best point and a valid bound.
    #[must_use]
    pub fn interrupt(mut self, flag: Arc<AtomicBool>) -> Self {
        self.interrupt = Some(flag);
        self
    }

    /// The options set by [`param`](Self::param).
    pub fn params(&self) -> &[(String, OptionValue)] {
        &self.params
    }

    /// The absolute and the relative gap of a solve with these options.
    pub(crate) fn gaps(&self) -> (f64, f64) {
        let absolute = self.number("abs_gap").or(self.abs_gap).unwrap_or(1e-6);
        let relative = self.number("rel_gap").or(self.rel_gap).unwrap_or(1e-4);
        (absolute, relative)
    }

    /// Whether a solve goes on from the one before.
    pub(crate) fn keeps_search(&self) -> bool {
        self.number("keep_search") != Some(0.0)
    }

    /// The number that [`param`](Self::param) set last for `name`.
    fn number(&self, name: &str) -> Option<f64> {
        let found = self.params.iter().rev().find(|(n, _)| n == name);
        found.and_then(|(_, v)| match v {
            OptionValue::Number(v) => Some(*v),
            _ => None,
        })
    }

    /// Give all of them to `native`, with `left` as the time.
    pub(crate) fn apply(
        &self,
        native: &mut Native,
        left: Option<Duration>,
    ) -> Result<(), SolverError> {
        let seconds = left.map_or(f64::INFINITY, |t| t.as_secs_f64());
        let nodes = self.max_nodes.map_or(f64::INFINITY, |n| n as f64);
        let (absolute, relative) = self.gaps();
        for (name, value) in [
            ("time_limit", seconds),
            ("threads", f64::from(self.universal.threads.unwrap_or(0))),
            ("rel_gap", relative),
            ("abs_gap", absolute),
            ("max_nodes", nodes),
        ] {
            native.set_option(name, value).map_err(backend)?;
        }
        for (name, value) in &self.params {
            native.set_option(name, value.clone()).map_err(backend)?;
        }
        native.set_interrupt(self.interrupt.clone());
        let verbose = self.universal.verbose == Some(true);
        native.set_log(verbose.then(|| Log::new(|line: &str| eprintln!("{line}"))));
        Ok(())
    }
}

impl HasUniversal for DiscoptOptions {
    fn universal(&self) -> &UniversalOptions {
        &self.universal
    }
    fn universal_mut(&mut self) -> &mut UniversalOptions {
        &mut self.universal
    }
}
