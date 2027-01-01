//! One or more solves of [`Problem`]s on a model that stays in memory.

use crate::translate::{Problem, Resident};
use crate::{backend, DiscoptOptions};
use discopt_solver::{OptionValue, Outcome};
use oximo_solver::SolverError;
use std::time::{Duration, Instant};

/// How much of a call's time is left.
#[derive(Clone, Copy)]
pub(crate) struct Clock {
    pub(crate) begun: Instant,
    pub(crate) limit: Option<Duration>,
}

impl Clock {
    pub(crate) fn new(opts: &DiscoptOptions) -> Self {
        Clock {
            begun: Instant::now(),
            limit: opts.universal.time_limit,
        }
    }

    pub(crate) fn left(&self) -> Option<Duration> {
        self.limit.map(|t| t.saturating_sub(self.begun.elapsed()))
    }
}

struct State {
    params: Vec<(String, OptionValue)>,
    problem: Problem,
    resident: Resident,
}

/// The solver's model of the last solve, and how often it was built and changed.
#[derive(Default)]
pub(crate) struct Engine {
    state: Option<State>,
    pub(crate) builds: u64,
    pub(crate) reuses: u64,
}

impl Engine {
    pub(crate) fn has_model(&self) -> bool {
        self.state.is_some()
    }

    pub(crate) fn reset(&mut self) {
        self.state = None;
    }

    /// Solve `problem` for its `count` best solutions, best first and at least one. An error leaves no model behind.
    pub(crate) fn solve(
        &mut self,
        problem: Problem,
        opts: &DiscoptOptions,
        clock: Clock,
        count: usize,
    ) -> Result<Vec<Outcome>, SolverError> {
        let kept = self.state.take().filter(|s| {
            // An option once set cannot be taken back.
            s.params == opts.params() && !s.resident.is_spent(&s.problem, &problem)
        });
        let mut resident = match kept {
            Some(mut s) => {
                let changed = s.resident.update(Some(&s.problem), &problem);
                changed.map_err(backend)?;
                self.reuses += 1;
                s.resident
            }
            None => {
                self.builds += 1;
                Resident::new(&problem)?
            }
        };
        opts.apply(&mut resident.native, clock.left())?;
        let native = &mut resident.native;
        let found = match count {
            0 | 1 => native.solve().map(|o| vec![o]),
            _ => native.solve_pool(count),
        };
        let outcomes = found.map_err(backend)?;
        self.state = Some(State {
            params: opts.params().to_vec(),
            problem,
            resident,
        });
        Ok(outcomes)
    }

    /// The problem and the model of the last solve.
    pub(crate) fn last(&mut self) -> (&Problem, &mut Resident) {
        let state = self.state.as_mut().expect("a solve that ended well");
        (&state.problem, &mut state.resident)
    }
}
