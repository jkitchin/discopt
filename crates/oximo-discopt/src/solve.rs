//! One or more solves of [`Problem`]s on a model that stays in memory.

use crate::translate::{Problem, Resident};
use crate::{backend, rejection, DiscoptOptions};
use discopt_solver::{Model as Native, ModelError, OptionValue, Outcome, RefusalKind};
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

/// What a solve gave.
pub(crate) struct Solved {
    /// Best first, never empty.
    pub(crate) outcomes: Vec<Outcome>,
    /// The model that gave them, where it is not the engine's.
    other: Option<Resident>,
    /// What the caller should know of the way there.
    pub(crate) note: Option<String>,
}

impl Engine {
    pub(crate) fn has_model(&self) -> bool {
        self.state.is_some()
    }

    pub(crate) fn reset(&mut self) {
        self.state = None;
    }

    /// Solve `problem` for its `count` best solutions. An error leaves no model behind.
    pub(crate) fn solve(
        &mut self,
        problem: Problem,
        opts: &DiscoptOptions,
        clock: Clock,
        count: usize,
    ) -> Result<Solved, SolverError> {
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
                Resident::new(&problem, false)?
            }
        };
        opts.apply(&mut resident.native, clock.left())?;
        let native = &mut resident.native;
        let found = match count {
            0 | 1 => native.solve().map(|o| vec![o]),
            _ => native.solve_pool(count),
        };
        let solved = match found {
            Ok(outcomes) => Solved {
                outcomes,
                other: None,
                note: None,
            },
            Err(ModelError::NoFiniteBound(what)) if count <= 1 => {
                by_cases(&problem, opts, clock, &what)?
            }
            Err(why) => return Err(refused(why).unwrap_or_else(backend)),
        };
        self.state = Some(State {
            params: opts.params().to_vec(),
            problem,
            resident,
        });
        Ok(solved)
    }

    /// The problem and the model of the last solve, which gave `solved`.
    pub(crate) fn model_of<'a>(
        &'a mut self,
        solved: &'a mut Solved,
    ) -> (&'a Problem, &'a mut Resident) {
        let state = self.state.as_mut().expect("a solve that ended well");
        let resident = solved.other.as_mut().unwrap_or(&mut state.resident);
        (&state.problem, resident)
    }
}

/// The answer for a model with a function that the solver has no method for, at least not for
/// these ranges; `Err` hands any other error back.
fn refused(why: ModelError) -> Result<SolverError, ModelError> {
    match why {
        ModelError::Refused(why)
            if matches!(why.kind, RefusalKind::Function | RefusalKind::Exponent) =>
        {
            Ok(rejection(why.to_string()))
        }
        why => Err(why),
    }
}

/// Solve a model whose choices cannot be written as rows, for want of the bound `what`, by a
/// search over them.
fn by_cases(
    problem: &Problem,
    opts: &DiscoptOptions,
    clock: Clock,
    what: &str,
) -> Result<Solved, SolverError> {
    let mut resident = Resident::new(problem, true)?;
    opts.apply(&mut resident.native, clock.left())?;
    let outcome = Native::solve_cases(&resident.native).map_err(|why| {
        let both = |why| backend(format!("no finite bound for {what}, and by cases: {why}"));
        refused(why).unwrap_or_else(both)
    })?;
    Ok(Solved {
        outcomes: vec![outcome],
        other: Some(resident),
        note: Some(format!(
            "solved by a search over the cases, as there is no finite bound for {what}"
        )),
    })
}
