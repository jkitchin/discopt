//! The progress of a solve as a table: a row for every better point, and now and then one
//! for where the search stands. The colors say what a row is good for: how far the gap is
//! closed, a new best value, a bound that is still missing.

use crate::debug::paint::{Line, Tone};
use crate::debug::record_gap;
use crate::{Log, Standing};
use discopt_core::text::digits;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Most time without a row, while there are nodes.
const QUIET: Duration = Duration::from_secs(5);

struct State {
    begun: Instant,
    /// The last row, and when it was.
    last: Option<(Standing, Instant)>,
    /// Nodes at which there is a row in any case.
    next: usize,
    /// Whether the last line was a row, under its head.
    open: bool,
}

/// See the module.
#[derive(Clone)]
pub(super) struct Table {
    state: Arc<Mutex<State>>,
    say: Arc<dyn Fn(&Line) + Send + Sync>,
}

/// `12.4669688`, or `-` where there is none.
fn value(v: Option<f64>) -> String {
    let v = v.filter(|v| v.is_finite() && v.abs() < 1e20);
    v.map_or("-".into(), |v| digits(v, 9))
}

impl Table {
    pub(super) fn new(say: impl Fn(&Line) + Send + Sync + 'static) -> Table {
        Table {
            state: Arc::new(Mutex::new(State {
                begun: Instant::now(),
                last: None,
                next: 1,
                open: false,
            })),
            say: Arc::new(say),
        }
    }

    /// The log that writes it.
    pub(super) fn log(&self) -> Log {
        let (lines, rows) = (self.clone(), self.clone());
        Log::new(move |text| lines.text(text)).with_standing(move |s| rows.row(s))
    }

    fn text(&self, text: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let t = state.begun.elapsed().as_secs_f64();
        state.open = false;
        // Another search begins its rows anew.
        state.next = 1;
        (self.say)(&Line::new().dim(format!("{t:8.2}s  {text}")));
    }

    fn row(&self, s: &Standing) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let before = state.last.map(|l| l.0.best);
        let better = s.best.is_some() && before.is_none_or(|b| b != s.best);
        let quiet = state.last.is_none_or(|l| l.1.elapsed() >= QUIET);
        if !(better || s.nodes >= state.next || quiet) {
            return;
        }
        state.next = (s.nodes + 1).next_power_of_two();
        if !std::mem::replace(&mut state.open, true) {
            let head = format!(
                "{:>9} {:>10} {:>9} {:>17} {:>17} {:>9}",
                "time", "nodes", "open", "bound", "best", "gap"
            );
            (self.say)(&Line::new().put(Tone::Title, head));
        }
        state.last = Some((*s, Instant::now()));
        let t = state.begun.elapsed().as_secs_f64();
        let bound = value(Some(s.bound));
        let gap = record_gap(Some(s.bound).filter(|b| b.is_finite()), s.best);
        let mut line = Line::new().dim(format!("{t:8.2}s"));
        line = line.put(Tone::Best, if better { "*" } else { " " });
        line = line.text(format!("{:>9} {:>9} ", s.nodes, s.open));
        line = line.put(
            // Without a bound nothing is proved.
            if bound == "-" { Tone::Bad } else { Tone::Plain },
            format!("{bound:>17} "),
        );
        line = line.put(
            if better { Tone::Best } else { Tone::Plain },
            format!("{:>17} ", value(s.best)),
        );
        let text = gap.map_or("-".into(), crate::debug::percent);
        let tone = gap.map_or(Tone::Bad, Tone::Gap);
        (self.say)(&line.put(tone, format!("{text:>9}")));
    }
}
