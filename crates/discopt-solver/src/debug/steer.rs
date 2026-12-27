//! `inject` and `hint`, the two commands that change a search. What is proved holds with
//! both: a point counts only if the model accepts it, and the two halves of a node cover it
//! wherever it is split. No command changes a box or a bound.

use super::commands::find;
use super::event::Event;
use super::paint::{Line, Tone};
use super::session::{Place, Reply, Session, OVER};
use super::{num, some, READ_ONLY, STEERING};
use crate::PounceLocal;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_solve::LocalSolver;
use discopt_core::clock::Instant;
use discopt_core::debug::{self as core, column_names, Column};
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarType};
use serde_json::json;
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Duration;

/// Time for the rest of a point that is given in part.
const TIME: Duration = Duration::from_secs(5);
/// Most of it for one try.
const TRY: Duration = Duration::from_secs(1);
/// Tries from places in the box, when the known points did not help.
const TRIES: usize = 8;

/// What a person did to the solve.
#[derive(Default)]
pub(crate) struct Steering {
    warned: bool,
    /// The best point that they gave, of the model as given.
    pub(crate) kept: Option<CheckedPoint>,
}

/// Lower and upper bounds as given, and the integers.
fn columns(model: &ModelRepr) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let (mut lo, mut hi, mut whole) = (Vec::new(), Vec::new(), Vec::new());
    for v in &model.variables {
        lo.extend(v.lb.iter().take(v.size));
        hi.extend(v.ub.iter().take(v.size));
        whole.extend(std::iter::repeat_n(
            v.var_type != VarType::Continuous,
            v.size,
        ));
    }
    (lo, hi, whole)
}

/// What helps to find the rest of a point.
#[derive(Default)]
struct Hints {
    /// Values for all columns that are taken as given: the relaxation's point.
    whole: Option<Vec<f64>>,
    /// Points to begin with.
    near: Vec<Vec<f64>>,
    /// A box that is tighter than that of the model.
    domain: Option<(Vec<f64>, Vec<f64>)>,
}

/// A point that `model` accepts, with the values of `given`, and whether some of these had to
/// move.
fn completed(
    model: &ModelRepr,
    given: &[(usize, f64)],
    hints: &Hints,
) -> Result<(CheckedPoint, bool), String> {
    let (lo, hi, whole) = columns(model);
    let names = column_names(model);
    let n = model.n_vars;
    let mut known = vec![hints.whole.is_some(); n];
    let (l, h) = hints.domain.as_ref().map_or((&lo, &hi), |d| (&d.0, &d.1));
    // The place at the share `t` of a range, by its magnitudes where it has many.
    let place = |j: usize, t: f64| match (l[j].abs() < 1e20, h[j].abs() < 1e20) {
        (true, true) if l[j] > 0.0 && h[j] > 100.0 * l[j] => l[j] * (h[j] / l[j]).powf(t),
        (true, true) => l[j] + t * (h[j] - l[j]),
        (true, false) => l[j] + 2.0 * t * l[j].abs().max(1.0),
        (false, true) => h[j] - 2.0 * t * h[j].abs().max(1.0),
        (false, false) => 4.0 * t - 2.0,
    };
    let middle = || (0..n).map(|j| place(j, 0.5)).collect::<Vec<f64>>();
    let fixed_values = |mut x: Vec<f64>| {
        given.iter().for_each(|&(j, v)| x[j] = v);
        (0..n)
            .filter(|&j| whole[j])
            .for_each(|j| x[j] = x[j].round());
        x
    };
    let x = fixed_values(hints.whole.clone().unwrap_or_else(middle));
    given.iter().for_each(|&(j, _)| known[j] = true);
    (0..n).for_each(|j| known[j] |= lo[j] == hi[j]);
    let mut check = PointCheck::new(model)?;
    let mut why = match check.check(&x) {
        Ok(p) => return Ok((p, false)),
        Err(why) => why,
    };
    let missing: Vec<&str> = (0..x.len())
        .filter(|&j| whole[j] && !known[j])
        .map(|j| names[j].as_str())
        .collect();
    if let [first, ..] = missing[..] {
        let more = match missing.len() {
            1 => String::new(),
            n => format!(" and {} more", n - 1),
        };
        return Err(format!(
            "it needs a value for each integer variable: {first}{more} has none"
        ));
    }
    let mut local = PounceLocal::new(model)
        .map_err(|e| format!("{why}, and no local solver covers the model to repair it: {e}"))?;
    // From what is known, then from the middle, then from places that are spread over the box.
    let mut starts = vec![x.clone()];
    starts.extend(hints.near.iter().filter(|x| x.len() == n).cloned());
    starts.push(middle());
    let mut t = 0.5;
    for _ in 0..TRIES {
        let spread = (0..n).map(|j| {
            // The parts of the multiples of the golden ratio fill a range evenly.
            t = (t + 0.618_033_988_749_894_9f64).fract();
            place(j, 0.05 + 0.9 * (t + 0.37 * j as f64).fract())
        });
        starts.push(spread.collect());
    }
    // The given values stay, or else only the integers.
    let begun = Instant::now();
    for all in [true, false] {
        let fixed = |j: usize| whole[j] || (all && given.iter().any(|g| g.0 == j));
        if (0..n).all(fixed) || (!all && given.iter().all(|g| whole[g.0])) {
            continue;
        }
        let end = |j: usize, v: f64| if fixed(j) { x[j] } else { v };
        let l: Vec<f64> = (0..n).map(|j| end(j, lo[j])).collect();
        let h: Vec<f64> = (0..n).map(|j| end(j, hi[j])).collect();
        let mut best: Option<CheckedPoint> = None;
        for start in &starts {
            let time = TIME.saturating_sub(begun.elapsed()).min(TRY);
            if time.is_zero() || best.is_some() {
                break;
            }
            let start: Vec<f64> = fixed_values(start.clone());
            let start: Vec<f64> = (0..n).map(|j| start[j].max(l[j]).min(h[j])).collect();
            match local
                .solve(&start, &l, &h, time.into())
                .map(|x| check.check(&x))
            {
                Some(Ok(p)) => best = Some(p),
                Some(Err(e)) => why = e,
                None => {}
            }
        }
        if let Some(p) = best {
            return Ok((p, !all && !given.is_empty()));
        }
    }
    Err(why)
}

/// The columns and values of `NAME=VALUE NAME=VALUE ...`. A name can have spaces and `=` in it
/// (`x[0, 1]`, or whatever a model calls its variables): the longest one that fits is meant.
fn values(names: &[String], text: &str) -> Result<Vec<(usize, f64)>, String> {
    let mut known: HashMap<&str, usize> = HashMap::new();
    for (j, name) in names.iter().enumerate() {
        known.entry(name.as_str()).or_insert(j);
    }
    let mut out: Vec<(usize, f64)> = Vec::new();
    let mut rest = text.trim_start();
    while !rest.is_empty() {
        let ends = rest.char_indices().filter(|e| e.1 == '=').map(|e| e.0);
        // Up to the first `=` that a value follows; a name with one in it is longer.
        let mut found = None;
        for at in ends {
            let column = known.get(rest[..at].trim_end());
            found = column.map(|&j| (j, at)).or(found);
            let mut words = rest[at + 1..].split_whitespace();
            let value = words.next().is_some_and(|v| v.parse::<f64>().is_ok());
            if value && !words.next().is_some_and(|w| w.starts_with('=')) {
                break;
            }
        }
        let Some((j, at)) = found else {
            let word = rest.split_whitespace().next().unwrap_or_default();
            return Err(match rest.split_once('=') {
                Some((name, _)) if !name.trim().is_empty() => {
                    format!("the model has no variable {:?}", name.trim())
                }
                _ => format!("{word:?} is not NAME=VALUE"),
            });
        };
        let behind = rest[at + 1..].trim_start();
        let end = behind.find(char::is_whitespace).unwrap_or(behind.len());
        let (value, more) = behind.split_at(end);
        let name = &names[j];
        let v: f64 = value
            .parse()
            .map_err(|_| format!("{value:?} is not a number"))?;
        if !v.is_finite() {
            return Err(format!("{name} needs a finite value"));
        }
        if out.iter().any(|o| o.0 == j) {
            return Err(format!("{name} is given twice"));
        }
        out.push((j, v));
        rest = more.trim_start();
    }
    Ok(out)
}

/// The columns of `names` from a point with the columns `own`, if it has all.
fn by_name(names: &[String], own: &[String], x: &[f64]) -> Option<Vec<f64>> {
    let there: HashMap<&str, f64> = own
        .iter()
        .map(String::as_str)
        .zip(x.iter().copied())
        .collect();
    names
        .iter()
        .map(|n| there.get(n.as_str()).copied())
        .collect()
}

/// `constraint 3 ..` with the name of the constraint.
fn named(model: &ModelRepr, why: &str) -> String {
    let words: Vec<&str> = why.splitn(3, ' ').collect();
    let name = |k: &str| {
        let row = model.constraints.get(k.parse::<usize>().ok()?)?;
        row.name.clone()
    };
    match words[..] {
        ["constraint", k, rest] => match name(k) {
            Some(name) => format!("constraint {name} {rest}"),
            None => why.into(),
        },
        _ => why.into(),
    }
}

impl Session {
    fn may_steer(&self) -> Result<(), String> {
        match self.manner.steer {
            true => Ok(()),
            false => Err(READ_ONLY.into()),
        }
    }

    /// Write down a change, and say what it may bring the first time.
    fn steers(&mut self, command: String, outcome: &str, mut reply: Reply) -> Reply {
        let node = self.hand().map(|h| h.node.id);
        let event = Event::Steer {
            t: self.hear.t(),
            node,
            command,
            outcome: outcome.into(),
        };
        self.hear.take(event);
        if !std::mem::replace(&mut self.steering.warned, true) {
            reply.lines.push(Line::new().put(Tone::Warn, STEERING));
            if let Some(data) = &mut reply.data {
                data["warning"] = json!(STEERING);
            }
        }
        reply
    }

    /// `inject [NAME=VALUE ...]`.
    pub(crate) fn inject(&mut self, args: &[&str], place: &Place<'_>) -> Result<Reply, String> {
        self.may_steer()?;
        let model = self
            .given
            .clone()
            .ok_or("this is a trace of a solve that is over")?;
        let names = column_names(&model);
        let given = values(&names, &args.join(" "))?;
        // The point of the relaxation, by the names it shares with the model.
        let running = self.hear.model().cloned();
        let own = running.as_ref().map_or(Vec::new(), |m| column_names(m));
        let here = self
            .hand()
            .and_then(|h| by_name(&names, &own, h.point.as_ref()?));
        if given.is_empty() && here.is_none() {
            return Err(
                "there is no relaxation's point of the whole model here; give one: \
                        inject NAME=VALUE ..."
                    .into(),
            );
        }
        let mut hints = Hints::default();
        if given.is_empty() {
            hints.whole = here;
        } else {
            hints.near.extend(here);
        }
        let known = self.best_point();
        hints
            .near
            .extend(known.and_then(|(form, x)| by_name(&names, &form.names, &x)));
        hints
            .near
            .extend(self.steering.kept.as_ref().map(|p| p.x.clone()));
        hints.domain = self.search().and_then(|s| {
            let d = s.domain(1)?;
            let side = |v: &[f64]| by_name(&names, &s.form.names, v.get(..own.len())?);
            Some((side(&d.0)?, side(&d.1)?))
        });
        let (point, moved) = completed(&model, &given, &hints)
            .map_err(|why| format!("not injected: {}", named(&model, &why)))?;

        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let known = self.steering.kept.as_ref().map(|p| p.objective);
        let best = [self.best_of_all(), known].into_iter().flatten();
        let best = best.reduce(|a, b| if sign * a < sign * b { a } else { b });
        let value = point.objective;
        let better = best.is_none_or(|b| sign * value < sign * b);
        let shown: serde_json::Map<String, serde_json::Value> = (names.iter())
            .zip(&point.x)
            .map(|(n, v)| (n.clone(), json!(v)))
            .collect();
        let mut line = Line::new().put(Tone::Good, "a feasible point");
        if !given.is_empty() && (moved || point.x.len() > given.len()) {
            line = line.dim(match moved {
                true => ", with some of the given values moved",
                false => ", the other variables chosen to go with it",
            });
        }
        line = line.dim(", worth ").text(num(value));
        let outcome;
        if better {
            let live = match (&running, place.name != OVER && core::is_steered()) {
                (Some(m), true) => offer(&names, m, &point.x),
                _ => Err("this search takes no point while it runs".to_string()),
            };
            line = line.dim(match best {
                Some(b) => format!("; the best so far is worth {}. ", num(b)),
                None => "; there was none. ".into(),
            });
            outcome = match live {
                Ok(()) => "taken by the search before its next node".to_string(),
                Err(why) => {
                    format!("{why}. It counts for the answer, and 'restart' begins with it")
                }
            };
            self.steering.kept = Some(point);
        } else {
            outcome = format!("not better than {}: it changes nothing", some(best));
            line = line.dim("; ");
        }
        let reply = Reply::say([line.text(&outcome)]).with(json!({
            "accepted": better, "objective": value, "moved": moved, "outcome": outcome,
            "point": shown,
        }));
        if !better {
            return Ok(reply);
        }
        let command = format!("inject {}", args.join(" "));
        Ok(self.steers(command.trim().into(), &outcome, reply))
    }

    /// The best value of the model as given that this solve knows.
    fn best_of_all(&self) -> Option<f64> {
        let record = self.record();
        let done = record.done.as_ref().and_then(|d| d.objective);
        // Other forms of the model have its objective, except in the logarithms, and a
        // search for any point has none.
        let other = |p: &String| p == crate::IN_LOGS || super::HELPERS.contains(&p.as_str());
        let own = record.searches.iter().filter(|s| !s.path.iter().any(other));
        done.or_else(|| own.filter_map(|s| s.now.best).next_back())
    }

    /// `hint NAME`.
    pub(crate) fn hint(&mut self, args: &[&str], place: &Place<'_>) -> Result<Reply, String> {
        self.may_steer()?;
        let name = args.join(" ");
        if name.is_empty() {
            return Err("usage: hint NAME, a variable or a term of this search".into());
        }
        let s = self.search().filter(|_| place.name != OVER);
        let s = s.ok_or("no search runs")?;
        if !core::is_steered() {
            return Err(format!(
                "the {} search does not let its splits be chosen; only the nonconvex one does",
                s.method
            ));
        }
        let c = find(s, &name)?;
        let own = s.column(Some(c));
        let n = s.form.names.len();
        let next = place.name == "iter_start" || place.name == "after_process";
        let hand = self.hand().filter(|_| !next);
        if let Some(d) = hand.and_then(|h| h.domain.as_ref()) {
            if d.0.get(c).is_some_and(|l| d.1[c] <= *l) {
                return Err(format!("{own} has one value in this node, {}", num(d.0[c])));
            }
        }
        core::split_at(match c < n {
            true => Column::Var(c),
            false => Column::Own(c - n),
        });
        let which = match hand {
            Some(h) => format!("node {}", h.node.id),
            None => "the next node".into(),
        };
        let line = Line::from(format!("{which} is split at ")).name(&own);
        let line = line.dim(", if it is split at all and there is room for it");
        let reply = Reply::say([line]).with(json!({"node": which, "column": own}));
        Ok(self.steers(
            format!("hint {own}"),
            &format!("{which} is split there"),
            reply,
        ))
    }

    /// The point to begin with, if someone gave one, for a model of `n` columns.
    pub(crate) fn start(&self, n: usize) -> Option<Vec<f64>> {
        let kept = self.steering.kept.as_ref()?;
        (kept.x.len() == n).then(|| kept.x.clone())
    }
}

/// Offer the search on `running` the point `x` of the model with the columns `names`.
fn offer(names: &[String], running: &Rc<ModelRepr>, x: &[f64]) -> Result<(), String> {
    let known: HashMap<&str, f64> = names
        .iter()
        .map(String::as_str)
        .zip(x.iter().copied())
        .collect();
    let own = column_names(running);
    let given: Vec<(usize, f64)> = (own.iter().enumerate())
        .filter_map(|(j, n)| Some((j, *known.get(n.as_str())?)))
        .collect();
    let there = completed(running, &given, &Hints::default());
    let (point, _) = there.map_err(|_| {
        "this search runs on another form of the model, where the point has no counterpart that \
         was found"
            .to_string()
    })?;
    match core::offer(point.x) {
        true => Ok(()),
        false => Err("this search takes no point while it runs".into()),
    }
}
