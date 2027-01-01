//! The parts of a `.nl` file that are not rows of its model: conditions, complementarity
//! relations, and SOS sets in the `sosno`/`ref` suffixes.

use crate::conditions::{self, Conditions};
use crate::logic::Logic;
use crate::solve;
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions};
use discopt_core::clock::Instant;
use discopt_core::expr::{
    BinOp, ComplementarityRepr, ConstraintRepr, ConstraintSense, ExprId, ExprNode, MathFunc,
    ModelRepr,
};
use discopt_core::nl_parser::{NlSuffix, ParsedNl};
use std::collections::BTreeMap;

/// The solver's infinity.
const INF: f64 = 1e20;

/// Solve a parsed `.nl` file, its conditions, complementarity
/// relations and SOS sets included. The
/// point is over the file's variables. `Err` says what cannot be solved, or what the
/// file does not state clearly enough.
pub fn solve_nl(nl: &ParsedNl, opts: &SolveOptions) -> Result<Solution, String> {
    let begun = Instant::now();
    let mut logic = sos_sets(&nl.suffixes, nl.own_vars)?;
    let written = conditions::write(nl)?;
    let mut model = with_complementarity(written.model, &nl.complementarities)?;
    let mut tight = Conditions::default();
    for part in written.parts {
        conditions::add_rows(&mut model, part.closed.rows, &part.name);
        logic.extend(part.closed.logic);
        if let Some(part) = part.tight {
            tight.rows.extend(part.rows);
            tight.logic.extend(part.logic);
        }
    }
    let extended = |mut x: Vec<f64>| {
        // A column of the reader's has no value yet.
        if x.len() == nl.own_vars {
            x.resize(model.n_vars, f64::NAN);
        }
        x
    };
    let inner = SolveOptions {
        start: opts.start.clone().map(extended),
        time_limit: opts.time_limit.map(|t| t.saturating_sub(begun.elapsed())),
        ..opts.clone()
    };
    let mut found = conditions::solve_with(&model, &logic, tight, &inner, &solve)
        .map_err(|why| why.to_string())?;
    if let Some(x) = &mut found.x {
        x.truncate(nl.own_vars);
    }
    Ok(found)
}

/// `model` with a row for each relation.
///
/// `body` complements `x in [l, u]`: `body >= 0` at `x = l`, `body <= 0` at `x = u`, and
/// `body = 0` between (Ferris, Fourer & Gay 1999). That is
/// `min(x - l, max(x - u, body)) = 0`, where an end that is not there leaves its part
/// out, and its residual is how far the relation is missed.
pub(crate) fn with_complementarity(
    mut model: ModelRepr,
    pairs: &[ComplementarityRepr],
) -> Result<ModelRepr, String> {
    for (k, pair) in pairs.iter().enumerate() {
        let index = pair.var_index;
        let block = model.variables[index].clone();
        if block.size != 1 {
            return Err(format!(
                "complementarity: relation {k} is not on one variable"
            ));
        }
        let (l, u) = (block.lb[0], block.ub[0]);
        let ends = (l > -INF, u < INF);
        // AMPL derives the flag from the bounds. Where the two disagree the file does
        // not say which relation it means.
        if pair.flag != usize::from(ends.0) + 2 * usize::from(ends.1) {
            return Err(format!(
                "complementarity: relation {k} is malformed, its flag {} does not fit the bounds \
                 [{l}, {u}] of {}",
                pair.flag, block.name
            ));
        }
        let arena = &mut model.arena;
        let x = arena.add(ExprNode::Variable {
            name: block.name,
            index,
            size: 1,
            shape: vec![],
        });
        let mut from = |bound: f64| -> ExprId {
            let right = arena.add(ExprNode::Constant(bound));
            arena.add(ExprNode::BinaryOp {
                op: BinOp::Sub,
                left: x,
                right,
            })
        };
        let above = ends.1.then(|| from(u));
        let below = ends.0.then(|| from(l));
        let mut body = pair.body;
        for (func, side) in [(MathFunc::Max, above), (MathFunc::Min, below)] {
            if let Some(side) = side {
                let args = vec![side, body];
                body = arena.add(ExprNode::FunctionCall { func, args });
            }
        }
        model.constraints.push(ConstraintRepr {
            body,
            sense: ConstraintSense::Eq,
            rhs: 0.0,
            name: Some(format!("complementarity {k}")),
        });
    }
    Ok(model)
}

/// The SOS sets of the suffixes, as AMPL writes them: a column is in the set its `sosno`
/// names, SOS1 if that is positive and SOS2 if negative, in the order of the `ref`s.
/// What cannot be read faithfully is an error, never a dropped constraint.
pub(crate) fn sos_sets(suffixes: &[NlSuffix], n: usize) -> Result<Vec<Logic>, String> {
    let mut number: BTreeMap<usize, f64> = BTreeMap::new();
    let mut weight: BTreeMap<usize, f64> = BTreeMap::new();
    for s in suffixes {
        let into = match s.name.as_str() {
            "sosno" => &mut number,
            "ref" => &mut weight,
            "sos" | "sosref" => {
                return Err(format!(
                    "sos: the suffix '{}' encodes piecewise-linear terms; write the file with \
                     pl_linearize 1",
                    s.name
                ))
            }
            _ => continue,
        };
        if s.kind & 3 != 0 {
            return Err(format!("sos: the suffix '{}' is not on variables", s.name));
        }
        into.extend(s.entries.iter().copied());
    }
    let mut sets: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (&j, &set) in &number {
        if j >= n || set.fract() != 0.0 || set.abs() > 1e15 {
            return Err(format!("sos: column {j} in set {set}"));
        }
        if set != 0.0 {
            sets.entry(set as i64).or_default().push(j);
        }
    }
    let mut out = Vec::new();
    for (set, mut members) in sets {
        let (most, name) = match set > 0 {
            true => (1, format!("SOS1 set {set}")),
            false => (2, format!("SOS2 set {}", -set)),
        };
        let place = |j: &usize| weight.get(j).copied().unwrap_or(f64::INFINITY);
        members.sort_by(|a, b| place(a).total_cmp(&place(b)));
        let unclear = members.iter().any(|j| !place(j).is_finite())
            || members.windows(2).any(|w| place(&w[0]) == place(&w[1]));
        if most == 2 && unclear {
            return Err(format!("sos: the 'ref' weights of {name} give no order"));
        }
        if members.len() > most {
            out.push(Logic::Sos {
                name,
                most,
                members,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SolveStatus;
    use discopt_core::nl_parser::parse_nl_file_full;

    fn data(name: &str) -> ParsedNl {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/tests/data");
        parse_nl_file_full(&format!("{dir}/{name}.nl")).unwrap()
    }

    /// The optima `test_nl_complementarity_bounds.py` checks `Model.solve()` against.
    #[test]
    fn complementarity_relations_are_solved() {
        for (name, best) in [
            ("base", 1.0),
            ("box", 0.0),
            ("lo", 0.0),
            ("up", 0.0),
            ("swap", 1.0),
        ] {
            let nl = data(&format!("nl_complementarity/ampl_{name}"));
            let s = solve_nl(&nl, &SolveOptions::default()).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal, "{name}");
            let v = s.objective.unwrap();
            assert!((v - best).abs() <= 1e-4, "{name}: {v}");
        }
    }

    #[test]
    fn a_relation_the_file_contradicts_is_refused() {
        let nl = data("mpcc_complementarity");
        let why = solve_nl(&nl, &SolveOptions::default()).unwrap_err();
        assert!(why.contains("malformed"), "{why}");
        let mut nl = data("nl_complementarity/ampl_base");
        for flag in [0, 2, 3] {
            nl.complementarities[0].flag = flag;
            assert!(solve_nl(&nl, &SolveOptions::default()).is_err());
        }
    }

    fn suffix(name: &str, kind: u32, values: &[f64]) -> NlSuffix {
        NlSuffix {
            kind: kind as _,
            name: name.into(),
            entries: values.iter().copied().enumerate().collect(),
        }
    }

    #[test]
    fn sos_suffixes_become_ordered_sets() {
        let sets = sos_sets(
            &[
                suffix("sosno", 0, &[7.0, 7.0, -2.0, -2.0, -2.0, 0.0]),
                suffix("ref", 4, &[2.0, 1.0, 3.0, 1.0, 2.0, 0.0]),
            ],
            6,
        )
        .unwrap();
        let got: Vec<(usize, Vec<usize>)> = (sets.iter())
            .map(|s| match s {
                Logic::Sos { most, members, .. } => (*most, members.clone()),
                _ => panic!("only sets"),
            })
            .collect();
        assert_eq!(got, [(2, vec![3, 4, 2]), (1, vec![1, 0])]);
    }

    #[test]
    fn a_set_that_cannot_be_read_is_refused() {
        let no = suffix("sosno", 0, &[-1.0, -1.0, -1.0]);
        for bad in [
            vec![no.clone()],
            vec![no.clone(), suffix("ref", 4, &[1.0, 1.0, 2.0])],
            vec![suffix("sosno", 1, &[1.0, 1.0])],
            vec![suffix("sosno", 0, &[1.5, 1.0])],
            vec![suffix("sosref", 0, &[1.0])],
            vec![suffix("sosno", 0, &[1.0; 4])],
        ] {
            assert!(sos_sets(&bad, 3).is_err(), "{bad:?}");
        }
    }
}
