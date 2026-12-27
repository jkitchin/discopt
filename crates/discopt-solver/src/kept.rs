//! The form of a model that the solver reads, kept from one solve to the next (#2610).
//!
//! An edit only notes which part it changed; the next solve writes those parts again. The
//! arena only grows, so what an edit replaces stays in it unread until there is too much
//! of that and all is written anew. A deleted variable keeps its column, fixed at 0.

use crate::model::{add_column, push_sides, shuffled, ConstrData, Model, VarData};
use discopt_core::expr::{
    ConstraintRepr, ExprArena, ExprId, ModelRepr, ObjectiveSense, VarInfo, VarType,
};
use std::collections::{BTreeMap, BTreeSet};

/// A part of a model, by slot.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Part {
    Variable(usize),
    /// Only the sides of a constraint.
    Sides(usize),
    Constraint(usize),
    Objective,
    All,
}

/// A working copy, and where each part of the model is in it.
#[derive(Debug)]
pub(crate) struct Kept {
    model: ModelRepr,
    places: Places,
}

#[derive(Debug, Default)]
pub(crate) struct Places {
    /// The slot of each column.
    pub(crate) columns: Vec<usize>,
    /// The column of each slot, `usize::MAX` where there is none.
    pub(crate) column: Vec<usize>,
    /// The node of each slot's variable.
    pub(crate) node: Vec<Option<ExprId>>,
    /// The slots of the constraints, in the order of their rows.
    pub(crate) order: Vec<usize>,
    /// The body of each constraint and the number of its rows, by slot.
    pub(crate) rows: Vec<Option<(ExprId, usize)>>,
    /// The seed of the order.
    seed: u64,
    /// Nodes when all was last written.
    written: usize,
    variables: BTreeSet<usize>,
    /// Whether the body changed too.
    constraints: BTreeMap<usize, bool>,
    objective: bool,
}

impl Kept {
    /// The working copy of `model`: `last`, which knows what changed since, or a new one.
    pub(crate) fn of(model: &Model, last: Option<Kept>) -> Kept {
        if let Some(mut kept) = last.filter(|k| k.places.seed == model.seed) {
            let p = &mut kept.places;
            let variables = std::mem::take(&mut p.variables);
            let constraints: Vec<_> = std::mem::take(&mut p.constraints).into_iter().collect();
            let objective = std::mem::take(&mut p.objective);
            kept.write(model, variables, constraints, objective);
            let dead = kept
                .places
                .columns
                .iter()
                .filter(|&&s| model.vars[s].is_none());
            let unread = kept.model.arena.len() > 2 * kept.places.written + 1000;
            if !unread && 4 * dead.count() <= kept.places.columns.len() {
                return kept;
            }
        }
        let mut kept = Kept {
            model: ModelRepr {
                arena: ExprArena::new(),
                objective: ExprId(0),
                objective_sense: ObjectiveSense::Minimize,
                constraints: Vec::new(),
                n_vars: 0,
                variables: Vec::new(),
            },
            places: Places {
                seed: model.seed,
                ..Places::default()
            },
        };
        let constraints = shuffled(model.constraints.len(), model.seed);
        let constraints = constraints.into_iter().map(|k| (k, true)).collect();
        let variables = shuffled(model.vars.len(), model.seed);
        kept.write(model, variables, constraints, true);
        kept.places.written = kept.model.arena.len();
        kept
    }

    pub(crate) fn split(self) -> (ModelRepr, Places) {
        (self.model, self.places)
    }

    pub(crate) fn join(model: ModelRepr, places: Places) -> Kept {
        Kept { model, places }
    }

    /// Note that `part` is to be written.
    pub(crate) fn touch(&mut self, part: Part) {
        let p = &mut self.places;
        match part {
            Part::Variable(slot) => {
                p.variables.insert(slot);
            }
            Part::Sides(slot) => {
                p.constraints.entry(slot).or_insert(false);
            }
            Part::Constraint(slot) => {
                p.constraints.insert(slot, true);
            }
            Part::Objective => p.objective = true,
            Part::All => unreachable!("such a copy is dropped"),
        }
    }

    /// Write the given parts as `model` has them now. New ones go to the end, in the
    /// order given.
    fn write(
        &mut self,
        model: &Model,
        variables: impl IntoIterator<Item = usize>,
        constraints: Vec<(usize, bool)>,
        objective: bool,
    ) {
        let (repr, p) = (&mut self.model, &mut self.places);
        p.column.resize(model.vars.len(), usize::MAX);
        p.node.resize(model.vars.len(), None);
        for slot in variables {
            let data = model.vars[slot];
            if let Some(v) = repr.variables.get_mut(p.column[slot]) {
                write_variable(v, data);
            } else if let Some(data) = data {
                p.column[slot] = p.columns.len();
                p.columns.push(slot);
                let name = match model.names.get(&slot) {
                    Some(name) => name.clone(),
                    None => format!("x{slot}"),
                };
                let id = add_column(&mut repr.arena, &mut repr.variables, name, data);
                p.node[slot] = Some(id);
            }
        }
        repr.n_vars = repr.variables.len();
        repr.objective_sense = model.sense;
        if objective {
            repr.objective = model.objective.lower(&mut repr.arena, &p.node);
        }
        if constraints.is_empty() {
            return;
        }

        p.rows.resize(model.constraints.len(), None);
        let mut changed: BTreeMap<usize, Vec<ConstraintRepr>> = BTreeMap::new();
        let mut new = Vec::new();
        let mut had = vec![0; p.order.len()];
        for (count, &slot) in had.iter_mut().zip(&p.order) {
            *count = p.rows[slot].map_or(0, |r| r.1);
        }
        for (slot, body_too) in constraints {
            let mut rows = Vec::new();
            let old = p.rows[slot];
            // The others are rows only in the lowered model.
            p.rows[slot] = match &model.constraints[slot] {
                Some(ConstrData::Row(body, lower, upper)) => {
                    let id = match old {
                        Some((id, _)) if !body_too => id,
                        _ => body.lower(&mut repr.arena, &p.node),
                    };
                    let name = match model.row_names.get(&slot) {
                        Some(name) => name.clone(),
                        None => format!("c{slot}"),
                    };
                    push_sides(&mut rows, id, *lower, *upper, &name);
                    Some((id, rows.len()))
                }
                _ => None,
            };
            if old.is_none() && p.rows[slot].is_some() {
                new.push(slot);
            }
            changed.insert(slot, rows);
        }
        let mut last = std::mem::take(&mut repr.constraints).into_iter();
        for (count, slot) in had.into_iter().zip(&p.order) {
            let kept = last.by_ref().take(count);
            match changed.remove(slot) {
                None => repr.constraints.extend(kept),
                Some(rows) => {
                    kept.for_each(drop);
                    repr.constraints.extend(rows);
                }
            }
        }
        p.order.retain(|&slot| p.rows[slot].is_some());
        for slot in new {
            let rows = changed.remove(&slot).expect("written above");
            repr.constraints.extend(rows);
            p.order.push(slot);
        }
    }
}

fn write_variable(v: &mut VarInfo, data: Option<VarData>) {
    let gone = VarData {
        kind: VarType::Continuous,
        lower: 0.0,
        upper: 0.0,
    };
    let data = data.unwrap_or(gone);
    v.var_type = data.kind;
    (v.lb[0], v.ub[0]) = (data.lower, data.upper);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Constr, Expr, SolveStatus, Var};

    /// Numbers from 0 up to `n`, by an xorshift.
    struct Dice(u64);
    impl Dice {
        fn up_to(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
        fn number(&mut self) -> f64 {
            self.up_to(9) as f64 - 4.0
        }
    }

    type Row = (Option<String>, String, f64, f64);

    /// What a copy says, apart from order and columns that stand for nothing.
    fn meaning(kept: &Kept, model: &Model) -> (Vec<String>, Vec<Row>, f64) {
        let (m, p) = (&kept.model, &kept.places);
        assert_eq!(m.n_vars, p.columns.len());
        let x: Vec<f64> = (p.columns.iter())
            .map(|&s| model.vars[s].map_or(0.0, |_| 0.3 + 0.17 * s as f64))
            .collect();
        let mut variables: Vec<String> = (m.variables.iter().zip(&p.columns))
            .filter(|(_, &s)| model.vars[s].is_some())
            .map(|(v, _)| format!("{} {:?} {:?} {:?}", v.name, v.var_type, v.lb, v.ub))
            .collect();
        variables.sort();
        let mut rows: Vec<Row> = (m.constraints.iter())
            .map(|c| {
                let body = m.arena.evaluate(c.body, &x);
                (c.name.clone(), format!("{:?}", c.sense), c.rhs, body)
            })
            .collect();
        rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let objective = m.arena.evaluate(m.objective, &x);
        (variables, rows, objective)
    }

    fn body(dice: &mut Dice, vars: &[Var], nonlinear: bool) -> Expr {
        let mut e: Expr = (0..3)
            .map(|_| dice.number() * vars[dice.up_to(vars.len())])
            .sum();
        if nonlinear && dice.up_to(2) == 0 {
            let (a, b) = (dice.up_to(vars.len()), dice.up_to(vars.len()));
            e += vars[a] * vars[b] + 0.1 * vars[a].exp();
        }
        e
    }

    /// Models of integers under random edits of every kind: each solve finds in the kept
    /// copy what a new one says, and gives the answer of a model without one.
    #[test]
    fn a_kept_copy_follows_every_edit() {
        let (mut solves, mut patched, mut proven) = (0, 0, 0);
        for case in 0..24u64 {
            let mut dice = Dice(0x9e37_79b9_7f4a_7c15 ^ (case + 1));
            let nonlinear = case % 2 == 1;
            let mut m = Model::new();
            m.seed = case % 3;
            let add = |m: &mut Model| m.add_var(VarType::Integer, -2.0, 2.0).unwrap();
            let mut vars: Vec<Var> = (0..5).map(|_| add(&mut m)).collect();
            let mut rows: Vec<Constr> = Vec::new();
            for step in 0..60 {
                let v = dice.up_to(vars.len());
                let k = dice.up_to(rows.len().max(1));
                let side = dice.number();
                let (low, high) = match dice.up_to(3) {
                    0 => (side - 3.0, side + 3.0),
                    1 => (f64::NEG_INFINITY, side + 3.0),
                    _ => (side - 3.0, f64::INFINITY),
                };
                match dice.up_to(10) {
                    0 => vars.push(add(&mut m)),
                    1 if vars.len() > 3 => {
                        if m.delete_var(vars[v]).is_ok() {
                            vars.remove(v);
                        }
                    }
                    2 | 3 => {
                        let e = body(&mut dice, &vars, nonlinear);
                        rows.push(m.add_constraint(low, e, high).unwrap());
                    }
                    4 if rows.len() > 2 => m.delete_constraint(rows.swap_remove(k)).unwrap(),
                    5 if !rows.is_empty() => m.set_sides(rows[k], low, high).unwrap(),
                    6 if !rows.is_empty() => {
                        let a = dice.number();
                        m.set_coefficient(rows[k], vars[v], a).unwrap()
                    }
                    7 => m.set_bounds(vars[v], -1.0, dice.up_to(3) as f64).unwrap(),
                    8 => {
                        let kinds = [VarType::Integer, VarType::Binary];
                        m.set_type(vars[v], kinds[dice.up_to(2)]).unwrap()
                    }
                    _ if dice.up_to(3) == 0 => {
                        let e = body(&mut dice, &vars, nonlinear);
                        let senses = [ObjectiveSense::Minimize, ObjectiveSense::Maximize];
                        m.set_objective(senses[dice.up_to(2)], e).unwrap()
                    }
                    _ => {
                        let a = dice.number();
                        m.set_objective_coefficient(vars[v], a).unwrap()
                    }
                }
                if step % 4 != 3 {
                    continue;
                }
                let last = m.kept();
                let before = last.as_ref().map(|k| k.places.written);
                let kept = Kept::of(&m, last);
                let grown = kept.model.arena.len() != kept.places.written;
                patched += usize::from(before.is_some() && grown);
                let fresh = Kept::of(&m, None);
                assert_eq!(meaning(&kept, &m), meaning(&fresh, &m), "{case} {step}");
                if step % 12 == 11 {
                    let theirs = m.solve().unwrap();
                    *m.kept.lock().unwrap() = Some(kept);
                    let ours = m.solve().unwrap();
                    assert_eq!(ours.status, theirs.status, "{case} {step}");
                    if let (Some(a), Some(b)) = (ours.objective, theirs.objective) {
                        assert!((a - b).abs() <= 1e-3 * a.abs().max(1.0), "{a} {b}");
                    }
                    solves += 1;
                    proven += usize::from(ours.status == SolveStatus::Optimal);
                    assert!(m.kept.lock().unwrap().is_some());
                } else {
                    *m.kept.lock().unwrap() = Some(kept);
                }
            }
        }
        assert!(solves == 120 && patched > 150, "{solves} {patched}");
        assert!(proven > 60, "{proven}");
    }
}
