//! Rows that a caller writes at the nodes of a solve (#2610): the `cut_callback` of Python.
//!
//! The caller has a point that a node's relaxation is optimal at, and says which rows it
//! breaks that every solution of the model keeps. The search adds them to its relaxation. They
//! hold everywhere, so the bound stays one.
//!
//! A search may run on another form of the model, so the point, the box and the rows go through
//! what each rewriting said of its columns ([`crate::debug::stands_for`]). Of a form that nobody
//! said that of, as of a part of the model that only helps to find a point, the caller is not
//! asked: a row of the model need not hold there. A row that holds at every solution of the
//! model holds at one that is best, and each form has the best value at the columns of one such
//! solution, its mirror image maybe. That one is not cut off.

use crate::bnb::convex_terms::{ColMap, NONE};
use crate::bnb::milp_driver::HookedNode;
use crate::bnb::spatial_kernel::FixedRow;
use crate::debug::{scaled, way_of_columns, OfBound};
use crate::expr::ModelRepr;
use crate::lp::gomory::GomoryCut;
use std::cell::RefCell;
use std::sync::Arc;

/// How often a search asks at its first node, and at any other, as long as rows come back.
pub const ROOT_ROUNDS: usize = 30;
/// See [`ROOT_ROUNDS`].
pub const NODE_ROUNDS: usize = 3;
/// It ends at the first node where the value of the relaxation has risen by less than
/// [`LEAST_GAIN`] (relative) for this many rounds.
pub const IDLE_ROUNDS: usize = 5;
/// See [`IDLE_ROUNDS`].
pub const LEAST_GAIN: f64 = 1e-6;

/// Where a search asks, in the columns and the units of the model as given.
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    /// The optimal point of the node's relaxation with the rows so far.
    pub x: Vec<f64>,
    /// Lower bounds of the node's box, `-inf` for none.
    pub lower: Vec<f64>,
    /// Upper bounds, `inf` for none.
    pub upper: Vec<f64>,
    /// What the relaxation says of the model's best value on that box, if anything.
    pub bound: Option<f64>,
    /// The node's number in its search, from 0.
    pub node: usize,
}

/// Writes rows.
pub trait Cutter: Send + Sync {
    /// A search begins that will ask, and numbers its nodes from 0.
    fn begins(&self) {}

    /// Rows that every solution of the model keeps and `place.x` breaks.
    fn rows(&self, place: &Place) -> Vec<FixedRow>;
}

thread_local! {
    static CUTTER: RefCell<Option<Arc<dyn Cutter>>> = const { RefCell::new(None) };
}

/// Ends what [`cut_by`] began.
#[must_use = "it is asked only while this lives"]
pub struct Cutting(Option<Arc<dyn Cutter>>);

/// Have the searches that start on this thread from now on ask `cutter`, or no one.
pub fn cut_by(cutter: Option<Arc<dyn Cutter>>) -> Cutting {
    Cutting(CUTTER.replace(cutter))
}

impl Drop for Cutting {
    fn drop(&mut self) {
        CUTTER.set(self.0.take());
    }
}

/// Whether the searches of this thread have someone to ask.
pub fn is_on() -> bool {
    CUTTER.with_borrow(Option::is_some)
}

/// Asks the caller for a search of one form of the model.
#[derive(Clone)]
pub struct Asking {
    cutter: Arc<dyn Cutter>,
    /// The columns of the model as given, from those of the form.
    from: Arc<[ColMap]>,
    /// What a bound of the form proves, one step after the other.
    bounds: Vec<OfBound>,
    /// The form's value is `sign * (own value + offset)`.
    sign: f64,
    offset: f64,
}

impl Asking {
    /// `None` where there is no one to ask, or `form` is not known to stand for the model.
    pub fn of(form: &ModelRepr) -> Option<Asking> {
        let cutter = CUTTER.with_borrow(Clone::clone)?;
        let (from, bounds) = way_of_columns(form)?;
        cutter.begins();
        Some(Asking {
            cutter,
            from: from.into(),
            bounds,
            sign: 1.0,
            offset: 0.0,
        })
    }

    /// For a search that minimises: `v` there is `sign * (v + offset)` for its model.
    pub fn valued(mut self, sign: f64, offset: f64) -> Asking {
        (self.sign, self.offset) = (sign, offset);
        self
    }

    /// Rows that hold at every solution and that `x` breaks, in the columns of the form, which
    /// come first in `x`, `lower` and `upper`. `bound` is the search's own, `-inf` for none.
    pub fn rows(
        &self,
        x: &[f64],
        (lower, upper): (&[f64], &[f64]),
        bound: f64,
        node: usize,
    ) -> Vec<FixedRow> {
        let at = |c: &ColMap, v: &[f64]| match c.col {
            NONE => c.off,
            col => scaled(c, v[col]),
        };
        let (lower, upper) = (self.from.iter())
            .map(|c| match c.scale < 0.0 && c.col != NONE {
                true => (at(c, upper), at(c, lower)),
                false => (at(c, lower), at(c, upper)),
            })
            .unzip();
        let own = self.sign * (bound + self.offset);
        let place = Place {
            x: self.from.iter().map(|c| at(c, x)).collect(),
            lower,
            upper,
            bound: (bound.abs() < 1e20)
                .then(|| self.bounds.iter().fold(own, |b, of| of(b)))
                .filter(|b| b.is_finite()),
            node,
        };
        let rows = self.cutter.rows(&place);
        rows.iter().filter_map(|r| self.of_the_form(r)).collect()
    }

    /// [`Self::rows`] for [`MilpNodeHook::more_rows`](crate::bnb::milp_driver::MilpNodeHook).
    pub fn at_milp_node(&self, x: &[f64], at: &HookedNode<'_>) -> Vec<GomoryCut> {
        let most = if at.is_root { ROOT_ROUNDS } else { NODE_ROUNDS };
        if at.round >= most || crate::clock::raised() {
            return Vec::new();
        }
        let rows = self.rows(x, (at.lower, at.upper), at.bound, at.number);
        rows.iter().map(|row| as_cut(row, x.len())).collect()
    }

    /// A row of the model in the columns of the form. `None` for one without a term there.
    fn of_the_form(&self, row: &FixedRow) -> Option<FixedRow> {
        let mut terms: Vec<(usize, f64)> = Vec::with_capacity(row.cols.len());
        let mut rhs = row.rhs;
        for (&j, &a) in row.cols.iter().zip(&row.coeffs) {
            let c = self.from[j];
            rhs -= a * c.off;
            if c.col != NONE {
                terms.push((c.col, a * c.scale));
            }
        }
        terms.sort_unstable_by_key(|t| t.0);
        terms.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 += b.1;
            }
            same
        });
        terms.retain(|t| t.1 != 0.0);
        let (cols, coeffs): (Vec<_>, Vec<_>) = terms.into_iter().unzip();
        let sound = !cols.is_empty() && rhs.is_finite() && coeffs.iter().all(|a| a.is_finite());
        sound.then_some(FixedRow { cols, coeffs, rhs })
    }
}

/// `row` over `n` columns, for the MILP engine.
fn as_cut(row: &FixedRow, n: usize) -> GomoryCut {
    let mut coeffs = vec![0.0; n];
    row.cols
        .iter()
        .zip(&row.coeffs)
        .for_each(|(&j, a)| coeffs[j] = -a);
    let rhs = -row.rhs;
    GomoryCut { coeffs, rhs }
}

/// Whether to go on at a node after a round that took the value of its relaxation from `before`
/// to `after`; `idle` counts the rounds in a row that gave little.
pub(crate) fn pays(before: f64, after: f64, idle: &mut usize) -> bool {
    match after - before > LEAST_GAIN * after.abs().max(1.0) {
        true => *idle = 0,
        false => *idle += 1,
    }
    *idle < IDLE_ROUNDS
}
