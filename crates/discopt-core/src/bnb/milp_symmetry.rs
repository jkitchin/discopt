//! Formulation symmetry of a MILP and static lexicographic-leader rows
//! (`DISCOPT_MILP_SYM_LEX`).
//!
//! Independent implementation (no translated code). The methods are the standard ones:
//! colour refinement of the coefficient graph, individualisation to propose
//! automorphisms (McKay & Piperno 2014, `mckay2014practical`), and symmetry-breaking
//! lexicographic-leader constraints (Crawford et al. 1996, `crawford1996symmetry`;
//! Margot 2010, `margot2010symmetry`, for the MILP setting; Pfetsch & Rehn 2019,
//! `pfetsch2019computational`, for their use in a MIP solver).
//!
//! # What is claimed, and why it is sound
//!
//! The input is the driver's working form `A [x; s] = b`, columns `0..ns` structural
//! and `ns..n` slacks, bounds `l <= [x; s] <= u`, cost `c`, integrality `is_int`.
//!
//! * A permutation `pi` of the columns is a **formulation automorphism** when it maps
//!   each column to one with the same integrality, bounds, cost and structural/slack
//!   kind, and maps the multiset of rows onto itself (each row's image, as a set of
//!   `(pi(col), coef)` with the same `b`, is a row, with multiplicities). Every
//!   candidate is checked exactly against those conditions ([`verify`]); colour
//!   refinement only *proposes* candidates, so a hash collision or a wrong guess costs
//!   a rejected candidate, never a wrong reduction. Only automorphisms verified on the
//!   model being solved are used.
//! * An automorphism maps feasible points to feasible points of equal cost, so the
//!   group `G` they generate does too. Fix ONE order of the structural columns
//!   ([`Symmetry::order`]: column index, or the one the orbitopes rest on,
//!   [`Symmetry::align_order`]). Every `G`-orbit of feasible points contains
//!   its lexicographic maximum `x*` in that order, and `x* >=_lex gamma(x*)` for every
//!   `gamma` in `G`, where `gamma(x)_j = x_{pi(j)}`. Positions `pi(j) = j` compare
//!   equal, and `x >=_lex y` implies the same on any prefix of the moved positions.
//!   Because every row uses the same order, the rows are jointly satisfied by `x*`:
//!   they remove points, never an orbit (`assert_common_order`).
//! * A prefix of bounded integer positions `p_1 < ... < p_k` is encoded as
//!   `sum_t w_t (x_{p_t} - x_{pi(p_t)}) >= 0` with `w_t = prod_{t' > t} r_{t'}`,
//!   `r = floor(u) - ceil(l) + 1` (an integer, so all weights are integers below
//!   [`WEIGHT_CAP`] and the row's activity is exact in `f64`). If the prefixes differ first at `t`, the left side is at least
//!   `w_t - sum_{t' > t} w_{t'} (r_{t'} - 1) = 1 > 0` (telescoping); if they are
//!   equal it is `0`. So the row is exactly non-strict lex on the prefix. The prefix
//!   stops before the first moved continuous or unbounded column and before the
//!   weight product would exceed [`WEIGHT_CAP`]; a shorter prefix is still valid.
//!
//! The rows rest on the invariance of the whole model: any infeasibility proof that
//! uses one has the whole model as its support (closure under the permutations
//! used). [`Symmetry::generators`] records them for that closure.

use crate::lp::highs_cutgen::orbitope::{Orbitope, Orbitopes};
use crate::lp::highs_cutgen::sym_dynamic::DynamicLex;
use crate::lp::highs_cutgen::sym_orbital::OrbitalReduction;
use crate::lp::highs_cutgen::sym_orbitopal::DynamicOrbitopes;
use crate::lp::simplex::sparse::SparseCols;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

/// The largest product of column ranges a lex row's weights may reach. Kept small:
/// the weights are LP coefficients (measured on no-ip-65059, HiGHS on the
/// augmented model: 2088 nodes at 1e6, 1713 at 1e3, 2418 at 1e2).
pub const WEIGHT_CAP: f64 = 1e3;

/// Bounds at or beyond this magnitude are infinite (the driver's sentinel).
const INF: f64 = 1e20;

/// `DISCOPT_MILP_SYM_LEX`: append verified symmetry's lexicographic-leader rows to
/// the top-level MILP before the search. Default OFF; garbage refused.
/// Kept as a documented opt-out (owner decision 2026-11-26), not the default: on the
/// 2026-11-25 §5 panel the static bundle (`SYM_LEX` + `ORBITOPE`) was sound but
/// harmful against `MILP_CONFLICT` alone (`docs/dev/flag-retirement-audit.md`). What
/// would make it the default: a panel against today's defaults that passes bar 2.
pub fn sym_lex_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_SYM_LEX") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!("DISCOPT_MILP_SYM_LEX={other:?} is not recognized (expected 1 or 0)"),
        },
    }
}

/// `DISCOPT_MILP_SYM_IMPLIED_INT`: symmetry detection sees presolve-implied integer
/// columns (`MilpOptions::implied_int_cols`) as integers, as HiGHS's does (its
/// orbitopes take any non-continuous 0/1 column, `kImplicitInteger` included). Without
/// it a generator that moves an implied-integer column is no orbitope generator, and an
/// orbitope whose columns carry implied-integer entries is never formed.
///
/// Sound: the search already restricts these columns to integers (branching, node
/// integrality, propagation), a restriction presolve proved keeps an optimum, so the
/// problem it searches is the one with them integer, and an automorphism verified on
/// that problem (integrality is one of the colours) maps its feasible points to
/// feasible points of equal cost.
///
/// Measured 2026-12-20 on graphpart_clique-30 (#2674): presolve marks the 1,305 edge
/// columns implied integer; without the flag the part-swap generators move 870
/// non-integer columns each and no orbitope forms; HiGHS 1.16.1 finds the same 3
/// generators and certifies in 7.9 s. Bound-changing. Default ON since 2026-12-21 (graduated with the #2674 bundle, performance-plan section 193); `=0` opts out.
/// Garbage is refused.
pub fn sym_implied_int_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_SYM_IMPLIED_INT") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_MILP_SYM_IMPLIED_INT={other:?} is not recognized (expected 1 or 0)")
            }
        },
    })
}

/// `DISCOPT_MILP_ORBITOPE`: propagate the column-lex order of full integer orbitopes
/// built from verified automorphisms (see [`crate::lp::highs_cutgen::orbitope`]), in one
/// static column order. Bound-changing. This is the explicit setting, garbage refused:
/// `=1` forces the static order on every model (the branching-order methods then stand
/// aside), `=0` forbids it. Left unset, the model decides
/// ([`static_orbitope_first`]): the static order where an orbitope forms and there is an
/// objective, the branching-order pair `DISCOPT_MILP_ORBITOPAL` and
/// `DISCOPT_MILP_SYM_ORBITAL` everywhere else.
pub fn orbitope_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = ORBITOPE_TEST.with(|c| c.get()) {
        return v;
    }
    match std::env::var("DISCOPT_MILP_ORBITOPE") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!("DISCOPT_MILP_ORBITOPE={other:?} is not recognized (expected 1 or 0)"),
        },
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only override of [`orbitope_enabled`] (per thread).
    pub(crate) static ORBITOPE_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether the model decides between the static orbitope and the branching-order
/// methods (#2720): neither kind was asked for (or refused) by name, and the model has an
/// objective over its `ns` structural columns. The static order is then used when a
/// verified orbitope forms, and the branching-order methods otherwise.
///
/// Neither kind wins everywhere. With an objective and an orbitope, the static order is
/// far stronger (`graphpart_clique-30`, 30 s: certified at 495 against bound 206;
/// `graphpart_clique-40`: bound 328 against 65). Without an orbitope it has nothing to
/// propagate, and switching the others off for it left verified symmetry unused (a
/// `hole10` IIS probe: 16 generators, 0 orbitopes, undecided after 45,502 nodes; orbital
/// reduction proves it in 7,974). In a zero-objective search any point ends the solve,
/// and one imposed representative per orbit hides the others (40 `hole10` probes: 10,469
/// nodes against 984).
pub fn static_orbitope_first(ns: usize, c: &[f64]) -> bool {
    let named = [
        "DISCOPT_MILP_ORBITOPE",
        "DISCOPT_MILP_SYM_LEX",
        "DISCOPT_MILP_SYM_DYNAMIC",
        SYM_ORBITAL_VAR,
        ORBITOPAL_VAR,
    ];
    #[cfg(test)]
    if ORBITOPE_TEST.with(|c| c.get()).is_some() {
        return false;
    }
    !named.iter().any(|v| set_explicitly(v)) && c[..ns].iter().any(|&v| v != 0.0)
}

/// The parsed value of `DISCOPT_MILP_SYM_DYNAMIC` (default OFF; garbage refused).
fn sym_dynamic_requested() -> bool {
    match std::env::var("DISCOPT_MILP_SYM_DYNAMIC") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_MILP_SYM_DYNAMIC={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// `DISCOPT_MILP_SYM_DYNAMIC`: dynamic lexicographic reduction in the search's
/// branching order over verified automorphisms (see
/// [`crate::lp::highs_cutgen::sym_dynamic`]). Default OFF (bound-changing, §5 panel
/// owed). Panics on an unrecognized value, and when combined with
/// `DISCOPT_MILP_SYM_LEX` or `DISCOPT_MILP_ORBITOPE`: those keep the lex maximum in
/// one static column order, and keeping lex maxima in two different orders can remove
/// every representative of an orbit. Neither is silently preferred.
pub fn sym_dynamic_enabled() -> bool {
    let on = sym_dynamic_requested();
    if on {
        assert!(
            !sym_lex_enabled() && !orbitope_enabled(),
            "DISCOPT_MILP_SYM_DYNAMIC cannot be combined with DISCOPT_MILP_SYM_LEX or \
             DISCOPT_MILP_ORBITOPE: they keep lex maxima in different column orders, \
             which together can remove every solution of an orbit. Set only one."
        );
    }
    on
}

const SYM_ORBITAL_VAR: &str = "DISCOPT_MILP_SYM_ORBITAL";
const ORBITOPAL_VAR: &str = "DISCOPT_MILP_ORBITOPAL";

/// Whether the variable `name` has a value in the environment, whatever it is: a gate
/// uses it to tell an explicit request from its default. An empty value is the default.
fn set_explicitly(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

/// The parsed value of `DISCOPT_MILP_SYM_ORBITAL` (default ON; garbage refused).
fn sym_orbital_requested() -> bool {
    match std::env::var("DISCOPT_MILP_SYM_ORBITAL") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => {
                panic!("DISCOPT_MILP_SYM_ORBITAL={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// `DISCOPT_MILP_SYM_ORBITAL` (default ON since 2026-12-06; `=0` opts out): orbital
/// reduction (orbital branching and orbital fixing) in the search's branching order, over the same verified
/// automorphisms (`lp::highs_cutgen::sym_orbital`). Compatible with
/// `DISCOPT_MILP_SYM_DYNAMIC` (both keep representatives in the branching order);
/// refuses loudly when combined with the static-order methods `DISCOPT_MILP_SYM_LEX`
/// or `DISCOPT_MILP_ORBITOPE` when set explicitly; left unset, it stands aside for
/// them. HiGHS runs orbital fixing by default. MIPLIB-38 panel (R arm, 3 rounds, 20 s,
/// with `DISCOPT_MILP_ORBITOPAL`): cert-clean, certified 102 -> 102, wall 649 -> 624 s,
/// neos-911970 bound 52.51 -> 54.70 and incumbent 55.62 -> 54.76 (the optimum).
pub fn sym_orbital_enabled() -> bool {
    let explicit = set_explicitly(SYM_ORBITAL_VAR);
    let on = sym_orbital_requested();
    // Default ON (graduated 2026-12-06): left unset, it stands aside, instead of
    // refusing, when a static-order method was asked for explicitly.
    if on && !explicit && (sym_lex_enabled() || orbitope_enabled()) {
        return false;
    }
    if on {
        assert!(
            !sym_lex_enabled() && !orbitope_enabled(),
            "DISCOPT_MILP_SYM_ORBITAL cannot be combined with DISCOPT_MILP_SYM_LEX or \
             DISCOPT_MILP_ORBITOPE: orbital reduction keeps representatives in the \
             branching order, the static methods in one fixed column order, and the two \
             together can remove every solution of an orbit. Set only one."
        );
    }
    on
}

/// `DISCOPT_MILP_SYM_ORBITAL_CLOSURE` (#2674; default ON since 2026-12-21, graduated
/// with the #2674 bundle, performance-plan section 193; `=0` opts out): orbital
/// reduction over every element of the group its generators generate, when that group
/// is small
/// (`OrbitalReduction::with_group_closure`), not over the generators alone. Its
/// stabilizer test keeps or drops one map at a time, so a branching on a column every
/// generator moves leaves it nothing to use. Bound-changing (more reductions). Entry
/// (graphpart_clique-30, Rust engine, with `DISCOPT_HIGHS_SYM_SB_CHILDREN`): 30 s
/// bound 211 -> 313, incumbent 539 -> 495 (optimal); certified in 37 s (1,872 nodes)
/// against bound 433 after 90 s without it. HiGHS (8 s) uses generators alone but
/// happened to branch first on a column one generator fixes.
pub fn orbital_closure_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_SYM_ORBITAL_CLOSURE") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!(
                "DISCOPT_MILP_SYM_ORBITAL_CLOSURE={other:?} is not recognized (expected 1 or 0)"
            ),
        },
    })
}

/// The parsed value of `DISCOPT_MILP_ORBITOPAL` (default ON; garbage refused).
fn orbitopal_requested() -> bool {
    match std::env::var("DISCOPT_MILP_ORBITOPAL") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => {
                panic!("DISCOPT_MILP_ORBITOPAL={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// `DISCOPT_MILP_ORBITOPAL` (default ON since 2026-12-06; `=0` opts out): dynamic
/// orbitopal fixing of the verified full integer orbitopes, with rows in the search's branching order
/// (`lp::highs_cutgen::sym_orbitopal`). Combines with `DISCOPT_MILP_SYM_DYNAMIC` and
/// `DISCOPT_MILP_SYM_ORBITAL`, which then get only the generators that move no
/// orbitope entry; refuses loudly when combined with the static-order methods
/// `DISCOPT_MILP_SYM_LEX` or `DISCOPT_MILP_ORBITOPE` when set explicitly; left unset,
/// it stands aside for them. HiGHS runs orbitope handling by default; graduated on the
/// same panel as `DISCOPT_MILP_SYM_ORBITAL`.
pub fn orbitopal_enabled() -> bool {
    let explicit = set_explicitly(ORBITOPAL_VAR);
    let on = orbitopal_requested();
    // Default ON (graduated 2026-12-06): left unset, it stands aside, instead of
    // refusing, when a static-order method was asked for explicitly.
    if on && !explicit && (sym_lex_enabled() || orbitope_enabled()) {
        return false;
    }
    if on {
        assert!(
            !sym_lex_enabled() && !orbitope_enabled(),
            "DISCOPT_MILP_ORBITOPAL cannot be combined with DISCOPT_MILP_SYM_LEX or \
             DISCOPT_MILP_ORBITOPE: dynamic orbitopal fixing orders the rows by \
             branching, the static methods use one fixed order, and the two together \
             can remove every solution of an orbit. Set only one."
        );
    }
    on
}

/// One lexicographic-leader row `sum coef_j x_j >= 0` over structural columns.
#[derive(Debug, Clone, PartialEq)]
pub struct LexRow {
    /// The generator it was derived from (index into [`Symmetry::generators`]).
    pub generator: usize,
    /// The prefix of moved positions, in [`Symmetry::order`].
    pub positions: Vec<usize>,
    /// Nonzero coefficients, ascending column.
    pub coefs: Vec<(usize, f64)>,
}

/// Verified automorphisms and the rows derived from them.
#[derive(Debug, Clone, Default)]
pub struct Symmetry {
    /// The one structural-column order every row uses.
    pub order: Vec<usize>,
    /// Verified automorphisms, as column maps over all `n` columns.
    pub generators: Vec<Vec<usize>>,
    /// The lex-leader rows, one per generator whose first moved position encodes.
    pub rows: Vec<LexRow>,
    /// Candidates proposed and checked.
    pub tried: usize,
}

/// Which in-tree methods a [`SymSource`] builds.
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct SymWanted {
    pub dynamic: bool,
    pub orbital: bool,
    pub orbitopal: bool,
}

/// The in-tree symmetry methods of one model (see [`SymSource`]).
#[derive(Default)]
#[allow(missing_docs)]
pub struct SymMethods {
    pub dynamic: Option<Arc<DynamicLex>>,
    pub orbital: Option<Arc<OrbitalReduction>>,
    pub orbitopal: Option<Arc<DynamicOrbitopes>>,
}

impl SymMethods {
    /// Whether every method was derived on a model with `ns` structural columns and
    /// costs `c[..ns]`.
    pub fn matches(&self, ns: usize, c: &[f64]) -> bool {
        self.dynamic.as_ref().is_none_or(|l| l.matches(ns, c))
            && self.orbital.as_ref().is_none_or(|o| o.matches(ns, c))
            && self.orbitopal.as_ref().is_none_or(|o| o.matches(ns, c))
    }

    /// Whether no method has anything to work with.
    pub fn is_empty(&self) -> bool {
        self.dynamic.is_none() && self.orbital.is_none() && self.orbitopal.is_none()
    }
}

/// The model a deferred detection runs on, owned (the driver's working form).
struct OwnedForm {
    csc: SparseCols,
    m: usize,
    n: usize,
    ns: usize,
    c: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    b: Vec<f64>,
    is_int: Vec<bool>,
    implied: Vec<bool>,
}

/// A model's in-tree symmetry methods, detected on first use (#2720).
///
/// The branching-order methods do nothing before the node search starts, so a solve the
/// root closes need not pay for detection. Deferring it changes no search: detection
/// reads only the model stored here, which is the one the search was given.
pub struct SymSource {
    model: Mutex<Option<OwnedForm>>,
    want: SymWanted,
    /// The longest one detection may run, and the instant the solve's own time ends.
    budget: (std::time::Duration, Option<std::time::Instant>),
    /// A detection the driver already ran on `model` ([`SymSource::found`]).
    found: Mutex<Option<(Symmetry, Vec<Orbitope>)>>,
    ready: OnceLock<SymMethods>,
}

impl SymSource {
    /// Detection of `want` on the model `(csc, m, n, ns, [c, l, u, b], is_int)`, when
    /// first asked for. `implied` marks the integers the search never branches on.
    #[allow(clippy::too_many_arguments)]
    pub fn deferred(
        csc: SparseCols,
        m: usize,
        n: usize,
        ns: usize,
        [c, l, u, b]: [&[f64]; 4],
        [is_int, implied]: [Vec<bool>; 2],
        want: SymWanted,
        budget: (std::time::Duration, Option<std::time::Instant>),
    ) -> Arc<Self> {
        Arc::new(SymSource {
            model: Mutex::new(Some(OwnedForm {
                csc,
                m,
                n,
                ns,
                c: c.to_vec(),
                l: l.to_vec(),
                u: u.to_vec(),
                b: b.to_vec(),
                is_int,
                implied,
            })),
            want,
            budget,
            found: Mutex::new(None),
            ready: OnceLock::new(),
        })
    }

    /// The same source, holding what a detection on its model already found.
    pub fn found(self: Arc<Self>, s: Symmetry, orbs: Vec<Orbitope>) -> Arc<Self> {
        *self
            .found
            .lock()
            .expect("the symmetry lock is never held across a panic") = Some((s, orbs));
        self
    }

    /// The methods, running the detection the first time.
    pub fn methods(&self) -> &SymMethods {
        self.ready.get_or_init(|| {
            let model = self
                .model
                .lock()
                .expect("the symmetry model lock is never held across a panic")
                .take()
                .expect("the symmetry model is taken once");
            let mut deadline = std::time::Instant::now() + self.budget.0;
            if let Some(end) = self.budget.1 {
                deadline = deadline.min(end);
            }
            let found = self
                .found
                .lock()
                .expect("the symmetry lock is never held across a panic")
                .take();
            self.want.build(&model, deadline, found)
        })
    }
}

impl SymWanted {
    fn build(
        self,
        w: &OwnedForm,
        deadline: std::time::Instant,
        found: Option<(Symmetry, Vec<Orbitope>)>,
    ) -> SymMethods {
        let f = Form {
            csc: &w.csc,
            m: w.m,
            n: w.n,
            ns: w.ns,
            c: &w.c,
            l: &w.l,
            u: &w.u,
            b: &w.b,
            is_int: &w.is_int,
        };
        let (s, orbs) = found.unwrap_or_else(|| {
            let mut s = detect(&f, 1000, Some(deadline));
            let orbs = if self.orbitopal {
                orbitopes(&f, &mut s, &w.implied)
            } else {
                Vec::new()
            };
            (s, orbs)
        });
        use crate::profile::{incr, incr_by, Ctr};
        incr(Ctr::MilpSymDetections);
        incr_by(Ctr::MilpSymLexGenerators, s.generators.len() as u64);
        incr_by(Ctr::MilpSymLexTried, s.tried as u64);
        incr_by(Ctr::MilpOrbitopes, orbs.len() as u64);
        let reordered = orbs.iter().filter(|o| !o.in_index_order()).count();
        incr_by(Ctr::MilpOrbitopesReordered, reordered as u64);
        incr_by(
            Ctr::MilpOrbitopeColumns,
            orbs.iter().map(|o| o.cols.len()).sum::<usize>() as u64,
        );
        // With dynamic orbitopal fixing, the other methods get only the generators that
        // move no orbitope entry: the two groups then act on disjoint columns (sharing
        // the orbitope's swaps loses orbits; see the negative control in
        // `sym_orbitopal`).
        let mut member = vec![false; w.ns];
        for &j in orbs.iter().flat_map(|o| o.cols.iter().flatten()) {
            member[j] = true;
        }
        let rest: Vec<Vec<usize>> = s
            .generators
            .iter()
            .filter(|g| (0..w.ns).all(|j| g[j] == j || !member[j]))
            .cloned()
            .collect();
        if self.dynamic {
            incr_by(Ctr::MilpSymDynGenerators, rest.len() as u64);
        }
        if self.orbital {
            incr_by(Ctr::MilpSymOrbGenerators, rest.len() as u64);
        }
        let some = !rest.is_empty();
        SymMethods {
            orbitopal: (!orbs.is_empty())
                .then(|| DynamicOrbitopes::new(Orbitopes::new(orbs, w.ns, &w.c))),
            // The same verified generators; the search applies them in its own branching
            // order (no rows, no static order).
            dynamic: (self.dynamic && some).then(|| DynamicLex::new(&rest, w.ns, &w.c, &w.is_int)),
            orbital: (self.orbital && some).then(|| {
                if orbital_closure_enabled() {
                    OrbitalReduction::with_group_closure(&rest, w.ns, &w.c)
                } else {
                    OrbitalReduction::new(&rest, w.ns, &w.c)
                }
            }),
        }
    }
}

/// The model the detection reads (the driver's working form).
#[allow(missing_docs)]
pub struct Form<'a> {
    pub csc: &'a SparseCols,
    pub m: usize,
    pub n: usize,
    pub ns: usize,
    pub c: &'a [f64],
    pub l: &'a [f64],
    pub u: &'a [f64],
    pub b: &'a [f64],
    pub is_int: &'a [bool],
}

fn bits(v: f64) -> u64 {
    // -0.0 and 0.0 are the same coefficient; every infinite bound is the same.
    if v == 0.0 {
        0
    } else if v >= INF {
        f64::INFINITY.to_bits()
    } else if v <= -INF {
        f64::NEG_INFINITY.to_bits()
    } else {
        v.to_bits()
    }
}

fn h<T: Hash>(t: T) -> u64 {
    let mut s = DefaultHasher::new();
    t.hash(&mut s);
    s.finish()
}

/// The splitmix64 finaliser: a bijection of `u64` that mixes every input bit.
fn mix(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The new colour of a vertex: its own, and the multiset of its incident
/// `(coefficient, neighbour colour)` pairs as a sum of mixed terms, so the neighbours
/// need no sorting (#2720). A collision only merges two cells: the partition is a
/// guide, and `verify` checks every candidate exactly.
fn recolour(own: u64, adj: &[(usize, u64)], nbr: &[u64]) -> u64 {
    let sum = adj.iter().fold(0u64, |s, &(k, v)| {
        s.wrapping_add(mix(v.wrapping_add(nbr[k])))
    });
    mix(mix(own.wrapping_add(0x9e37_79b9_7f4a_7c15)) ^ sum)
}

/// A sparse matrix's nonzeros by row or by column: `(index, mixed coefficient)`.
struct Adjacency {
    start: Vec<usize>,
    entry: Vec<(usize, u64)>,
}

impl Adjacency {
    fn new(lists: impl Iterator<Item = Vec<(usize, u64)>>) -> Self {
        let (mut start, mut entry) = (vec![0], Vec::new());
        for list in lists {
            entry.extend(list.into_iter().map(|(k, v)| (k, mix(v))));
            start.push(entry.len());
        }
        Adjacency { start, entry }
    }

    fn recolour(&self, own: &[u64], nbr: &[u64]) -> Vec<u64> {
        own.iter()
            .enumerate()
            .map(|(i, &c)| recolour(c, &self.entry[self.start[i]..self.start[i + 1]], nbr))
            .collect()
    }
}

type ColKey = (bool, bool, u64, u64, u64);

struct Graph<'a> {
    f: &'a Form<'a>,
    /// CSR of the rows: `(col, coef bits)`.
    rows: Vec<Vec<(usize, u64)>>,
    /// The same nonzeros by row and by column, for [`Graph::refine`].
    by_row: Adjacency,
    by_col: Adjacency,
    colkey: Vec<ColKey>,
    /// Row signature (sorted `(col, coef)`, `b`) -> multiplicity.
    sigs: HashMap<(Vec<(usize, u64)>, u64), usize>,
    /// [`detect`]'s deadline, read by every refinement round (#2491).
    deadline: Option<std::time::Instant>,
}

/// The rounds count [`Graph::refine`] returns when the deadline stopped it short of a
/// fixpoint: its colours are then only a coarser partition, and the callers give up
/// (no generator from it). Sound either way -- `verify` checks every candidate exactly.
const REFINE_STOPPED: usize = usize::MAX;

impl<'a> Graph<'a> {
    fn new(f: &'a Form<'a>) -> Self {
        let mut rows = vec![Vec::new(); f.m];
        for j in 0..f.n {
            let (ri, vs) = f.csc.col(j);
            for (&i, &v) in ri.iter().zip(vs) {
                if v != 0.0 {
                    rows[i].push((j, bits(v)));
                }
            }
        }
        let colkey = (0..f.n)
            .map(|j| {
                (
                    j < f.ns,
                    f.is_int[j],
                    bits(f.l[j]),
                    bits(f.u[j]),
                    bits(f.c[j]),
                )
            })
            .collect();
        let mut sigs = HashMap::new();
        for (i, r) in rows.iter().enumerate() {
            let mut s = r.clone();
            s.sort_unstable();
            *sigs.entry((s, bits(f.b[i]))).or_insert(0) += 1;
        }
        let by_row = Adjacency::new(rows.iter().cloned());
        let by_col = Adjacency::new((0..f.n).map(|j| {
            let (ri, vs) = f.csc.col(j);
            ri.iter()
                .zip(vs)
                .filter(|(_, &v)| v != 0.0)
                .map(|(&i, &v)| (i, bits(v)))
                .collect()
        }));
        Graph {
            f,
            rows,
            by_row,
            by_col,
            colkey,
            sigs,
            deadline: None,
        }
    }

    /// Colour refinement to a fixpoint: `(column colours, row colours, rounds)`.
    fn refine(&self, mut cc: Vec<u64>, mut rc: Vec<u64>) -> (Vec<u64>, Vec<u64>, usize) {
        let mut ncls = usize::MAX;
        for it in 0..1000 {
            if self
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
            {
                return (cc, rc, REFINE_STOPPED);
            }
            let nr = self.by_row.recolour(&rc, &cc);
            let nc = self.by_col.recolour(&cc, &nr);
            let k = distinct(&nc) + distinct(&nr);
            cc = nc;
            rc = nr;
            if k == ncls {
                return (cc, rc, it);
            }
            ncls = k;
        }
        panic!("colour refinement did not reach a fixpoint in 1000 rounds");
    }

    /// Exact check: `pi` is a bijection preserving column attributes and the row
    /// multiset.
    fn verify(&self, pi: &[usize]) -> bool {
        let n = self.f.n;
        if pi.len() != n {
            return false;
        }
        let mut seen = vec![false; n];
        for &k in pi {
            if k >= n || seen[k] {
                return false;
            }
            seen[k] = true;
        }
        if (0..n).any(|j| self.colkey[j] != self.colkey[pi[j]]) {
            return false;
        }
        let mut need: HashMap<(Vec<(usize, u64)>, u64), usize> = HashMap::new();
        for (i, r) in self.rows.iter().enumerate() {
            let mut s: Vec<(usize, u64)> = r.iter().map(|&(j, v)| (pi[j], v)).collect();
            s.sort_unstable();
            let key = (s, bits(self.f.b[i]));
            let have = match self.sigs.get(&key) {
                Some(&c) => c,
                None => return false,
            };
            let e = need.entry(key).or_insert(0);
            *e += 1;
            if *e > have {
                return false;
            }
        }
        true
    }

    /// A candidate `pi` with `pi(v) = w`: individualise `v` in one copy of the base
    /// partition and `w` in the other, refine both, and pair the cells.
    fn find(&self, base: &(Vec<u64>, Vec<u64>, usize), v: usize, w: usize) -> Option<Vec<usize>> {
        let mut a = base.0.clone();
        a[v] = h(("individualised", a[v]));
        let mut b = base.0.clone();
        b[w] = h(("individualised", b[w]));
        let r1 = self.refine(a, base.1.clone());
        let r2 = self.refine(b, base.1.clone());
        if r1.2 != r2.2 || r1.2 == REFINE_STOPPED {
            return None;
        }
        let mut g1: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut g2: HashMap<u64, Vec<usize>> = HashMap::new();
        for j in 0..self.f.n {
            g1.entry(r1.0[j]).or_default().push(j);
            g2.entry(r2.0[j]).or_default().push(j);
        }
        if g1.len() != g2.len() {
            return None;
        }
        let mut pi = vec![usize::MAX; self.f.n];
        for (k, x) in &g1 {
            let y = g2.get(k)?;
            if x.len() != y.len() {
                return None;
            }
            // Common members stay; the rest pair in ascending order (a block swap comes
            // out as a transposition, not a shift).
            let iny: std::collections::HashSet<usize> = y.iter().copied().collect();
            let inx: std::collections::HashSet<usize> = x.iter().copied().collect();
            let xs: Vec<usize> = x.iter().copied().filter(|j| !iny.contains(j)).collect();
            let ys: Vec<usize> = y.iter().copied().filter(|j| !inx.contains(j)).collect();
            for &j in x.iter().filter(|j| iny.contains(j)) {
                pi[j] = j;
            }
            for (&p, &q) in xs.iter().zip(&ys) {
                pi[p] = q;
            }
        }
        if self.verify(&pi) {
            return Some(pi);
        }
        if deep_find_enabled() {
            return self.find_deep(base, v, w);
        }
        None
    }

    /// #2225: the pairing above after more individualisation. When one
    /// individualise-refine step leaves cells that the "common members stay, the rest
    /// ascend" pairing does not turn into an automorphism, keep individualising in
    /// lockstep, the first non-singleton cell (by colour) at a time, its smallest
    /// member in the first copy and, in the second, the same column when the matching
    /// cell holds it (so common columns stay fixed) or else its smallest member, until
    /// the pairing verifies or every cell is a singleton. Only a candidate: `verify`
    /// still decides, so a wrong choice loses a generator, never adds a false one.
    fn find_deep(
        &self,
        base: &(Vec<u64>, Vec<u64>, usize),
        v: usize,
        w: usize,
    ) -> Option<Vec<usize>> {
        let n = self.f.n;
        let mut a = base.0.clone();
        a[v] = h(("individualised", a[v]));
        let mut b = base.0.clone();
        b[w] = h(("individualised", b[w]));
        let (mut ra, mut rb) = (base.1.clone(), base.1.clone());
        for depth in 0..n {
            let r1 = self.refine(a, ra);
            let r2 = self.refine(b, rb);
            if r1.2 == REFINE_STOPPED || r2.2 == REFINE_STOPPED {
                return None;
            }
            let mut g1: HashMap<u64, Vec<usize>> = HashMap::new();
            let mut g2: HashMap<u64, Vec<usize>> = HashMap::new();
            for j in 0..n {
                g1.entry(r1.0[j]).or_default().push(j);
                g2.entry(r2.0[j]).or_default().push(j);
            }
            if g1.len() != g2.len() {
                return None;
            }
            let mut pi = vec![usize::MAX; n];
            let mut open: Option<(u64, usize, usize)> = None;
            for (k, x) in &g1 {
                let y = g2.get(k)?;
                if x.len() != y.len() {
                    return None;
                }
                let iny: std::collections::HashSet<usize> = y.iter().copied().collect();
                let inx: std::collections::HashSet<usize> = x.iter().copied().collect();
                let xs: Vec<usize> = x.iter().copied().filter(|j| !iny.contains(j)).collect();
                let ys: Vec<usize> = y.iter().copied().filter(|j| !inx.contains(j)).collect();
                for &j in x.iter().filter(|j| iny.contains(j)) {
                    pi[j] = j;
                }
                for (&p, &q) in xs.iter().zip(&ys) {
                    pi[p] = q;
                }
                if x.len() > 1 && open.is_none_or(|(c, _, _)| *k < c) {
                    let p = *x.iter().min().unwrap();
                    let q = if iny.contains(&p) {
                        p
                    } else {
                        *y.iter().min().unwrap()
                    };
                    open = Some((*k, p, q));
                }
            }
            crate::profile::incr(crate::profile::Ctr::MilpSymDeepSteps);
            if depth > 0 && self.verify(&pi) {
                crate::profile::incr(crate::profile::Ctr::MilpSymDeepFound);
                return Some(pi);
            }
            let (_, p, q) = open?;
            a = r1.0;
            b = r2.0;
            a[p] = h(("individualised", depth, a[p]));
            b[q] = h(("individualised", depth, b[q]));
            ra = r1.1;
            rb = r2.1;
        }
        None
    }
}

/// `DISCOPT_SYM_DEEP_FIND` (#2225; read once, garbage refused; **default ON** since
/// 2026-12-08, `=0` opts out): look for a generator past the first individualise-refine
/// step ([`Graph::find_deep`]).
///
/// Only the candidate changes: `verify` accepts a permutation only if it is an
/// automorphism of the model, with or without this. Measured on MIPcc27 IIS probes: a
/// vertex-cover probe 0 -> 1 generators of 9 tried and 134 -> 98 nodes; a `hole10`
/// probe 8 -> 16 of 16 (HiGHS finds 16); the vertex-cover instance's IIS completes in
/// the 120 s entry panel with it (2 of 2 runs, 88.7 and 95.0 s) and not without
/// (0 of 2). Section 5 panels, `=0` vs `=1`: MIPLIB-38 on the Rust engine at 30 s
/// interleaved, 33/33 certified in both, nodes (52,379) and optima identical on all 33
/// (it fired on `b-ball`, 7 -> 17 generators); in-repo corpus (74 `.nl`, 20 s), 0
/// problems, certified 60 = 60, 134 incumbent checks.
fn deep_find_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DISCOPT_SYM_DEEP_FIND") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_SYM_DEEP_FIND={other:?}: expected 0 or 1"),
        },
    })
}

fn distinct(v: &[u64]) -> usize {
    let mut s = v.to_vec();
    s.sort_unstable();
    s.dedup();
    s.len()
}

/// Detect verified automorphisms (at most `max_tries` candidates, stopping at
/// `deadline`) and derive the lex-leader rows.
pub fn detect(f: &Form<'_>, max_tries: usize, deadline: Option<std::time::Instant>) -> Symmetry {
    assert_eq!(f.is_int.len(), f.n);
    let mut sym = Symmetry {
        order: (0..f.ns).collect(),
        ..Default::default()
    };
    let past = || deadline.is_some_and(|d| std::time::Instant::now() >= d);
    if past() {
        return sym;
    }
    let mut g = Graph::new(f);
    g.deadline = deadline;
    let cc0: Vec<u64> = g.colkey.iter().map(h).collect();
    let rc0: Vec<u64> = (0..f.m).map(|i| h(("row", bits(f.b[i])))).collect();
    let base = g.refine(cc0, rc0);
    if base.2 == REFINE_STOPPED {
        // #2491: the base partition did not finish (measured: ~2.4 s of colour
        // refinement on a 107k-column MILP started after its time limit had passed).
        return sym;
    }
    let mut cells: HashMap<u64, Vec<usize>> = HashMap::new();
    for j in 0..f.ns {
        if f.is_int[j] {
            cells.entry(base.0[j]).or_default().push(j);
        }
    }
    let mut cells: Vec<Vec<usize>> = cells.into_values().filter(|c| c.len() > 1).collect();
    // Deterministic: largest cells first, ties by first column.
    cells.sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));
    'cells: for cell in &cells {
        for w in cell.windows(2) {
            if sym.tried >= max_tries || past() {
                break 'cells;
            }
            let (a, b) = (w[0], w[1]);
            if sym.generators.iter().any(|p| p[a] == b) {
                continue;
            }
            sym.tried += 1;
            if let Some(pi) = g.find(&base, a, b) {
                sym.generators.push(pi);
            }
        }
    }
    sym.derive_rows(f);
    sym
}

impl Symmetry {
    /// The lex-leader rows of every generator in [`Self::order`].
    fn derive_rows(&mut self, f: &Form<'_>) {
        self.rows = self
            .generators
            .iter()
            .enumerate()
            .filter_map(|(k, pi)| lex_row(f, &self.order, pi, k))
            .collect();
        assert_common_order(self);
    }

    /// Make the common column order the one `orbs` rest on, and derive the lex rows again
    /// in it: every orbitope's entries, row by row in chain order, then the other columns
    /// by index.
    ///
    /// In that order the first position where `x` and the swap of the adjacent columns
    /// `C_j`, `C_{j+1}` of an orbitope differ is `C_j[alpha]`, `alpha` the first row where
    /// `x_{C_j} != x_{C_{j+1}}`: the swap moves no other structural column, and the
    /// orbitopes are disjoint. So the orbit's lex maximum in this order satisfies every
    /// chain and every row, whatever the indices of the entries are.
    pub fn align_order(
        &mut self,
        f: &Form<'_>,
        orbs: &[crate::lp::highs_cutgen::orbitope::Orbitope],
    ) {
        let mut placed = vec![false; f.ns];
        let mut order = Vec::with_capacity(f.ns);
        for o in orbs {
            for r in 0..o.cols[0].len() {
                for c in &o.cols {
                    assert!(!placed[c[r]], "orbitope entries are distinct");
                    placed[c[r]] = true;
                    order.push(c[r]);
                }
            }
        }
        order.extend((0..f.ns).filter(|&j| !placed[j]));
        self.order = order;
        self.derive_rows(f);
    }
}

/// The lex-leader row of `pi` in `order` (see the module docs), or `None` when its
/// first moved position cannot be encoded.
fn lex_row(f: &Form<'_>, order: &[usize], pi: &[usize], generator: usize) -> Option<LexRow> {
    let mut positions = Vec::new();
    let mut weight = 1.0f64;
    for &j in order {
        if pi[j] == j {
            continue;
        }
        if !f.is_int[j] || f.l[j] <= -INF || f.u[j] >= INF {
            break;
        }
        // Integer range, so every weight is an integer below WEIGHT_CAP and the row's
        // activity is exact in f64: propagation on it (and an infeasible domain it
        // yields) involves no rounding.
        let r = f.u[j].floor() - f.l[j].ceil() + 1.0;
        if r < 1.0 || weight * r > WEIGHT_CAP {
            break;
        }
        positions.push(j);
        weight *= r;
    }
    if positions.is_empty() {
        return None;
    }
    let mut coef: HashMap<usize, f64> = HashMap::new();
    let mut w = 1.0f64;
    for &j in positions.iter().rev() {
        *coef.entry(j).or_insert(0.0) += w;
        *coef.entry(pi[j]).or_insert(0.0) -= w;
        w *= f.u[j].floor() - f.l[j].ceil() + 1.0;
    }
    let mut coefs: Vec<(usize, f64)> = coef.into_iter().filter(|&(_, v)| v != 0.0).collect();
    coefs.sort_unstable_by_key(|&(j, _)| j);
    (!coefs.is_empty()).then_some(LexRow {
        generator,
        positions,
        coefs,
    })
}

/// Every row's prefix is an increasing subsequence of the ONE common order: the
/// condition that makes the rows jointly valid (they all keep the same orbit
/// representative).
fn assert_common_order(sym: &Symmetry) {
    let rank: HashMap<usize, usize> = sym.order.iter().enumerate().map(|(k, &j)| (j, k)).collect();
    for r in &sym.rows {
        let ranks: Vec<usize> = r.positions.iter().map(|j| rank[j]).collect();
        assert!(
            ranks.windows(2).all(|w| w[0] < w[1]),
            "lex row of generator {} does not follow the common column order",
            r.generator
        );
    }
}

/// `DISCOPT_MILP_ORBITOPE_ANY_ORDER` (#2795; default ON, `=0` opts out, garbage refused):
/// find orbitopes whatever the order of the model's columns ([`orbitopes_any_order`]). The
/// opt-out is [`orbitopes_index_order`], which needs the column indices to ascend along
/// every orbitope row and column and so loses the orbitope when the same model is written
/// in another order. Measured on graphpart_clique-20: with its columns and rows permuted
/// it no longer certified in 28 s (0 of 3 seeds), against 1.0 s in the original order; now
/// 1.4 s on all three.
fn orbitope_any_order_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = ANY_ORDER_TEST.with(|c| c.get()) {
        return v;
    }
    match std::env::var("DISCOPT_MILP_ORBITOPE_ANY_ORDER") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => panic!(
                "DISCOPT_MILP_ORBITOPE_ANY_ORDER={other:?} is not recognized (expected 1 or 0)"
            ),
        },
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only override of [`orbitope_any_order_enabled`] (per thread).
    static ANY_ORDER_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The generators an orbitope can be built from: involutions whose moved structurals are
/// bounded integers.
fn swap_generators<'a>(f: &Form<'_>, sym: &'a Symmetry) -> Vec<&'a Vec<usize>> {
    let ns = f.ns;
    let ok_col = |j: usize| f.is_int[j] && f.l[j] > -INF && f.u[j] < INF;
    sym.generators
        .iter()
        .filter(|g| {
            (0..f.n).all(|j| g[g[j]] == j)
                && (0..ns).any(|j| g[j] != j)
                && (0..ns).all(|j| g[j] == j || (g[j] < ns && ok_col(j)))
        })
        .collect()
}

/// The model's full integer orbitopes, with `sym`'s common order and lex rows made to
/// agree with them: the conditions [`crate::lp::highs_cutgen::orbitope`] rests on. `late`
/// marks the structural columns the search never branches on ([`orbitopes_any_order`]).
pub fn orbitopes(
    f: &Form<'_>,
    sym: &mut Symmetry,
    late: &[bool],
) -> Vec<crate::lp::highs_cutgen::orbitope::Orbitope> {
    if !orbitope_any_order_enabled() {
        return orbitopes_index_order(f, sym);
    }
    let orbs = orbitopes_any_order(f, sym, late);
    if !orbs.is_empty() {
        sym.align_order(f, &orbs);
    }
    orbs
}

/// Full integer orbitopes from the verified generators, whatever the column indices are.
///
/// Disjoint column sets `C_0, ..., C_{k-1}` of equal size `p`, joined into a tree by
/// verified involutions that each swap two of them elementwise and move no other
/// structural column. The swaps along a tree generate every permutation of the sets, so
/// the swap of ANY two of them is an automorphism (a product of verified ones), and the
/// sets may be put in any chain order and their rows in any row order. Rows whose columns
/// are `late` (the ones the search never branches on: presolve-implied integers) go last,
/// because the chain fixes nothing until its leading rows are fixed; then rows go by their
/// smallest index, and columns by their entry in the first row.
///
/// A generator alone does not say which end of each of its transpositions belongs to which
/// set. A second generator that moves exactly one end of each does.
fn orbitopes_any_order(
    f: &Form<'_>,
    sym: &Symmetry,
    late: &[bool],
) -> Vec<crate::lp::highs_cutgen::orbitope::Orbitope> {
    use crate::lp::highs_cutgen::orbitope::Orbitope;
    let ns = f.ns;
    let gens = swap_generators(f, sym);
    let moved: Vec<usize> = gens
        .iter()
        .map(|g| (0..ns).filter(|&j| g[j] != j).count())
        .collect();
    // Column sets grown from generator `i` over the generators not `used`, on columns not
    // `taken`: at least the two sets it swaps, or nothing when it moves a taken column.
    let grow = |i: usize, taken: &[bool], used: &mut [bool]| -> Vec<Vec<usize>> {
        let g = gens[i];
        if (0..ns).any(|j| g[j] != j && taken[j]) {
            return Vec::new();
        }
        used[i] = true;
        let low: Vec<usize> = (0..ns).filter(|&j| g[j] > j).collect();
        // The end of each transposition that a neighbouring swap moves too.
        let shared = (0..gens.len())
            .filter(|&t| t != i && moved[t] == moved[i])
            .find_map(|t| {
                let h = gens[t];
                low.iter()
                    .map(|&j| match (h[j] != j, h[g[j]] != g[j]) {
                        (true, false) => Some(j),
                        (false, true) => Some(g[j]),
                        _ => None,
                    })
                    .collect::<Option<Vec<usize>>>()
                    .filter(|s| s.iter().all(|&j| g[h[j]] == h[j] && !taken[h[j]]))
            });
        let a = shared.unwrap_or(low);
        let b: Vec<usize> = a.iter().map(|&j| g[j]).collect();
        let mut mine = taken.to_vec();
        for &j in a.iter().chain(&b) {
            mine[j] = true;
        }
        let mut cols = vec![a, b];
        loop {
            let mut grew = false;
            for t in 0..gens.len() {
                if used[t] || moved[t] != moved[i] {
                    continue;
                }
                let h = gens[t];
                // `h` moves `2p` columns: all of `C` onto `p` new ones is all it does.
                let new = cols
                    .iter()
                    .find(|c| c.iter().all(|&j| h[j] != j && !mine[h[j]]))
                    .map(|c| c.iter().map(|&j| h[j]).collect::<Vec<_>>());
                if let Some(new) = new {
                    for &j in &new {
                        mine[j] = true;
                    }
                    cols.push(new);
                    used[t] = true;
                    grew = true;
                }
            }
            if !grew {
                return cols;
            }
        }
    };
    // Widest first (`k` sets are `k!` permutations), then the most rows. With several
    // independent symmetries some generators are products of them, and one of those taken
    // first covers the columns of a wider orbitope: graphpart_clique's part swaps against
    // the same swaps combined with the reflection of its vertices.
    let none = vec![false; ns];
    let mut used = vec![false; gens.len()];
    let mut starts: Vec<(usize, usize, usize)> = Vec::new();
    for i in 0..gens.len() {
        if !used[i] {
            let k = grow(i, &none, &mut used).len();
            starts.push((k, moved[i], i));
        }
    }
    starts.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)).then(a.2.cmp(&b.2)));
    let mut taken = none;
    let mut used = vec![false; gens.len()];
    let mut out = Vec::new();
    for &(_, _, i) in &starts {
        if used[i] {
            continue;
        }
        let mut cols = grow(i, &taken, &mut used);
        if cols.is_empty() {
            continue;
        }
        cols.iter().flatten().for_each(|&j| taken[j] = true);
        let mut rows: Vec<Vec<usize>> = (0..cols[0].len())
            .map(|r| cols.iter().map(|c| c[r]).collect())
            .collect();
        rows.sort_unstable_by_key(|r| {
            let first = *r.iter().min().expect("two columns or more");
            (late[first], first)
        });
        cols.sort_unstable_by_key(|c| {
            let first = &rows[0];
            *c.iter()
                .find(|&j| first.contains(j))
                .expect("one entry a row")
        });
        let at: HashMap<usize, usize> = rows
            .iter()
            .enumerate()
            .flat_map(|(r, row)| row.iter().map(move |&j| (j, r)))
            .collect();
        for c in &mut cols {
            c.sort_unstable_by_key(|j| at[j]);
        }
        out.push(Orbitope { cols });
    }
    out
}

/// Full integer orbitopes from the verified generators: chains `C_0, ..., C_{k-1}` of
/// disjoint structural column sets in which a verified involution `g_j` swaps `C_j` and
/// `C_{j+1}` elementwise and moves no other structural column. Every entry is a bounded
/// integer, the indices increase along each row, and every column is ascending in the
/// one row order, so the common order can stay the column index.
fn orbitopes_index_order(
    f: &Form<'_>,
    sym: &Symmetry,
) -> Vec<crate::lp::highs_cutgen::orbitope::Orbitope> {
    use crate::lp::highs_cutgen::orbitope::Orbitope;
    let ns = f.ns;
    let gens = swap_generators(f, sym);
    let moved = |g: &Vec<usize>| (0..ns).filter(|&j| g[j] != j).count();
    let valid = |cols: &[Vec<usize>]| {
        let p = cols[0].len();
        cols.iter()
            .all(|c| c.len() == p && c.windows(2).all(|w| w[0] < w[1]))
            && (0..p).all(|r| cols.windows(2).all(|w| w[0][r] < w[1][r]))
    };
    let mut taken = vec![false; ns];
    let mut used = vec![false; gens.len()];
    let mut out = Vec::new();
    for i in 0..gens.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let g = gens[i];
        if (0..ns).any(|j| g[j] != j && taken[j]) {
            continue;
        }
        let a: Vec<usize> = (0..ns).filter(|&j| g[j] > j).collect();
        let mut cols = vec![a.clone(), a.iter().map(|&j| g[j]).collect::<Vec<_>>()];
        if !valid(&cols) {
            continue;
        }
        let mut mine = taken.clone();
        for c in &cols {
            for &j in c {
                mine[j] = true;
            }
        }
        loop {
            let mut grew = false;
            for t in 0..gens.len() {
                if used[t] {
                    continue;
                }
                let h = gens[t];
                for front in [false, true] {
                    let end = if front {
                        &cols[0]
                    } else {
                        &cols[cols.len() - 1]
                    };
                    if moved(h) != 2 * end.len() || end.iter().any(|&j| h[j] == j || mine[h[j]]) {
                        continue;
                    }
                    let new: Vec<usize> = end.iter().map(|&j| h[j]).collect();
                    let mut cand = cols.clone();
                    if front {
                        cand.insert(0, new.clone());
                    } else {
                        cand.push(new.clone());
                    }
                    if !valid(&cand) {
                        continue;
                    }
                    cols = cand;
                    for &j in &new {
                        mine[j] = true;
                    }
                    used[t] = true;
                    grew = true;
                    break;
                }
            }
            if !grew {
                break;
            }
        }
        taken = mine;
        out.push(Orbitope { cols });
    }
    out
}

/// The working form with `rows` appended as `sum coef x - s = 0`, `s in [0, INF)`
/// (a new slack column per row, after the existing columns). Returns
/// `(csc, m, n, c, l, u, b)`.
#[allow(clippy::type_complexity)]
pub fn augment(
    f: &Form<'_>,
    rows: &[LexRow],
) -> (
    SparseCols,
    usize,
    usize,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
) {
    let k = rows.len();
    let mut extra: Vec<Vec<(usize, f64)>> = vec![Vec::new(); f.n];
    for (t, r) in rows.iter().enumerate() {
        for &(j, v) in &r.coefs {
            assert!(j < f.ns, "lex rows are over structural columns");
            extra[j].push((f.m + t, v));
        }
    }
    let (cp, ri, vs) = f.csc.raw();
    let mut col_ptr = vec![0usize];
    let mut row_idx = Vec::with_capacity(ri.len() + 2 * k);
    let mut vals = Vec::with_capacity(ri.len() + 2 * k);
    for j in 0..f.n {
        row_idx.extend_from_slice(&ri[cp[j]..cp[j + 1]]);
        vals.extend_from_slice(&vs[cp[j]..cp[j + 1]]);
        for &(i, v) in &extra[j] {
            row_idx.push(i);
            vals.push(v);
        }
        col_ptr.push(row_idx.len());
    }
    for t in 0..k {
        row_idx.push(f.m + t);
        vals.push(-1.0);
        col_ptr.push(row_idx.len());
    }
    let mut c = f.c.to_vec();
    let mut l = f.l.to_vec();
    let mut u = f.u.to_vec();
    let mut b = f.b.to_vec();
    c.resize(f.n + k, 0.0);
    l.resize(f.n + k, 0.0);
    u.resize(f.n + k, INF);
    b.resize(f.m + k, 0.0);
    (
        SparseCols::from_csc(col_ptr, row_idx, vals),
        f.m + k,
        f.n + k,
        c,
        l,
        u,
        b,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #2720: the branching-order pair is on by default, and the static orbitope is a
    /// per-model choice, not a switch that turns the pair off.
    #[test]
    fn branching_order_symmetry_is_the_default_2720() {
        let quiet = [
            "DISCOPT_MILP_ORBITOPE",
            "DISCOPT_MILP_SYM_IMPLIED_INT",
            "DISCOPT_MILP_SYM_ORBITAL_CLOSURE",
            "DISCOPT_MILP_SYM_ORBITAL",
            "DISCOPT_MILP_ORBITOPAL",
            "DISCOPT_MILP_SYM_DYNAMIC",
            "DISCOPT_MILP_SYM_LEX",
        ];
        if quiet.iter().any(|k| std::env::var_os(k).is_some()) {
            return; // the defaults are not observable under an explicit setting
        }
        assert!(!orbitope_enabled());
        // The model decides: an objective is needed for the static order.
        assert!(static_orbitope_first(2, &[0.0, 1.0, 0.0]));
        assert!(!static_orbitope_first(2, &[0.0, 0.0, 1.0]));
        assert!(sym_implied_int_enabled());
        assert!(orbital_closure_enabled());
        assert!(sym_orbital_enabled());
        assert!(orbitopal_enabled());
        assert!(!sym_dynamic_enabled());
    }

    /// A test model: `(csc, m, n, c, l, u, b, is_int)`.
    type Model = (
        SparseCols,
        usize,
        usize,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<bool>,
    );

    /// `k` interchangeable blocks of `d` general integers in `[0, r-1]`, one shared
    /// row `sum x >= 1` (with surplus) and per-block rows `x_b1 + x_b2 <= cap`.
    fn blocks(k: usize, d: usize, r: f64, cap: f64) -> Model {
        let ns = k * d;
        let m = 1 + k;
        let n = ns + m;
        let mut dense = vec![0.0; m * n];
        dense[..ns].iter_mut().for_each(|v| *v = 1.0);
        dense[ns] = -1.0;
        for bk in 0..k {
            let i = 1 + bk;
            dense[i * n + bk * d] = 1.0;
            dense[i * n + bk * d + 1] = 1.0;
            dense[i * n + ns + i] = -1.0;
        }
        let csc = SparseCols::from_dense(&dense, m, n);
        let mut l = vec![0.0; n];
        let mut u = vec![r - 1.0; n];
        u[ns] = INF;
        l[ns] = 1.0;
        for i in 1..m {
            l[ns + i] = -INF;
            u[ns + i] = cap;
        }
        let c = vec![0.0; n];
        let b = vec![0.0; m];
        let mut is_int = vec![false; n];
        is_int[..ns].iter_mut().for_each(|v| *v = true);
        (csc, m, n, c, l, u, b, is_int)
    }

    fn form<'a>(t: &'a Model, ns: usize) -> Form<'a> {
        Form {
            csc: &t.0,
            m: t.1,
            n: t.2,
            ns,
            c: &t.3,
            l: &t.4,
            u: &t.5,
            b: &t.6,
            is_int: &t.7,
        }
    }

    #[test]
    fn finds_verified_block_and_coordinate_symmetry() {
        let t = blocks(4, 2, 3.0, 3.0);
        let f = form(&t, 8);
        let s = detect(&f, 1000, None);
        let g = Graph::new(&f);
        assert!(!s.generators.is_empty());
        for p in &s.generators {
            assert!(g.verify(p));
        }
        assert!(!s.rows.is_empty());
    }

    /// #2491: detection honours its deadline. A deadline already past returns no
    /// generators and no rows (symmetry is optional; an empty result is sound),
    /// where the same form with no deadline finds them.
    #[test]
    fn test_2491_detect_returns_nothing_past_its_deadline() {
        let t = blocks(4, 2, 3.0, 3.0);
        let f = form(&t, 8);
        let past = std::time::Instant::now() - std::time::Duration::from_millis(1);
        let s = detect(&f, 1000, Some(past));
        assert!(s.generators.is_empty());
        assert!(s.rows.is_empty());
        let s = detect(&f, 1000, None);
        assert!(!s.generators.is_empty());
    }

    #[test]
    fn rejects_a_non_automorphism() {
        let t = blocks(3, 2, 3.0, 3.0);
        let f = form(&t, 6);
        let g = Graph::new(&f);
        // Swapping x_0 with x_2 alone (different blocks' rows) is not an automorphism.
        let mut pi: Vec<usize> = (0..f.n).collect();
        pi.swap(0, 2);
        assert!(!g.verify(&pi));
        // A non-bijection is refused.
        let mut pi: Vec<usize> = (0..f.n).collect();
        pi[1] = 0;
        assert!(!g.verify(&pi));
    }

    /// Feasible-point sampling: enumerate every integer point of a small symmetric
    /// model; each orbit's lex-max (in the common order) satisfies every row, and the
    /// set kept by the rows meets every orbit.
    #[test]
    fn rows_keep_every_orbit_lex_max() {
        let (k, d, r) = (3usize, 2usize, 3.0f64);
        let t = blocks(k, d, r, 3.0);
        let ns = k * d;
        let f = form(&t, ns);
        let s = detect(&f, 1000, None);
        assert!(!s.rows.is_empty());
        let total = (r as usize).pow(ns as u32);
        let mut checked = 0usize;
        let feasible = |x: &[f64]| {
            x.iter().sum::<f64>() >= 1.0 && (0..k).all(|bk| x[bk * d] + x[bk * d + 1] <= 3.0)
        };
        let point = |mut code: usize| {
            let mut x = vec![0.0; ns];
            for v in x.iter_mut() {
                *v = (code % r as usize) as f64;
                code /= r as usize;
            }
            x
        };
        let keep = |x: &[f64]| {
            s.rows
                .iter()
                .all(|row| row.coefs.iter().map(|&(j, v)| v * x[j]).sum::<f64>() >= 0.0)
        };
        // Orbit of x under the generated group (closure by BFS over generators).
        let orbit = |x: &[f64]| {
            let mut seen = vec![x.to_vec()];
            let mut k = 0;
            while k < seen.len() {
                let y = seen[k].clone();
                for p in &s.generators {
                    let z: Vec<f64> = (0..ns).map(|j| y[p[j]]).collect();
                    if !seen.contains(&z) {
                        seen.push(z);
                    }
                }
                k += 1;
            }
            seen
        };
        for code in 0..total {
            let x = point(code);
            if !feasible(&x) {
                continue;
            }
            let orb = orbit(&x);
            let lexmax = orb.iter().max_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
            assert!(keep(lexmax), "lex-max {lexmax:?} of an orbit is cut");
            assert!(orb.iter().any(|y| keep(y)));
            checked += 1;
        }
        assert!(checked > 100, "probe fired on {checked} points");
    }

    /// `t` with its structural columns and its rows (with their slacks) shuffled by `seed`;
    /// `at[j]` is where column `j` went. Seed 0 changes nothing.
    fn permuted(t: &Model, ns: usize, seed: u64) -> (Model, Vec<usize>) {
        let mut state = seed;
        let mut shuffle = |k: usize| -> Vec<usize> {
            let mut p: Vec<usize> = (0..k).collect();
            for a in (1..k).rev().filter(|_| seed > 0) {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                p.swap(a, (state >> 33) as usize % (a + 1));
            }
            p
        };
        let (m, n) = (t.1, t.2);
        assert_eq!(n, ns + m, "one slack per row");
        let mut at = shuffle(ns);
        let row_at = shuffle(m);
        at.extend(row_at.iter().map(|&i| ns + i));
        let mut dense = vec![0.0; m * n];
        let mut out = t.clone();
        for j in 0..n {
            let (ri, vs) = t.0.col(j);
            for (&i, &v) in ri.iter().zip(vs) {
                dense[row_at[i] * n + at[j]] = v;
            }
            out.3[at[j]] = t.3[j];
            out.4[at[j]] = t.4[j];
            out.5[at[j]] = t.5[j];
            out.7[at[j]] = t.7[j];
        }
        for i in 0..m {
            out.6[row_at[i]] = t.6[i];
        }
        out.0 = SparseCols::from_dense(&dense, m, n);
        (out, at)
    }

    /// The group `gens` generates (the test models' groups are small).
    fn closure(gens: &[Vec<usize>], n: usize) -> Vec<Vec<usize>> {
        let mut all = vec![(0..n).collect::<Vec<usize>>()];
        let mut seen: std::collections::HashSet<Vec<usize>> = all.iter().cloned().collect();
        let mut q = 0;
        while q < all.len() {
            for g in gens {
                let p: Vec<usize> = all[q].iter().map(|&j| g[j]).collect();
                if seen.insert(p.clone()) {
                    all.push(p);
                }
            }
            q += 1;
            assert!(all.len() < 100_000);
        }
        all
    }

    /// The map that swaps the orbitope columns `a` and `b` and fixes the rest.
    fn swap_of(a: &[usize], b: &[usize], ns: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..ns).collect();
        for (&x, &y) in a.iter().zip(b) {
            p[x] = y;
            p[y] = x;
        }
        p
    }

    /// Joint soundness of the lex rows and the orbitope chains (feasible-point
    /// sampling), on every column order: every orbit of feasible points keeps its lex-max
    /// (in the common order) under BOTH, every orbitope's adjacent swap is an automorphism
    /// of the verified group, and orbitopes were found. The index-order detector keeps
    /// the property too, and loses orbitopes when the columns are shuffled (#2795).
    #[test]
    fn orbitopes_and_rows_keep_every_orbit_lex_max() {
        let mut probes = 0usize;
        let (mut found, mut found_index_order) = (0usize, 0usize);
        for &(k, d, r) in &[(3usize, 2usize, 3.0f64), (4, 2, 2.0), (2, 3, 3.0)] {
            for (seed, any) in (0..8).flat_map(|s| [(s, false), (s, true)]) {
                let ns = k * d;
                let (t, at) = permuted(&blocks(k, d, r, 3.0), ns, seed);
                let f = form(&t, ns);
                let mut s = detect(&f, 1000, None);
                ANY_ORDER_TEST.with(|c| c.set(Some(any)));
                let orbs = orbitopes(&f, &mut s, &vec![false; ns]);
                ANY_ORDER_TEST.with(|c| c.set(None));
                // Entries related by a swap to a neighbour: one wide orbitope counts for
                // more than the pieces it can fall into.
                let e: usize = orbs
                    .iter()
                    .map(|o| (o.cols.len() - 1) * o.cols[0].len())
                    .sum();
                if any {
                    found += e;
                } else {
                    found_index_order += e;
                }
                let g = Graph::new(&f);
                assert!(s.generators.iter().all(|p| g.verify(p)));
                let group = closure(&s.generators, f.n);
                for o in &orbs {
                    for w in o.cols.windows(2) {
                        let want = swap_of(&w[0], &w[1], ns);
                        assert!(group.iter().any(|p| p[..ns] == want[..]), "{o:?}");
                    }
                }
                let chains = |x: &[f64]| {
                    orbs.iter().all(|o| {
                        o.cols.windows(2).all(|w| {
                            for (&a, &b) in w[0].iter().zip(&w[1]) {
                                if x[a] != x[b] {
                                    return x[a] > x[b];
                                }
                            }
                            true
                        })
                    })
                };
                let keep = |x: &[f64]| {
                    s.rows
                        .iter()
                        .all(|row| row.coefs.iter().map(|&(j, v)| v * x[j]).sum::<f64>() >= 0.0)
                        && chains(x)
                };
                let feasible = |x: &[f64]| {
                    x.iter().sum::<f64>() >= 1.0
                        && (0..k).all(|bk| x[at[bk * d]] + x[at[bk * d + 1]] <= 3.0)
                };
                let total = (r as usize).pow(ns as u32);
                for mut code in 0..total {
                    let mut x = vec![0.0; ns];
                    for v in x.iter_mut() {
                        *v = (code % r as usize) as f64;
                        code /= r as usize;
                    }
                    if !feasible(&x) {
                        continue;
                    }
                    // The orbit's lex-max in the common order.
                    let mut lexmax = x.clone();
                    for p in &group {
                        let better = s
                            .order
                            .iter()
                            .map(|&j| (x[p[j]], lexmax[j]))
                            .find(|(a, b)| a != b)
                            .is_some_and(|(a, b)| a > b);
                        if better {
                            lexmax = (0..ns).map(|j| x[p[j]]).collect();
                        }
                    }
                    assert!(keep(&lexmax), "lex-max {lexmax:?} of an orbit is cut");
                    probes += 1;
                }
            }
        }
        assert!(
            probes > 5000 && found > found_index_order && found_index_order > 0,
            "probes {probes}, orbitopes {found}, in index order {found_index_order}"
        );
    }

    /// A graph-partition model (`parts` interchangeable parts, a node column `x[v,k]` and
    /// an edge column `y[e,k]` each) gives the same orbitope, entry for entry up to the
    /// order of its rows and columns, however its columns and rows are listed. In the
    /// original order it is the index-order detector's, exactly (#2795).
    #[test]
    fn orbitope_does_not_depend_on_the_column_order_2795() {
        let graph = vec![
            (0, 1, 5.0),
            (0, 2, 3.0),
            (1, 3, 4.0),
            (2, 3, 7.0),
            (1, 4, 2.0),
        ];
        // Complete, with weights that a reflection of the vertices keeps: generators that
        // combine it with a part swap move more columns than the swap does.
        let mirrored: Vec<(usize, usize, f64)> = (0..5)
            .flat_map(|a| (a + 1..5).map(move |b| (a, b, (b - a) as f64)))
            .collect();
        let (nodes, mut full) = (5usize, 0usize);
        // (Two mirrored parts have two orbitopes of the same size, with and without the
        // reflection.)
        for (edges, parts) in [
            (&graph, 2usize),
            (&graph, 3),
            (&graph, 4),
            (&mirrored, 3),
            (&mirrored, 4),
        ] {
            let ns = (nodes + edges.len()) * parts;
            let m = nodes + edges.len() * parts;
            let n = ns + m;
            let mut dense = vec![0.0; m * n];
            let mut c = vec![0.0; n];
            let mut hi = vec![1.0; n];
            for v in 0..nodes {
                (0..parts).for_each(|k| dense[v * n + v * parts + k] = 1.0);
                hi[ns + v] = 0.0;
            }
            for (e, &(a, b, w)) in edges.iter().enumerate() {
                for k in 0..parts {
                    let (i, y) = (nodes + e * parts + k, (nodes + e) * parts + k);
                    dense[i * n + a * parts + k] = 1.0;
                    dense[i * n + b * parts + k] = 1.0;
                    dense[i * n + y] = -1.0;
                    c[y] = w;
                    hi[ns + i] = INF;
                }
            }
            (0..m).for_each(|i| dense[i * n + ns + i] = 1.0);
            let t: Model = (
                SparseCols::from_dense(&dense, m, n),
                m,
                n,
                c,
                vec![0.0; n],
                hi,
                vec![1.0; m],
                (0..n).map(|j| j < ns).collect(),
            );
            let canon = |cols: &[Vec<usize>], back: &[usize]| {
                let mut rows: Vec<Vec<usize>> = (0..cols[0].len())
                    .map(|r| cols.iter().map(|c| back[c[r]]).collect())
                    .collect();
                rows.iter_mut().for_each(|r| r.sort_unstable());
                rows.sort_unstable();
                rows
            };
            let mut want = None;
            for seed in 0..12 {
                let (p, at) = permuted(&t, ns, seed);
                let f = form(&p, ns);
                let mut s = detect(&f, 1000, None);
                let mut late = vec![false; ns];
                (nodes * parts..ns).for_each(|j| late[at[j]] = true);
                let orbs = orbitopes_any_order(&f, &s, &late);
                if seed == 0 && edges.len() == graph.len() {
                    assert_eq!(orbs, orbitopes_index_order(&f, &s), "{parts} parts");
                }
                assert_eq!(orbs.len(), 1, "{parts} parts, seed {seed}");
                // The node rows lead, whatever their indices are.
                let lead = &orbs[0].cols[0];
                assert!((0..lead.len()).all(|r| late[lead[r]] == (r >= nodes)));
                assert_eq!(orbs[0].cols.len(), parts, "{parts} parts, seed {seed}");
                s.align_order(&f, &orbs);
                let mut back = vec![0; ns];
                (0..ns).for_each(|j| back[at[j]] = j);
                let rows = canon(&orbs[0].cols, &back);
                assert_eq!(*want.get_or_insert_with(|| rows.clone()), rows);
                full += 1;
            }
        }
        assert_eq!(full, 60);
    }

    #[test]
    fn weights_encode_exact_lex_on_the_prefix() {
        let t = blocks(2, 3, 4.0, 5.0);
        let f = form(&t, 6);
        let s = detect(&f, 1000, None);
        for row in &s.rows {
            for &j in &row.positions {
                assert!(f.is_int[j]);
            }
            let prod: f64 = row
                .positions
                .iter()
                .map(|&j| f.u[j] - f.l[j] + 1.0)
                .product();
            assert!(prod <= WEIGHT_CAP);
        }
    }

    #[test]
    fn augment_appends_rows_with_surplus() {
        let t = blocks(2, 2, 3.0, 3.0);
        let f = form(&t, 4);
        let rows = vec![LexRow {
            generator: 0,
            positions: vec![0],
            coefs: vec![(0, 1.0), (2, -1.0)],
        }];
        let (csc, m, n, c, l, u, b) = augment(&f, &rows);
        assert_eq!((m, n), (f.m + 1, f.n + 1));
        assert_eq!(csc.col(n - 1), (&[m - 1][..], &[-1.0][..]));
        assert_eq!(*csc.col(0).0.last().unwrap(), m - 1);
        assert_eq!(
            (c[n - 1], l[n - 1], u[n - 1], b[m - 1]),
            (0.0, 0.0, INF, 0.0)
        );
    }
}
