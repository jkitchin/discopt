//! Exact Farkas certificate over open columns (highs-parity P3.2,
//! `DISCOPT_FARKAS_EXACT_OPEN`, default ON; `=0` opts out).
//!
//! **The gap it closes.** [`super::primal::farkas_ray_certifies_cols`] verifies a
//! ray `y` for `{A x = b, l ≤ x ≤ u}` in floating point: each reduced cost
//! `(Aᵀy)_j` is known only to an interval `[t − e, t + e]` with
//! `e = γ·Σ|a_ij·y_i| > 0`. For a column that is open on a side (free, or
//! `u_j = INF`), a true certificate needs `(Aᵀy)_j` exactly zero (or of the safe
//! sign), and the interval of a float ray *always* straddles zero, so it selects the
//! open side and the ray is rejected (`FarkasRejectOpen`). That is structural, not
//! noise: no float rescaling or projection of `y` can certify it. Measured
//! (highs-parity P3.2): on two P0.6 IIS fixtures the Rust MILP driver logged 516
//! `FarkasRejectOpen` and left the probes undecided, where HiGHS (and the Python
//! ladder's rational correction, P2.5) prove them infeasible.
//!
//! **What this does.** Over the rationals (`f64` values convert exactly): repeatedly
//! find the columns whose exact reduced cost selects an open side, and solve
//! `A_{R,S}ᵀ dy = −(Aᵀy)_S` for the held set `S` so their reduced costs become
//! exactly zero (sparse rational elimination, the P2.5 algorithm, with the same work
//! caps); when no column selects an open side, check the Farkas inequality
//! `bᵀy > Σ_j sup_{x_j ∈ [l_j, u_j]} (Aᵀy)_j x_j` **exactly**. Both orientations of
//! `y` are tried.
//!
//! **Why it is sound.** Weak duality holds for *every* `y`: if `bᵀy` exceeds that
//! supremum, no `x` in the box satisfies `A x = b`. The arithmetic here is exact, so
//! a `true` is a proof whatever float choices led to the candidate; the float ray
//! only decides whether a certificate is *found*, never whether it is valid. A refusal
//! (work cap, inconsistent system, still an open side, inequality fails) returns
//! `false`, which is the pre-flag behaviour.

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::collections::{BTreeMap, BTreeSet};

use super::sparse::SparseCols;

/// The Rust LP layer's infinity sentinel.
const INF: f64 = 1e20;
/// Most columns one correction may hold at an exact zero (as `EXACT_MAX_COLUMNS`).
const MAX_COLUMNS: usize = 256;
/// Correction rounds (as `EXACT_MAX_ROUNDS`).
const MAX_ROUNDS: usize = 64;
/// Bit-operation budget of one elimination, and of all of one certificate's
/// eliminations together (as `EXACT_MAX_WORK` / `EXACT_MAX_TOTAL_WORK`): a count,
/// not a clock, so whether a certificate is found does not depend on machine speed.
const MAX_WORK: u64 = 200_000_000;
const MAX_TOTAL_WORK: u64 = 400_000_000;

/// Whether the exact open-column Farkas check runs (`DISCOPT_FARKAS_EXACT_OPEN`,
/// read once). **Default ON** since its §5 panel (highs-parity P3.2, owner decision
/// 2026-11-05); `=0` opts out to the float-only verifier. Bound-changing (it decides
/// which node LPs are proven infeasible), so it was gated: 132-instance MINLP corpus ON
/// vs OFF cert-clean (0 problems, 244 incumbent checks, certified 107 = 107), L/M/INF on
/// the Rust route identical certification (130 runs, 0 incorrect), and decisive on its
/// class -- the Rust IIS engine returns P0.6's baseline IIS on 53/53 fixtures (51/53
/// without it) and the random-MILP IIS test's 131 uncertifiable node LPs certify. (A
/// first panel was retracted: it ran while a length check made this a no-op on the
/// primal simplex's call site.)
pub(crate) fn farkas_exact_open_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_FARKAS_EXACT_OPEN").unwrap_or_default();
        parse_farkas_exact_open(&raw)
    })
}

thread_local! {
    static NOT_NEEDED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// While alive, this thread's LP solves skip the exact open-column check: the caller
/// does not use an infeasible verdict as a proof (#2225).
///
/// **Why.** A primal heuristic's completion LP (`fix_and_complete`: randomized
/// rounding and the RENS-style rounding) maps every non-`Optimal` status to "no point
/// found", so a certificate it cannot use is pure cost. Measured on a MIPcc27
/// `misc05inf` IIS probe (301 rows, 136 columns, 7 binaries): 18.2 s in Rust, 11.6 s
/// of it in two randomized-rounding LPs, nearly all in this check (134 attempts, 112
/// refused at about 125 ms each); HiGHS, which has no exact check, decides it in
/// 0.04 s.
///
/// #2722: `lp_presolve::solve_equality_presolved` enters it for the reduced LP, whose
/// every non-`Optimal` result it declines before solving the given LP from scratch.
/// Measured with the Rust engine on HiGHS's `refinery` (infeasible): the reduced LP
/// cost 18 refused exact attempts (about 1.5 s) before presolve declined it, and with
/// those gone its uncertified exit still ran the cold re-solves (LP call 0.129 s ->
/// 0.033 s without them); `vol1`'s reduced LP was proved infeasible, and the proof
/// discarded.
///
/// **Why it is sound.** The check can only turn a refused float ray into a proof of
/// infeasibility; skipping it can never make an LP report `Optimal`, and a point the
/// heuristic does find is re-validated against the original rows either way. Callers
/// whose infeasible verdict prunes a node or certifies a sub-MIP must not enter it.
pub struct ExactFarkasNotNeeded(());

impl ExactFarkasNotNeeded {
    /// From here to where the value is dropped, on this thread.
    pub fn enter() -> Self {
        NOT_NEEDED.with(|c| c.set(c.get() + 1));
        Self(())
    }
}

impl Drop for ExactFarkasNotNeeded {
    fn drop(&mut self) {
        NOT_NEEDED.with(|c| c.set(c.get() - 1));
    }
}

/// `DISCOPT_FARKAS_SMALL_CORRECTION` (read once; default ON, `=0` opts out to the
/// legacy rules, garbage refused): keep the exact rung's correction `dy` at the size of
/// the float ray's error (#2722). Two parts, one aim:
/// * [`solve_rect`] picks its pivots by threshold Markowitz ([`Markowitz::pick`]) instead of the sparsest
///   equation's first entry;
/// * the seed of each orientation ([`orient_seed`]) holds only the noise-level open
///   columns whose reduced cost can select an open side in that orientation.
///
/// Bound-changing only in which LPs the exact rung certifies: the arithmetic is exact
/// and the final test is unchanged, so neither part can certify an LP that is not empty
/// within tolerance.
fn small_correction_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DISCOPT_FARKAS_SMALL_CORRECTION") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_FARKAS_SMALL_CORRECTION must be 0 or 1, got {other:?}"),
        },
    })
}

thread_local! {
    static BASIS_HINT: std::cell::RefCell<Option<(Vec<usize>, usize)>> =
        const { std::cell::RefCell::new(None) };
}

/// While alive, this thread's exact Farkas checks know the ray came from a simplex
/// basis: `ρ = e_rᵀ B⁻¹` with `B` the columns `basis[k]` in slot order and `r` the
/// leaving slot (#2225). Only a starting point: [`farkas_exact_open`] solves
/// `Bᵀ y = e_r` exactly and still runs the correction rounds and the exact test on it,
/// so a wrong or stale hint can cost a solve but never certify anything.
pub(crate) struct BasisHint(());

impl BasisHint {
    pub(crate) fn set(basis: &[usize], r: usize) -> Self {
        BASIS_HINT.with(|h| *h.borrow_mut() = Some((basis.to_vec(), r)));
        Self(())
    }
}

impl Drop for BasisHint {
    fn drop(&mut self) {
        BASIS_HINT.with(|h| *h.borrow_mut() = None);
    }
}

thread_local! {
    static CERT_RAY: std::cell::RefCell<Option<Vec<f64>>> = const { std::cell::RefCell::new(None) };
}

/// `DISCOPT_FARKAS_EXPORT_CERTIFIED` (read once; default ON, `=0` opts out, garbage
/// refused): a successful exact check hands its corrected ray back to the simplex,
/// which exports it in place of the float ray it started from (#2225).
///
/// **Why.** The check certifies a *corrected* `y`; the simplex went on exporting the
/// uncorrected one, and the MILP driver re-verifies whatever is exported before it
/// fathoms a node (`robust_infeasible`). Where the correction was more than noise the
/// exported ray fails that test although the LP holds an exact certificate. Measured
/// on a MIPcc27 `jjliu_clique` IIS probe (128 rows, 283 columns, 37 binaries, 132 free
/// columns, all coefficients +-1): 451 node LPs whose exported ray had one open column
/// with a reduced cost of 1 to 4 on its open side, against a certified margin of about
/// 2; each cost two tolerance-relaxed re-solves, ended as an unresolved leaf, and the
/// presolve-off probe came back `node_limit` after 9,657 nodes with no budget spent
/// (HiGHS: infeasible in 772 nodes).
///
/// **Why it is sound.** Only the candidate changes. Every consumer of an `Infeasible`
/// LP's ray verifies it itself, and the ray handed back is the one the exact test
/// proved (rounded to floats, so the consumer's own test still decides).
fn export_certified_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DISCOPT_FARKAS_EXPORT_CERTIFIED") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_FARKAS_EXPORT_CERTIFIED must be 0 or 1, got {other:?}"),
        },
    })
}

/// Forget the last certified ray (each float-or-exact certification starts clean, so
/// a ray is only ever adopted by the call that produced it).
pub(crate) fn clear_certified_ray() {
    CERT_RAY.with(|c| *c.borrow_mut() = None);
}

/// The ray the last successful exact check on this thread proved, in the orientation
/// of the ray it was given; `None` when the check did not run, did not certify, the
/// export is off, or the ray does not round to finite floats.
pub(crate) fn take_certified_ray() -> Option<Vec<f64>> {
    CERT_RAY.with(|c| c.borrow_mut().take())
}

/// Scope of one orientation's attempts in [`farkas_exact_open_try`].
struct CandSign;

impl CandSign {
    fn set(sgn: f64) -> Self {
        CAND_SIGN.with(|c| c.set(sgn));
        Self
    }
}

impl Drop for CandSign {
    fn drop(&mut self) {
        CAND_SIGN.with(|c| c.set(1.0));
    }
}

/// Record `sgn * yq` as the certified ray (see [`take_certified_ray`]).
fn stash_certified(yq: &[BigRational], sgn: f64) {
    if !export_certified_enabled() {
        return;
    }
    let ray = to_floats(yq).map(|mut v| {
        if sgn < 0.0 {
            for x in &mut v {
                *x = -*x;
            }
        }
        v
    });
    CERT_RAY.with(|c| *c.borrow_mut() = ray);
}

thread_local! {
    /// The orientation (relative to the caller's ray) of the candidate
    /// [`certify_rounds`] is working on, for [`stash_certified`].
    static CAND_SIGN: std::cell::Cell<f64> = const { std::cell::Cell::new(1.0) };
}

/// `DISCOPT_FARKAS_BASIS_SOLVE` (read once; default ON, `=0` opts out, garbage
/// refused): use the [`BasisHint`] when there is one.
fn basis_solve_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DISCOPT_FARKAS_BASIS_SOLVE") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_FARKAS_BASIS_SOLVE must be 0 or 1, got {other:?}"),
        },
    })
}

/// #2225: the exact ray of the hinted basis. A dual-simplex Farkas ray is row `r` of
/// `B⁻¹`; solving `Bᵀ y = e_r` over the rationals gives it exactly, with a reduced cost
/// of exactly zero on every basic column but the leaving one, so the round-by-round
/// correction (which finds the basic open columns a few at a time and re-eliminates the
/// growing set each round) has at most the nonbasic stragglers left. Measured on a
/// MIPcc27 `misc05inf` IIS probe: 726 such eliminations for 37 checks, 1.8 of 2.6 s.
fn certify_from_basis(
    cols: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    let Some((basis, r)) = BASIS_HINT.with(|h| h.borrow().clone()) else {
        return false;
    };
    if basis.len() != m || r >= m || basis.iter().any(|&j| j >= n) {
        return false;
    }
    crate::profile::incr(crate::profile::Ctr::FarkasBasisTried);
    let rhs: Vec<BigRational> = (0..m)
        .map(|k| {
            if k == r {
                BigRational::one()
            } else {
                BigRational::zero()
            }
        })
        .collect();
    let mut spent = 0u64;
    let _tb = crate::profile::Timer::new(crate::profile::Phase::FarkasFfBasisSolve);
    let sol = solve_rect(cols, &basis, &rhs, &mut spent);
    drop(_tb);
    let Some(sol) = sol else {
        crate::profile::incr(crate::profile::Ctr::FarkasBasisSolveFail);
        return false;
    };
    let mut y0 = vec![BigRational::zero(); m];
    for (i, v) in sol {
        y0[i] = v;
    }
    let held: BTreeSet<usize> = basis
        .iter()
        .enumerate()
        .filter(|&(k, &j)| k != r && (l[j] <= -INF || u[j] >= INF))
        .map(|(_, &j)| j)
        .collect();
    for sgn in [1i32, -1] {
        let yq: Vec<BigRational> = if sgn > 0 {
            y0.clone()
        } else {
            y0.iter().map(|v| -v).collect()
        };
        let mut sp = spent;
        CAND_SIGN.with(|c| c.set(f64::from(sgn)));
        let ok = certify_rounds(yq, held.clone(), cols, n, b, l, u, &mut sp);
        CAND_SIGN.with(|c| c.set(1.0));
        if ok {
            crate::profile::incr(crate::profile::Ctr::FarkasBasisCertified);
            return true;
        }
    }
    false
}

thread_local! {
    static TRUST_FLOAT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// While alive, an LP solve on this thread takes a Farkas ray the floating-point
/// verifier refused as infeasible, without the exact rescue, and a node LP so ended is
/// pruned (#2720). Entered by a heuristic sub-MIP (`SubMipNest`, under
/// `DISCOPT_SUBMIP_TRUST_LP_INFEASIBLE`), as HiGHS's sub-MIPs take their dual simplex's
/// infeasible verdict.
///
/// **Why it is sound.** A heuristic sub-MIP issues no certificate: its callers use only
/// a point it finds, re-validated on the original rows, and read anything else as "no
/// point" (#2454, `DISCOPT_SUBMIP_TRUST_INFEASIBLE`). A wrong prune here can only lose
/// a heuristic solution. It must never be entered by a solve whose verdict prunes or
/// certifies anything of the caller's. Nothing a sub-MIP learns reaches the main tree:
/// its pseudocosts, clique table, conflict domain and cut pool belong to its own
/// search, and every carrier across searches (restart cut pool, pseudocost
/// initialization, restart arm) is written and read only at the top level outside any
/// sub-MIP. What comes back is a re-validated point, the fixing-rate statistics
/// (`record_fixing_outcome`) and the work charge.
///
/// **Why.** Without it a sub-MIP node LP on a model with free columns paid the exact
/// rational rescue under the work meter (the reference rational path, since the
/// fraction-free one is not used there): measured on a MIPcc27 `misc05inf` IIS probe,
/// a 6-node RENS sub-MIP took 0.23 s, 0.21 s of it exact; 8 ms with this, same nodes and
/// verdict. Skipping the rescue without trusting the ray (`ExactFarkasNotNeeded`) left
/// those nodes untrusted, so the sub-MIP branched them to its node cap instead.
pub(crate) struct TrustFloatInfeasible(());

impl TrustFloatInfeasible {
    pub(crate) fn enter() -> Self {
        TRUST_FLOAT.with(|c| c.set(c.get() + 1));
        Self(())
    }
}

impl Drop for TrustFloatInfeasible {
    fn drop(&mut self) {
        TRUST_FLOAT.with(|c| c.set(c.get() - 1));
    }
}

/// Runs a parallel task under its spawning thread's [`TrustFloatInfeasible`] state,
/// restoring this thread's own on drop. A rayon worker that waits inside a heuristic
/// sub-MIP's parallel batch may steal an unrelated task (a main-tree node LP); without
/// this it would run that task under the sub-MIP's trust and prune a node on an
/// uncertified ray. Every `par_iter` that can reach an LP solve enters it per task.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))] // used by the parallel batches
pub(crate) struct TrustFloatCarry(u32);

#[cfg_attr(not(feature = "parallel"), allow(dead_code))] // used by the parallel batches
impl TrustFloatCarry {
    /// `state` is [`trust_float_state`] read on the spawning thread.
    pub(crate) fn enter(state: u32) -> Self {
        Self(TRUST_FLOAT.with(|c| c.replace(state)))
    }
}

impl Drop for TrustFloatCarry {
    fn drop(&mut self) {
        TRUST_FLOAT.with(|c| c.set(self.0));
    }
}

/// This thread's [`TrustFloatInfeasible`] depth, for [`TrustFloatCarry`].
#[cfg_attr(not(feature = "parallel"), allow(dead_code))] // used by the parallel batches
pub(crate) fn trust_float_state() -> u32 {
    TRUST_FLOAT.with(|c| c.get())
}

/// Whether this thread is inside [`TrustFloatInfeasible`].
pub(crate) fn trust_float_infeasible() -> bool {
    TRUST_FLOAT.with(|c| c.get() > 0)
}

/// Whether the caller on this thread has said it needs no exact certificate.
pub(crate) fn exact_farkas_not_needed() -> bool {
    NOT_NEEDED.with(|c| c.get() > 0)
}

/// The parse table behind `DISCOPT_FARKAS_EXACT_OPEN`; garbage is refused.
fn parse_farkas_exact_open(raw: &str) -> bool {
    match raw.trim() {
        "0" | "false" | "False" | "off" | "OFF" => false,
        "" | "1" | "true" | "True" | "on" | "ON" => true,
        other => panic!(
            "DISCOPT_FARKAS_EXACT_OPEN={other:?} is not a recognized value; use 1/on or 0/off"
        ),
    }
}

fn q(v: f64) -> BigRational {
    // Finite inputs only (the caller checks); `from_float` is exact for every finite f64.
    BigRational::from_float(v).expect("finite float")
}

fn bits(v: &BigRational) -> u64 {
    (v.numer().bits() + v.denom().bits()).max(1)
}

/// `(Aᵀy)_j` exactly.
fn reduced(cols: &SparseCols, j: usize, y: &[BigRational]) -> BigRational {
    let _t = crate::profile::Timer::new(crate::profile::Phase::FarkasExactReduced);
    let (rows, vals) = cols.col(j);
    let mut s = BigRational::zero();
    let mut units = 0u64;
    for (k, &i) in rows.iter().enumerate() {
        if !y[i].is_zero() && vals[k] != 0.0 {
            // Limb operations of one exact multiply-add (`crate::work`).
            units += 1 + (bits(&y[i]) + bits(&s)) / 64;
            s += q(vals[k]) * &y[i];
        }
    }
    crate::work::add(crate::work::Kind::ExactLimb, units);
    s
}

/// #2648: an exact dyadic rational `m · 2^e`, kept normalized (`m` odd, or `m = 0`
/// with `e = 0`).
///
/// **Why.** Every value the final Farkas test forms from a float ray is a sum of
/// products of floats, and so dyadic. Over [`BigRational`] each addition of two such
/// values reduces the result by a binary gcd, quadratic in the operand length, while
/// aligning the exponents and adding the mantissas is linear and needs no gcd. Measured
/// on MINLPLib `oil2` with the kernel's tangent cuts (Linux, `5013667`): each exact
/// attempt evaluated 1,279 noise-level reduced costs (the basic columns of the ray)
/// over 5,588 rows, ~50 ms per orientation, almost all in that gcd; a `sample` of the
/// same solve on macOS put ~90% of the node LP time in `num_bigint` gcd, shifts and
/// subtraction under `certify_rounds` -> `reduced`.
///
/// **Why it changes nothing.** The value is the same exact rational; it is converted
/// back with [`Dyadic::to_rational`], so every sign, comparison and float conversion
/// downstream is the one the rational path computed. The work charged to
/// [`crate::work`] is computed from the normalized value's bit lengths, the same units
/// [`reduced`] charges, so a work budget sees the same count.
#[derive(Clone, Debug)]
struct Dyadic {
    m: BigInt,
    e: i64,
}

impl Dyadic {
    fn zero() -> Self {
        Self {
            m: BigInt::zero(),
            e: 0,
        }
    }

    fn is_zero(&self) -> bool {
        self.m.is_zero()
    }

    fn normalized(mut self) -> Self {
        match self.m.trailing_zeros() {
            None => Self::zero(),
            Some(0) => self,
            Some(k) => {
                // The low `k` bits are zero, so the shift is exact for either sign.
                self.m >>= k;
                self.e += k as i64;
                self
            }
        }
    }

    /// A finite float, exactly.
    fn from_f64(v: f64) -> Self {
        debug_assert!(v.is_finite());
        if v == 0.0 {
            return Self::zero();
        }
        let raw = v.to_bits();
        let exp = ((raw >> 52) & 0x7ff) as i64;
        let frac = raw & ((1u64 << 52) - 1);
        let (mant, e) = if exp == 0 {
            (frac, -1074)
        } else {
            (frac | (1u64 << 52), exp - 1075)
        };
        let m = BigInt::from(mant);
        let m = if raw >> 63 == 1 { -m } else { m };
        Self { m, e }.normalized()
    }

    /// `r` when its denominator is a power of two, else `None`.
    fn from_rational(r: &BigRational) -> Option<Self> {
        let d = r.denom();
        let k = d.trailing_zeros()?;
        if d.bits() != k + 1 {
            return None; // an odd factor in the denominator
        }
        Some(
            Self {
                m: r.numer().clone(),
                e: -(k as i64),
            }
            .normalized(),
        )
    }

    fn mul(&self, o: &Self) -> Self {
        if self.is_zero() || o.is_zero() {
            return Self::zero();
        }
        // A product of odd mantissas is odd: still normalized.
        Self {
            m: &self.m * &o.m,
            e: self.e + o.e,
        }
    }

    fn neg(&self) -> Self {
        Self {
            m: -&self.m,
            e: self.e,
        }
    }

    fn add_assign(&mut self, o: &Self) {
        if o.is_zero() {
            return;
        }
        if self.is_zero() {
            *self = o.clone();
            return;
        }
        if self.e <= o.e {
            self.m += &o.m << ((o.e - self.e) as u64);
        } else {
            self.m <<= (self.e - o.e) as u64;
            self.m += &o.m;
            self.e = o.e;
        }
        *self = std::mem::replace(self, Self::zero()).normalized();
    }

    fn sign(&self) -> Sign {
        self.m.sign()
    }

    /// [`bits`] of the equal [`BigRational`] (numerator plus denominator bit lengths).
    fn bits(&self) -> u64 {
        if self.is_zero() {
            return 1;
        }
        if self.e >= 0 {
            self.m.bits() + self.e as u64 + 1
        } else {
            self.m.bits() + (-self.e) as u64 + 1
        }
    }

    /// The equal [`BigRational`], already in lowest terms (odd numerator over a power of
    /// two), so it is built without a gcd.
    fn to_rational(&self) -> BigRational {
        if self.e >= 0 {
            BigRational::from_integer(&self.m << (self.e as u64))
        } else {
            BigRational::new_raw(self.m.clone(), BigInt::one() << ((-self.e) as u64))
        }
    }
}

/// `y` as [`Dyadic`]s when every entry is dyadic (a float ray, or one corrected only
/// by dyadic amounts), else `None`.
fn to_dyadics(y: &[BigRational]) -> Option<Vec<Dyadic>> {
    y.iter().map(Dyadic::from_rational).collect()
}

/// [`reduced`] over a dyadic `y`: the same value, and the same work charged.
fn reduced_dyadic(cols: &SparseCols, j: usize, yd: &[Dyadic]) -> BigRational {
    let _t = crate::profile::Timer::new(crate::profile::Phase::FarkasExactReduced);
    let (rows, vals) = cols.col(j);
    let mut s = Dyadic::zero();
    let mut units = 0u64;
    for (k, &i) in rows.iter().enumerate() {
        if !yd[i].is_zero() && vals[k] != 0.0 {
            units += 1 + (yd[i].bits() + s.bits()) / 64;
            s.add_assign(&Dyadic::from_f64(vals[k]).mul(&yd[i]));
        }
    }
    crate::work::add(crate::work::Kind::ExactLimb, units);
    s.to_rational()
}

/// #2720: `y = Y / den` with every `Y_i` an integer (kept as a [`Dyadic`]) and
/// `den > 0` the least common denominator, so `(Aᵀy)_j = (Σ_i a_ij Y_i) / den` is a
/// dyadic sum and one division: no gcd per term. A corrected ray is not dyadic (the
/// exact solve divides by pivots), and [`reduced`] on it paid a gcd on every add;
/// measured on the captured `misc05inf` probe, 103,830 exact reduced costs took 2.1 s of
/// an 8.2 s search. Built only on the fraction-free route ([`ff_active`]), where
/// [`crate::work`] is not metering; the value is the same exact rational.
struct Common {
    y: Vec<Dyadic>,
    den: BigInt,
}

fn to_common(y: &[BigRational]) -> Common {
    use num_integer::Integer;
    let mut den = BigInt::one();
    for v in y {
        let d = v.denom();
        if !v.is_zero() && !d.is_one() && !den.is_multiple_of(d) {
            den = den.lcm(d);
        }
    }
    let y = y
        .iter()
        .map(|v| {
            if v.is_zero() {
                Dyadic::zero()
            } else {
                Dyadic {
                    m: v.numer() * (&den / v.denom()),
                    e: 0,
                }
                .normalized()
            }
        })
        .collect();
    Common { y, den }
}

impl Common {
    /// `s / den` for a dyadic `s`, as a reduced rational.
    fn over_den(&self, s: &Dyadic) -> BigRational {
        if s.is_zero() {
            return BigRational::zero();
        }
        if s.e >= 0 {
            BigRational::new(&s.m << (s.e as u64), self.den.clone())
        } else {
            BigRational::new(s.m.clone(), &self.den << ((-s.e) as u64))
        }
    }
}

/// `(Aᵀy)_j` from the [`Common`] form of `y`.
fn reduced_common(cols: &SparseCols, j: usize, c: &Common) -> BigRational {
    let _t = crate::profile::Timer::new(crate::profile::Phase::FarkasExactReduced);
    let (rows, vals) = cols.col(j);
    let mut s = Dyadic::zero();
    for (k, &i) in rows.iter().enumerate() {
        if !c.y[i].is_zero() && vals[k] != 0.0 {
            s.add_assign(&Dyadic::from_f64(vals[k]).mul(&c.y[i]));
        }
    }
    c.over_den(&s)
}

/// An exact form of `y` that [`reduced_form`] evaluates without a gcd per term when it
/// can: dyadic when every entry is (#2648), else [`Common`] on the fraction-free route
/// (#2720), else the rationals themselves.
enum YForm {
    Rational,
    Dyadic(Vec<Dyadic>),
    Common(Common),
}

fn y_form(y: &[BigRational]) -> YForm {
    if let Some(d) = to_dyadics(y) {
        YForm::Dyadic(d)
    } else if ff_active() {
        YForm::Common(to_common(y))
    } else {
        YForm::Rational
    }
}

/// `(Aᵀy)_j` exactly, from `form` (built from this `y` by [`y_form`]). The dyadic and
/// rational forms charge [`crate::work`] identically (#2648); the common form is only
/// built where nothing is metered.
fn reduced_form(cols: &SparseCols, j: usize, y: &[BigRational], form: &YForm) -> BigRational {
    match form {
        YForm::Rational => reduced(cols, j, y),
        YForm::Dyadic(yd) => reduced_dyadic(cols, j, yd),
        YForm::Common(c) => {
            let v = reduced_common(cols, j, c);
            if ff_mode() == FfMode::Check {
                assert_eq!(
                    v,
                    reduced(cols, j, y),
                    "#2720 common-denominator reduced cost"
                );
            }
            v
        }
    }
}

/// `DISCOPT_FARKAS_FRACTION_FREE` (#2720; read once, garbage refused): `1` (default)
/// takes the fraction-free route ([`super::exact_ff`], [`Common`]) wherever no
/// [`crate::work`] sink is installed; `0` keeps the rational reference everywhere;
/// `check` takes the route and also runs the reference on every solve and every exact
/// reduced cost, panicking on a disagreement.
///
/// **Why it is not a bound change.** The route computes the same exact values in a
/// different representation: the same solutions, reduced costs, verdicts and exported
/// rays. Two things the reference computes from its representation are kept: the
/// elimination's work caps (bounded from above; a bound past a cap reruns the attempt
/// the reference way, `FarkasFfOverCap`), and the limb count charged to
/// [`crate::work`], which a heuristic sub-MIP's deterministic budget reads -- so inside
/// such a scope the reference runs, and the budget sees the same count.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FfMode {
    Off,
    On,
    Check,
}

fn ff_mode() -> FfMode {
    static M: std::sync::OnceLock<FfMode> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DISCOPT_FARKAS_FRACTION_FREE") {
        Err(_) => FfMode::On,
        Ok(v) => parse_ff_mode(&v),
    })
}

fn parse_ff_mode(raw: &str) -> FfMode {
    match raw.trim() {
        "" | "1" => FfMode::On,
        "0" => FfMode::Off,
        "check" => FfMode::Check,
        other => panic!("DISCOPT_FARKAS_FRACTION_FREE={other:?} is not 1, 0 or check"),
    }
}

thread_local! {
    /// Whether this thread's current exact attempt is on the fraction-free route.
    static FF_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set when a fraction-free solve's work bound passed a cap in this attempt.
    static FF_OVERCAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn ff_active() -> bool {
    FF_ACTIVE.with(|c| c.get())
}

/// Scope of one attempt on the fraction-free route.
struct FfScope;

impl FfScope {
    fn enter() -> Self {
        FF_ACTIVE.with(|c| c.set(true));
        FF_OVERCAP.with(|c| c.set(false));
        Self
    }
}

impl Drop for FfScope {
    fn drop(&mut self) {
        FF_ACTIVE.with(|c| c.set(false));
    }
}

/// `y` as floats, or `None` when a value does not convert to a finite, normal-range
/// float (then every sign is decided exactly).
fn to_floats(y: &[BigRational]) -> Option<Vec<f64>> {
    use num_traits::ToPrimitive;
    y.iter()
        .map(|v| {
            if v.is_zero() {
                return Some(0.0);
            }
            v.to_f64()
                .filter(|f| f.is_finite() && f.abs() >= f64::MIN_POSITIVE * 1e10)
        })
        .collect()
}

/// #2225: the sign of `(Aᵀy)_j` when floating point decides it, else `None`. `yf` is
/// `y` rounded to floats (each within a relative `2^-53`); the float sum over `k` terms
/// is then within `(k + 2) eps Σ|a_ij yf_i|` of the exact one (Higham's bound on a
/// recursive sum, plus the conversion), so a value past four times that has the exact
/// value's sign. Anything closer is left to the exact evaluation.
fn float_sign(cols: &SparseCols, j: usize, yf: &[f64]) -> Option<i8> {
    let (rows, vals) = cols.col(j);
    let (mut t, mut mag) = (0.0f64, 0.0f64);
    for (k, &i) in rows.iter().enumerate() {
        let p = vals[k] * yf[i];
        t += p;
        mag += p.abs();
    }
    if mag == 0.0 {
        // Exactly zero only when every term is (a product can underflow to 0).
        let exact_zero = rows
            .iter()
            .enumerate()
            .all(|(k, &i)| vals[k] == 0.0 || yf[i] == 0.0);
        return exact_zero.then_some(0);
    }
    let bound = 4.0 * (rows.len() as f64 + 2.0) * f64::EPSILON * mag;
    // Below this, products may have lost bits to gradual underflow: decide exactly.
    if !t.is_finite() || !mag.is_finite() || mag < 1e-280 || t.abs() <= bound {
        return None;
    }
    Some(if t > 0.0 { 1 } else { -1 })
}

/// #2225: does floating point already show that the exact Farkas inequality below
/// FAILS for `yq`? Only ever a refusal (the caller then returns `false`, as the exact
/// test would); a certificate is issued by the exact arithmetic alone.
///
/// `held` columns have an exactly zero reduced cost. Every other column must have its
/// sign decided by [`float_sign`], else nothing is concluded. Then (a) a column whose
/// sign selects an open side fails the exact test outright, and (b) the float value of
/// `g - margin` is within `TOL * S` of the exact one, `S` the sum of the magnitudes of
/// every term (each term's float error is a few `eps` of its magnitude, and the float
/// reduced cost's own error is below `1e-12` of `mag` by `float_sign`'s screen), so a
/// value below `-TOL * S` refutes.
fn float_refutes(
    yq: &[BigRational],
    held: &BTreeSet<usize>,
    cols: &SparseCols,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    const TOL: f64 = 1e-9;
    if n + b.len() > 1_000_000 {
        return false;
    }
    let Some(yf) = to_floats(yq) else {
        crate::profile::incr(crate::profile::Ctr::FloatCertNoFloats);
        return false;
    };
    let feas = super::primal::AUDIT_FEAS;
    let (mut g, mut margin, mut scale) = (0.0f64, 0.0f64, 0.0f64);
    for (bi, yi) in b.iter().zip(&yf) {
        g += bi * yi;
        margin += yi.abs() * feas * (1.0 + bi.abs());
        scale += (bi * yi).abs();
    }
    for j in 0..n {
        if held.contains(&j) {
            continue;
        }
        let (rows, vals) = cols.col(j);
        let (mut t, mut mag) = (0.0f64, 0.0f64);
        for (k, &i) in rows.iter().enumerate() {
            let p = vals[k] * yf[i];
            t += p;
            mag += p.abs();
        }
        let Some(sg) = float_sign(cols, j, &yf) else {
            // Sign unknown, `|rc| <= |t| + mag` for sure. The exact test either fails
            // on this column (an open side) or charges `-rc * side <= |rc| * |side|`
            // with `side` finite, and its margin term is `>= 0`: bound `g - margin`
            // above by that.
            let fin = [l[j], u[j]]
                .iter()
                .filter(|v| v.abs() < INF)
                .fold(0.0f64, |a, v| a.max(v.abs()));
            g += (t.abs() + mag) * fin;
            scale += mag * (1.0 + fin);
            continue;
        };
        if sg == 0 {
            continue;
        }
        let side = if sg > 0 { u[j] } else { l[j] };
        if side.abs() >= INF {
            return true; // selects an open side: the exact test refuses
        }
        g -= t * side;
        margin += t.abs() * feas * (1.0 + side.abs());
        scale += mag * (1.0 + side.abs());
    }
    let (v, s) = (g - margin, scale + margin);
    v.is_finite() && s.is_finite() && v < -TOL * s
}

/// `DISCOPT_FARKAS_FLOAT_CERT`: decide the final exact Farkas inequality in floating
/// point when a rigorous error bound already settles it ([`float_certifies`]); anything
/// closer goes to the rational evaluation as before. `1` (default) on, `0` off (every
/// certificate is decided over the rationals), `check` runs both whenever floating point
/// certifies and panics if the exact test disagrees. Read once; garbage is refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FloatCert {
    Off,
    On,
    Check,
}

fn float_cert_mode() -> FloatCert {
    static M: std::sync::OnceLock<FloatCert> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DISCOPT_FARKAS_FLOAT_CERT") {
        Err(_) => FloatCert::On,
        Ok(v) => parse_float_cert(&v),
    })
}

fn parse_float_cert(raw: &str) -> FloatCert {
    match raw.trim() {
        "" | "1" | "on" | "true" => FloatCert::On,
        "0" | "off" | "false" => FloatCert::Off,
        "check" => FloatCert::Check,
        other => panic!("DISCOPT_FARKAS_FLOAT_CERT={other:?} is not 1, 0 or check"),
    }
}

/// #2225: does floating point already PROVE the exact Farkas inequality of
/// [`exact_final`] for `yq`? The mirror of [`float_refutes`]: `true` only when the
/// float value of `g - margin` exceeds `TOL * S`, `S` the sum of the magnitudes of
/// every term, which bounds its distance from the exact value (each `y` entry is within
/// a relative `2^-53` of `yq`; a column's float reduced cost is within `(k + 2) eps`
/// of its magnitude, [`float_sign`]; the outer sums of at most `10^6` terms add
/// `10^6 eps S`; all below `1e-9 S`). Held columns have an exactly zero reduced cost
/// (the last exact solve made it so) and contribute nothing, as in the exact sum. A
/// column whose sign floating point cannot decide is charged its worst case,
/// `|rc| <= |t| + mag` against the farther finite side, and refuses the shortcut when a
/// side is open. Every other case returns `false`, and the exact evaluation decides.
/// Measured on a MIPcc27 `misc05inf` IIS probe: the exact final evaluation was 11.5 s
/// of a 14.6 s solve (7,406 calls).
fn float_certifies(
    yq: &[BigRational],
    held: &BTreeSet<usize>,
    cols: &SparseCols,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    const TOL: f64 = 1e-9;
    if n + b.len() > 1_000_000 {
        return false;
    }
    let Some(yf) = to_floats(yq) else {
        return false;
    };
    let feas = super::primal::AUDIT_FEAS;
    let (mut g, mut margin, mut scale) = (0.0f64, 0.0f64, 0.0f64);
    for (bi, yi) in b.iter().zip(&yf) {
        g += bi * yi;
        margin += yi.abs() * feas * (1.0 + bi.abs());
        scale += (bi * yi).abs();
    }
    for j in 0..n {
        // A held column is skipped on the premise that the correction rounds left its
        // reduced cost exactly zero. `exact_final` recomputes it instead; here the
        // premise supports a certificate, so `DISCOPT_FARKAS_FLOAT_CERT=check` is the
        // mode that cross-checks it.
        if held.contains(&j) {
            continue;
        }
        let (rows, vals) = cols.col(j);
        let (mut t, mut mag) = (0.0f64, 0.0f64);
        for (k, &i) in rows.iter().enumerate() {
            let p = vals[k] * yf[i];
            t += p;
            mag += p.abs();
        }
        match float_sign(cols, j, &yf) {
            Some(0) => {}
            Some(sg) => {
                let side = if sg > 0 { u[j] } else { l[j] };
                if side.abs() >= INF {
                    crate::profile::incr(crate::profile::Ctr::FloatCertOpenSide);
                    return false;
                }
                g -= t * side;
                margin += t.abs() * feas * (1.0 + side.abs());
                scale += mag * (1.0 + side.abs());
            }
            None => {
                if l[j] <= -INF || u[j] >= INF {
                    crate::profile::incr(crate::profile::Ctr::FloatCertOpenUndecided);
                    return false;
                }
                let r = t.abs() + mag;
                let fin = l[j].abs().max(u[j].abs());
                g -= r * fin;
                margin += r * feas * (1.0 + fin);
                scale += r * (1.0 + fin);
            }
        }
    }
    let (v, s) = (g - margin, scale + margin);
    let ok = v.is_finite() && s.is_finite() && v > TOL * s;
    if !ok {
        crate::profile::incr(crate::profile::Ctr::FloatCertMargin);
    }
    ok
}

/// Does a reduced cost of this sign select an open side of column `j`?
fn selects_open(rc: &BigRational, l: f64, u: f64) -> bool {
    (rc.is_positive() && u >= INF) || (rc.is_negative() && l <= -INF)
}

thread_local! {
    /// The deadline of the exact check running on this thread, and whether it has
    /// been seen to pass ([`deadline_passed`]).
    static CHECK_DEADLINE: std::cell::Cell<(Option<crate::clock::Instant>, bool)> =
        const { std::cell::Cell::new((None, false)) };
}

/// Sets [`CHECK_DEADLINE`] for one exact check; the previous value returns on drop.
/// Entered only by [`farkas_exact_open_by`], whose work never leaves this thread.
struct CheckDeadline((Option<crate::clock::Instant>, bool));

impl CheckDeadline {
    fn enter(deadline: Option<crate::clock::Instant>) -> Self {
        Self(CHECK_DEADLINE.with(|c| c.replace((deadline, false))))
    }
}

impl Drop for CheckDeadline {
    fn drop(&mut self) {
        CHECK_DEADLINE.with(|c| c.set(self.0));
    }
}

/// #2676: whether the running check's deadline has passed. It stays `true` for the rest
/// of the check once it was seen, so a loop cut short can never be read as complete:
/// every stage that polls refuses, and a refusal decides nothing. One exact elimination
/// can take seconds (measured: 3.4-4.1 s past a 1 s limit on gastrans582 node LPs with
/// 10,000 rows, all in [`certify_from_basis`]), and one clock read is tens of ns against
/// the rational row operation it precedes.
pub(super) fn deadline_passed() -> bool {
    CHECK_DEADLINE.with(|c| match c.get() {
        (None, _) => crate::clock::raised(),
        (_, true) => true,
        (Some(d), false) => {
            let hit = crate::clock::past(d);
            c.set((Some(d), hit));
            hit
        }
    })
}

/// Solve `M dy = rhs` where row `k` of `M` is column `cols_s[k]` of `A` restricted to
/// the rows it touches (unknowns: `dy_i` for every touched row; free unknowns are 0).
/// `None` when an equation reduces to `0 = c ≠ 0` (no exact zero is reachable on this
/// set), the work caps are hit or the check's deadline passes ([`deadline_passed`]). With the legacy pivots on the fraction-free route
/// ([`ff_active`]) by [`super::exact_ff::solve_rect_ff`], which returns the same
/// solution as [`solve_rect_q`]; a work bound
/// past a cap there marks the attempt for a rerun by the reference
/// ([`farkas_exact_open_try`]).
fn solve_rect(
    cols: &SparseCols,
    cols_s: &[usize],
    rhs: &[BigRational],
    spent: &mut u64,
) -> Option<BTreeMap<usize, BigRational>> {
    #[cfg(test)]
    let markowitz = PIVOT_OVERRIDE
        .with(|c| c.get())
        .unwrap_or_else(small_correction_enabled);
    #[cfg(not(test))]
    let markowitz = small_correction_enabled();
    // #2722's threshold Markowitz pivots (`DISCOPT_FARKAS_SMALL_CORRECTION`) run on the
    // rational elimination. The fraction-free route (#2720) replays the legacy
    // fewest-nonzeros pivots, whose correction `dy` blew up on `vol1`, and its rows carry
    // unreduced scalars, so the magnitudes the Markowitz test compares (`lg`, of the
    // reduced rational) are not at hand there without a gcd per entry. Measured on the
    // merged tree (fresh process, 3 reps): `vol1` 0.118 s here vs 0.598 s on the
    // fraction-free legacy route, `refinery` 0.108 vs 0.456 s; the misc05inf exact probe
    // (`test_2225_iis_rust_probes`, 400 nodes) 0.61 vs 0.52 s, same verdicts and counters.
    if markowitz {
        return solve_rect_with(cols, cols_s, rhs, spent, true);
    }
    use super::exact_ff::{solve_rect_ff, FfSolve};
    if !ff_active() {
        return solve_rect_q(cols, cols_s, rhs, spent);
    }
    crate::profile::incr(crate::profile::Ctr::FarkasFfSolve);
    #[cfg(test)]
    FF_SOLVES.with(|c| c.set(c.get() + 1));
    let out = solve_rect_ff(cols, cols_s, rhs, spent, MAX_WORK, MAX_TOTAL_WORK);
    if ff_mode() == FfMode::Check {
        // The reference on the same system, with a fresh total: the fast route's per-
        // solve bound is under MAX_WORK < MAX_TOTAL_WORK whenever it answers, so the
        // reference cannot hit a cap there either.
        let mut tmp = 0u64;
        let r = solve_rect_q(cols, cols_s, rhs, &mut tmp);
        match &out {
            FfSolve::Solved(sol) => assert_eq!(
                r.as_ref(),
                Some(sol),
                "#2720 fraction-free solve disagrees with the rational one"
            ),
            FfSolve::Inconsistent => assert!(
                r.is_none(),
                "#2720 fraction-free solve found an inconsistency the rational one did not"
            ),
            FfSolve::OverCap | FfSolve::Expired => {}
        }
    }
    match out {
        FfSolve::Solved(sol) => Some(sol),
        FfSolve::Inconsistent | FfSolve::Expired => None,
        FfSolve::OverCap => {
            crate::profile::incr(crate::profile::Ctr::FarkasFfOverCap);
            FF_OVERCAP.with(|c| c.set(true));
            None
        }
    }
}

/// The reference form of [`solve_rect`] on the fraction-free route: sparse rational
/// Gaussian elimination, fewest-nonzeros pivots.
fn solve_rect_q(
    cols: &SparseCols,
    cols_s: &[usize],
    rhs: &[BigRational],
    spent: &mut u64,
) -> Option<BTreeMap<usize, BigRational>> {
    solve_rect_with(cols, cols_s, rhs, spent, false)
}

#[cfg(test)]
thread_local! {
    /// Tests only: replayed [`Markowitz::pick`] calls by branch (stopped at a `(0, 0)`
    /// key, best key after a full scan, empty equation).
    static PICK_BRANCHES: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

#[cfg(test)]
fn note_pick_branch(i: usize) {
    PICK_BRANCHES.with(|c| {
        let mut a = c.get();
        a[i] += 1;
        c.set(a);
    });
}

#[cfg(test)]
thread_local! {
    /// Tests only: this thread's fraction-free [`solve_rect`] calls.
    static FF_SOLVES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// Tests only: the pivot rule of this thread's [`solve_rect`] calls (on the legacy
    /// rule a fraction-free scope still takes the fraction-free elimination).
    static PIVOT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`solve_rect`] with the pivot rule given: threshold Markowitz ([`Markowitz::pick`]) or
/// the legacy one.
fn solve_rect_with(
    cols: &SparseCols,
    cols_s: &[usize],
    rhs: &[BigRational],
    spent: &mut u64,
    markowitz: bool,
) -> Option<BTreeMap<usize, BigRational>> {
    let _t = crate::profile::Timer::new(crate::profile::Phase::FarkasExactSolve);
    // Equations as maps row-unknown -> coefficient, with the rhs alongside.
    let mut eqs: Vec<(BTreeMap<usize, BigRational>, BigRational)> = cols_s
        .iter()
        .zip(rhs)
        .map(|(&j, r)| {
            let (rows, vals) = cols.col(j);
            let mut m = BTreeMap::new();
            for (k, &i) in rows.iter().enumerate() {
                if vals[k] != 0.0 {
                    m.insert(i, q(vals[k]));
                }
            }
            (m, r.clone())
        })
        .collect();
    let mut work = 0u64;
    let mut pivots: Vec<(usize, usize)> = Vec::new(); // (equation, unknown)
    let mut done = vec![false; eqs.len()];
    let n_unknowns = eqs
        .iter()
        .filter_map(|(e, _)| e.keys().next_back())
        .max()
        .map_or(0, |&v| v + 1);
    let mut mk = markowitz.then(|| Markowitz::new(&eqs, n_unknowns));
    loop {
        if deadline_passed() {
            return None;
        }
        let pick = if let Some(mk) = mk.as_ref() {
            let pick = mk.pick(&eqs);
            // Every test that solves under the Markowitz rule replays the reference.
            #[cfg(test)]
            assert_eq!(
                pick,
                pivot_markowitz(&eqs, &done, n_unknowns, &mut Vec::new()),
                "the incremental pick must equal the recomputed one"
            );
            pick
        } else {
            // Legacy: the unfinished equation with the fewest nonzeros, its first entry.
            match (0..eqs.len())
                .filter(|&k| !done[k])
                .min_by_key(|&k| (eqs[k].0.len(), k))
            {
                None => Pick::Done,
                Some(k) if eqs[k].0.is_empty() => Pick::Empty(k),
                Some(k) => Pick::Pivot(k, *eqs[k].0.keys().next().expect("nonempty")),
            }
        };
        let (k, var) = match pick {
            Pick::Done => break,
            Pick::Empty(k) => {
                done[k] = true;
                if let Some(mk) = mk.as_mut() {
                    mk.finish(k, &eqs[k].0);
                }
                if !eqs[k].1.is_zero() {
                    return None; // 0 = c, c ≠ 0
                }
                continue; // a dependent equation, consistent
            }
            Pick::Pivot(k, var) => (k, var),
        };
        done[k] = true;
        if let Some(mk) = mk.as_mut() {
            mk.finish(k, &eqs[k].0);
        }
        let p = eqs[k].0[&var].clone();
        let prow: Vec<(usize, BigRational)> =
            eqs[k].0.iter().map(|(a, b)| (*a, b.clone())).collect();
        let prhs = eqs[k].1.clone();
        let row_bits: u64 = prow.iter().map(|(_, v)| bits(v)).max().unwrap_or(1) + bits(&prhs);
        // Under the Markowitz state only the unfinished equations holding `var` (in
        // ascending order, as the full scan meets them); otherwise every equation.
        let targets: Vec<usize> = match mk.as_ref() {
            Some(mk) => mk.rows_of[var].iter().copied().collect(),
            None => (0..eqs.len()).collect(),
        };
        for r in targets {
            if r == k || done[r] {
                continue;
            }
            let eq = &mut eqs[r];
            let Some(c) = eq.0.remove(&var) else { continue };
            if deadline_passed() {
                return None;
            }
            if let Some(mk) = mk.as_mut() {
                mk.remove(r, var, &c);
            }
            let f = c / &p;
            let step = (prow.len() as u64 + 1) * (bits(&f) + row_bits);
            work += step;
            *spent += step;
            crate::work::add(crate::work::Kind::ExactLimb, 1 + step / 64);
            if work > MAX_WORK || *spent > MAX_TOTAL_WORK {
                return None;
            }
            for (col, v) in &prow {
                if *col == var {
                    continue;
                }
                let old = eq.0.get(col);
                let nv = old.cloned().unwrap_or_else(BigRational::zero) - &f * v;
                if let Some(mk) = mk.as_mut() {
                    if let Some(o) = old {
                        mk.remove(r, *col, o);
                    }
                    if !nv.is_zero() {
                        mk.add(r, *col, &nv);
                    }
                }
                if nv.is_zero() {
                    eq.0.remove(col);
                } else {
                    eq.0.insert(*col, nv);
                }
            }
            eq.1 = &eq.1 - &f * &prhs;
            if eq.0.is_empty() {
                if let Some(mk) = mk.as_mut() {
                    mk.empty.insert(r);
                }
            }
        }
        pivots.push((k, var));
    }
    // Back-substitute in reverse pivot order; unknowns never pivoted stay 0.
    let mut sol: BTreeMap<usize, BigRational> = BTreeMap::new();
    for &(k, var) in pivots.iter().rev() {
        if deadline_passed() {
            return None;
        }
        let (m, r) = &eqs[k];
        let mut acc = r.clone();
        for (col, v) in m {
            if *col != var {
                if let Some(x) = sol.get(col) {
                    acc -= v * x;
                }
            }
        }
        let piv = m.get(&var).expect("pivot entry");
        sol.insert(var, acc / piv);
    }
    Some(sol)
}

/// What [`solve_rect`] does next.
#[derive(Debug, PartialEq, Eq)]
enum Pick {
    /// Every equation is pivoted or empty.
    Done,
    /// An unfinished equation with no unknown left: consistent iff its rhs is zero.
    Empty(usize),
    /// Eliminate unknown `.1` using equation `.0`.
    Pivot(usize, usize),
}

/// `floor(log2 |v|)` to within one, for `v != 0`; only used to compare magnitudes.
fn lg(v: &BigRational) -> i64 {
    v.numer().bits() as i64 - v.denom().bits() as i64
}

/// How far below the largest entry of its equation, and of its unknown's column, a
/// pivot may be (in powers of two) under [`Markowitz::pick`].
const PIVOT_SLACK_LG: i64 = 4;

/// The state the threshold Markowitz rule (`pivot_markowitz`, kept as the tests'
/// reference) recomputed on every call, kept up to date by [`solve_rect`]'s elimination
/// instead: each unknown's count of unfinished equations
/// and the multiset of its entries' magnitudes (`lg`), the unfinished equations, and
/// those of them left empty. [`Markowitz::pick`] returns exactly the reference's pivot
/// (every test solve replays both), for the cost of the entries it
/// scans before the first key no later entry can beat. Measured (#2722, `cplex1`, 3005
/// pivots): the recomputing rule spent 120 ms choosing pivots, the legacy rule 8.5 ms.
struct Markowitz {
    /// The unfinished equations holding each unknown (its count is the set's size).
    rows_of: Vec<BTreeSet<usize>>,
    mags: Vec<BTreeMap<i64, u32>>,
    unfinished: BTreeSet<usize>,
    empty: BTreeSet<usize>,
}

impl Markowitz {
    fn new(eqs: &[(BTreeMap<usize, BigRational>, BigRational)], n_unknowns: usize) -> Self {
        let mut mk = Markowitz {
            rows_of: vec![BTreeSet::new(); n_unknowns],
            mags: vec![BTreeMap::new(); n_unknowns],
            unfinished: (0..eqs.len()).collect(),
            empty: BTreeSet::new(),
        };
        for (k, (e, _)) in eqs.iter().enumerate() {
            if e.is_empty() {
                mk.empty.insert(k);
            }
            for (&v, a) in e {
                mk.add(k, v, a);
            }
        }
        mk
    }

    fn add(&mut self, k: usize, v: usize, a: &BigRational) {
        self.rows_of[v].insert(k);
        *self.mags[v].entry(lg(a)).or_insert(0) += 1;
    }

    fn remove(&mut self, k: usize, v: usize, a: &BigRational) {
        self.rows_of[v].remove(&k);
        let l = lg(a);
        let m = self.mags[v].get_mut(&l).expect("magnitude tracked");
        *m -= 1;
        if *m == 0 {
            self.mags[v].remove(&l);
        }
    }

    /// Equation `k` is pivoted or found empty: its entries leave the column counts.
    fn finish(&mut self, k: usize, e: &BTreeMap<usize, BigRational>) {
        self.unfinished.remove(&k);
        self.empty.remove(&k);
        for (&v, a) in e {
            self.remove(k, v, a);
        }
    }

    /// The reference rule's pick (`pivot_markowitz`, whose doc gives the rule and why).
    /// Its keys are `>= (0, 0)` and it keeps the first
    /// strict minimum in (equation, unknown) order, so the first `(0, 0)` key is its
    /// answer and the scan stops there.
    fn pick(&self, eqs: &[(BTreeMap<usize, BigRational>, BigRational)]) -> Pick {
        if let Some(&k) = self.empty.first() {
            #[cfg(test)]
            note_pick_branch(2);
            return Pick::Empty(k);
        }
        if self.unfinished.is_empty() {
            return Pick::Done;
        }
        let mut best: Option<((usize, i64), usize, usize)> = None;
        for &k in &self.unfinished {
            let e = &eqs[k].0;
            let r = e.len() - 1;
            let row_max = e.values().map(lg).max().expect("nonempty");
            for (&v, a) in e {
                let col_max = *self.mags[v].last_key_value().expect("counted").0;
                let c = self.rows_of[v].len();
                let la = lg(a);
                if la < col_max - PIVOT_SLACK_LG || la < row_max - PIVOT_SLACK_LG {
                    continue;
                }
                let key = (r * (c - 1), col_max - la);
                if best.as_ref().is_none_or(|(b, _, _)| key < *b) {
                    if key == (0, 0) {
                        #[cfg(test)]
                        note_pick_branch(0);
                        return Pick::Pivot(k, v);
                    }
                    best = Some((key, k, v));
                }
            }
        }
        // The entry of largest `lg` over the unfinished equations is the largest of its
        // equation and of its unknown's column, so it passes both tests: `best` is set.
        // (The reference's sparsest-equation fallback is unreachable for that reason.)
        let (_, k, v) = best.expect("the largest entry passes both threshold tests");
        #[cfg(test)]
        note_pick_branch(1);
        Pick::Pivot(k, v)
    }
}

/// #2722: the next pivot of [`solve_rect`] by threshold Markowitz with a rook-style
/// test: among the entries within `2^PIVOT_SLACK_LG` of the largest magnitude in BOTH
/// their equation and their unknown's column (over the unfinished equations), the one
/// of least Markowitz cost `(r - 1)(c - 1)`, then the largest relative to its column,
/// then the first in (equation, unknown) order. When no entry passes both, the largest
/// entry of the sparsest unfinished equation.
///
/// **Why.** The system is underdetermined (an unknown per row the held columns touch)
/// and every unknown left unpivoted is set to zero, so the pivots choose WHICH exact
/// solution `dy` is returned, and with it how far the correction moves `y`. The legacy
/// rule (the sparsest equation's first entry, by row index) ignores magnitude. Measured
/// on `vol1` (HiGHS `check/instances`, Rust engine): a correction right-hand side of
/// `4e-11` came back as `|dy| = 5e7` to `1e19`, on rays whose float Farkas value was
/// about 1000 times the final test's margin; every such ray was then refuted, and 29
/// of 32 exact attempts failed (2.8 of a 3.0 s solve). A pivot that is small in its
/// equation divides that equation's right-hand side by a small number; one small in
/// its column makes large multipliers. Bounding both keeps the chosen basic solution
/// near the size the data allows. The arithmetic stays exact, so this changes which
/// certificate is FOUND, never whether one is valid: the final test decides that.
///
/// [`solve_rect`] runs it as [`Markowitz::pick`], which keeps this function's state
/// incrementally; this recomputing form is the reference the tests replay it against.
#[cfg(test)]
fn pivot_markowitz(
    eqs: &[(BTreeMap<usize, BigRational>, BigRational)],
    done: &[bool],
    n_unknowns: usize,
    col: &mut Vec<(i64, usize)>,
) -> Pick {
    col.clear();
    col.resize(n_unknowns, (i64::MIN, 0));
    let mut any = false;
    for (k, (e, _)) in eqs.iter().enumerate() {
        if done[k] {
            continue;
        }
        if e.is_empty() {
            return Pick::Empty(k);
        }
        any = true;
        for (&v, a) in e {
            let c = &mut col[v];
            c.0 = c.0.max(lg(a));
            c.1 += 1;
        }
    }
    if !any {
        return Pick::Done;
    }
    let mut best: Option<((usize, i64), usize, usize)> = None;
    let mut sparsest: Option<(usize, usize)> = None; // (length, equation)
    for (k, (e, _)) in eqs.iter().enumerate() {
        if done[k] {
            continue;
        }
        if sparsest.is_none_or(|(len, _)| e.len() < len) {
            sparsest = Some((e.len(), k));
        }
        let r = e.len() - 1;
        let row_max = e.values().map(lg).max().expect("nonempty");
        for (&v, a) in e {
            let (col_max, c) = col[v];
            let la = lg(a);
            if la < col_max - PIVOT_SLACK_LG || la < row_max - PIVOT_SLACK_LG {
                continue;
            }
            let key = (r * (c - 1), col_max - la);
            if best.as_ref().is_none_or(|(b, _, _)| key < *b) {
                best = Some((key, k, v));
            }
        }
    }
    if let Some((_, k, v)) = best {
        return Pick::Pivot(k, v);
    }
    let (_, k) = sparsest.expect("an unfinished equation");
    let mut v_best = None;
    for (&v, a) in &eqs[k].0 {
        let la = lg(a);
        if v_best.is_none_or(|(l, _)| la > l) {
            v_best = Some((la, v));
        }
    }
    Pick::Pivot(k, v_best.expect("nonempty").1)
}

/// One orientation: try to turn `y` into an exact Farkas certificate. With `seed`,
/// the open columns whose float reduced cost is at rounding-noise level are held from
/// the first round (see [`noise_open_columns`]); the rounds then only pick up what that
/// missed.
fn certify_one(
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    seed: &[usize],
) -> bool {
    let mut yq: Vec<BigRational> = y.iter().map(|&v| q(v)).collect();
    let held: BTreeSet<usize> = seed.iter().copied().collect();
    let mut spent = 0u64;
    if !held.is_empty() {
        if held.len() > MAX_COLUMNS {
            crate::profile::incr(crate::profile::Ctr::FarkasFailTooMany);
            return false;
        }
        let set: Vec<usize> = held.iter().copied().collect();
        let form = y_form(&yq);
        let rhs: Vec<BigRational> = set
            .iter()
            .map(|&j| -reduced_form(cols, j, &yq, &form))
            .collect();
        let Some(dy) = solve_rect(cols, &set, &rhs, &mut spent) else {
            crate::profile::incr(crate::profile::Ctr::FarkasFailSeedSolve);
            return false;
        };
        for (i, v) in dy {
            yq[i] += v;
        }
    }
    certify_rounds(yq, held, cols, n, b, l, u, &mut spent)
}

/// [`certify_one`] from an exact `yq` whose reduced cost is exactly zero on every
/// column of `held`: the correction rounds and the exact Farkas inequality.
#[allow(clippy::too_many_arguments)]
fn certify_rounds(
    mut yq: Vec<BigRational>,
    held: BTreeSet<usize>,
    cols: &SparseCols,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    spent: &mut u64,
) -> bool {
    let ok = certify_rounds_on(&mut yq, held, cols, n, b, l, u, spent);
    if ok {
        stash_certified(&yq, CAND_SIGN.with(|c| c.get()));
    }
    ok
}

/// [`certify_rounds`] on a borrowed `yq`, left holding the corrected ray.
#[allow(clippy::too_many_arguments)]
fn certify_rounds_on(
    yq: &mut [BigRational],
    mut held: BTreeSet<usize>,
    cols: &SparseCols,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    spent: &mut u64,
) -> bool {
    let open_cols: Vec<usize> = (0..n).filter(|&j| l[j] <= -INF || u[j] >= INF).collect();
    for round in 0..=MAX_ROUNDS {
        // #2225: every held column's reduced cost is exactly zero here (the last
        // solve made it so, and a consistent exact solve satisfies every equation), so
        // it cannot select an open side and is not re-evaluated. The others are
        // screened in floating point; only a column the float value cannot sign goes
        // exact (`float_sign`).
        let yf = to_floats(yq);
        // The exact form of `yq`, built the first time a column needs an exact value.
        let form: std::cell::OnceCell<YForm> = std::cell::OnceCell::new();
        let wrong: Vec<usize> = open_cols
            .iter()
            .copied()
            .filter(|j| !held.contains(j))
            .filter(
                |&j| match yf.as_deref().and_then(|yf| float_sign(cols, j, yf)) {
                    Some(sg) => (sg > 0 && u[j] >= INF) || (sg < 0 && l[j] <= -INF),
                    // Past the deadline the answer is not used (checked below).
                    None if deadline_passed() => false,
                    None => {
                        let form = form.get_or_init(|| y_form(yq));
                        selects_open(&reduced_form(cols, j, yq, form), l[j], u[j])
                    }
                },
            )
            .collect();
        if deadline_passed() {
            return false;
        }
        if wrong.is_empty() {
            break;
        }
        if round == MAX_ROUNDS {
            crate::profile::incr(crate::profile::Ctr::FarkasFailRoundsOut);
            return false;
        }
        crate::profile::incr(crate::profile::Ctr::FarkasExactRounds);
        crate::profile::incr_by(crate::profile::Ctr::FarkasExactHeld, wrong.len() as u64);
        let fresh: BTreeSet<usize> = wrong.iter().copied().collect();
        held.extend(wrong);
        if held.len() > MAX_COLUMNS {
            crate::profile::incr(crate::profile::Ctr::FarkasFailTooMany);
            return false;
        }
        let set: Vec<usize> = held.iter().copied().collect();
        // Drive every held column's reduced cost to exactly zero: (A_S)ᵀ dy = −(Aᵀy)_S,
        // whose right-hand side is zero on the columns held before this round.
        let rhs: Vec<BigRational> = set
            .iter()
            .map(|&j| {
                if fresh.contains(&j) {
                    -reduced_form(cols, j, yq, form.get_or_init(|| y_form(yq)))
                } else {
                    BigRational::zero()
                }
            })
            .collect();
        let dy = solve_rect(cols, &set, &rhs, spent);
        let Some(dy) = dy else {
            crate::profile::incr(crate::profile::Ctr::FarkasFailRoundSolve);
            return false;
        };
        for (i, v) in dy {
            yq[i] += v;
        }
    }
    // Exact Farkas inequality, with the solver's own feasibility tolerance as the
    // margin: certify only if NO point the solver would accept as feasible exists.
    //
    // For `x` with `A x = b + r`, `|r_i| <= tol_i = AUDIT_FEAS (1 + |b_i|)` and
    // `l_j - tol_j <= x_j <= u_j + tol_j`, `tol_j = AUDIT_FEAS (1 + |bound_j|)` (the
    // row and bound tests of `primal::audit_feasibility`):
    //   bᵀy = rcᵀx − rᵀy <= Σ_j sup_box rc_j x_j + Σ_j |rc_j| tol_j + Σ_i |y_i| tol_i.
    // So `g = bᵀy − Σ_j sup_box rc_j x_j > Σ_i |y_i| tol_i + Σ_j |rc_j| tol_j` proves
    // the tolerance-widened system empty. A bare `g > 0` (P3.2 as first graduated)
    // proves only the EXACT system empty, and certified a #2142 cstr node LP that is
    // infeasible by ~1e-8 but feasible within tolerance (HiGHS solves it): a false
    // `Infeasible` that would fathom a node holding accepted points.
    let _tf = crate::profile::Timer::new(crate::profile::Phase::FarkasExactFinal);
    if float_refutes(yq, &held, cols, n, b, l, u) {
        crate::profile::incr(crate::profile::Ctr::FarkasExactFloatRefuted);
        crate::profile::incr(crate::profile::Ctr::FarkasFailFinal);
        return false;
    }
    let mode = float_cert_mode();
    if mode != FloatCert::Off && float_certifies(yq, &held, cols, n, b, l, u) {
        if mode == FloatCert::Check {
            assert!(
                exact_final(yq, cols, n, b, l, u),
                "#2225 float Farkas certification disagrees with the exact test"
            );
        }
        crate::profile::incr(crate::profile::Ctr::FarkasExactFloatCertified);
        return true;
    }
    if mode != FloatCert::Off {
        if let Some(v) = final_by_rows(yq, cols, n, b, l, u) {
            if mode == FloatCert::Check {
                assert_eq!(
                    v,
                    exact_final(yq, cols, n, b, l, u),
                    "#2225 row-form exact Farkas test disagrees with the column form"
                );
            }
            crate::profile::incr(if v {
                crate::profile::Ctr::FarkasRowFormCertified
            } else {
                crate::profile::Ctr::FarkasRowFormRefused
            });
            return v;
        }
        crate::profile::incr(crate::profile::Ctr::FarkasRowFormUndecided);
    }
    exact_final(yq, cols, n, b, l, u)
}

/// `f` widened outward by `k` units in the last place: `(lo, hi)` with
/// `lo <= f_exact <= hi` whenever `f` is within `k` ulps of `f_exact`.
fn widen(f: f64, k: f64) -> (f64, f64) {
    let d = f.abs() * k * f64::EPSILON + f64::MIN_POSITIVE;
    (f - d, f + d)
}

/// #2225: [`exact_final`] by rows. With the sign of every reduced cost known, the sum
/// `sum_j rc_j side_j` over the columns with `rc_j != 0` equals `sum_i y_i w_i`,
/// `w = A_J side_J` (a finite rearrangement), and `w` has float entries only, so `g`
/// costs one general-rational product per row instead of one per nonzero. Signs come
/// from [`float_sign`] where it decides them (it never disagrees with the exact sign),
/// else from the exact reduced cost; held columns get no special trust and go through
/// the same test. The margin needs no exactness, only bounds: it is evaluated in
/// floating point and widened outward, so `g > margin_hi` proves `g > margin` and
/// `g <= margin_lo` proves the opposite; anything between, or any non-finite value,
/// is `None` and the column form decides. Returns the same answer as [`exact_final`]
/// whenever it returns one (`DISCOPT_FARKAS_FLOAT_CERT=check` asserts it).
/// Measured on a MIPcc27 `misc05inf` IIS probe: the column form was 11.4 s of a 14.5 s
/// solve.
fn final_by_rows(
    yq: &[BigRational],
    cols: &SparseCols,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> Option<bool> {
    use num_traits::ToPrimitive;
    let m = b.len();
    if n + m > 1_000_000 {
        return None;
    }
    let yf = to_floats(yq)?;
    let form = y_form(yq);
    let feas = super::primal::AUDIT_FEAS;
    // Each margin term is a product of at most four rounded factors; the outer sum of
    // n + m positive terms adds at most (n + m) eps relative. 8 (n + m + 8) ulps covers
    // both with room.
    let k = 8.0 * (n + m + 8) as f64;
    let (mut mlo, mut mhi) = (0.0f64, 0.0f64);
    for (bi, yi) in b.iter().zip(&yf) {
        let t = yi.abs() * feas * (1.0 + bi.abs());
        mlo += t;
        mhi += t;
    }
    // `w_i = sum_{j in J} a_ij side_j`, exactly: in floating point while every product
    // and partial sum is provably error-free (`fma` residual and TwoSum error both
    // zero), else as dyadic rationals from that row on.
    let mut w: Vec<Dyadic> = vec![Dyadic::zero(); m];
    let mut wf = vec![0.0f64; m];
    let mut inexact = vec![false; m];
    let mut touched = vec![false; m];
    for j in 0..n {
        let (rows, vals) = cols.col(j);
        let (mut t, mut mag) = (0.0f64, 0.0f64);
        for (k2, &i) in rows.iter().enumerate() {
            let p = vals[k2] * yf[i];
            t += p;
            mag += p.abs();
        }
        let (sg, rc_lo, rc_hi) = match float_sign(cols, j, &yf) {
            Some(0) => continue,
            Some(sg) => {
                // `float_sign` decided: `|t - rc| <= (k + 2) eps mag`; twice that here.
                let e = 2.0 * (rows.len() as f64 + 2.0) * f64::EPSILON * mag;
                (sg, (t.abs() - e).max(0.0), t.abs() + e)
            }
            None => {
                if deadline_passed() {
                    return Some(false); // refused, not decided
                }
                let rc = reduced_form(cols, j, yq, &form);
                if rc.is_zero() {
                    continue;
                }
                let f = rc.abs().to_f64()?;
                if !f.is_finite() {
                    return None;
                }
                let (a, z) = widen(f, 2.0);
                (if rc.is_positive() { 1 } else { -1 }, a.max(0.0), z)
            }
        };
        let side = if sg > 0 { u[j] } else { l[j] };
        if side.abs() >= INF {
            return Some(false); // selects an open side: the exact test refuses
        }
        let f = feas * (1.0 + side.abs());
        mlo += rc_lo * f;
        mhi += rc_hi * f;
        if side != 0.0 {
            for (k2, &i) in rows.iter().enumerate() {
                let a = vals[k2];
                if a == 0.0 {
                    continue;
                }
                touched[i] = true;
                if !inexact[i] {
                    let p = a * side;
                    let sum = wf[i] + p;
                    // TwoSum: the rounding error of `wf[i] + p`, exactly.
                    let bp = sum - wf[i];
                    let err = (wf[i] - (sum - bp)) + (p - bp);
                    if p.is_finite() && sum.is_finite() && a.mul_add(side, -p) == 0.0 && err == 0.0
                    {
                        wf[i] = sum;
                        continue;
                    }
                    inexact[i] = true;
                    w[i] = Dyadic::from_f64(wf[i]);
                }
                w[i].add_assign(&Dyadic::from_f64(a).mul(&Dyadic::from_f64(side)));
            }
        }
    }
    let (mlo, _) = widen(mlo, k);
    let (_, mhi) = widen(mhi, k);
    if !mlo.is_finite() || !mhi.is_finite() {
        return None;
    }
    // g = b.y - sum_i y_i w_i, exactly. `c_i = b_i - w_i` is dyadic; so is `g` when
    // `y` is (#2648: then it is summed without a gcd).
    let c_of = |i: usize| -> Dyadic {
        let mut c = Dyadic::from_f64(b[i]);
        if touched[i] {
            if inexact[i] {
                c.add_assign(&w[i].neg());
            } else if wf[i] != 0.0 {
                c.add_assign(&Dyadic::from_f64(-wf[i]));
            }
        }
        c
    };
    // The dyadic sum `G = Σ c_i Y_i` of a dyadic `Y`; `g = G / den`.
    let dyadic_sum = |yd: &[Dyadic]| {
        let mut g = Dyadic::zero();
        for (i, yi) in yd.iter().enumerate() {
            if yi.is_zero() {
                continue;
            }
            let c = c_of(i);
            if !c.is_zero() {
                g.add_assign(&c.mul(yi));
            }
        }
        g
    };
    let (above, at_most) = if let YForm::Dyadic(yd) = &form {
        let g = dyadic_sum(yd);
        let mut over = g.clone();
        over.add_assign(&Dyadic::from_f64(-mhi));
        let mut under = g;
        under.add_assign(&Dyadic::from_f64(-mlo.max(0.0)));
        (over.sign() == Sign::Plus, under.sign() != Sign::Plus)
    } else if let YForm::Common(c) = &form {
        // #2720: `g > t` iff `G > t den` (den > 0), both dyadic.
        let g = dyadic_sum(&c.y);
        let den = Dyadic {
            m: c.den.clone(),
            e: 0,
        }
        .normalized();
        let mut over = g.clone();
        over.add_assign(&Dyadic::from_f64(-mhi).mul(&den));
        let mut under = g;
        under.add_assign(&Dyadic::from_f64(-mlo.max(0.0)).mul(&den));
        (over.sign() == Sign::Plus, under.sign() != Sign::Plus)
    } else {
        let mut g = BigRational::zero();
        for (i, yi) in yq.iter().enumerate() {
            if yi.is_zero() {
                continue;
            }
            if deadline_passed() {
                return Some(false); // refused, not decided
            }
            let c = c_of(i);
            if !c.is_zero() {
                g += c.to_rational() * yi;
            }
        }
        (g > q(mhi), g <= q(mlo.max(0.0)))
    };
    if above {
        Some(true)
    } else if at_most {
        Some(false)
    } else {
        None
    }
}

/// The exact Farkas inequality with the solver's feasibility margin (see the comment
/// at its call in [`certify_one`]).
fn exact_final(
    yq: &[BigRational],
    cols: &SparseCols,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    let feas = q(super::primal::AUDIT_FEAS);
    let one = BigRational::one();
    let mut g = BigRational::zero();
    let mut margin = BigRational::zero();
    for (bi, yi) in b.iter().zip(yq) {
        if yi.is_zero() {
            continue;
        }
        if *bi != 0.0 {
            g += q(*bi) * yi;
        }
        margin += yi.abs() * &feas * (&one + q(bi.abs()));
    }
    let form = y_form(yq);
    for j in 0..n {
        if deadline_passed() {
            return false;
        }
        let rc = reduced_form(cols, j, yq, &form);
        if rc.is_zero() {
            continue;
        }
        let side = if rc.is_positive() {
            if u[j] >= INF {
                return false;
            }
            u[j]
        } else {
            if l[j] <= -INF {
                return false;
            }
            l[j]
        };
        g -= &rc * q(side);
        margin += rc.abs() * &feas * (&one + q(side.abs()));
    }
    g > margin
}

/// Is `y` (in either orientation), corrected exactly on its open columns, a Farkas
/// certificate that `{A x = b, l ≤ x ≤ u}` is empty? `false` decides nothing, and is the
/// answer once `deadline`, the calling solve's, passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn farkas_exact_open_by(
    deadline: Option<crate::clock::Instant>,
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    // The simplex passes its working box, which also carries its `m` artificial
    // columns after the `n` real ones (`lb.len() == n + m`); like the float verifier,
    // only the real columns' sides enter the certificate.
    if y.len() != m || b.len() != m || l.len() < n || u.len() < n {
        return false;
    }
    let (l, u) = (&l[..n], &u[..n]);
    if !y.iter().chain(b).chain(l).chain(u).all(|v| v.is_finite()) {
        return false;
    }
    let key = (m, n, cols.raw().2.len());
    if backoff_skips(key) {
        crate::profile::incr(crate::profile::Ctr::FarkasExactBackoff);
        return false;
    }
    // #2225: the same system proved empty by the previous check on this thread.
    if proved_again(cols, n, b, l, u) {
        crate::profile::incr(crate::profile::Ctr::FarkasExactProvedAgain);
        return true;
    }
    crate::profile::incr(crate::profile::Ctr::FarkasExactAttempt);
    let _t = crate::profile::Timer::new(crate::profile::Phase::FarkasExactOpen);
    // The `check` modes compare two routes, which a deadline could cut at different
    // places, so they run without one.
    let checking = ff_mode() == FfMode::Check || float_cert_mode() == FloatCert::Check;
    let _dl = CheckDeadline::enter(if checking { None } else { deadline });
    let ok = !deadline_passed() && farkas_exact_open_try(y, cols, n, b, l, u);
    if !ok && deadline_passed() {
        // Not a refusal of this structure, which is what the backoff counts.
        crate::profile::incr(crate::profile::Ctr::FarkasExactDeadline);
        return false;
    }
    backoff_record(key, ok);
    if ok {
        remember_proved(cols, n, b, l, u);
    }
    ok
}

/// [`farkas_exact_open_by`] without a deadline.
#[cfg(test)]
pub(crate) fn farkas_exact_open(
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    farkas_exact_open_by(None, y, cols, n, m, b, l, u)
}

/// The last system this thread's exact check proved empty, and the ray that did it.
struct Proved {
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    vals: Vec<f64>,
    b: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    ray: Option<Vec<f64>>,
}

thread_local! {
    static PROVED: std::cell::RefCell<Option<Proved>> = const { std::cell::RefCell::new(None) };
}

/// The real columns' part of the CSC arrays.
fn real_part(cols: &SparseCols, n: usize) -> (&[usize], &[usize], &[f64]) {
    let (ptr, idx, vals) = cols.raw();
    let nnz = ptr[n];
    (&ptr[..=n], &idx[..nnz], &vals[..nnz])
}

/// #2225: record that `{A x = b, l <= x <= u}` was proved empty
/// (`DISCOPT_FARKAS_EXPORT_CERTIFIED`). The dual simplex verifies an infeasible
/// cost-perturbed solve's ray and then, one frame up, verifies the returned ray again
/// on the same `A`, `b`, `l`, `u` (only the costs differ, and no certificate reads
/// them); with open columns that second verification repeated the whole exact
/// correction. Measured on a MIPcc27 `jjliu_clique` IIS probe: 5,952 exact attempts
/// for 2,958 infeasible node LPs.
fn remember_proved(cols: &SparseCols, n: usize, b: &[f64], l: &[f64], u: &[f64]) {
    if !export_certified_enabled() {
        return;
    }
    let (ptr, idx, vals) = real_part(cols, n);
    let ray = CERT_RAY.with(|c| c.borrow().clone());
    PROVED.with(|p| {
        *p.borrow_mut() = Some(Proved {
            col_ptr: ptr.to_vec(),
            row_idx: idx.to_vec(),
            vals: vals.to_vec(),
            b: b.to_vec(),
            l: l.to_vec(),
            u: u.to_vec(),
            ray,
        });
    });
}

/// Whether this exact system (every array equal, entry by entry) is the one
/// [`remember_proved`] recorded; if so its ray is offered for export again. Emptiness
/// is a property of the system, not of the candidate ray, so the earlier proof stands
/// for any `y`.
fn proved_again(cols: &SparseCols, n: usize, b: &[f64], l: &[f64], u: &[f64]) -> bool {
    if !export_certified_enabled() {
        return false;
    }
    let (ptr, idx, vals) = real_part(cols, n);
    PROVED.with(|p| {
        let p = p.borrow();
        let Some(pr) = p.as_ref() else { return false };
        let same = pr.b == b
            && pr.l == l
            && pr.u == u
            && pr.col_ptr == ptr
            && pr.row_idx == idx
            && pr.vals == vals;
        if same {
            CERT_RAY.with(|c| *c.borrow_mut() = pr.ray.clone());
        }
        same
    })
}

/// Consecutive refusals on one LP structure before the check backs off.
const BACKOFF_AFTER: u32 = 32;
/// While backed off, one attempt in this many still runs (a success resets).
const BACKOFF_EVERY: u32 = 32;

/// LP structures the backoff remembers per thread (least recently used goes first).
const BACKOFF_SLOTS: usize = 8;

/// One remembered structure: its key `(rows, columns, nonzeros)`, its run of
/// consecutive refusals, and the attempts made since backing off.
type BackoffSlot = ((usize, usize, usize), u32, u32);

thread_local! {
    /// Per thread: the last [`BACKOFF_SLOTS`] LP structures checked, most recent last.
    /// #2614: one slot was not enough. A spatial tree alternates between a node LP and
    /// its retry (more rows and columns), so a single remembered key reset on every
    /// switch: on the #1858 seed-41 hull model the runs of one key were at most 30
    /// long, under [`BACKOFF_AFTER`], and 50,624 attempts were all refused.
    static BACKOFF: std::cell::RefCell<Vec<BackoffSlot>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether the backoff work limit is on (`DISCOPT_FARKAS_EXACT_BACKOFF`, read once;
/// default ON, `=0` opts out). See [`backoff_skips`].
fn backoff_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DISCOPT_FARKAS_EXACT_BACKOFF") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_FARKAS_EXACT_BACKOFF={other:?}: expected 0 or 1"),
        },
    })
}

/// #2225: a deterministic work limit on the exact check. After [`BACKOFF_AFTER`]
/// consecutive refusals on the same LP structure, only every [`BACKOFF_EVERY`]-th
/// attempt runs until one certifies. A refusal is always sound (the LP stays
/// `Numerical` and its node is not pruned), so skipping an attempt can only leave a
/// node unpruned, never prune a wrong one.
///
/// Why it is needed. A float ray whose open columns are nearly but not exactly
/// dependent has no exact certificate at all: the exact correction must zero more
/// independent columns than the float rank suggests, and the ray it leaves is zero.
/// Measured on MIPcc27 dell IIS probes: the presolved node LPs hold free columns whose
/// float rank is 15 and exact rank 16 (singular values down to 1.7e-16); all 1,840
/// exact attempts were refused and took 9.5 of the probe's 9.7 s, where the same
/// probe without presolve certifies in 0.45 s. Structure is the key because the
/// refusal is a property of the matrix, not of the node's bounds.
fn backoff_skips(key: (usize, usize, usize)) -> bool {
    if !backoff_enabled() {
        return false;
    }
    BACKOFF.with(|c| {
        let mut slots = c.borrow_mut();
        let Some(i) = slots.iter().position(|s| s.0 == key) else {
            return false;
        };
        // A lookup is a use: move the slot to the most-recent end, so a key that is
        // mostly skipped is not evicted and given its BACKOFF_AFTER attempts again
        // (#2614 review).
        let mut slot = slots.remove(i);
        let skip = slot.1 >= BACKOFF_AFTER && {
            slot.2 += 1;
            slot.2 % BACKOFF_EVERY != 0
        };
        slots.push(slot);
        skip
    })
}

fn backoff_record(key: (usize, usize, usize), ok: bool) {
    BACKOFF.with(|c| {
        let mut slots = c.borrow_mut();
        let mut slot = match slots.iter().position(|s| s.0 == key) {
            Some(i) => slots.remove(i),
            None => (key, 0, 0),
        };
        if ok {
            slot.1 = 0;
            slot.2 = 0;
        } else {
            slot.1 = slot.1.saturating_add(1);
        }
        if slots.len() >= BACKOFF_SLOTS {
            slots.remove(0);
        }
        slots.push(slot);
    });
}

/// The check itself, both orientations ([`farkas_exact_open_by`] adds the backoff), on
/// the fraction-free route when it applies (#2720, [`ff_mode`]): no [`crate::work`]
/// sink is installed on this thread. If a fraction-free solve could not show it stayed
/// under the reference's work caps, the attempt is redone the reference way from the
/// same state, so the answer, and the ray handed back, are the reference's.
fn farkas_exact_open_try(
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    if ff_mode() == FfMode::Off {
        return farkas_exact_open_try_inner(y, cols, n, b, l, u);
    }
    if crate::work::metered() {
        crate::profile::incr(crate::profile::Ctr::FarkasFfMetered);
        let _t = crate::profile::Timer::new(crate::profile::Phase::FarkasExactMetered);
        return farkas_exact_open_try_inner(y, cols, n, b, l, u);
    }
    crate::profile::incr(crate::profile::Ctr::FarkasFfAttempt);
    let ray_before = CERT_RAY.with(|c| c.borrow().clone());
    let ok = {
        let _ff = FfScope::enter();
        farkas_exact_open_try_inner(y, cols, n, b, l, u)
    };
    if !FF_OVERCAP.with(|c| c.get()) {
        return ok;
    }
    crate::profile::incr(crate::profile::Ctr::FarkasFfRerun);
    CERT_RAY.with(|c| *c.borrow_mut() = ray_before);
    farkas_exact_open_try_inner(y, cols, n, b, l, u)
}

fn farkas_exact_open_try_inner(
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    if basis_solve_enabled() && certify_from_basis(cols, n, b.len(), b, l, u) {
        crate::profile::incr(crate::profile::Ctr::FarkasExactRescue);
        return true;
    }
    let seed = noise_open_columns(y, cols, n, l, u);
    crate::profile::incr_by(crate::profile::Ctr::FarkasExactSeedCols, seed.len() as u64);
    for sgn in [1.0f64, -1.0] {
        let ys: Vec<f64> = y.iter().map(|v| sgn * v).collect();
        // The corrected ray goes back in the caller's orientation.
        let _sign = CandSign::set(sgn);
        // #2225: hold the noise-level open columns from the start (one elimination
        // instead of a dozen growing ones); if that system is inconsistent, the
        // round-by-round correction decides, as before. Either way only the exact
        // inequality at the end certifies.
        let oriented;
        let seed = if small_correction_enabled() {
            oriented = orient_seed(&seed, &ys, cols, l, u);
            &oriented
        } else {
            &seed
        };
        if !seed.is_empty() && certify_one(&ys, cols, n, b, l, u, seed) {
            crate::profile::incr(crate::profile::Ctr::FarkasExactRescue);
            crate::profile::incr(crate::profile::Ctr::FarkasExactSeeded);
            if sgn < 0.0 {
                crate::profile::incr(crate::profile::Ctr::FarkasRescueNeg);
            }
            return true;
        }
        if certify_one(&ys, cols, n, b, l, u, &[]) {
            crate::profile::incr(crate::profile::Ctr::FarkasExactRescue);
            if sgn < 0.0 {
                crate::profile::incr(crate::profile::Ctr::FarkasRescueNeg);
            }
            return true;
        }
    }
    false
}

/// #2722: the columns of `seed` (from [`noise_open_columns`]) worth holding for the
/// orientation `ys`: free columns, and a one-sided open column only when the float sign
/// of `(Aᵀys)_j` does not already select its finite side (`u_j = INF`: `t >= 0`;
/// `l_j = -INF`: `t <= 0`). Holding a column at an exact zero it does not need adds an
/// equation to the correction, and with nearly dependent columns that forces a large
/// `dy`. Only the starting set changes: a column left out whose exact reduced cost
/// selects its open side is held by the first correction round. Measured on `vol1`
/// (all 214 open columns are `[0, INF)`): the seeded attempt was refuted in both checks
/// and the unseeded rounds certified (59 ms exact); oriented, the seeded attempt
/// certifies (20 ms).
fn orient_seed(seed: &[usize], ys: &[f64], cols: &SparseCols, l: &[f64], u: &[f64]) -> Vec<usize> {
    seed.iter()
        .copied()
        .filter(|&j| {
            let (lo_open, up_open) = (l[j] <= -INF, u[j] >= INF);
            if lo_open && up_open {
                return true;
            }
            let (rows, vals) = cols.col(j);
            let t: f64 = rows.iter().zip(vals).map(|(&i, &a)| a * ys[i]).sum();
            (up_open && t >= 0.0) || (lo_open && t <= 0.0)
        })
        .collect()
}

/// #2225: the open columns of `y`'s support whose float reduced cost `(Aᵀy)_j` is
/// rounding noise, `|(Aᵀy)_j| <= 1e-9 Σ_i |a_ij y_i|`. A float ray of an infeasible
/// system with open columns is a rounded certificate whose reduced cost on those
/// columns is exactly zero, so the correction holds them at zero anyway; the round-by-
/// round loop found them a few at a time (measured on MIPcc27 `bell3ainf` IIS probes:
/// ~12 rounds and ~83 held columns per call, each round re-eliminating the whole held
/// set over the rationals). Only a choice of which columns to correct: the result is
/// still checked exactly.
fn noise_open_columns(y: &[f64], cols: &SparseCols, n: usize, l: &[f64], u: &[f64]) -> Vec<usize> {
    let open: Vec<usize> = (0..n).filter(|&j| l[j] <= -INF || u[j] >= INF).collect();
    let mut zero = Vec::new();
    let mut seed = Vec::new();
    for &j in &open {
        let (rows, vals) = cols.col(j);
        let (mut t, mut mag) = (0.0f64, 0.0f64);
        for (k, &i) in rows.iter().enumerate() {
            let p = vals[k] * y[i];
            t += p;
            mag += p.abs();
        }
        if mag > 0.0 && t.abs() <= 1e-9 * mag {
            seed.push(j);
        } else if mag == 0.0 {
            zero.push(j);
        }
    }
    {
        // Open columns off `y`'s support that share a row with a seed column: the
        // correction moves `y` on those rows, and would hold them a round later
        // (measured on the same probes: 1100 rounds -> 190, 1318 eliminations -> 408,
        // every certificate still found by the seeded attempt).
        let m = (0..n)
            .flat_map(|j| cols.col(j).0.iter().copied())
            .max()
            .map_or(0, |v| v + 1);
        let mut touched = vec![false; m];
        for &j in &seed {
            for &i in cols.col(j).0 {
                touched[i] = true;
            }
        }
        for j in zero {
            if cols.col(j).0.iter().any(|&i| touched[i]) {
                seed.push(j);
            }
        }
        seed.sort_unstable();
    }
    seed
}

#[cfg(test)]
mod tests {

    /// #2720: a task entered with its spawner's state runs under that state, whatever
    /// scope the executing thread holds, and leaves that scope as it found it.
    #[test]
    fn trust_float_carry_runs_a_task_under_its_spawners_state_2720() {
        let spawner = trust_float_state();
        assert!(!trust_float_infeasible());
        let held = TrustFloatInfeasible::enter();
        assert!(trust_float_infeasible());
        {
            // A stolen task from a spawner outside any sub-MIP.
            let _c = TrustFloatCarry::enter(spawner);
            assert!(!trust_float_infeasible());
            // A task spawned inside one.
            let _d = TrustFloatCarry::enter(1);
            assert!(trust_float_infeasible());
        }
        assert!(trust_float_infeasible());
        drop(held);
        assert!(!trust_float_infeasible());
        assert_eq!(trust_float_state(), spawner);
    }

    /// #2225: the backoff engages only after `BACKOFF_AFTER` consecutive refusals on
    /// one structure, lets every `BACKOFF_EVERY`-th attempt through, and resets on a
    /// success. #2614: a check on another structure no longer resets it; only being
    /// evicted, after `BACKOFF_SLOTS` other structures, does.
    #[test]
    fn exact_backoff_counts_refusals_per_structure_2225() {
        let (a, b) = ((3, 5, 9), (4, 5, 9));
        BACKOFF.with(|c| c.borrow_mut().clear()); // fresh state on this thread
        for _ in 0..BACKOFF_AFTER {
            assert!(!backoff_skips(a));
            backoff_record(a, false);
        }
        let mut ran = 0;
        for k in 1..=2 * BACKOFF_EVERY {
            if !backoff_skips(a) {
                ran += 1;
                assert_eq!(k % BACKOFF_EVERY, 0, "only every BACKOFF_EVERY-th runs");
                backoff_record(a, false);
            }
        }
        assert_eq!(ran, 2);
        assert!(!backoff_skips(b), "another structure is not backed off");
        backoff_record(b, false);
        assert!(
            backoff_skips(a),
            "another structure does not reset the run (#2614)"
        );
        for i in 0..BACKOFF_SLOTS {
            backoff_record((100 + i, 1, 1), false);
        }
        assert!(!backoff_skips(a), "an evicted structure starts afresh");
        for _ in 0..BACKOFF_AFTER {
            backoff_record(a, false);
        }
        assert!(backoff_skips(a));
        backoff_record(a, true);
        assert!(!backoff_skips(a), "a success resets the run");
    }

    /// #2614: two structures checked alternately, in runs shorter than
    /// `BACKOFF_AFTER` (the node LP and its retry, as on the #1858 seed-41 hull
    /// model), both back off once each has `BACKOFF_AFTER` refusals in total.
    /// #2614 review: a skipped lookup refreshes the slot's LRU position, so a key that
    /// is backed off and mostly skipped survives bursts of other structures. Before,
    /// a skip left the slot where it was: after `BACKOFF_SLOTS` other keys recorded
    /// failures it was evicted and ran its `BACKOFF_AFTER` attempts again.
    #[test]
    fn exact_backoff_skip_refreshes_lru_2614() {
        let hot = (7, 7, 7);
        BACKOFF.with(|c| c.borrow_mut().clear());
        for _ in 0..BACKOFF_AFTER {
            assert!(!backoff_skips(hot));
            backoff_record(hot, false);
        }
        let mut ran = 0;
        for round in 0..20usize {
            // One lookup of `hot` (mostly a skip), then BACKOFF_SLOTS - 1 other
            // structures, each recording a failure.
            if !backoff_skips(hot) {
                ran += 1;
                backoff_record(hot, false);
            }
            for k in 0..BACKOFF_SLOTS - 1 {
                let other = (1000 + round, k, 0);
                if !backoff_skips(other) {
                    backoff_record(other, false);
                }
            }
        }
        // 20 lookups after backing off: at most one in BACKOFF_EVERY runs. Without
        // the refresh `hot` is evicted and runs on every lookup (20).
        assert!(ran <= 20 / BACKOFF_EVERY + 1, "ran {ran} of 20");
    }

    #[test]
    fn exact_backoff_survives_alternating_structures_2614() {
        let (a, b) = ((166, 208, 692), (166, 374, 858));
        BACKOFF.with(|c| c.borrow_mut().clear());
        let (mut ran_a, mut ran_b) = (0, 0);
        for _ in 0..40 {
            for _ in 0..8 {
                if !backoff_skips(a) {
                    ran_a += 1;
                    backoff_record(a, false);
                }
            }
            for _ in 0..14 {
                if !backoff_skips(b) {
                    ran_b += 1;
                    backoff_record(b, false);
                }
            }
        }
        // 320 checks of `a`: 32 before backing off, then one in 32 of the other 288.
        assert_eq!(ran_a, BACKOFF_AFTER + 288 / BACKOFF_EVERY);
        // 560 checks of `b`: 32, then one in 32 of 528.
        assert_eq!(ran_b, BACKOFF_AFTER + 528 / BACKOFF_EVERY);
    }

    use super::*;

    /// The pre-#2225 `certify_one`, verbatim: every round re-evaluates every open
    /// column exactly and re-solves the whole held set. The reference the faster
    /// routine must agree with.
    fn certify_one_reference(
        y: &[f64],
        cols: &SparseCols,
        n: usize,
        b: &[f64],
        l: &[f64],
        u: &[f64],
    ) -> bool {
        let mut yq: Vec<BigRational> = y.iter().map(|&v| q(v)).collect();
        let open_cols: Vec<usize> = (0..n).filter(|&j| l[j] <= -INF || u[j] >= INF).collect();
        let mut held: BTreeSet<usize> = BTreeSet::new();
        let mut spent = 0u64;
        for round in 0..=MAX_ROUNDS {
            let wrong: Vec<usize> = open_cols
                .iter()
                .copied()
                .filter(|&j| selects_open(&reduced(cols, j, &yq), l[j], u[j]))
                .collect();
            if wrong.is_empty() {
                break;
            }
            if round == MAX_ROUNDS {
                return false;
            }
            held.extend(wrong);
            if held.len() > MAX_COLUMNS {
                return false;
            }
            let set: Vec<usize> = held.iter().copied().collect();
            let rhs: Vec<BigRational> = set.iter().map(|&j| -reduced(cols, j, &yq)).collect();
            let Some(dy) = solve_rect(cols, &set, &rhs, &mut spent) else {
                return false;
            };
            for (i, v) in dy {
                yq[i] += v;
            }
        }
        let feas = q(super::super::primal::AUDIT_FEAS);
        let one = BigRational::one();
        let mut g = BigRational::zero();
        let mut margin = BigRational::zero();
        for (bi, yi) in b.iter().zip(&yq) {
            if yi.is_zero() {
                continue;
            }
            if *bi != 0.0 {
                g += q(*bi) * yi;
            }
            margin += yi.abs() * &feas * (&one + q(bi.abs()));
        }
        for j in 0..n {
            let rc = reduced(cols, j, &yq);
            if rc.is_zero() {
                continue;
            }
            let side = if rc.is_positive() {
                if u[j] >= INF {
                    return false;
                }
                u[j]
            } else {
                if l[j] <= -INF {
                    return false;
                }
                l[j]
            };
            g -= &rc * q(side);
            margin += rc.abs() * &feas * (&one + q(side.abs()));
        }
        g > margin
    }

    fn reference(y: &[f64], c: &SparseCols, n: usize, b: &[f64], l: &[f64], u: &[f64]) -> bool {
        [1.0f64, -1.0].iter().any(|s| {
            let ys: Vec<f64> = y.iter().map(|v| s * v).collect();
            certify_one_reference(&ys, c, n, b, l, u)
        })
    }

    /// Deterministic LCG (no `rand` dependency in this crate's tests).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn int(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % ((hi - lo + 1) as u64)) as i64
        }
    }

    /// One random system `A x = b`, `l <= x <= u` with open columns, and a float ray.
    /// `planted`: an exact certificate `y*` (small integers) exists -- every open
    /// column's reduced cost is exactly zero under it and `b` beats the box supremum by
    /// a margin -- and the ray handed over is `y*/3` in floating point, so its reduced
    /// costs on the open columns are rounding noise, not zero (what the simplex hands
    /// over). Else `b = A x0` for a point `x0` of the box: feasible.
    #[allow(clippy::type_complexity)]
    fn random_case(
        r: &mut Lcg,
        planted: bool,
    ) -> (
        SparseCols,
        usize,
        usize,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        let m = r.int(2, 6) as usize;
        let n = r.int(3, 10) as usize;
        let ystar: Vec<f64> = (0..m).map(|_| r.int(-3, 3) as f64).collect();
        let mut a = vec![0.0; m * n];
        let (mut l, mut u) = (vec![0.0; n], vec![0.0; n]);
        for j in 0..n {
            for i in 0..m {
                if r.int(0, 2) > 0 {
                    // Decimal entries make the float ray's reduced costs inexact.
                    a[i * n + j] = r.int(-9, 9) as f64 * if r.int(0, 1) == 0 { 1.0 } else { 0.1 };
                }
            }
            match r.int(0, 3) {
                0 => (l[j], u[j]) = (-INF, INF),
                1 => (l[j], u[j]) = (r.int(-3, 0) as f64, INF),
                2 => (l[j], u[j]) = (-INF, r.int(0, 3) as f64),
                _ => (l[j], u[j]) = (r.int(-3, 0) as f64, r.int(0, 3) as f64),
            }
            let open = l[j] <= -INF || u[j] >= INF;
            if planted && open {
                // Make (A^T y*)_j exactly zero: put an integer entry on a row where
                // y* is nonzero, chosen to cancel the rest exactly (y* integer).
                if let Some(k) = (0..m).find(|&i| ystar[i] != 0.0) {
                    for i in 0..m {
                        a[i * n + j] = a[i * n + j].round();
                    }
                    let rest: f64 = (0..m)
                        .filter(|&i| i != k)
                        .map(|i| a[i * n + j] * ystar[i])
                        .sum();
                    a[k * n + j] = -rest / ystar[k];
                    if a[k * n + j] != a[k * n + j].round() {
                        // Not an exact integer: scale the column so it is.
                        for i in 0..m {
                            a[i * n + j] *= ystar[k];
                        }
                        a[k * n + j] = -rest;
                    }
                } else {
                    for i in 0..m {
                        a[i * n + j] = 0.0;
                    }
                }
            }
        }
        let c = csc(&a, m, n);
        let b: Vec<f64> = if planted {
            // b^T y* = sup over the box of (A^T y*)^T x, plus a clear margin: put it all
            // on one row where y* is nonzero.
            let mut sup = 0.0;
            for j in 0..n {
                let rc: f64 = (0..m).map(|i| a[i * n + j] * ystar[i]).sum();
                if rc > 0.0 {
                    sup += rc * if u[j] >= INF { 0.0 } else { u[j] };
                } else if rc < 0.0 {
                    sup += rc * if l[j] <= -INF { 0.0 } else { l[j] };
                }
            }
            let mut b = vec![0.0; m];
            if let Some(k) = (0..m).find(|&i| ystar[i] != 0.0) {
                b[k] = (sup + 1.0) / ystar[k];
            }
            b
        } else {
            let x0: Vec<f64> = (0..n)
                .map(|j| match (l[j] > -INF, u[j] < INF) {
                    (true, true) => 0.5 * (l[j] + u[j]),
                    (true, false) => l[j] + 1.0,
                    (false, true) => u[j] - 1.0,
                    (false, false) => r.int(-2, 2) as f64,
                })
                .collect();
            (0..m)
                .map(|i| (0..n).map(|j| a[i * n + j] * x0[j]).sum())
                .collect()
        };
        let y: Vec<f64> = if planted {
            ystar.iter().map(|v| v / 3.0).collect()
        } else {
            (0..m).map(|_| r.int(-5, 5) as f64 / 7.0).collect()
        };
        (c, m, n, b, l, u, y)
    }

    /// #2225: the faster routine (held columns not re-evaluated, float sign screens, a
    /// seeded first elimination, a float refutation of the final inequality) certifies
    /// every ray the reference certifies, and never certifies a feasible system.
    #[test]
    fn faster_routine_certifies_whatever_the_reference_does_2225() {
        let mut r = Lcg(0x2225);
        let (mut both, mut only_new, mut feasible_checked) = (0usize, 0usize, 0usize);
        for k in 0..3000 {
            let planted = k % 2 == 0;
            let (c, m, n, b, l, u, y) = random_case(&mut r, planted);
            let new = farkas_exact_open(&y, &c, n, m, &b, &l, &u);
            if planted {
                let old = reference(&y, &c, n, &b, &l, &u);
                assert!(
                    !old || new,
                    "case {k}: the reference certifies, the new routine refuses"
                );
                both += (old && new) as usize;
                only_new += (!old && new) as usize;
            } else {
                assert!(!new, "case {k}: a feasible system was certified empty");
                feasible_checked += 1;
            }
        }
        // The probe fired: planted certificates were found, feasible systems checked.
        assert!(both > 300, "only {both} planted certificates found by both");
        assert_eq!(feasible_checked, 1500);
        eprintln!("certified by both {both}, by the new routine only {only_new}");
    }

    /// #2225: `float_sign` never disagrees with the exact sign.
    #[test]
    fn float_sign_agrees_with_the_exact_sign() {
        let mut r = Lcg(7);
        let mut decided = 0;
        for _ in 0..3000 {
            let m = r.int(1, 8) as usize;
            let a: Vec<f64> = (0..m)
                .map(|_| r.int(-9, 9) as f64 * 0.1f64.powi(r.int(0, 3) as i32))
                .collect();
            let c = csc(&a, m, 1);
            // Rays with exactly cancelling and near-cancelling entries.
            let y: Vec<f64> = (0..m)
                .map(|_| r.int(-9, 9) as f64 / (r.int(1, 7) as f64))
                .collect();
            let yq: Vec<BigRational> = y.iter().map(|&v| q(v)).collect();
            let exact = reduced(&c, 0, &yq);
            if let Some(sg) = float_sign(&c, 0, &y) {
                decided += 1;
                let want = if exact.is_positive() {
                    1
                } else if exact.is_negative() {
                    -1
                } else {
                    0
                };
                assert_eq!(sg, want, "a={a:?} y={y:?}");
            }
        }
        assert!(
            decided > 2000,
            "only {decided} signs decided in floating point"
        );
    }

    /// #2225: whenever `float_certifies` certifies, the exact inequality holds; and it
    /// does fire (it is the fast path, not a no-op). Random boxes and rays, including
    /// near-zero margins where only the exact evaluation can decide.
    #[test]
    fn float_certification_never_disagrees_with_the_exact_test_2225() {
        let mut r = Lcg(11);
        let (mut fired, mut exact_true) = (0, 0);
        for _ in 0..4000 {
            let m = r.int(1, 5) as usize;
            let n = r.int(1, 6) as usize;
            let a: Vec<f64> = (0..m * n)
                .map(|_| r.int(-9, 9) as f64 * 0.1f64.powi(r.int(0, 2) as i32))
                .collect();
            let c = csc(&a, m, n);
            let l: Vec<f64> = (0..n).map(|_| -(r.int(0, 4) as f64)).collect();
            let u: Vec<f64> = (0..n)
                .zip(&l)
                .map(|(_, lo)| lo + r.int(0, 5) as f64 / r.int(1, 3) as f64)
                .collect();
            // b near the box image of the rows: some certify by a wide margin, some by
            // nothing, some by less than the solver's tolerance.
            let b: Vec<f64> = (0..m)
                .map(|_| r.int(-40, 40) as f64 / 4.0 + r.int(-1, 1) as f64 * 1e-9)
                .collect();
            let y: Vec<f64> = (0..m)
                .map(|_| r.int(-9, 9) as f64 / (r.int(1, 7) as f64))
                .collect();
            let yq: Vec<BigRational> = y.iter().map(|&v| q(v)).collect();
            let held = BTreeSet::new();
            let ex = exact_final(&yq, &c, n, &b, &l, &u);
            exact_true += ex as usize;
            if float_certifies(&yq, &held, &c, n, &b, &l, &u) {
                fired += 1;
                assert!(ex, "a={a:?} b={b:?} l={l:?} u={u:?} y={y:?}");
            }
        }
        assert!(fired > 200, "float certification fired {fired} times");
        assert!(fired <= exact_true);
    }

    /// #2225: the row form of the final test returns the column form's answer
    /// whenever it returns one, and decides most cases itself.
    #[test]
    fn row_form_final_matches_the_column_form_2225() {
        let mut r = Lcg(23);
        let (mut decided, mut total, mut yes) = (0, 0, 0);
        for _ in 0..4000 {
            let m = r.int(1, 5) as usize;
            let n = r.int(1, 6) as usize;
            let a: Vec<f64> = (0..m * n)
                .map(|_| r.int(-9, 9) as f64 * 0.1f64.powi(r.int(0, 2) as i32))
                .collect();
            let c = csc(&a, m, n);
            let l: Vec<f64> = (0..n)
                .map(|_| {
                    if r.int(0, 6) == 0 {
                        -INF
                    } else {
                        -(r.int(0, 4) as f64)
                    }
                })
                .collect();
            let u: Vec<f64> = (0..n)
                .zip(&l)
                .map(|(_, lo)| {
                    if r.int(0, 6) == 0 {
                        INF
                    } else {
                        lo.max(-4.0) + r.int(0, 5) as f64 / r.int(1, 3) as f64
                    }
                })
                .collect();
            let b: Vec<f64> = (0..m)
                .map(|_| r.int(-40, 40) as f64 / 4.0 + r.int(-1, 1) as f64 * 1e-9)
                .collect();
            // Rational rays with large denominators, as the exact correction makes.
            let yq: Vec<BigRational> = (0..m)
                .map(|_| {
                    BigRational::new(
                        num_bigint::BigInt::from(r.int(-90, 90)),
                        num_bigint::BigInt::from(r.int(1, 97)),
                    )
                })
                .collect();
            let ex = exact_final(&yq, &c, n, &b, &l, &u);
            total += 1;
            yes += ex as usize;
            if let Some(v) = final_by_rows(&yq, &c, n, &b, &l, &u) {
                decided += 1;
                assert_eq!(v, ex, "a={a:?} b={b:?} l={l:?} u={u:?} y={yq:?}");
            }
        }
        assert!(yes > 100, "only {yes} certificates in the sample");
        assert!(
            decided * 10 > total * 9,
            "row form decided {decided} of {total}"
        );
    }

    /// A float with a random sign and mantissa over a wide exponent range: zero,
    /// subnormals, and magnitudes from 1e-300 to 1e300.
    fn wild_float(r: &mut Lcg) -> f64 {
        let mant = (r.next() as f64) / (1u64 << 31) as f64 + 0.5;
        let sign = if r.int(0, 1) == 0 { 1.0 } else { -1.0 };
        match r.int(0, 9) {
            0 => 0.0,
            1 => sign * f64::from_bits(r.next() % (1u64 << 52)), // subnormal
            2 => sign * mant * 10f64.powi(r.int(-300, 300) as i32),
            _ => sign * mant * 2f64.powi(r.int(-40, 40) as i32),
        }
    }

    /// #2648: [`Dyadic`] is exact, and agrees with [`BigRational`] in value and in the
    /// bit lengths the work count is charged by.
    #[test]
    fn dyadic_matches_rational_2648() {
        let mut r = Lcg(2648);
        let mut checks = 0usize;
        for _ in 0..3000 {
            let (a, b) = (wild_float(&mut r), wild_float(&mut r));
            let (da, db) = (Dyadic::from_f64(a), Dyadic::from_f64(b));
            assert_eq!(da.to_rational(), q(a), "{a:e}");
            assert_eq!(da.bits(), bits(&q(a)), "{a:e}");
            let p = da.mul(&db);
            assert_eq!(p.to_rational(), q(a) * q(b));
            let mut s = da.clone();
            s.add_assign(&db);
            let qs = q(a) + q(b);
            assert_eq!(s.to_rational(), qs, "{a:e} + {b:e}");
            assert_eq!(s.bits(), bits(&qs));
            let mut z = da.clone();
            z.add_assign(&da.neg());
            assert!(z.is_zero() && z.to_rational().is_zero());
            let back = Dyadic::from_rational(&qs).expect("a sum of floats is dyadic");
            assert_eq!(back.to_rational(), qs);
            assert_eq!(back.sign(), s.sign());
            checks += 8;
        }
        // An odd factor in the denominator is not dyadic.
        let third = BigRational::new(BigInt::from(1), BigInt::from(3));
        assert!(Dyadic::from_rational(&third).is_none());
        assert!(Dyadic::from_rational(&BigRational::from_integer(BigInt::from(12))).is_some());
        assert!(checks > 20_000, "{checks}");
    }

    /// #2648: [`reduced_dyadic`] returns [`reduced`]'s value and charges the same work.
    #[test]
    fn reduced_dyadic_matches_value_and_work_2648() {
        let mut r = Lcg(0x2648);
        let mut compared = 0usize;
        for _ in 0..400 {
            let m = r.int(1, 12) as usize;
            let n = r.int(1, 8) as usize;
            let a: Vec<f64> = (0..m * n)
                .map(|_| {
                    if r.int(0, 2) == 0 {
                        0.0
                    } else {
                        wild_float(&mut r)
                    }
                })
                .collect();
            let c = csc(&a, m, n);
            let yq: Vec<BigRational> = (0..m).map(|_| q(wild_float(&mut r))).collect();
            let yd = to_dyadics(&yq).expect("a float ray is dyadic");
            for j in 0..n {
                let (_s1, w1) = crate::work::Scope::new_solve(None);
                let v1 = reduced(&c, j, &yq);
                let (_s2, w2) = crate::work::Scope::new_solve(None);
                let v2 = reduced_dyadic(&c, j, &yd);
                assert_eq!(v1, v2);
                assert_eq!(
                    w1.get(crate::work::Kind::ExactLimb),
                    w2.get(crate::work::Kind::ExactLimb)
                );
                compared += 1;
            }
        }
        assert!(compared > 1000, "{compared}");
    }

    /// #2648: on dyadic (float) rays the row form, now summed without a gcd, still
    /// returns the column form's answer whenever it returns one.
    #[test]
    fn row_form_final_on_float_rays_matches_the_column_form_2648() {
        let mut r = Lcg(0xF1A7);
        let (mut decided, mut total, mut yes) = (0, 0, 0);
        for _ in 0..4000 {
            let m = r.int(1, 5) as usize;
            let n = r.int(1, 6) as usize;
            let a: Vec<f64> = (0..m * n)
                .map(|_| r.int(-9, 9) as f64 * 0.1f64.powi(r.int(0, 2) as i32))
                .collect();
            let c = csc(&a, m, n);
            let l: Vec<f64> = (0..n)
                .map(|_| {
                    if r.int(0, 6) == 0 {
                        -INF
                    } else {
                        -(r.int(0, 4) as f64) * 0.3
                    }
                })
                .collect();
            let u: Vec<f64> = l
                .iter()
                .map(|lo| {
                    if r.int(0, 6) == 0 {
                        INF
                    } else {
                        lo.max(-4.0) + r.int(0, 5) as f64 / 3.0
                    }
                })
                .collect();
            let b: Vec<f64> = (0..m)
                .map(|_| r.int(-40, 40) as f64 / 7.0 + r.int(-1, 1) as f64 * 1e-9)
                .collect();
            // A float ray: `k / 3` rounded, so reduced costs land at rounding noise.
            let yq: Vec<BigRational> = (0..m).map(|_| q(r.int(-9, 9) as f64 / 3.0)).collect();
            assert!(to_dyadics(&yq).is_some());
            let ex = exact_final(&yq, &c, n, &b, &l, &u);
            total += 1;
            yes += ex as usize;
            if let Some(v) = final_by_rows(&yq, &c, n, &b, &l, &u) {
                decided += 1;
                assert_eq!(v, ex, "a={a:?} b={b:?} l={l:?} u={u:?} y={yq:?}");
            }
        }
        assert!(yes > 100, "only {yes} certificates in the sample");
        assert!(
            decided * 10 > total * 9,
            "row form decided {decided} of {total}"
        );
    }

    /// #2225: a [`BasisHint`] is only a starting point. Whatever basis it names, a
    /// feasible system is never certified; a genuine basis ray certifies.
    #[test]
    fn basis_hint_never_certifies_a_feasible_system_2225() {
        let mut r = Lcg(0xBA515);
        let (mut solved, mut checked) = (0usize, 0usize);
        for _ in 0..3000 {
            let (c, m, n, b, l, u, y) = random_case(&mut r, false);
            if n < m {
                continue;
            }
            // A random set of m distinct columns, in random slot order, and a slot.
            let mut basis: Vec<usize> = (0..n).collect();
            for k in (1..n).rev() {
                basis.swap(k, r.int(0, k as i64) as usize);
            }
            basis.truncate(m);
            let slot = r.int(0, m as i64 - 1) as usize;
            let _h = BasisHint::set(&basis, slot);
            let rhs: Vec<BigRational> = (0..m)
                .map(|k| {
                    if k == slot {
                        BigRational::one()
                    } else {
                        BigRational::zero()
                    }
                })
                .collect();
            solved += solve_rect(&c, &basis, &rhs, &mut 0).is_some() as usize;
            assert!(
                !certify_from_basis(&c, n, m, &b, &l, &u),
                "basis {basis:?} slot {slot}"
            );
            assert!(!farkas_exact_open(&y, &c, n, m, &b, &l, &u));
            checked += 1;
        }
        // The probe fired: most random bases gave an exact ray to test.
        assert!(
            checked > 2000 && solved > 1000,
            "checked {checked}, solved {solved}"
        );
        // A genuine one: x0 + x1 + 0.1 x2 - 0.1 x3 = -1 with x0, x1 >= 0 and x2 = x3
        // forced by the second row, x2 free. The basis {x0, x2} has the exact ray
        // y = (1, -0.1), whose reduced cost on the free x2 is exactly zero.
        let a = [1.0, 1.0, 0.1, -0.1, 0.0, 0.0, 1.0, -1.0];
        let c = csc(&a, 2, 4);
        let (b, l, u) = (
            vec![-1.0, 0.0],
            vec![0.0, 0.0, -INF, 0.0],
            vec![INF, INF, INF, INF],
        );
        let _h = BasisHint::set(&[0, 2], 0);
        assert!(certify_from_basis(&c, 4, 2, &b, &l, &u));
    }

    #[test]
    fn float_cert_switch_parses_and_refuses_garbage() {
        assert_eq!(parse_float_cert(""), FloatCert::On);
        assert_eq!(parse_float_cert("0"), FloatCert::Off);
        assert_eq!(parse_float_cert("check"), FloatCert::Check);
        assert!(std::panic::catch_unwind(|| parse_float_cert("yes")).is_err());
    }

    fn csc(a: &[f64], m: usize, n: usize) -> SparseCols {
        SparseCols::from_dense(a, m, n)
    }

    /// The P3.2 probe: rows `-3x0+2x1+3x2+x3 - s3 = 0`, `2x0-x1+3x2 - s4 = 0`,
    /// `s3 <= 4.5`, `s4 <= -2.5`, `x1` free, `x0 >= 0`, `x2, x3 in [0, 3]`.
    /// Infeasible (row3 + 2 row4 forces `x0 + 9x2 + x3 <= -0.5`).
    fn probe() -> (SparseCols, usize, usize, Vec<f64>, Vec<f64>, Vec<f64>) {
        let a = vec![
            -3.0, 2.0, 3.0, 1.0, -1.0, 0.0, //
            2.0, -1.0, 3.0, 0.0, 0.0, -1.0,
        ];
        let (m, n) = (2, 6);
        let b = vec![0.0, 0.0];
        let l = vec![0.0, -INF, 0.0, 0.0, -INF, -INF];
        let u = vec![INF, INF, 3.0, 3.0, 4.5, -2.5];
        (csc(&a, m, n), m, n, b, l, u)
    }

    #[test]
    fn certifies_a_free_column_ray_the_float_check_cannot() {
        let (c, m, n, b, l, u) = probe();
        // A noisy multiple of the true ray (1, 2): x1's reduced cost is ~1e-17, not 0.
        let y = vec![0.333_333_333_333_333_3, 0.666_666_666_666_666_7];
        // The float verifier alone rejects it (the exact fallback is what certifies).
        assert!(!super::super::primal::farkas_ray_certifies_raw(
            &y, &c, n, m, &b, &l, &u
        ));
        assert!(farkas_exact_open(&y, &c, n, m, &b, &l, &u));
    }

    /// #2722: the pivot rule picks which exact solution of the underdetermined
    /// correction is returned. One held column with a tiny entry on the lower row and
    /// a unit entry on the upper one, right-hand side `1e-12`: the legacy rule pivots on
    /// the first row and returns `dy ≈ 1.1`; the Markowitz rule pivots on the large
    /// entry and returns `dy = 1e-12`. Both are exact solutions.
    #[test]
    fn markowitz_pivot_returns_the_small_correction_2722() {
        // Column 0 touches rows 0 (coefficient 2^-40) and 1 (coefficient 1).
        let c = SparseCols::from_csc(vec![0, 2], vec![0, 1], vec![2f64.powi(-40), 1.0]);
        let rhs = vec![q(1e-12)];
        for (markowitz, row) in [(false, 0usize), (true, 1usize)] {
            let mut spent = 0;
            let dy = solve_rect_with(&c, &[0], &rhs, &mut spent, markowitz).expect("consistent");
            assert_eq!(dy.len(), 1, "one unknown pivoted, the other left at zero");
            let (&i, v) = dy.iter().next().unwrap();
            assert_eq!(i, row);
            // The equation holds exactly whichever unknown carries it.
            assert_eq!(q(c.col(0).1[i]) * v, rhs[0]);
        }
    }

    /// #2722: the Markowitz rule solves what the legacy rule solves, on random sparse
    /// consistent systems, and every returned `dy` satisfies every equation exactly;
    /// an inconsistent system is refused by both.
    #[test]
    fn markowitz_pivot_solves_exactly_like_the_legacy_rule_2722() {
        let mut state = 0x2722u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut checked = 0;
        for _ in 0..200 {
            let m = 2 + (rnd() % 7) as usize;
            let k = 1 + (rnd() % 6) as usize;
            let (mut ptr, mut idx, mut val) = (vec![0usize], Vec::new(), Vec::new());
            for _ in 0..k {
                for i in 0..m {
                    if rnd() % 3 == 0 {
                        idx.push(i);
                        let e = (rnd() % 41) as i32 - 20;
                        let s = if rnd() % 2 == 0 { 1.0 } else { -1.0 };
                        val.push(s * (1 + rnd() % 7) as f64 * 2f64.powi(e));
                    }
                }
                ptr.push(idx.len());
            }
            let c = SparseCols::from_csc(ptr, idx, val);
            let set: Vec<usize> = (0..k).collect();
            // A consistent right-hand side: A_Sᵀ z for a random z, sometimes perturbed.
            let z: Vec<f64> = (0..m).map(|_| (rnd() % 9) as f64 - 4.0).collect();
            let perturb = rnd() % 4 == 0;
            let rhs: Vec<BigRational> = set
                .iter()
                .enumerate()
                .map(|(t, &j)| {
                    let (rows, vals) = c.col(j);
                    let mut s = BigRational::zero();
                    for (a, &i) in rows.iter().enumerate() {
                        s += q(vals[a]) * q(z[i]);
                    }
                    if perturb && t == 0 {
                        s += BigRational::one();
                    }
                    s
                })
                .collect();
            let mut sp = 0;
            let legacy = solve_rect_with(&c, &set, &rhs, &mut sp, false);
            let mut sp = 0;
            let new = solve_rect_with(&c, &set, &rhs, &mut sp, true);
            assert_eq!(
                legacy.is_some(),
                new.is_some(),
                "the rules agree on consistency"
            );
            if !perturb {
                assert!(new.is_some(), "a consistent system is solved");
            }
            for dy in [legacy, new].into_iter().flatten() {
                for (t, &j) in set.iter().enumerate() {
                    let (rows, vals) = c.col(j);
                    let mut s = BigRational::zero();
                    for (a, &i) in rows.iter().enumerate() {
                        if let Some(v) = dy.get(&i) {
                            s += q(vals[a]) * v;
                        }
                    }
                    assert_eq!(s, rhs[t], "every equation holds exactly");
                    checked += 1;
                }
            }
        }
        assert!(checked > 200, "the probe checked {checked} equations");
        // Every Markowitz solve above replayed each incremental pick against the
        // recomputing reference (`solve_rect_with`); each branch of the pick must have run.
        let b = PICK_BRANCHES.with(|c| c.get());
        assert!(b.iter().all(|&n| n > 0), "pick branches replayed: {b:?}");
    }

    /// #2722: a certificate the legacy pivot cannot find and the Markowitz pivot does.
    /// Two copies of `{2^-60 x0 + x2 = 20, x0 + x1 = 0}`, `x0` free, `x1 ∈ [0, 1]`,
    /// `x2 ∈ [0, 10]` (so `x2 ≈ 20 > 10`: empty). Its certificates have
    /// `y1 = -2^-60 y0` per block. The float ray carries `±2^-50` of noise on `y1`, which
    /// leaves a reduced cost on the free `x0`: no float rung certifies it. Holding `x0`
    /// at zero, the legacy pivot (row 0, coefficient `2^-60`) moves `y0` by `∓1024`,
    /// flipping one block's sign in each orientation of the ray, and both are refuted;
    /// the Markowitz pivot moves `y1` by `∓2^-50`, and the ray certifies.
    #[test]
    fn markowitz_pivot_finds_the_certificate_the_legacy_pivot_misses_2722() {
        let t = 2f64.powi(-60);
        let block = |r: usize| {
            vec![
                (vec![r, r + 1], vec![t, 1.0]), // x0, free
                (vec![r + 1], vec![1.0]),       // x1 in [0, 1]
                (vec![r], vec![1.0]),           // x2 in [0, 10]
            ]
        };
        let (mut ptr, mut idx, mut val) = (vec![0usize], Vec::new(), Vec::new());
        for (rows, vals) in block(0).into_iter().chain(block(2)) {
            idx.extend(rows);
            val.extend(vals);
            ptr.push(idx.len());
        }
        let c = SparseCols::from_csc(ptr, idx, val);
        let (m, n) = (4, 6);
        let b = vec![20.0, 0.0, 20.0, 0.0];
        let l = vec![-INF, 0.0, 0.0, -INF, 0.0, 0.0];
        let u = vec![INF, 1.0, 10.0, INF, 1.0, 10.0];
        let e = 2f64.powi(-50);
        let y = vec![1.0, -t + e, 1.0, -t - e];
        assert!(!super::super::primal::farkas_ray_certifies_raw(
            &y, &c, n, m, &b, &l, &u
        ));
        assert!(
            noise_open_columns(&y, &c, n, &l, &u).is_empty(),
            "no seed: the rounds decide"
        );
        let run = |markowitz: bool| {
            PIVOT_OVERRIDE.with(|o| o.set(Some(markowitz)));
            let ok = farkas_exact_open_try(&y, &c, n, &b, &l, &u);
            PIVOT_OVERRIDE.with(|o| o.set(None));
            ok
        };
        assert!(
            !run(false),
            "the legacy pivot's correction leaves the certificate cone"
        );
        assert!(
            run(true),
            "the Markowitz pivot's correction stays at noise size"
        );
        // A feasible variant (x2 up to 30) is refused by both rules.
        let u_feas = vec![INF, 1.0, 30.0, INF, 1.0, 30.0];
        for markowitz in [false, true] {
            PIVOT_OVERRIDE.with(|o| o.set(Some(markowitz)));
            assert!(!farkas_exact_open_try(&y, &c, n, &b, &l, &u_feas));
            PIVOT_OVERRIDE.with(|o| o.set(None));
        }
    }

    /// #2722: the oriented seed keeps a free column always, a `[l, INF)` column only
    /// when its float reduced cost is `>= 0` in this orientation, and a `(-INF, u]`
    /// column only when it is `<= 0`.
    #[test]
    fn orient_seed_keeps_columns_that_can_select_an_open_side_2722() {
        // One row; columns: free, [0, INF), (-INF, 0], each with coefficient +1.
        let c = SparseCols::from_csc(vec![0, 1, 2, 3], vec![0, 0, 0], vec![1.0, 1.0, 1.0]);
        let (l, u) = (vec![-INF, 0.0, -INF], vec![INF, INF, 0.0]);
        let seed = vec![0, 1, 2];
        assert_eq!(orient_seed(&seed, &[1e-17], &c, &l, &u), vec![0, 1]);
        assert_eq!(orient_seed(&seed, &[-1e-17], &c, &l, &u), vec![0, 2]);
        assert_eq!(orient_seed(&seed, &[0.0], &c, &l, &u), vec![0, 1, 2]);
    }

    /// #2225: inside `ExactFarkasNotNeeded` the verifier skips only the exact rescue.
    /// A ray only the exact check certifies is refused there and certified again once
    /// the (nested) scopes have dropped.
    #[test]
    fn not_needed_scope_skips_only_the_exact_rescue_2225() {
        use super::super::primal::farkas_ray_certifies_cols;
        if !farkas_exact_open_enabled() {
            return;
        }
        let (c, m, n, b, l, u) = probe();
        let y = vec![0.333_333_333_333_333_3, 0.666_666_666_666_666_7];
        assert!(farkas_ray_certifies_cols(None, &y, &c, n, m, &b, &l, &u));
        {
            let _a = ExactFarkasNotNeeded::enter();
            let _b = ExactFarkasNotNeeded::enter();
            assert!(exact_farkas_not_needed());
            assert!(!farkas_ray_certifies_cols(None, &y, &c, n, m, &b, &l, &u));
        }
        assert!(!exact_farkas_not_needed());
        assert!(farkas_ray_certifies_cols(None, &y, &c, n, m, &b, &l, &u));
        // The scope is per thread: another thread still certifies.
        let _held = ExactFarkasNotNeeded::enter();
        let (c2, b2, l2, u2, y2) = (c.clone(), b.clone(), l.clone(), u.clone(), y.clone());
        let other = std::thread::spawn(move || {
            farkas_ray_certifies_cols(None, &y2, &c2, n, m, &b2, &l2, &u2)
        });
        assert!(other.join().unwrap());
    }

    /// #2225: when the exact rung certifies, the ray it proved is handed back (in the
    /// caller's orientation) and is the one to export: here the candidate's reduced
    /// cost on the free column `x1` is 0.1, the corrected ray's is exactly zero. A call
    /// the float rungs decide, or one that does not certify, leaves nothing to adopt.
    #[test]
    fn exact_rung_hands_back_the_ray_it_proved_2225() {
        use super::super::primal::{adopt_certified_ray, farkas_ray_certifies_cols};
        if !farkas_exact_open_enabled() || !export_certified_enabled() {
            return;
        }
        let (c, m, n, b, l, u) = probe();
        // The true ray is (1, 2); this one misses `x1` (column 1) by 0.1.
        let y = vec![1.0, 1.9];
        assert!((c.dot(1, &y) - 0.1).abs() < 1e-12);
        assert!(!super::super::primal::farkas_ray_certifies_raw(
            &y, &c, n, m, &b, &l, &u
        ));
        assert!(farkas_ray_certifies_cols(None, &y, &c, n, m, &b, &l, &u));
        let mut exported = y.clone();
        adopt_certified_ray(&mut exported);
        assert_ne!(exported, y, "the corrected ray replaces the candidate");
        assert_eq!(c.dot(1, &exported), 0.0, "exactly zero on the free column");
        let along: f64 = exported.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert!(along > 0.0, "same orientation as the candidate");
        // Adopted once: nothing is left for a later, unrelated solve.
        assert!(take_certified_ray().is_none());

        // A ray the float rung certifies (x1 boxed, so no exact zero is needed) is
        // exported as it is, and clears whatever an earlier call left behind.
        assert!(farkas_ray_certifies_cols(None, &y, &c, n, m, &b, &l, &u));
        let (mut lb, mut ub) = (l.clone(), u.clone());
        (lb[1], ub[1]) = (-1.0, 1.0);
        let good = vec![1.0, 2.0];
        assert!(super::super::primal::farkas_ray_certifies_raw(
            &good, &c, n, m, &b, &lb, &ub
        ));
        assert!(farkas_ray_certifies_cols(
            None, &good, &c, n, m, &b, &lb, &ub
        ));
        assert!(take_certified_ray().is_none());

        // A refusal (the feasible variant of the system) leaves nothing either.
        let mut uf = u.clone();
        uf[5] = 2.5;
        assert!(!farkas_ray_certifies_cols(None, &y, &c, n, m, &b, &l, &uf));
        assert!(take_certified_ray().is_none());
    }

    /// #2225: a system the exact check proved empty is not proved again for another
    /// candidate ray (emptiness belongs to the system), and the memo never answers for
    /// a different system: one changed bound, side or coefficient is a fresh check.
    #[test]
    fn proved_system_is_remembered_exactly_2225() {
        if !export_certified_enabled() {
            return;
        }
        let (c, m, n, b, l, u) = probe();
        let useless = vec![0.0, 0.0];
        // Control, on a thread with no memo: the useless candidate proves nothing.
        {
            let (c2, b2, l2, u2, y2) =
                (c.clone(), b.clone(), l.clone(), u.clone(), useless.clone());
            let fresh =
                std::thread::spawn(move || farkas_exact_open(&y2, &c2, n, m, &b2, &l2, &u2));
            assert!(!fresh.join().unwrap());
        }
        assert!(farkas_exact_open(&[1.0, 1.9], &c, n, m, &b, &l, &u));
        let first = take_certified_ray().expect("a certified ray");
        // The same system again, whatever the candidate: proved, same ray offered.
        assert!(farkas_exact_open(&useless, &c, n, m, &b, &l, &u));
        assert_eq!(take_certified_ray().as_deref(), Some(&first[..]));
        // Any other system is checked afresh. The feasible variant must be refused,
        let mut uf = u.clone();
        uf[5] = 2.5;
        assert!(!farkas_exact_open(&useless, &c, n, m, &b, &l, &uf));
        assert!(!farkas_exact_open(&[1.0, 1.9], &c, n, m, &b, &l, &uf));
        // and so must the original system for the useless candidate once the memo
        // holds something else (a refusal does not overwrite it, so re-prove first).
        let mut b2 = b.clone();
        b2[0] = -1.0;
        let mut checked = 0;
        for (bb, ll) in [
            (&b2, &l),
            (&b, &{
                let mut l2 = l.clone();
                l2[2] = 0.5;
                l2
            }),
        ] {
            // A different system: the memo is silent, the useless candidate proves nothing.
            assert!(!farkas_exact_open(&useless, &c, n, m, bb, ll, &u));
            checked += 1;
        }
        let other = csc(
            &[
                -3.0, 2.0, 3.0, 1.0, -1.0, 0.0, //
                2.0, -1.0, 3.5, 0.0, 0.0, -1.0,
            ],
            m,
            n,
        );
        assert!(!farkas_exact_open(&useless, &other, n, m, &b, &l, &u));
        assert_eq!(checked + 1, 3);
    }

    #[test]
    fn accepts_a_working_box_that_carries_artificials() {
        // The simplex hands its `n + m`-long box (artificials appended); the extra
        // entries must be ignored, not make the check a silent no-op.
        let (c, m, n, b, mut l, mut u) = probe();
        l.extend([0.0, 0.0]);
        u.extend([0.0, 0.0]);
        let y = vec![0.333_333_333_333_333_3, 0.666_666_666_666_666_7];
        assert!(farkas_exact_open(&y, &c, n, m, &b, &l, &u));
    }

    #[test]
    fn never_certifies_a_feasible_system() {
        // Same rows with s4 <= +2.5: feasible (x = 0, x1 = 2, s3 = 4, s4 = -2).
        let (c, m, n, b, l, mut u) = probe();
        u[5] = 2.5;
        let mut checked = 0;
        for y in [
            vec![1.0, 2.0],
            vec![0.3, 0.7],
            vec![-1.0, 1.0],
            vec![1e-3, 5.0],
        ] {
            assert!(!farkas_exact_open(&y, &c, n, m, &b, &l, &u), "{y:?}");
            checked += 1;
        }
        assert_eq!(checked, 4);
    }

    #[test]
    fn inconsistent_correction_is_refused() {
        // x free in x = 1 and x = 2 written as two rows: any ray has rc_x = y0 + y1;
        // the exact system y0 + y1 = 0 is consistent and certifies (b'y = y0 + 2 y1 = y1
        // with y1 > 0 after correction). A ray whose correction cannot zero a free
        // column must be refused: a single row x - y_free = 3 with both free.
        let a = vec![1.0, -1.0];
        let c = csc(&a, 1, 2);
        let (b, l, u) = (vec![3.0], vec![-INF, -INF], vec![INF, INF]);
        assert!(!farkas_exact_open(&[1.0], &c, 2, 1, &b, &l, &u));
        let a2 = vec![1.0, 1.0];
        let c2 = csc(&a2, 2, 1);
        let (b2, l2, u2) = (vec![1.0, 2.0], vec![-INF], vec![INF]);
        assert!(farkas_exact_open(
            &[-0.5, 0.5000000000000001],
            &c2,
            1,
            2,
            &b2,
            &l2,
            &u2
        ));
    }

    #[test]
    fn tolerance_feasible_system_is_not_certified_2142() {
        // x0 in [0, 1] and x0 - x1 = 1 + 1e-8 with x1 free in the row but fixed in
        // [0, 0]: exactly infeasible by 1e-8, yet x0 = 1 satisfies the row within the
        // solver's feasibility tolerance (1e-6 relative), so no certificate may be
        // issued. A bare exact `g > 0` (P3.2 as first graduated) certified it: the
        // #2142 cstr node LP failure, which HiGHS solves.
        let a = vec![1.0, -1.0];
        let c = csc(&a, 1, 2);
        let (b, l, u) = (vec![1.0 + 1e-8], vec![0.0, 0.0], vec![1.0, 0.0]);
        assert!(!farkas_exact_open(&[1.0], &c, 2, 1, &b, &l, &u));
        // Infeasible by a clear margin (0.5): certified.
        let b2 = vec![1.5];
        assert!(farkas_exact_open(&[1.0], &c, 2, 1, &b2, &l, &u));
    }

    /// A random sparse rectangular system for the #2720 solve tests: `ne` equations
    /// (columns of a `m x n` matrix with integer, decimal and wild float entries, some
    /// shared rows so the elimination fills in), and rational right-hand sides with odd
    /// denominators (what a corrected ray's reduced costs look like).
    fn ff_system(r: &mut Lcg) -> (SparseCols, Vec<usize>, Vec<BigRational>) {
        let m = r.int(1, 9) as usize;
        let n = r.int(1, 9) as usize;
        let a: Vec<f64> = (0..m * n)
            .map(|_| match r.int(0, 5) {
                0 | 1 => 0.0,
                2 => r.int(-3, 3) as f64,
                3 => r.int(-9, 9) as f64 * 0.1,
                4 => r.int(-5, 5) as f64 * 0.8,
                _ => wild_float(r),
            })
            .collect();
        let c = csc(&a, m, n);
        let ne = r.int(1, n as i64) as usize;
        let mut set: Vec<usize> = (0..n).collect();
        // A deterministic shuffle, then the first `ne`.
        for i in (1..n).rev() {
            let k = r.int(0, i as i64) as usize;
            set.swap(i, k);
        }
        set.truncate(ne);
        let rhs = set
            .iter()
            .map(|_| match r.int(0, 3) {
                0 => BigRational::zero(),
                1 => q(wild_float(r)),
                _ => BigRational::new(BigInt::from(r.int(-50, 50)), BigInt::from(r.int(1, 40))),
            })
            .collect();
        (c, set, rhs)
    }

    /// #2720: the fraction-free elimination returns the rational reference's solution
    /// value for value, refuses exactly the systems it refuses, and its work bound is at
    /// least the reference's count on every solve.
    #[test]
    fn fraction_free_solve_matches_rational_2720() {
        use super::super::exact_ff::{solve_rect_ff, FfSolve};
        let mut r = Lcg(0x2720);
        let (mut solved, mut refused) = (0usize, 0usize);
        for _ in 0..4000 {
            let (c, set, rhs) = ff_system(&mut r);
            let mut sq = 0u64;
            let want = solve_rect_q(&c, &set, &rhs, &mut sq);
            let mut sf = 0u64;
            match solve_rect_ff(&c, &set, &rhs, &mut sf, MAX_WORK, MAX_TOTAL_WORK) {
                FfSolve::Expired => unreachable!("no deadline is set"),
                FfSolve::Solved(sol) => {
                    assert_eq!(want.as_ref(), Some(&sol));
                    assert!(sf >= sq, "work bound {sf} below the reference's {sq}");
                    solved += 1;
                }
                FfSolve::Inconsistent => {
                    assert!(want.is_none());
                    refused += 1;
                }
                FfSolve::OverCap => panic!("caps reached on a 9 x 9 system"),
            }
        }
        assert!(
            solved > 1000 && refused > 100,
            "{solved} solved, {refused} refused"
        );
    }

    /// #2720: past a cap the fraction-free solve says so instead of answering.
    #[test]
    fn fraction_free_solve_reports_a_cap_2720() {
        use super::super::exact_ff::{solve_rect_ff, FfSolve};
        let mut r = Lcg(0x2721);
        let mut capped = 0usize;
        for _ in 0..500 {
            let (c, set, rhs) = ff_system(&mut r);
            let mut sf = 0u64;
            if let FfSolve::OverCap = solve_rect_ff(&c, &set, &rhs, &mut sf, 0, 0) {
                capped += 1;
            }
            let mut sf = 0u64;
            assert!(!matches!(
                solve_rect_ff(&c, &set, &rhs, &mut sf, u64::MAX, u64::MAX),
                FfSolve::OverCap
            ));
        }
        assert!(capped > 100, "{capped}");
    }

    /// #2720: the common-denominator reduced cost is the rational one.
    #[test]
    fn common_reduced_matches_rational_2720() {
        let mut r = Lcg(0x2722);
        let mut compared = 0usize;
        for _ in 0..600 {
            let m = r.int(1, 10) as usize;
            let n = r.int(1, 8) as usize;
            let a: Vec<f64> = (0..m * n)
                .map(|_| {
                    if r.int(0, 2) == 0 {
                        0.0
                    } else {
                        wild_float(&mut r)
                    }
                })
                .collect();
            let c = csc(&a, m, n);
            let y: Vec<BigRational> = (0..m)
                .map(|_| match r.int(0, 2) {
                    0 => q(wild_float(&mut r)),
                    _ => BigRational::new(
                        BigInt::from(r.int(-1000, 1000)),
                        BigInt::from(r.int(1, 999)),
                    ),
                })
                .collect();
            let cm = to_common(&y);
            for j in 0..n {
                assert_eq!(reduced_common(&c, j, &cm), reduced(&c, j, &y));
                compared += 1;
            }
        }
        assert!(compared > 1000, "{compared}");
    }

    /// #2720: the whole exact attempt on the fraction-free route gives the reference's
    /// verdict and hands back the same ray, on certifiable and feasible systems alike.
    #[test]
    fn fraction_free_route_matches_reference_2720() {
        // The fraction-free elimination serves the legacy pivots only (#2722's Markowitz
        // pivots stay rational), so pin them, and check the route ran.
        PIVOT_OVERRIDE.with(|o| o.set(Some(false)));
        FF_SOLVES.with(|c| c.set(0));
        let mut r = Lcg(0x2723);
        let (mut certified, mut refused) = (0usize, 0usize);
        for k in 0..3000 {
            let (c, _m, n, b, l, u, y) = random_case(&mut r, k % 2 == 0);
            clear_certified_ray();
            let want = farkas_exact_open_try_inner(&y, &c, n, &b, &l, &u);
            let want_ray = take_certified_ray();
            let got = {
                let _ff = FfScope::enter();
                farkas_exact_open_try_inner(&y, &c, n, &b, &l, &u)
            };
            assert!(!FF_OVERCAP.with(|c| c.get()));
            assert_eq!(got, want, "case {k}");
            assert_eq!(take_certified_ray(), want_ray, "case {k}");
            if want {
                certified += 1;
            } else {
                refused += 1;
            }
        }
        PIVOT_OVERRIDE.with(|o| o.set(None));
        assert!(certified > 300 && refused > 1000, "{certified} / {refused}");
        assert!(
            FF_SOLVES.with(|c| c.get()) > 1000,
            "the fraction-free route never ran"
        );
    }

    /// #2722: on the default (Markowitz) pivots a fraction-free scope stays on the
    /// rational elimination, with the same verdicts and rays as outside the scope.
    #[test]
    fn markowitz_pivots_stay_rational_in_a_fraction_free_scope_2722() {
        PIVOT_OVERRIDE.with(|o| o.set(Some(true)));
        FF_SOLVES.with(|c| c.set(0));
        let mut r = Lcg(0x2724);
        let mut certified = 0usize;
        for k in 0..600 {
            let (c, _m, n, b, l, u, y) = random_case(&mut r, k % 2 == 0);
            clear_certified_ray();
            let want = farkas_exact_open_try_inner(&y, &c, n, &b, &l, &u);
            let want_ray = take_certified_ray();
            let got = {
                let _ff = FfScope::enter();
                farkas_exact_open_try_inner(&y, &c, n, &b, &l, &u)
            };
            assert_eq!(got, want, "case {k}");
            assert_eq!(take_certified_ray(), want_ray, "case {k}");
            certified += want as usize;
        }
        PIVOT_OVERRIDE.with(|o| o.set(None));
        assert!(certified > 50, "{certified}");
        assert_eq!(FF_SOLVES.with(|c| c.get()), 0);
    }

    /// #2720: the route is not taken while a work sink is installed (a heuristic
    /// sub-MIP's budget reads the reference's limb count).
    #[test]
    fn fraction_free_route_is_off_under_a_work_meter_2720() {
        assert!(!crate::work::metered());
        let (_s, _w) = crate::work::Scope::new_solve(None);
        assert!(crate::work::metered());
    }

    #[test]
    fn fraction_free_switch_parses_and_refuses_garbage() {
        assert_eq!(parse_ff_mode(""), FfMode::On);
        assert_eq!(parse_ff_mode("1"), FfMode::On);
        assert_eq!(parse_ff_mode("0"), FfMode::Off);
        assert_eq!(parse_ff_mode("check"), FfMode::Check);
        assert!(std::panic::catch_unwind(|| parse_ff_mode("yes")).is_err());
    }

    /// #2676: past its deadline the check refuses a ray it otherwise certifies, without
    /// counting that as a refusal of the structure, and a system already proved is still
    /// proved.
    #[test]
    fn a_passed_deadline_refuses_and_is_not_a_backoff_refusal_2676() {
        let (c, m, n, b, l, u) = probe();
        let y = vec![0.333_333_333_333_333_3, 0.666_666_666_666_666_7];
        let past = Some(crate::clock::Instant::now() - std::time::Duration::from_millis(1));
        for _ in 0..=BACKOFF_AFTER {
            assert!(!farkas_exact_open_by(past, &y, &c, n, m, &b, &l, &u));
        }
        assert!(!deadline_passed(), "the scope ends with the check");
        assert!(BACKOFF.with(|k| k.borrow().is_empty()));
        assert!(farkas_exact_open(&y, &c, n, m, &b, &l, &u));
        assert!(farkas_exact_open_by(past, &y, &c, n, m, &b, &l, &u));
    }

    /// #2676: each elimination route stops inside a solve that its deadline cuts, and
    /// the fraction-free one does not report it as a work cap (which re-runs the
    /// attempt on the reference route).
    #[test]
    fn an_exact_elimination_stops_at_its_deadline_2676() {
        use crate::clock::Instant;
        use std::time::Duration;
        // Dense, 53-bit entries: over the work caps after far longer than the deadline.
        let k = 120usize;
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let vals: Vec<f64> = (0..k * k)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                0.5 + (s >> 12) as f64 / (1u64 << 52) as f64
            })
            .collect();
        let c = SparseCols::from_csc(
            (0..=k).map(|j| j * k).collect(),
            (0..k * k).map(|t| t % k).collect(),
            vals,
        );
        let set: Vec<usize> = (0..k).collect();
        let rhs = vec![BigRational::one(); k];
        for route in 0..3 {
            let limit = Duration::from_millis(30);
            let t = Instant::now();
            let _dl = CheckDeadline::enter(Some(t + limit));
            let _ff = (route == 2).then(FfScope::enter);
            let mut spent = 0u64;
            let none = match route {
                0 | 1 => solve_rect_with(&c, &set, &rhs, &mut spent, route == 0).is_none(),
                _ => matches!(
                    super::super::exact_ff::solve_rect_ff(
                        &c,
                        &set,
                        &rhs,
                        &mut spent,
                        MAX_WORK,
                        MAX_TOTAL_WORK
                    ),
                    super::super::exact_ff::FfSolve::Expired
                ),
            };
            let dt = t.elapsed();
            assert!(none, "route {route} finished in {dt:?}");
            assert!(spent < MAX_WORK, "route {route}: stopped by the clock");
            assert!(CHECK_DEADLINE.with(|d| d.get().1), "route {route}");
            assert!(dt < Duration::from_secs(2), "route {route}: {dt:?}");
        }
    }
}
