# Global optimization: what discopt can and can't certify

discopt's branch-and-bound engine is a *deterministic global* optimizer: when it
returns `status="optimal"` it also returns a **certificate** — a valid lower
bound on the true optimum together with a feasible incumbent — so the reported
solution is provably within the optimality gap of the global optimum
{cite:p}`Belotti2013,Tawarmalani2005`. This is fundamentally different from a
local NLP solve, which only finds a stationary point and can get stuck in a poor
local minimum on a nonconvex problem.

That guarantee is not free, and it does not apply to every model you can write.
This guide explains **which problems are amenable** to certified global solving in
discopt, **which are clearly not**, and what to do about the gap between the two.
It complements rather than repeats the mechanics covered elsewhere: the
{doc}`AMP global solver <notebooks/amp_global_minlp>`, {doc}`convexity detection
<notebooks/convexity_detection>`, {doc}`bound tightening <notebooks/bound_tightening>`,
and the {doc}`relaxation internals <notebooks/solver_internals>`.

## Did I actually get a certified global optimum?

Every `SolveResult` carries the evidence. You do not have to take `status` on
faith — inspect the bound and the gap:

```python
result = model.solve()

result.status          # "optimal" only when the gap is closed within tolerance
result.objective       # the incumbent (best feasible objective found)
result.bound           # the dual bound (valid LB for min / UB for max)
result.gap             # |incumbent - bound| / |incumbent|
result.gap_certified   # True when the gap is proved to be closed
result.bound_valid     # True when discopt vouches for `bound`, whatever the status
```

A result is a **certified global optimum** when `status == "optimal"`,
`gap_certified is True`, and `gap` is at or below your tolerance. If instead you
see `status == "feasible"`, a non-`None` gap that never closed, or
`gap_certified is False`, then discopt found a feasible point but **could not
prove** it is global — treat it as a (possibly very good) heuristic solution, not
a certificate.

```{important}
`gap_certified` is the single most important field to check on a nonconvex model.
`gap_certified=False` means that nothing proves the point optimal, however small `gap`
is: the gap is still open, or discopt does not vouch for the bound.
```

## How feasible is the reported point?

No result is reported `optimal` unless its point passes one check, on the model as you
wrote it. A row `g(x) <= b`, `>= b` or `== b` may be violated by at most

$$10^{-6} \cdot \max\bigl(1,\; |b|,\; \max_j |\partial g / \partial x_j| \, |x_j|\bigr),$$

that is, one part in a million of the largest term in the row. So on a row whose terms
are in the thousands, a violation of `1e-3` can pass. On rows that are nearly flat the
check is stricter instead: to first order, the point may be at most `1e-4` away from
satisfying the row. Integer variables may be `1e-5` from an integer.

Before it returns, the solve also tries to remove what violation is left, down to
rounding. It keeps back up to 5% of `time_limit` for that, also when the search itself ends
late: a 30 s limit can then end up to 1.5 s after the search does. The point is left as it
is when there is no time, when the system is too large, or when moving it would cost the
objective more than rounding.

If a row needs a fixed absolute tolerance, scale it so that its terms are near 1, or
check the point yourself:

```python
violation = abs(result.value(x) * 5000.0 - result.value(y))
```

## What makes a problem amenable

Certified global solving in discopt needs terms that it can relax, and works best
when their variables have finite bounds. A certificate is only given where the search
closes the gap; these two things decide whether it can.

### 1. Finite variable bounds

The relaxations that produce the dual bound are built over the variable box. A
nonconvex term such as a product $x\,y$ is replaced by its McCormick envelope
{cite:p}`McCormick1976`, whose tightness depends entirely on the bounds
$[x^L,x^U]\times[y^L,y^U]$. So give every variable in a nonconvex term a realistic
finite range:

```python
x = m.continuous("x", lb=0, ub=1000)     # bounded: the envelope is tight from the start
theta = m.continuous("theta", lb=-3.15, ub=3.15)
```

The bounds need not be tight by hand: discopt contracts them itself
({doc}`notebooks/bound_tightening`).

**Bounds are not required.** Without them the default solver looks for a box itself,
in the constraints and in the objective: no point where the objective is above the best
value so far can be better. Where that closes the box, the result is a proof like any
other:

```python
import discopt.modeling as dm

m = dm.Model("quartic")
x = m.continuous("x")
y = m.continuous("y")
m.minimize(x**4 + y**4 - 3 * x * y + x)
result = m.solve()
print(result.status, result.objective, result.gap_certified)
# optimal -2.0477173103913806 True
```

Where nothing closes the box, the solve can end with a gap that stays open, or with a
point and no bound at all. Then `status` is not `"optimal"`, `gap_certified` is `False`,
and a finite range on the variables that the warnings name is the first thing to try. AMP
(`solver="amp"`) does need finite bounds: on the model above it finds the same point and
proves nothing.

### 2. Factorable structure from supported intrinsics

discopt builds relaxations by decomposing each expression into elementary
operations it knows how to under- and over-estimate — *factorable* programming
{cite:p}`Tawarmalani2005`. The relaxation library covers a broad menu of
intrinsics, each with a convex/concave envelope or αBB underestimator
{cite:p}`Adjiman1998`:

- **Bilinear, trilinear, and general multilinear products** (McCormick / RLT
  {cite:p}`Sherali1990`);
- **Polynomials and quadratics**, including QCQP (PSD/SOC cuts);
- **Fractional terms** — reciprocals, ratios of products, fractional powers;
- **Transcendentals** — `exp`, `log`, the trig family, `asin`/`acos`/`acosh`,
  `erf`; and
- **Saturating activations** — `sigmoid`, `tanh`, `softplus` (used by
  {doc}`neural-network embeddings <notebooks/nn_embedding>`).

If your model is composed of these building blocks over bounded variables, it is
amenable. Integer and binary variables are fully supported — they are branched
just like spatial branching on continuous nonconvex terms — as is
{doc}`generalized disjunctive programming <notebooks/tutorial_gdp>` once
reformulated.

### Amenable problem classes (worked elsewhere)

| Class | discopt support | See |
|-------|-----------------|-----|
| Bilinear / QCQP | McCormick + RLT/PSD/SOC cuts | {doc}`notebooks/solver_internals` |
| Pooling / blending | pq-formulation builder | {doc}`notebooks/pooling_pq` |
| Signomial / posynomial | factorable lift; GP log-transform | {doc}`notebooks/geometric_programming` |
| Polynomial / concave | piecewise-McCormick, αBB | {doc}`notebooks/amp_global_minlp` |
| MINLP (general nonconvex) | spatial B&B; AMP for hard cases | {doc}`notebooks/tutorial_minlp` |
| Embedded ML models | big-M / full-space formulations | {doc}`notebooks/nn_embedding` |

## What is clearly *not* amenable

The following do **not** yield a certified global optimum. In most cases discopt
will still return a feasible point (from its local solves and primal heuristics),
but the global *guarantee* is gone — so do not read `result.objective` as global.

- **Open variables in nonconvex terms that nothing else bounds.** If neither the
  constraints nor the objective limit a variable, its terms have no relaxation that
  gives a bound, and the result has `gap_certified=False`. The model may then be
  unbounded as well: `x*y` with both variables free has no minimum. *Fix:* add finite
  bounds.

- **Black-box / user-defined functions** (`udf`, `custom`, `external`,
  `CustomCall`). These call arbitrary Python and have **no algebraic relaxation**,
  so the bounding step cannot reason about them. They are evaluated pointwise
  during local NLP solves only — useful for modeling convenience, but they reduce
  the run to local optimization with no global certificate. If the body traces
  through the reduced-space `MCBox` type you *do* get a certificate — see
  {doc}`notebooks/reduced_space_customcall`. If it does not, `solver="direct"`
  gives you a systematic global *search* over the box in place of a single local
  solve ({doc}`notebooks/direct_global`) — still with no certificate, but a much
  better answer on a multimodal objective.

  The degradation is **whole-model, not per-term**. One opaque body anywhere in the
  objective or a constraint routes the entire solve to the local NLP path, so the
  algebraic structure in the *rest* of the model stops being exploited too. If only
  a small part of your model is genuinely opaque, it is worth asking whether that
  part can be written algebraically (or traced through `MCBox`) before accepting
  the loss for everything else.

  `solver="amp"` **refuses** such a model outright rather than returning
  something: it certifies by linearizing a partitioned relaxation, and there is
  nothing to linearize. That is a deliberate refusal, not a limitation to work
  around.

- **External simulators, table lookups, or interpolated data** used as objective
  or constraint terms. Same reason as black-box functions: discopt cannot
  construct a valid under/over-estimator for something it cannot see symbolically.
  {doc}`notebooks/external_function_node` shows how to embed one with
  `dm.external(fn, jac=..., hess=...)` — you supply the derivatives, the block
  becomes twice differentiable and solves on the NLP path, and it is
  `status="feasible"` with no dual bound, by contract. Supplying derivatives buys
  you a *solvable* block, not a *boundable* one; a certificate would additionally
  need a valid interval or Lipschitz enclosure of the block over a box, which
  discopt cannot obtain from a function it can only evaluate pointwise and would
  have no way to verify if you asserted it.

- **Operators with no implemented envelope, or genuinely non-factorable
  expressions.** If an intrinsic is outside the supported menu above, or an
  expression cannot be decomposed into supported elementary operations, no sound
  relaxation is available.

- **Discontinuous or pathologically non-smooth terms** (step functions, `floor`,
  expressions with poles inside the variable box, regions where the function is
  undefined / returns `NaN`). Convex relaxation theory assumes the function is
  defined and finite on the box.

- **Very high-dimensional nonconvexity.** This is a *tractability* limit, not a
  correctness one: the certificate remains sound, but spatial branch-and-bound
  scales poorly with the number of nonconvex terms and integer variables. A model
  with hundreds of independent bilinear terms or a deep combinatorial structure
  may not close its gap within any reasonable time budget. Expect
  `status="feasible"` at the time limit with a non-zero gap.

```{warning}
A black-box `udf` does not raise an error — it silently turns a global solve into
a local one. If you need a *certificate*, keep the model algebraic and built from
the supported intrinsics. If you cannot, `solver="direct"` at least searches the
box instead of taking the first local minimum it finds — but it does not restore
the certificate, and nothing else will either.
```

## A quick amenability checklist

Before expecting a certified global optimum, confirm:

1. **Bounds.** Does every variable in a nonlinear term have finite `lb`/`ub`? (No
   bounds warning at solve time.) This one is advice, not a condition.
2. **Algebraic.** Is every nonlinearity written with discopt intrinsics — no
   `udf`/`custom`, no external calls, no table lookups?
3. **Supported.** Are all operators in the relaxation menu (products, polynomials,
   fractional, the transcendental/activation list)?
4. **Smooth & defined.** Is every function finite and free of poles/`NaN` across
   the whole box (no `floor`/step inside nonconvex terms)?
5. **Sized sensibly.** Is the count of nonconvex terms and integers small enough to
   close the gap in your time budget?

If all five are "yes," expect `status="optimal"` with `gap_certified=True`. If one is
"no," see the remedies below.

## Remediation

- **Add or tighten bounds.** Provide finite `lb`/`ub`; let
  {doc}`FBBT/OBBT presolve <notebooks/bound_tightening>` contract them further.
- **Reformulate to expose structure.** Use the {doc}`pooling pq-formulation
  <notebooks/pooling_pq>` for blending, the {doc}`geometric-programming
  <notebooks/geometric_programming>` log-transform for posynomials, or
  {doc}`GDP <notebooks/tutorial_gdp>` for logical/disjunctive structure — each
  turns a hard or unsupported form into one discopt relaxes well.
- **Replace black boxes with algebra.** If a `udf` wraps something expressible in
  intrinsics, write it out; if it wraps a trained model, embed it as
  {doc}`algebraic NN constraints <notebooks/nn_embedding>` instead.
- **Escalate to AMP for hard nonconvex MINLPs.** The {doc}`Adaptive Multivariate
  Partitioning solver <notebooks/amp_global_minlp>` {cite:p}`Nagarajan2019`
  (`model.solve(solver="amp")`) refines a piecewise relaxation where the gap is
  largest. It bounds the model in another way than the default spatial branch-and-bound,
  so it is worth a try where that one stalls. Tighter cuts (`rlt_cuts=True`, PSD/SOC
  separators) can also close stubborn gaps, see {doc}`notebooks/solver_internals`. They
  belong to the engines in Python, so asking for them also changes the engine
  ({ref}`choosing-the-engine`).
- **Register a composite the relaxer should treat as one atom.** Factorable
  relaxation decomposes an expression term by term, which throws away cancellation
  *between* terms. `dm.register_function(name, lower)` declares a named univariate
  composite whose definition is built from `dm.*` primitives; the relaxation layer
  then envelopes the composite as a single atom instead of relaxing its expansion:

  ```python
  import discopt.modeling as dm

  rk = dm.register_function(
      "redlich_kister",
      lambda x: x * (1 - x) * (L0 + L1 * (2 * x - 1)),
      description="binary excess Gibbs energy",
  )
  m.subject_to(g == rk(x))          # relaxed as one atom, not four products
  ```

  The name must not collide with a built-in operator — `register_function` raises
  rather than silently re-defining an operator's envelope process-wide. Re-binding
  an existing name needs `replace=True`, and expressions already built keep the old
  body and lose the atom envelope. `dm.registered_names()` lists what is registered.
  This is the mechanism plugins use to hand the relaxer structure they know and
  generic factorable reformulation cannot recover (#1248).
  The Python spatial tree uses the envelope (`solver="bb"`, or a call with an option that
  the Rust search does not have). A default solve goes to the Rust search, which reads the
  terms of the definition: a named composite costs it nothing, and brings it nothing.
- **Look at what holds the solve back.** The {doc}`debugger <debugger>` names the term
  that the relaxation loses most on, or the variable without a range, from the solve
  itself.
- **Accept a local solution deliberately.** If global is genuinely out of reach,
  read `result.objective` as a high-quality heuristic value and report it as such
  — but check `gap_certified` so you *know* that is what you have.

(choosing-the-engine)=
## How the default engine is chosen

`model.solve()` asks the Rust solver `discopt-solver` first. It is linked into the
package, and it is the same one as the command of that name ({doc}`discopt_solver`).
Each class of model has a method in it, and `result.algorithm_route` names the one that
gave the answer:

| Model | `algorithm_route` begins with | Method |
|---|---|---|
| LP | `rust-lp: discopt-solver` | simplex, to a vertex |
| MILP | `rust-linear: discopt-solver` | the MILP engine |
| convex, with integers | `rust-convex: discopt-solver LP/NLP` | branch and bound on a MILP that tangents refine |
| convex, continuous | `rust-convex: discopt-solver, one local solve` | one local solve, proved optimal by its multipliers |
| geometric program | `rust-geometric: discopt-solver` | convex in the logarithms of the variables |
| declared logic: indicators, either-or, SOS, formulas, complementarity | `rust-logic: discopt-solver` | any of the others, on big-M rows |
| nonconvex, continuous or with integers | `rust-spatial: discopt-solver` | spatial branch and bound |

A note in brackets can stand before it: `[presolve-apply 12->7 cols]` says that presolve
took columns out first.

**0/1 polynomials without constraints** (QUBO, max-cut, spin glasses, and higher degrees) have
two exact methods inside that last row, and need no option. Both compute in whole numbers, so
the optimum has no tolerance:

- *Elimination* {cite:p}`Dechter1999,CramaHansenJaumard1990` removes one variable after the
  other. It takes 2 to the power of the variables that one meets when it goes, so it suits
  sparse and long graphs of any size.
- *Fixing signs* is for the opposite case: at most 64 variables, nearly all of which meet. With
  -1 and 1 in place of 0 and 1, each variable that is fixed makes coefficients cancel, and the
  constant less the sum of the absolute values of the others is a bound.

What each one takes is known or estimated {cite:p}`Knuth1975` before it starts, against half of
the time that is left. The cheaper one runs, and if neither fits, the model goes to spatial
branch and bound. More time or `threads` can therefore change which method you get. The log says
`solved by elimination` or `solved by fixing signs`; `algorithm_route` begins with
`rust-spatial` for both. A single constraint is enough to rule both out.

Where neither fits, a search for a good point comes first, for a twentieth of the time and at
most 5 s, and the log gives its value as `a point to start from`. On dense polynomials it flips
one variable at a time {cite:p}`LuGloverHao2010`; on sparse ones it fixes a few variables and
finds the best values of all others together, again and again
{cite:p}`HamzeDeFreitas2004,Selby2014`. The point proves nothing by itself: the gap that is
reported is still that of the search after it.

Models that have no scale of their own get a method as well. A phase of a mixture is one: twice
the amounts have twice the Gibbs energy. Such a function takes its least value over a box at 0 or
on the far ends of the variables, so only those faces are searched; a search of the whole box
stalls on the rays along which the value is the same. It applies to up to 8 continuous variables,
and the log says `bound by 3 faces of the box`. Where linear rows hold several such functions
together, as the balances of the components do with the phases, the multipliers of the best
point take the rows into the objective, and each phase is solved by itself
(`3 blocks at the multipliers of the best point`). If the gap closes, that point is proved to be
the equilibrium; this is the tangent plane criterion {cite:p}`Michelsen1982`, which others have
used for global optimization of the same models {cite:p}`McDonaldFloudas1997`. If not, the search
goes on from that bound and point. The same is done for a budget spread over many things, where every
row is a sum of functions of one variable each: with the rows priced, each variable goes to its
global minimum by itself. The option `faces` of the Rust solver switches all of this off.

Power flow in a network is quadratic in the real and imaginary parts of the voltages, and its
Shor relaxation is exact for many networks {cite:p}`Lavaei2012`. Two forms of it hide that. In polar
coordinates the products are `v * w * cos(s - t)`; they are written back as `x = v cos(t)` and
`y = v sin(t)`. And where a 0/1 variable switches a line on, its flow is that variable times a
quadratic function. Then the voltages at the ends of the line get two copies, one for each side
of the switch, and the relaxation has the convex hull of both sides {cite:p}`Ceria1999,Kocuk2017`.
A tree over the switches does the rest, with a few of them tried at each node
{cite:p}`Achterberg2005`. The bound of every node is proved from the multipliers, and the log says
`bound by 69 semidefinite relaxations`. It applies to any quadratic model with such parts,
unless all of them are convex. Where more than 5 % of the value is open after the first relaxation,
the search takes over at once. The option `semidefinite` of the Rust solver switches it off.

A nonlinear equation is never convex, but often only one side of it matters. In a model of growth,
`y = F(k, l)` with a concave production function `F` and an objective that wants more of `y`, the side
`y <= F(k, l)` is convex and the other one is never pressed on. Where every equation of a continuous
model has a convex side and the objective is convex, the other sides are left out and a local solve
gives the best point of what remains. If that point satisfies the whole model, its multipliers
and the tangents there are a proof, without a search
(`the convex sides of the rows alone: bound ..`), for thousands of variables too. If not, the
search starts from it. Variables without bounds get theirs from the rows and the value of the
point, and where one stays open, the multipliers are taken from a model that differs by a small
fraction of the allowed gap. Production functions count as concave with their exponents as they are
printed, with 15 digits, and the bound has room for what those add up to above 1. The option
`one_sided` of the Rust solver switches the step off.

In a model of the least time the length `h` of a step is a variable, and it multiplies every rate:
`v[k+1] == v[k] + h*a*cos(u[k])`. If each row keeps its form when the other variables are measured in powers of
`h`, as speeds in `h` and positions in `h**2`, then `h` can be divided out, and only the ends of the path still
read it. Where every term reads one variable after that, the rows are priced at the multipliers of the best point
and each variable goes to its least value by itself. This often is the whole proof
(`without h as a factor, at the multipliers of the best point: bound ..`), for 400 steps too. That `h` cannot
be close to 0 is shown first. The option `timestep` of the Rust solver switches the step off.

In a chain of stages with one control each, such as a reactor with a choice of catalyst along its length, a harvest
or a switched linear system, everything is linear in the states once the controls are given. Then the least cost to come
is a concave function of what one stage hands to the next, and if that is two numbers (or one, with constants beside the
states) it is a function of one direction. The solver bounds it from the last stage to the first on a grid of directions and
of intervals of the control, and refines both until the gap is closed
(`101 stages, 500 directions, 256 intervals: bound ..`). The time grows with the number of stages, not with the
number of ways to choose the controls. Ends of states and rows over several stages take part with a price, which can leave a
gap to the search. The option `stages` of the Rust solver switches the step off.

Bound tightening says little about a row in which every term is a product, such as
`c*x[1]*x[3] <= x[1]*x[2] + x[2]*x[3]`, which keeps an outline convex. Divided by `x[1]*x[3]` it reads
`c <= x[2]/x[3] + x[2]/x[1]`. If all but one factor of each product are also in another one, and the variables are
positive, each ratio gets bounds of its own, and these are tightened together with those of the variables and the
linear rows, before the search begins (`185 variables have narrower ends by their ratios with others`). The
option `ratios` of the Rust solver switches the step off.

One step goes before it. A nonconvex continuous model in which everything is linear or
quadratic is first given to its Shor relaxation. That settles the model in about the time of
a local solve, or it does not at all, and then the route begins with `lagrangian-convex`
(`DISCOPT_SHOR_CERTIFICATE=0` turns the step off).

### What it honours, and what makes it step aside

These arguments keep a model with the Rust solver: `time_limit`, `gap_tolerance`,
`abs_gap_tolerance`, `max_nodes`, `initial_solution`, `warm_start`, `debug`, `threads` and
`gdp_method` as `"big-m"`, `"hull"`, `"mbigm"` or `"auto"`. So do those that only add to the
result or its checks, such as `validate`.

`threads` is the number of threads of the search of a linear model, and of the linear
problems that a convex one with integers is solved by. Without it the solver takes one per CPU
and at most four, or what `DISCOPT_MILP_THREADS` says. The search of a nonconvex model has one
thread, and the tree over switches above as many as a linear model. With `threads=1` the whole
solve computes on one thread: the factorizations of the local solver do too, which otherwise use
every CPU for a large model. Use it to run many solves side by side. The BLAS of NumPy has its own
setting, `OPENBLAS_NUM_THREADS`.

`node_callback` watches the search and does not steer it. It is called after each node, with
the bound, the value and the node's point for the model as you wrote it. A solve with one can still
differ from a solve without, for two reasons. A few steps that come before the solver, such as
taking out columns, are left out with a callback. And its time counts against `time_limit`: a call
costs about 0.05 to 0.1 ms and what your function takes, which shows on a small model with many
nodes (a knapsack with 20,000 calls took 2.9 s instead of 1.8 s).

`incumbent_callback` and `lazy_constraints` say which points are solutions. The solver asks about
each point that would be the best one so far, and its answer is the best of those you keep. While
you keep every point, the search is the one without a callback. After a refusal it goes on with
methods that skip no solution, which can take longer. If a model has continuous variables, a refusal is
about one point only: other values of them with the same integers may still be good, and nobody asked you
about them. The result is then `feasible`, with a valid bound, unless a point as good as the bound was
kept. Where a linear constraint can say what is wrong with a point, return it from
`lazy_constraints`: that has no such gap. Return only constraints that the point breaks: one
that it keeps refuses it too, but the solver then proves no bound better than its objective. A model with continuous variables only goes to the
engines behind when it is linear or convex.

**Any other option of `solve` that differs from its default makes it step aside**, because
the option belongs to one of the other engines: `rlt=True`,
`strategy="depth_first"`, `nlp_solver="ipopt"`, `pounce_options={...}`, `gdp_method="loa"`,
`nlp_bb=True`, `heuristics={...}`, a `SolverTuning`. An
option changes the engine, then, and not only the thing it is named after. Compare
`algorithm_route` before you put a change in time or in nodes down to the option.

It also leaves a model that it cannot represent, such as one with a `dm.custom` or
`dm.external` block, and a continuous one with declared blocks (`set_block`), which its local
solve does not use.

### What happens then

The engines in Python take the model, each with its own certificate:

| Model | Next engine | `algorithm_route` begins with |
|---|---|---|
| LP | the same simplex, called from Python; HiGHS if it gives no answer | `rust-lp: discopt LP solve` |
| MILP | the same MILP engine, called from Python; HiGHS if it gives no answer | `native-milp` |
| convex QP / MIQP | POUNCE, or a convex MIQP branch and bound | `convex-qp`, `miqp-bb` |
| any other nonlinear model | the spatial branch and bound in Python | `spatial-bb` |

An explicit `solver=` (`mip-nlp`, `gp`, `amp`, ...) or `nlp_bb=True` runs that engine instead.

When the Rust solver takes a model, its answer is final: a model it leaves open (a time
limit with a gap, a point and no bound) comes back as it left it, and no Python engine
searches after it.

### Choosing it yourself

- `model.solve(solver="rust")` uses the Rust solver and nothing else. A model that it does not
  cover is an error. Options that steer the other engines are ignored with a
  warning, but `threads` and `gdp_method` (`"big-m"`, `"hull"`, `"mbigm"`, `"auto"`) work, and so does
  the limit `max_nodes`, which is 100,000 here unless you set it. The route begins with `rust: discopt-solver`.
- `model.solve(solver="bb")` skips it and runs the branch and bound behind it.
```python
import discopt.modeling as dm

m = dm.Model("bilinear")
x = m.continuous("x", lb=1.0, ub=5.0)
y = m.continuous("y", lb=1.0, ub=5.0)
m.minimize(x * y - 2 * x - 3 * y)
m.subject_to(x + y <= 7.0)
m.subject_to(x - y >= -3.0)

print(m.solve().algorithm_route)
# rust-spatial: discopt-solver
print(m.solve(strategy="depth_first").algorithm_route)
# spatial-bb: discopt spatial branch and bound (Python tree)
print(m.solve(solver="rust").algorithm_route)
# rust: discopt-solver, spatial
```

## Engine choice at a glance

| Situation | Recommended call |
|-----------|------------------|
| Any model, convex or not (default) | `model.solve()` |
| The Rust solver and no other | `model.solve(solver="rust")` |
| A model file, from a shell | `discopt-solver model.nl` ({doc}`discopt_solver`) |
| Hard nonconvex MINLP, default B&B stalls | `model.solve(solver="amp")`, and the {doc}`debugger` |
| Hard nonconvex MINLP with Gurobi available for MILP masters | `model.solve(solver="amp", milp_solver="gurobi")` |
| Cross-check against, or hand the whole model to, SCIP (reported, not certified) | `model.solve(solver="scip")` (`pip install discopt[scip]`) |
| Stubborn bilinear/QCQP gap | `model.solve(rlt_cuts=True)` (+ PSD/SOC cuts) |
| Only a feasible/local point is needed quickly | `model.solve(time_limit=...)`, read the incumbent |

`solver="gurobi"` is a direct matrix backend for LP/MILP/QP/QCP-family models.
It intentionally does not translate arbitrary nonlinear expression DAGs into
Gurobi nonlinear constraints. For general NLP/MINLP, use discopt's global
algorithms and select Gurobi only where it is a matrix subsolver, for example
`solver="amp", milp_solver="gurobi"`.

`solver="scip"` hands the *whole* model, nonlinear expressions included, to the
open-source global solver SCIP through PySCIPOpt, whose wheel bundles SCIP, so
no license or separate install is needed. The expression DAG is translated in
memory, not through an `.nl` file. Every node is either translated exactly or
refused by name: SCIP has no `atan`, `erf`, `min`/`max` or opaque `dm.custom`;
`x**y` and `xlogx` are only translated where their argument is provably
positive; and a fractional power or `sqrt` whose base may be negative gets the
row `base >= 0`, because discopt evaluates those to NaN there.

**SCIP's claims are reported, never certified.** A SCIP `optimal` comes back as
`status="feasible"`, and a SCIP `infeasible` or `unbounded` comes back as
`status="unknown"`, all with `gap_certified=False`. SCIP's own status is in
`result.termination`, and its dual bound is kept as information with
`bound_source="external_solver"` and `bound_valid=False`. This is measured, not
cautious: on MINLPLib `ex1252a`, SCIP's presolve certified 131452.97 with a bound
above the true optimum 128893.74, on a model whose reference solution is
feasible. discopt cannot check a bound it did not prove.

The point is checked: discopt re-verifies it on the declared model and recomputes
its objective. An answer that rests on SCIP's numerical limits is reported
without a bound. That means a point at a singularity the box admits (`1/x` near
0, `tan` near a pole, `log` near 0), or a value past SCIP's `numerics/hugeval`.
The usual cause is an unbounded problem: SCIP stops at `x = -1e-9` on `min 1/x`
and calls `-1e9` optimal.

Pass SCIP parameters as `scip_options={"limits/nodes": 1000, ...}`, and use
`{"display/verblevel": 4}` to see SCIP's log. The route bypasses discopt's own
search, so options that steer it (`threads`, `partitions`, `strategy`, ...) are
reported as ignored.

The throughline: a **certificate needs a model that is algebraically factorable from
supported intrinsics**, and finite bounds on the variables of its nonconvex terms are what
helps it most to close its gap. Step outside the supported intrinsics and you get a point
instead of a proof.
