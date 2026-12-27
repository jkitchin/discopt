# Run discopt in your browser

There is a version of discopt that needs no installation at all:

```{raw} html
<p style="font-size:1.15rem;margin:1.2rem 0;">
  <a href="wasm/index.html"><strong>&rarr; Open the in-browser solver</strong></a>
</p>
```

It is a single page with a code editor, a Run button and a console. Pick a model
from the dropdown — one for each problem class, LP through MINLP — edit it, and
solve it. The editor is real Python: anything you can write against
{mod}`discopt.modeling` works.

## What is actually running

The solver itself, not a client of a server. [Pyodide] supplies CPython compiled to WebAssembly, and
discopt is installed into it as an emscripten wheel together with
[POUNCE][pounce], the pure-Rust interior-point code discopt uses for its NLP
subproblems {cite:p}`Wachter2006`. The Rust core — the simplex, the
branch-and-bound tree, the AD tape — is the same code as a desktop install,
compiled to wasm rather than to native.

So the solve happens in your tab. Nothing is uploaded, there is no server doing
the work, and the page keeps running if you go offline after it loads. The cost
is the download: some tens of megabytes for Pyodide, numpy, scipy and the two
wheels on the first visit, which the browser then caches.

## How it differs from a local install

Three differences are worth knowing before you compare numbers with a desktop run.

**The engine can be another one.** The page brings its own build of discopt, which
is made apart from the releases. Where that build does not have the Rust solver that
a local install asks first, a model goes to the engines behind it
({ref}`choosing-the-engine`): the in-house simplex and MILP engine, branch and bound
on convex NLPs, or the spatial search. The page also sets
`DISCOPT_CONVEX_MINLP_ROUTE=0`, which leaves out one route for convex models with
integers. Each engine proves its own certificate, so the answers agree, but node
counts and times differ. `print(result.algorithm_route)` names the one that ran.

**There is no HiGHS.** `highspy` has no WebAssembly build. A local install uses it
for an LP or MILP only as the fallback, when the in-house Rust engine gives no
answer, or when you ask for it. In the tab there is no such fallback, and the page
says so to discopt with `DISCOPT_LP_MILP_BACKEND=rust`.

**There are no threads.** WebAssembly in this configuration has no pthreads, so
the parallel node waves fall back to the serial path they already had. Results
are identical — the serial branch-and-bound tree is deterministic and is the
reference the parallel one is checked against — but a large model will be slower
in the tab than on your machine, on top of the usual wasm penalty.

Everything else is the same package, so a model that solves here solves locally.

## When to use it

For trying discopt before installing it, for a small model you want to share as
a link, and for teaching — a class can open a URL instead of debugging six
different Python environments. For real work, install it: a native build is
faster, has HiGHS and the parallel paths, and can read your files.

[Pyodide]: https://pyodide.org
[pounce]: https://github.com/jkitchin/pounce
