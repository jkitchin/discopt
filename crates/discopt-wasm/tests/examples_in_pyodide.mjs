// End-to-end test of the emscripten wheels under real Pyodide.
//
// This is the same Pyodide build, the same two wheels, the same install order
// and the same environment variables the page's worker sets -- fetched over HTTP
// from the same local server, so the wheels are exercised exactly as a visitor
// would get them. What it does not cover is the DOM: CodeMirror, the worker
// plumbing and the theme are still unverified by this.
//
// Every example is run and counted; the script exits non-zero if fewer than
// seven ran or if any failed, so a harness that silently did nothing cannot
// report a pass. The IIS example's result is also put through the page's
// iis_view.py, loaded the way worker.js loads it, so the IIS view's data is
// checked under real Pyodide and not only under desktop CPython.
//
// Served from `overlay_wheel.py`'s output instead of `web/`, it tests this
// tree's Python inside the committed wheel (#2889). The compiled extension is
// then the one from the last release, so each failure is also checked for being
// a stale extension rather than a browser bug; see rust_api_check.py.
import { loadPyodide } from 'pyodide';
import { appendFileSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

// The page must be *served* -- micropip installs wheels over HTTP, not from
// disk. Start one first:
//
//   python -m http.server -d crates/discopt-wasm/web 8731
//   node crates/discopt-wasm/tests/examples_in_pyodide.mjs
//
// Override the origin with the first argument or DISCOPT_WASM_BASE.
const BASE = (process.argv[2] || process.env.DISCOPT_WASM_BASE || 'http://localhost:8731')
  .replace(/\/$/, '');
const HERE = dirname(fileURLToPath(import.meta.url));
const WEB = join(HERE, '..', 'web');
const PYODIDE_VERSION = '0.28.3';

const fail = (msg) => { console.error('FAIL: ' + msg); process.exit(1); };

// Parse examples.js the same way the Python test does.
const js = readFileSync(join(WEB, 'examples.js'), 'utf8');
const start = js.indexOf('[', js.indexOf('export const EXAMPLES'));
let body = js.slice(start, js.lastIndexOf(']') + 1);
body = body.replace(/^(\s*)(id|label|title|code):/gm, '$1"$2":').replace(/,(\s*[}\]])/g, '$1');
const examples = JSON.parse(body);
const EXPECTED = 7;
if (examples.length !== EXPECTED) fail(`parsed ${examples.length} examples, expected ${EXPECTED}`);
// Every example prints "optimal" except the infeasible one.
const STATUS = { IIS: 'infeasible' };

// The worker resolves wheels through a manifest; do the same, including its
// Pyodide-version check, so a mismatched manifest fails here too.
async function wheelFromManifest(which) {
  const res = await fetch(`${BASE}/wheels/${which}-wheel.json`);
  if (!res.ok) fail(`no ${which} manifest: HTTP ${res.status}`);
  const m = await res.json();
  if (m.pyodide_version !== PYODIDE_VERSION) {
    fail(`${which} wheel targets Pyodide ${m.pyodide_version}, running ${PYODIDE_VERSION}`);
  }
  return `${BASE}/wheels/${m.wheel}`;
}

const t0 = Date.now();
const pyodide = await loadPyodide();
console.log(`pyodide up (${Date.now() - t0} ms)`);

// An emscripten wheel is valid for exactly one Pyodide build. If the installed
// npm package drifts from the version the wheels were compiled against, this
// harness would be testing a combination nobody ships -- passing or failing for
// reasons that say nothing about the page.
if (pyodide.version !== PYODIDE_VERSION) {
  fail(`loaded Pyodide ${pyodide.version}, but the wheels target ${PYODIDE_VERSION}`);
}

await pyodide.loadPackage(['numpy', 'scipy', 'micropip']);
const micropip = pyodide.pyimport('micropip');

const pounceWheel = await wheelFromManifest('pounce');
console.log(`installing ${pounceWheel.split('/').pop()}`);
await micropip.install(pounceWheel);

const discoptWheel = await wheelFromManifest('discopt');
console.log(`installing ${discoptWheel.split('/').pop()} (deps: false)`);
try {
  await micropip.install.callKwargs(discoptWheel, { deps: false });
} catch (e) {
  console.error('INSTALL FAILED: ' + (e && e.message ? e.message : String(e)).slice(0, 3000));
  process.exit(1);
}

// Exactly what worker.js does, in the same order. The environment lines are read
// out of worker.js rather than copied here: a copy drifted once (the worker gained
// DISCOPT_CONVEX_MINLP_ROUTE=0 and this harness did not), and the MINLP example then
// failed here on a route the page never takes.
const worker = readFileSync(join(WEB, 'worker.js'), 'utf8');
const envLines = worker.match(/^os\.environ\["DISCOPT_[A-Z_]+"\] = "[^"]*"$/gm) || [];
if (envLines.length < 1) fail(`found ${envLines.length} os.environ lines in worker.js, expected >= 1`);
console.log('worker env: ' + envLines.join('; '));
await pyodide.runPythonAsync('import os\n' + envLines.join('\n') + '\n');

// Only an overlaid page has this file; the committed page answers 404.
const overlayRes = await fetch(`${BASE}/overlay.json`);
if (!overlayRes.ok && overlayRes.status !== 404) fail(`overlay.json: HTTP ${overlayRes.status}`);
const overlay = overlayRes.ok ? await overlayRes.json() : null;

const STALE = 'STALE EXTENSION';
const RESTAGE = `${STALE}: this tree's Python needs a newer compiled discopt._rust than the ` +
  'committed wheel has. This is not a browser bug and not a solver failure: restage the wasm ' +
  'wheel with crates/discopt-wasm/build-wheel.sh and commit it.';

// Every failure was a stale extension. That fails the PR that can restage the
// wheel; on any other PR (overlay.json, from `overlay_wheel.py --pr-base`) it is a
// warning, or each one would stay red until the next restage. `untested` is what
// the staleness hid.
function exitStale(untested) {
  if (!overlay || overlay.stale_is_fatal !== false) fail(RESTAGE);
  const msg = `${RESTAGE} Not failing: this PR changes neither the Rust nor the wheel. ` +
    `Not tested in the browser: ${untested}.`;
  console.log(`::warning title=${STALE}::${msg}`);
  if (process.env.GITHUB_STEP_SUMMARY) {
    appendFileSync(process.env.GITHUB_STEP_SUMMARY, `### ${STALE}\n\n${msg}\n`);
  }
  process.exit(0);
}

pyodide.FS.mkdirTree('/discopt_checks');
pyodide.FS.writeFile('/discopt_checks/rust_api_check.py',
  readFileSync(join(HERE, 'rust_api_check.py'), 'utf8'));
await pyodide.runPythonAsync(
  'import sys\nsys.path.insert(0, "/discopt_checks")\nimport rust_api_check\n',
);

// Why the Python exception just raised means a stale extension, or null. Taken
// from sys.modules, not imported: after a failed `import discopt` the extension is
// loaded but the package around it is not, and importing it would fail again.
const staleReason = () => pyodide.runPython(`
import sys
rust_api_check.stale_reason(sys.last_exc, sys.modules["discopt._rust"])
`) ?? null;

// The worker's leak guard, verbatim in effect.
try {
  await pyodide.runPythonAsync(`
import discopt.modeling as dm  # noqa: F401
import sys

_leaked = sorted({n.split(".")[0] for n in sys.modules} & {"jax", "jaxlib", "highspy"})
if _leaked:
    raise ImportError("leaked: " + ", ".join(_leaked))
print("discopt imported; no jax/jaxlib/highspy in sys.modules")
`);
} catch (err) {
  console.error(String(err));
  if (pyodide.runPython('"discopt._rust" in sys.modules') && staleReason()) {
    exitStale('all examples');
  }
  fail('import discopt.modeling failed under Pyodide');
}

// Emscripten's getrusage writes past the end of Rust's `libc::rusage` and corrupts the
// caller's stack; the extension brings its own (crates/discopt-python/src/lib.rs). Whether a
// solve then fails depends on the stack's layout, so look at the imports.
{
  const so = pyodide.runPython('import discopt._rust; discopt._rust.__file__');
  const imports = WebAssembly.Module.imports(new WebAssembly.Module(pyodide.FS.readFile(so)));
  if (!imports.length) fail(`${so} lists no imports, so the getrusage check saw nothing`);
  if (imports.some((i) => i.name === 'getrusage')) {
    fail(`${so} imports getrusage from emscripten, which overruns Rust's rusage`);
  }
  console.log(`extension imports: ${imports.length}, none is getrusage`);
}

// Every use of the extension in the package's source against what it exports. A
// mismatch the examples do not reach is reported and does not fail the check.
const [apiChecked, apiProblems] = JSON.parse(pyodide.runPython(`
import json, pathlib, discopt, discopt._rust
json.dumps(rust_api_check.mismatches(pathlib.Path(discopt.__file__).parent, discopt._rust))
`));
if (!apiChecked) fail('the extension API check compared nothing');
console.log(`extension API: ${apiChecked} uses checked, ${apiProblems.length} not in the extension`);
for (const p of apiProblems) console.log(`  ${p}`);

// The IIS view's helper, the way worker.js installs it: fetched over HTTP from
// the page's own directory, written into the file system, imported.
{
  const res = await fetch(`${BASE}/iis_view.py`);
  if (!res.ok) fail(`no iis_view.py: HTTP ${res.status}`);
  pyodide.FS.mkdirTree('/discopt_page');
  pyodide.FS.writeFile('/discopt_page/discopt_iis_view.py', await res.text());
  await pyodide.runPythonAsync(
    'import sys\nsys.path.insert(0, "/discopt_page")\nimport discopt_iis_view\n',
  );
}
const collect = pyodide.runPython('discopt_iis_view.collect_json');
let iisChecked = 0;

let ran = 0;
const failures = [];
let stale = 0;
for (const ex of examples) {
  ran += 1;
  const started = Date.now();
  try {
    pyodide.runPython(`
import io, sys
_buf = io.StringIO()
_stdout = sys.stdout
sys.stdout = _buf
`);
    // A fresh namespace per example, as worker.js gives each run.
    const ns = pyodide.globals.get('dict')();
    ns.set('__name__', '__main__');
    await pyodide.runPythonAsync(ex.code, { globals: ns });
    const printed = pyodide.runPython(`
sys.stdout = _stdout
_buf.getvalue()
`);
    const ms = Date.now() - started;
    const status = STATUS[ex.id] || 'optimal';
    const items = JSON.parse(collect(ns));
    ns.destroy();
    let iisNote = '';
    if (!printed.toLowerCase().includes(status)) {
      failures.push([ex.id, `no ${status} status`]);
      console.log(`  ${ex.id.padEnd(6)} FAIL  printed no ${status} status`);
    } else if (ex.id === 'IIS' && !(items.length === 1 && items[0].members.length > 0)) {
      failures.push([ex.id, `collected ${items.length} IIS payloads`]);
      console.log(`  ${ex.id.padEnd(6)} FAIL  collected ${JSON.stringify(items).slice(0, 200)}`);
    } else if (ex.id !== 'IIS' && items.length) {
      failures.push([ex.id, 'drew an IIS for a feasible model']);
      console.log(`  ${ex.id.padEnd(6)} FAIL  drew an IIS for a feasible model`);
    } else {
      if (ex.id === 'IIS') {
        iisChecked += 1;
        const p = items[0];
        iisNote = `  IIS: ${p.members.map((m) => m.name).join(', ')} | ` +
          `${p.variables.length} vars, ${p.context.length} context`;
      }
      console.log(`  ${ex.id.padEnd(6)} ok    ${ms} ms${iisNote}`);
    }
  } catch (err) {
    const reason = staleReason();
    pyodide.runPython('import sys; sys.stdout = _stdout');
    const line = reason || String(err).trim().split('\n').filter(Boolean).pop();
    if (reason) stale += 1;
    failures.push([ex.id, line]);
    console.log(`  ${ex.id.padEnd(6)} FAIL  ${reason ? STALE + ': ' : ''}${line}`);
    if (!reason) console.log(String(err));
  }
}

console.log(`\nEXAMPLES_RUN=${ran} IIS_CHECKED=${iisChecked} FAILURES=${failures.length}`);
if (ran !== EXPECTED) fail(`probe ran ${ran} examples, expected ${EXPECTED}`);
if (!failures.length && iisChecked !== 1) fail('the IIS payload was never checked');
if (failures.length) {
  if (stale === failures.length) exitStale(failures.map(([id]) => id).join(', '));
  if (stale) console.error(RESTAGE);
  console.error(`${failures.length - stale} failure(s) under Pyodide are not a recognized ` +
    'stale-extension error: treat them as browser bugs in python/discopt first.');
  if (apiProblems.length) {
    console.error(`But the extension lacks ${apiProblems.length} thing(s) the Python uses ` +
      '(listed above), so a stale extension may be the cause.');
  }
  // A changed return shape or behaviour has no signature to compare.
  if (overlay && overlay.rust_changes === null) {
    console.error(`Whether the Rust sources changed since ${overlay.built_from} is unknown ` +
      '(tag not fetched).');
  } else if (overlay && overlay.rust_changes.length) {
    console.error(`${overlay.rust_changes.length} Rust source file(s) changed since ` +
      `${overlay.built_from}, which the wheel's extension was built from; if the failing ` +
      'code depends on one of them, restage the wheel.');
  }
  process.exit(1);
}
process.exit(0);
