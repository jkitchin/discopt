"""#2231 entry experiment: HiGHS's root feasibility pump ON vs OFF inside HiGHS.

HiGHS has no option that disables the root pump, so this needs a highspy build whose
`HighsMipSolverData::evaluateRootNode` skips `heuristics.feasibilityPump(worker)` when the
environment variable ``HIGHS_SKIP_FEASIBILITY_PUMP=1`` is set and prints a
``[discopt-pump-patch] root feasibility pump RAN|SKIPPED`` marker to stderr either way
(the patch is recorded in docs/dev/highs-mip-replacement-plan.md). Point the script at
that build with ``HS_SITE=<pip --target dir>``; the child asserts it loaded highspy from
there, and the summary asserts the marker, so an unpatched highspy cannot pass for one.

Pre-registered population (written before any solve):
  MIPLIB 2017 ``easy-v2.test``, restricted to names with an ``=opt=`` line in
  ``miplib2017-v31.solu``, ``.mps.gz`` <= 1 MB, ordered by sha1(name); walk that order and
  keep the first 120 instances that HiGHS reads and that have <= 10,000 columns.

Pre-registered kill criterion:
  if the pump (source letter ``F``) supplies the first incumbent on < 5% of the
  population AND the OFF arm loses no certificate and no incumbent at 20 s, the pump is
  "not decisive on a general population".

Per solve: threads=1, time_limit=20, mip_rel_gap=1e-4, one fresh process, at most two
solves at once, arms interleaved with the order alternating per instance.

Usage:
  select  <easy-v2.test> <solu> <inst_dir> <out_names.txt>   (downloads into inst_dir)
  run     <names.txt> <inst_dir> <out.jsonl>
  summary <out.jsonl> <solu>
"""

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

URL = "https://miplib.zib.de/WebData/instances/{}.mps.gz"
MAX_BYTES = 1_000_000
MAX_COLS = 10_000
POP = 120
TL = 20.0

CHILD = r"""
import json, os, sys, time
sys.path.insert(0, os.environ["HS_SITE"])  # the patched build; -I drops PYTHONPATH
import highspy
assert highspy.__file__.startswith(os.environ["HS_SITE"]), highspy.__file__
h = highspy.Highs()
for k, v in (("threads", 1), ("time_limit", float(sys.argv[2])), ("mip_rel_gap", 1e-4),
             ("log_to_console", True), ("random_seed", 0)):
    h.setOptionValue(k, v)
h.readModel(sys.argv[1])
t = time.perf_counter()
h.run()
wall = time.perf_counter() - t
info = h.getInfo()
sol = h.getSolution()
print("@@" + json.dumps(dict(
    highspy=highspy.__file__, status=h.modelStatusToString(h.getModelStatus()),
    primal=info.objective_function_value if info.primal_solution_status == 2 else None,
    dual=info.mip_dual_bound, gap=info.mip_gap, nodes=info.mip_node_count, wall=wall,
    has_sol=bool(sol.value_valid))), flush=True)
"""

ROW = re.compile(
    r"^\s{0,2}([A-Za-z])?\s+\d+\s+\d+\s+\d+\s+\S+%?\s+(\S+)\s+(\S+).*?(\d+\.?\d*)s\s*$"
)


def first_incumbent(log):
    """(source letter, time in s) of the first B&B table row with a finite primal bound."""
    for line in log.splitlines():
        m = ROW.match(line)
        if m and m.group(3) not in ("inf", "-inf", "Inf", "-Inf"):
            return m.group(1), float(m.group(4))
    return None, None


def solve(path, skip):
    env = dict(os.environ, HIGHS_SKIP_FEASIBILITY_PUMP="1" if skip else "0")
    with tempfile.TemporaryDirectory() as d:
        mps = os.path.join(d, "m.mps")
        with gzip.open(path) as f, open(mps, "wb") as g:
            shutil.copyfileobj(f, g)
        try:
            p = subprocess.run(
                ["nice", "-n", "10", sys.executable, "-I", "-c", CHILD, mps, str(TL)],
                env=env,
                capture_output=True,
                text=True,
                timeout=TL * 6 + 120,
            )
        except subprocess.TimeoutExpired:
            return {"error": "hard timeout"}
    out = {}
    for line in p.stdout.splitlines():
        if line.startswith("@@"):
            out = json.loads(line[2:])
    if not out:
        return {"error": f"no result rc={p.returncode}: {p.stderr[-300:]}"}
    out["marker_ran"] = p.stderr.count("root feasibility pump RAN")
    out["marker_skipped"] = p.stderr.count("root feasibility pump SKIPPED")
    out["first_src"], out["first_t"] = first_incumbent(p.stdout)
    out["f_rows"] = len(re.findall(r"^\s{0,2}F\s+\d", p.stdout, re.M))
    out["presolve_solved"] = (
        "Presolve: Optimal" in p.stdout or "Presolve reductions: rows 0" in p.stdout
    )
    return out


def one(name, path, flip):
    arms = ["on", "off"][::-1] if flip else ["on", "off"]
    return name, {a: solve(path, a == "off") for a in arms}


def read_lines(path):
    with open(path) as fh:
        return fh.read().splitlines()


def read_opt(solu):
    opt = {}
    for line in read_lines(solu):
        p = line.split()
        if len(p) >= 3 and p[0] == "=opt=":
            opt[p[1]] = float(p[2])
    return opt


def select(test, solu, inst_dir, out):
    import highspy

    opt = read_opt(solu)
    names = [ln.split()[0].replace(".mps.gz", "") for ln in read_lines(test) if ln.strip()]
    names = sorted(
        (n for n in names if n in opt), key=lambda n: hashlib.sha1(n.encode()).hexdigest()
    )
    os.makedirs(inst_dir, exist_ok=True)
    kept, looked = [], 0
    for n in names:
        if len(kept) >= POP:
            break
        looked += 1
        dst = os.path.join(inst_dir, n + ".mps.gz")
        if not os.path.exists(dst):
            req = urllib.request.Request(URL.format(n), method="HEAD")
            size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])
            if size > MAX_BYTES:
                print(f"skip {n}: {size} bytes", flush=True)
                continue
            urllib.request.urlretrieve(URL.format(n), dst)
        if os.path.getsize(dst) > MAX_BYTES:
            print(f"skip {n}: {os.path.getsize(dst)} bytes", flush=True)
            continue
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        with tempfile.TemporaryDirectory() as d:
            mps = os.path.join(d, "m.mps")
            with gzip.open(dst) as f, open(mps, "wb") as g:
                shutil.copyfileobj(f, g)
            st = h.readModel(mps)
        ncol = h.getNumCol()
        if st == highspy.HighsStatus.kError or ncol == 0:
            print(f"skip {n}: does not load", flush=True)
            continue
        if ncol > MAX_COLS:
            print(f"skip {n}: {ncol} columns", flush=True)
            continue
        kept.append(n)
        print(f"[{len(kept)}] {n} cols={ncol}", flush=True)
    with open(out, "w") as fh:
        fh.write("\n".join(kept) + "\n")
    print(f"looked at {looked}, kept {len(kept)}")
    if len(kept) == 0:
        sys.exit("selected nothing")


def brief(r):
    if "error" in r:
        return r["error"][:50]
    return f"{r['status']} src={r['first_src']}@{r['first_t']} nd={r['nodes']} w={r['wall']:.1f}"


def run(names_file, inst_dir, out):
    names = " ".join(read_lines(names_file)).split()
    done = set()
    if os.path.exists(out):
        done = {json.loads(ln)["name"] for ln in read_lines(out)}
    todo = [(i, n) for i, n in enumerate(names) if n not in done]
    with open(out, "a") as fh, ProcessPoolExecutor(2) as ex:
        futs = [
            ex.submit(one, n, os.path.join(inst_dir, n + ".mps.gz"), i % 2 == 1) for i, n in todo
        ]
        for k, f in enumerate(as_completed(futs), 1):
            n, res = f.result()
            fh.write(json.dumps({"name": n, **res}) + "\n")
            fh.flush()
            print(
                f"[{k}/{len(todo)}] {n}: ON {brief(res['on'])} | OFF {brief(res['off'])}",
                flush=True,
            )


def summary(out, solu):
    opt = read_opt(solu)
    rows = [json.loads(ln) for ln in read_lines(out)]
    checks = 0
    # on_reached / off_reached: the root ended without a point, so the pump's call site ran.
    keys = ("err", "on_F", "on_cert", "off_cert", "on_inc", "off_inc", "on_reached", "off_reached")
    c = {"n": len(rows), **dict.fromkeys(keys, 0)}
    lost_cert, gained_cert, lost_inc, gained_inc, f_rows, later = [], [], [], [], [], []
    for r in rows:
        on, off = r["on"], r["off"]
        if "error" in on or "error" in off:
            c["err"] += 1
            continue
        # Section 6: the patch must have fired in the direction of each arm.
        assert on["marker_skipped"] == 0 and off["marker_ran"] == 0, r["name"]
        assert off["f_rows"] == 0, f"{r['name']}: F row with the pump skipped"
        checks += 3
        c["on_reached"] += on["marker_ran"] > 0
        c["off_reached"] += off["marker_skipped"] > 0
        cert = lambda a: a["status"] == "Optimal"  # noqa: E731
        inc = lambda a: a["has_sol"]  # noqa: E731
        c["on_F"] += on["first_src"] == "F"
        c["on_cert"] += cert(on)
        c["off_cert"] += cert(off)
        c["on_inc"] += inc(on)
        c["off_inc"] += inc(off)
        if on["first_src"] == "F":
            f_rows.append((r["name"], on["first_t"], off["first_src"], off["first_t"]))
        if cert(on) and not cert(off):
            lost_cert.append(r["name"])
        if cert(off) and not cert(on):
            gained_cert.append(r["name"])
        if inc(on) and not inc(off):
            lost_inc.append(r["name"])
        if inc(off) and not inc(on):
            gained_inc.append(r["name"])
        o = opt.get(r["name"])
        for a in (on, off):  # sanity: HiGHS's own certificates against the oracle
            if cert(a) and o is not None and a["primal"] is not None:
                checks += 1
                if abs(a["primal"] - o) > 1e-6 * (1 + abs(o)) + 1e-4 * abs(o):
                    print(f"ORACLE MISMATCH {r['name']}: {a['primal']} vs {o}")
        if on["first_t"] is not None and off["first_t"] is not None and on["first_src"] == "F":
            later.append(off["first_t"] - on["first_t"])
    m = c["n"] - c["err"]
    print(json.dumps(c))
    print(f"pump first-incumbent share: {c['on_F']}/{m} = {100.0 * c['on_F'] / max(m, 1):.1f}%")
    print("F rows (name, ON t, OFF src, OFF t):")
    for x in f_rows:
        print("  ", x)
    print("certificates lost with pump OFF:", lost_cert)
    print("certificates gained with pump OFF:", gained_cert)
    print("incumbents lost with pump OFF:", lost_inc)
    print("incumbents gained with pump OFF:", gained_inc)
    killed = c["on_F"] < 0.05 * m and not lost_cert and not lost_inc
    print("kill criterion met (pump not decisive):", killed)
    print("executed checks:", checks)
    if c["on_reached"] == 0 or c["off_reached"] == 0:
        sys.exit("the pump's call site was never reached in one arm: the patch is unverified")
    if checks == 0:
        sys.exit("nothing was checked")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select(*sys.argv[2:6])
    elif cmd == "run":
        run(*sys.argv[2:5])
    elif cmd == "summary":
        summary(*sys.argv[2:4])
    else:
        sys.exit(__doc__)
