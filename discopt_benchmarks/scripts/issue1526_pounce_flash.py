#!/usr/bin/env python3
"""Build the shared POUNCE/DiscOpt Gate-1 flash comparison artifact.

The input is a real ``pounce-flash-results/1`` or ``/2`` file emitted by POUNCE's
full harness.  This script preserves that evidence, replaces the reduced DiscOpt
comparison, validates the result against POUNCE's packaged version-2 schema,
and writes one ``pounce-flash-results/2`` file.

With ``--cold OUT`` it also runs the exact GDP/SOS1 arms *unseeded* (#2395) and
writes them to ``OUT`` as a companion ``discopt-flash-cold-arm/1`` file: POUNCE's v2
schema closes its records, so the cold arm cannot be stored inside the v2 file.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from pathlib import Path

from discopt.benchmarks.problems.pounce_flash import (
    FULL_TEMPERATURES,
    SMOKE_TEMPERATURES,
    augment_pounce_artifact,
    cold_arm_artifact,
    comparison_record_failures,
    pounce_seed,
    solve_flash_temperature,
    validate_cold_arm_artifact,
    validate_comparison_artifact,
)


def _git_revision() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pounce_artifact", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--full",
        action="store_true",
        help="run all 34 temperatures (default: the five-point PR path)",
    )
    parser.add_argument("--time-limit", type=float, default=30.0, help="seconds per exact solve")
    parser.add_argument(
        "--schema",
        type=Path,
        default=None,
        help="explicit POUNCE v2 schema (default: packaged resource)",
    )
    parser.add_argument(
        "--cold",
        type=Path,
        default=None,
        help="also run GDP/SOS1 unseeded and write the cold arm here (#2395)",
    )
    parser.add_argument(
        "--cold-time-limit", type=float, default=60.0, help="seconds per cold exact solve"
    )
    args = parser.parse_args()

    with args.pounce_artifact.open("r", encoding="utf-8") as handle:
        pounce_artifact = json.load(handle)

    temperatures = FULL_TEMPERATURES if args.full else SMOKE_TEMPERATURES
    records = []
    failures = []
    for temperature in temperatures:
        seed = pounce_seed(pounce_artifact, temperature)
        if seed is None:
            raise RuntimeError(
                f"the POUNCE artifact has no successful five-variable leg record at "
                f"{temperature:g} K; refusing to substitute an unstamped seed"
            )
        for method in ("gdp", "sos1", "scholtes"):
            print(f"T={temperature:6.1f} K  {method:8s}", flush=True)
            solved = solve_flash_temperature(
                temperature,
                method,
                seed=seed,
                time_limit=args.time_limit,
            )
            records.append(solved.record)
            if method != "scholtes" and not solved.warm_start_accepted:
                failures.append(f"T={temperature:g} {method}: POUNCE seed was not accepted")
            for failure in comparison_record_failures(solved.record):
                failures.append(f"T={temperature:g} {method}: {failure}")

    artifact = augment_pounce_artifact(
        pounce_artifact,
        records,
        discopt_commit=_git_revision(),
    )
    validate_comparison_artifact(artifact, args.schema)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=1, allow_nan=False)
        handle.write("\n")
    print(f"wrote schema-valid {args.output}")

    if args.cold is not None:
        cold_records = []
        for temperature in temperatures:
            seed = pounce_seed(pounce_artifact, temperature)
            for method in ("gdp", "sos1"):
                print(f"T={temperature:6.1f} K  {method:8s} cold", flush=True)
                solved = solve_flash_temperature(
                    temperature,
                    method,
                    seed=seed,
                    time_limit=args.cold_time_limit,
                    warm_start=False,
                )
                if solved.warm_start_accepted:
                    raise AssertionError("a cold solve was handed an incumbent")
                cold_records.append(solved.record)
                print(
                    f"    {solved.record['status']}  nodes={solved.record['node_count']}  "
                    f"wall={solved.record['wall_s']}",
                    flush=True,
                )
                for failure in comparison_record_failures(solved.record):
                    failures.append(f"T={temperature:g} {method} cold: {failure}")
        cold = cold_arm_artifact(
            cold_records,
            discopt_commit=_git_revision(),
            time_limit=args.cold_time_limit,
            hardware={
                "cpu_count": os.cpu_count(),
                "machine": platform.machine(),
                "processor": platform.processor() or None,
                "system": platform.system(),
                "python": platform.python_version(),
            },
            pounce_artifact=pounce_artifact,
        )
        validate_cold_arm_artifact(cold, args.schema)
        args.cold.parent.mkdir(parents=True, exist_ok=True)
        with args.cold.open("w", encoding="utf-8") as handle:
            json.dump(cold, handle, indent=1, allow_nan=False)
            handle.write("\n")
        print(f"wrote cold arm {args.cold}")
    if failures:
        print("comparison completed with explicit failures:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
