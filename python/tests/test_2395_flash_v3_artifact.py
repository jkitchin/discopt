"""#2395: the cold exact arm lives inside the shared ``pounce-flash-results/3`` artifact.

Version 2 of POUNCE's flash contract could not say whether an exact solve was
started from POUNCE's point, and closed its records, so the unseeded arm was
written to a separate ``discopt-flash-cold-arm/1`` file.  Version 3
(jkitchin/pounce#1282) adds ``start`` to every record and a ``comparison.cold``
block; these tests pin the producer side of that contract.
"""

from __future__ import annotations

import copy
import importlib.resources
import json
from pathlib import Path

import pytest
from discopt.benchmarks.problems import pounce_flash
from discopt.benchmarks.problems.pounce_flash import (
    FLASH_RESULTS_SCHEMA,
    _record_start,
    augment_pounce_artifact,
    cold_arm,
    oracle_point,
    validate_comparison_artifact,
)

_TRACKED = (
    Path(__file__).parents[2]
    / "discopt_benchmarks"
    / "results"
    / "issue1526"
    / "pounce_gate1_smoke_v2.json"
)
_HARDWARE = {
    "cpu_count": 4,
    "machine": "x86_64",
    "processor": None,
    "system": "Linux",
    "python": "3.13.0",
}
_COMMIT = "abcdef0123456789"


def _source() -> dict:
    with _TRACKED.open("r", encoding="utf-8") as handle:
        artifact: dict = json.load(handle)
    return artifact


def _seeded_records(source: dict) -> list[dict]:
    rows = copy.deepcopy(source["comparison"]["records"])
    for row in rows:
        row["start"] = "pounce"
    return rows


def _cold_records(source: dict, temperatures: tuple[float, ...] = (250.0, 300.0)) -> list[dict]:
    rows = []
    for row in source["comparison"]["records"]:
        if row["method"] in ("gdp", "sos1") and row["temperature_k"] in temperatures:
            cold = copy.deepcopy(row)
            cold.update(start=None, wall_s=12.0)
            rows.append(cold)
    return rows


def _failed_cold(temperature: float, method: str) -> dict:
    # What _comparison_record writes for a timeout: no objective, bound or gap.
    return {
        "temperature_k": temperature,
        "method": method,
        "state": "failed",
        "status": "time_limit",
        "gap_certified": False,
        "objective": None,
        "bound": None,
        "gap": None,
        "node_count": 57,
        "wall_s": 60.0,
        "point": None,
        "source": None,
        "lowered": None,
        "oracle": None,
        "error": None,
        "start": None,
    }


def _v3_schema() -> dict:
    pytest.importorskip("jsonschema")
    path = importlib.resources.files("pounce.examples").joinpath("flash_results_v3.schema.json")
    if not path.is_file():
        pytest.skip("requires companion POUNCE schema PR jkitchin/pounce#1282")
    with path.open("r", encoding="utf-8") as handle:
        schema: dict = json.load(handle)
    return schema


# ---------------------------------------------------------------------------
# start provenance
# ---------------------------------------------------------------------------


def test_record_start_names_the_point_a_solve_began_from():
    seed = oracle_point(300.0)
    checked = 0
    for method in ("gdp", "sos1"):
        assert _record_start(seed, method, warm_start_accepted=True) == "pounce"
        assert _record_start(seed, method, warm_start_accepted=False) is None
        assert _record_start(None, method, warm_start_accepted=True) == "oracle"
        assert _record_start(None, method, warm_start_accepted=False) is None
        checked += 4
    # Scholtes is local and always starts from the problem's seed.
    assert _record_start(seed, "scholtes", warm_start_accepted=False) == "pounce"
    assert _record_start(None, "scholtes", warm_start_accepted=False) == "oracle"
    checked += 2
    assert checked == 10


# ---------------------------------------------------------------------------
# The v3 artifact
# ---------------------------------------------------------------------------


def test_artifact_is_v3_with_the_cold_arm_inside():
    source = _source()
    original = copy.deepcopy(source)
    cold = cold_arm(_cold_records(source), time_limit=60.0, hardware=_HARDWARE)
    artifact = augment_pounce_artifact(
        source, _seeded_records(source), discopt_commit=_COMMIT, discopt_version="test", cold=cold
    )
    assert source == original, "input must not be mutated"
    assert artifact["schema"] == FLASH_RESULTS_SCHEMA == "pounce-flash-results/3"
    comparison = artifact["comparison"]
    assert {row["start"] for row in comparison["records"]} == {"pounce"}
    assert comparison["cold"]["state"] == "complete"
    assert comparison["cold"]["discopt_issue"] == "jkitchin/discopt#2395"
    assert comparison["cold"]["time_limit_s"] == 60.0
    assert comparison["cold"]["hardware"] == _HARDWARE
    assert comparison["cold"]["temperatures_k"] == [250.0, 300.0]
    assert len(comparison["cold"]["records"]) == 4
    assert all(row["start"] is None for row in comparison["cold"]["records"])
    assert artifact["oracle"] == source["oracle"]
    assert artifact["legs"] == source["legs"]


def test_without_a_cold_run_the_arm_is_not_run_with_a_reason():
    source = _source()
    artifact = augment_pounce_artifact(
        source, _seeded_records(source), discopt_commit=_COMMIT, discopt_version="test"
    )
    cold = artifact["comparison"]["cold"]
    assert cold["state"] == "not_run"
    assert cold["records"] == []
    assert cold["time_limit_s"] is None and cold["hardware"] is None
    assert cold["reason"]


def test_a_timed_out_cold_cell_is_kept_as_failed():
    source = _source()
    rows = _cold_records(source, temperatures=(300.0,))
    rows.extend([_failed_cold(250.0, "gdp"), _failed_cold(250.0, "sos1")])
    cold = cold_arm(rows, time_limit=60.0, hardware=_HARDWARE)
    states = sorted(row["state"] for row in cold["records"])
    assert states == ["certified", "certified", "failed", "failed"]


def test_seeded_records_must_state_their_start():
    source = _source()
    checked = 0
    for bad in ("missing", "oracle"):
        rows = _seeded_records(source)
        if bad == "missing":
            del rows[0]["start"]
        else:
            rows[0]["start"] = bad
        with pytest.raises(ValueError, match="start="):
            augment_pounce_artifact(source, rows, discopt_commit=_COMMIT, discopt_version="test")
        checked += 1
    assert checked == 2


def test_cold_arm_refuses_what_v3_or_its_producer_rules_forbid():
    source = _source()
    good = _cold_records(source)
    cases = []

    seeded = copy.deepcopy(good)
    seeded[0]["start"] = "pounce"
    cases.append(("seeded", seeded, {}, "started from a point"))

    no_start = copy.deepcopy(good)
    del no_start[0]["start"]
    cases.append(("no start", no_start, {}, "started from a point"))

    local = copy.deepcopy(good)
    local[0]["state"] = "local"
    cases.append(("local", local, {}, "has state"))

    duplicate = copy.deepcopy(good) + [copy.deepcopy(good[0])]
    cases.append(("duplicate", duplicate, {}, "exactly once"))

    missing_cell = copy.deepcopy(good[:-1])
    cases.append(("missing cell", missing_cell, {}, "exactly once"))

    scholtes = copy.deepcopy(good)
    scholtes[0]["method"] = "scholtes"
    cases.append(("scholtes", scholtes, {}, "exactly once"))

    cases.append(("no hardware", good, {"hardware": {"cpu_count": 4}}, "hardware is missing"))
    cases.append(("zero limit", good, {"time_limit": 0.0}, "time_limit"))

    for label, rows, overrides, message in cases:
        kwargs = {"time_limit": 60.0, "hardware": _HARDWARE, **overrides}
        with pytest.raises(ValueError, match=message):
            cold_arm(rows, **kwargs)
            pytest.fail(label)
    assert len(cases) == 8


def test_cold_temperatures_must_come_from_the_seeded_comparison():
    source = _source()
    rows = _cold_records(source) + [_failed_cold(230.0, "gdp"), _failed_cold(230.0, "sos1")]
    cold = cold_arm(rows, time_limit=60.0, hardware=_HARDWARE)
    with pytest.raises(ValueError, match="not in the seeded comparison"):
        augment_pounce_artifact(
            source,
            _seeded_records(source),
            discopt_commit=_COMMIT,
            discopt_version="test",
            cold=cold,
        )


def test_a_hand_built_cold_block_is_rechecked_not_trusted():
    # Review of #2411: augment must not trust a cold= block's own declarations.
    source = _source()
    good = cold_arm(_cold_records(source), time_limit=60.0, hardware=_HARDWARE)
    cases = []

    narrow = copy.deepcopy(good)
    narrow["temperatures_k"] = [250.0]  # records also hold 300 K
    cases.append((narrow, "do not match its records"))

    seeded = copy.deepcopy(good)
    seeded["records"][0]["start"] = "pounce"
    cases.append((seeded, "started from a point"))

    local = copy.deepcopy(good)
    local["records"][0]["state"] = "local"
    cases.append((local, "has state"))

    no_hardware = copy.deepcopy(good)
    no_hardware["hardware"] = None
    cases.append((no_hardware, "hardware is missing"))

    not_run_with_rows = copy.deepcopy(good)
    not_run_with_rows["state"] = "not_run"
    cases.append((not_run_with_rows, "cannot carry records"))

    unknown = copy.deepcopy(good)
    unknown["state"] = "partial"
    cases.append((unknown, "must be 'complete' or 'not_run'"))

    for block, message in cases:
        with pytest.raises(ValueError, match=message):
            augment_pounce_artifact(
                source,
                _seeded_records(source),
                discopt_commit=_COMMIT,
                discopt_version="test",
                cold=block,
            )
    assert len(cases) == 6

    # A consistent block passes through as rebuilt by cold_arm.
    artifact = augment_pounce_artifact(
        source, _seeded_records(source), discopt_commit=_COMMIT, discopt_version="test", cold=good
    )
    assert artifact["comparison"]["cold"] == good


# ---------------------------------------------------------------------------
# POUNCE's v3 schema
# ---------------------------------------------------------------------------


def test_missing_v3_schema_is_refused_not_downgraded(monkeypatch, tmp_path):
    # POUNCE 0.19.0 ships only v1/v2; the producer must not fall back to v2.
    pytest.importorskip("jsonschema")
    monkeypatch.setattr(pounce_flash, "_packaged_schema", lambda: tmp_path / "absent.json")
    source = _source()
    artifact = augment_pounce_artifact(
        source, _seeded_records(source), discopt_commit=_COMMIT, discopt_version="test"
    )
    with pytest.raises(FileNotFoundError, match="jkitchin/pounce#1282"):
        validate_comparison_artifact(artifact)


def test_artifact_validates_against_the_packaged_v3_schema():
    import jsonschema

    schema = _v3_schema()
    source = _source()
    rows = _cold_records(source, temperatures=(300.0,))
    rows.extend([_failed_cold(250.0, "gdp"), _failed_cold(250.0, "sos1")])
    cold = cold_arm(rows, time_limit=60.0, hardware=_HARDWARE)
    complete = augment_pounce_artifact(
        source, _seeded_records(source), discopt_commit=_COMMIT, discopt_version="test", cold=cold
    )
    not_run = augment_pounce_artifact(
        source, _seeded_records(source), discopt_commit=_COMMIT, discopt_version="test"
    )
    validate_comparison_artifact(complete)
    validate_comparison_artifact(not_run)

    # The validator is not vacuous: the shapes v2 used are rejected by v3.
    validator = jsonschema.Draft7Validator(schema)
    rejected = 0
    no_start = copy.deepcopy(complete)
    del no_start["comparison"]["records"][0]["start"]
    seeded_cold = copy.deepcopy(complete)
    seeded_cold["comparison"]["cold"]["records"][0]["start"] = "pounce"
    no_cold = copy.deepcopy(complete)
    del no_cold["comparison"]["cold"]
    for bad in (no_start, seeded_cold, no_cold):
        assert not validator.is_valid(bad)
        rejected += 1
    assert rejected == 3
