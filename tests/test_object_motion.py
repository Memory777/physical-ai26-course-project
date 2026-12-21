"""Object Motion axis (belt speed) through the store, on made-up LeRobot v3 datasets (no simulator)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdflib import Graph

from data_verification import compare_store, format_check, format_comparison, ingest_dataset, registry, verify_store
from data_verification.figures import save_figures
from data_verification.rollout_log import ROLLOUT_LOG_VERSION, RolloutLogError, read_rollout_log

SPEC = """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/test#> .

spec:axis a cp:ObjectMotionAxis ; cp:hasRequirement spec:req .
spec:req a cp:BeltSpeedRequirement ;
    cp:beltName "belt" ; cp:speedMin 0.03 ; cp:speedMax 0.08 ; cp:numBinsSpeed 5 ; cp:minEpisodesPerCell 1 .
"""
ALL_SPEEDS = [0.035, 0.045, 0.055, 0.065, 0.075]
ROUND_1 = [0.0455, 0.048, 0.0502, 0.0549]  # recorded with BELT_SPEED_CM_S=4.5-5.5


def write_dataset(root: Path, speeds: list[float], with_belt: bool = True) -> Path:
    features = {
        "observation.state": {"dtype": "float32", "shape": [10], "names": None},
        "object_position.blue_cup": {"dtype": "float32", "shape": [3], "names": ["x", "y", "z"]},
    }
    columns = {"episode_index": [], "frame_index": [], "object_position.blue_cup": []}
    if with_belt:
        features["belt_speed.belt"] = {"dtype": "float32", "shape": [1], "names": ["speed"]}
        columns["belt_speed.belt"] = []
    for i, speed in enumerate(speeds):
        for frame in range(2):
            columns["episode_index"].append(i)
            columns["frame_index"].append(frame)
            columns["object_position.blue_cup"].append([8.7, 6.5, 1.0])
            if with_belt:
                columns["belt_speed.belt"].append(speed)  # a plain number, the way LeRobot stores it
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "features": features}))
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(columns), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def check(tmp_path: Path, speeds: list[float], spec_text: str = SPEC, with_belt: bool = True):
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", speeds, with_belt), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(spec_text)
    return store, spec, verify_store(store, [spec])


def write_log(path: Path, runs: list[tuple[float | None, str]]) -> Path:
    lines = [{"type": "header", "version": ROLLOUT_LOG_VERSION, "eval_file": "eval/x.py", "eval_sha256": "0" * 64, "seed": 1}]
    for i, (speed, status) in enumerate(runs):
        factors = {"object_position": {"blue_cup": [8.7, 6.5, 1.0]}}
        if speed is not None:
            factors["belt_speed"] = {"belt": [speed]}
        lines.append({"type": "episode", "episode": i, "status": status, "factors": factors})
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def test_all_speeds_recorded_is_met(tmp_path: Path) -> None:
    _, _, result = check(tmp_path, ALL_SPEEDS)
    (report,) = result.checks
    assert report.passed, format_check(report)
    assert report.axes[0].coverage[0].counts == [1, 1, 1, 1, 1]


def test_round_1_covers_only_two_of_five_speeds(tmp_path: Path) -> None:
    _, _, result = check(tmp_path, ROUND_1)
    (report,) = result.checks
    assert not report.passed
    assert report.axes[0].coverage[0].counts == [0, 2, 2, 0, 0]
    assert sorted(v.message.split(" has ")[0] for v in report.violations) == ["'belt' speed 3..4 cm/s", "'belt' speed 6..7 cm/s", "'belt' speed 7..8 cm/s"]


def test_both_ends_of_the_range_count_and_outside_is_a_warning(tmp_path: Path) -> None:
    _, _, result = check(tmp_path, [0.03, 0.08, 0.085, 0.045, 0.055, 0.065])
    (report,) = result.checks
    assert report.passed, format_check(report)
    assert report.axes[0].coverage[0].counts == [1, 1, 1, 1, 1]
    assert any("outside the required range" in w.message for w in report.warnings)


def test_dataset_without_belt_speed_is_reported(tmp_path: Path) -> None:
    _, _, result = check(tmp_path, ALL_SPEEDS, with_belt=False)
    (report,) = result.checks
    assert not report.passed and any("no 'belt_speed.belt' column" in e for e in report.errors)


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("cp:speedMax 0.08", 'cp:speedMax "TODO"', "TODO"),
        ("cp:speedMax 0.08", "cp:speedMax 0.02", "speedMin must be < speedMax"),
        ("cp:numBinsSpeed 5", "cp:numBinsSpeed 2.5", "whole number"),
        ("cp:numBinsSpeed 5", "cp:numBinsSpeed 0", "at least 1"),
    ],
)
def test_wrong_specs_are_rejected(tmp_path: Path, old: str, new: str, problem: str) -> None:
    _, _, result = check(tmp_path, ALL_SPEEDS, SPEC.replace(old, new))
    (report,) = result.checks
    assert not report.passed and any(problem in error for error in report.errors), report.errors


def test_comparison_separates_seen_and_unseen_speeds(tmp_path: Path) -> None:
    store, spec, _ = check(tmp_path, ROUND_1)
    runs = [(0.045, "succeeded"), (0.052, "succeeded"), (0.055, "failed"), (0.035, "failed"), (0.075, "succeeded"), (0.09, "failed"), (0.05, "aborted")]
    log = write_log(tmp_path / "run.jsonl", runs)
    result = compare_store(store, [spec], [log])
    (comparison,) = result.comparisons
    (axis,) = comparison.axes
    assert axis.run_covered == {0: True, 1: True, 2: True, 3: False, 4: False, 5: False}
    (belt,) = axis.belts
    assert (belt.total("successes", True), belt.total("runs", True)) == (2, 3)
    assert (belt.total("successes", False), belt.total("runs", False)) == (1, 3)
    text = format_comparison(comparison)
    assert "3..4 cm/s" in text and "outside the range of your spec" in text

    names = [p.name for p in save_figures(store.root, result, checks=False)]
    assert names == ["spec__run__belt.png"]
    assert [p.name for p in save_figures(store.root, verify_store(store, [spec]), comparisons=False)] == ["spec__belt.png"]


def test_test_log_without_belt_speed_stops_the_comparison(tmp_path: Path) -> None:
    store, spec, _ = check(tmp_path, ALL_SPEEDS)
    (comparison,) = compare_store(store, [spec], [write_log(tmp_path / "run.jsonl", [(None, "failed")])]).comparisons
    assert "has no speed for belt 'belt'" in format_comparison(comparison)


def test_belt_speed_in_the_log_must_be_one_number(tmp_path: Path) -> None:
    log = write_log(tmp_path / "run.jsonl", [(0.05, "failed")])
    log.write_text(log.read_text().replace("[0.05]", "[0.05, 0.06]"))
    with pytest.raises(RolloutLogError, match="belt_speed"):
        read_rollout_log(log)


MINE = sorted((Path(__file__).resolve().parents[1] / "my_specs" / "conveyor_pick").glob("*.ttl"))


@pytest.mark.parametrize("path", MINE, ids=[p.name for p in MINE])
def test_our_filled_in_specs_are_complete(path: Path) -> None:
    verifier = registry.verifier_named(path.stem)
    assert verifier.spec_errors(Graph().parse(path, format="turtle")) == []
