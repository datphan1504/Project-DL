"""APP-01 provenance, locked replay and frozen-release checks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.final_evaluation import (
    EXPECTED_BENCHMARK,
    RELEASES,
    run_final_evaluation,
)
from scripts.freeze_release import release_dir, repository_artifacts, verify_release
from scripts.make_final_figures import make_figures
from src.evaluation.final_release import (
    confusion_counts,
    derive_locked_threshold,
    group_decisions,
    load_groups,
    stratified_bootstrap,
)
from src.evaluation.selection import LockedThreshold
from src.provenance import (
    FAILURES,
    ArtifactSpec,
    build_release_manifest,
    load_frozen_inputs,
    read_manifest,
    sha256_file,
    verify_release_manifest,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(root: Path, relative: str, data: bytes) -> str:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return relative


def test_sha256_matches_known_vector(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert sha256_file(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_spec_rejects_unsafe_paths_tiers_and_checksums():
    with pytest.raises(ValueError, match="repository-relative"):
        ArtifactSpec("x", "../outside.csv", "repository")
    with pytest.raises(ValueError, match="repository-relative"):
        ArtifactSpec("x", str(Path.cwd() / "a.csv"), "repository")
    with pytest.raises(ValueError, match="tier"):
        ArtifactSpec("x", "a.csv", "cloud")
    with pytest.raises(ValueError, match="SHA-256"):
        ArtifactSpec("x", "a.csv", "repository", "1234")
    assert ArtifactSpec("x", "a.csv", "repository", "A" * 64).expected_sha256 == (
        "a" * 64
    )


def test_frozen_inputs_put_weights_outside_git(tmp_path):
    manifest = tmp_path / "frozen.csv"
    manifest.write_text(
        "role,path,sha256,size_bytes\n"
        f"ckpt,models/a_fold0.pth,{'1' * 64},1\n"
        f"oof,preds/a.csv,{'2' * 64},1\n",
        encoding="utf-8",
    )
    specs = load_frozen_inputs(manifest, tmp_path)
    assert [spec.tier for spec in specs] == ["external", "repository"]
    assert {spec.source for spec in specs} == {"frozen.csv"}


def test_manifest_records_missing_and_blocks_contradicted_checksums(tmp_path):
    good = _write(tmp_path, "a.csv", b"a\n")
    specs = [
        ArtifactSpec("a", good, "repository", _digest(b"a\n")),
        ArtifactSpec("w", "model.pth", "external", "3" * 64),
        ArtifactSpec("b", _write(tmp_path, "b.csv", b"b\n"), "repository"),
    ]
    rows = build_release_manifest(tmp_path, specs)
    assert [row["status"] for row in rows] == ["ok", "missing", "ok"]
    assert rows[1]["sha256"] == "" and rows[1]["expected_sha256"] == "3" * 64
    assert rows[2]["sha256"] == _digest(b"b\n")

    bad = [ArtifactSpec("a", good, "repository", "4" * 64)]
    with pytest.raises(ValueError, match="contradicts"):
        build_release_manifest(tmp_path, bad)
    with pytest.raises(ValueError, match="twice"):
        build_release_manifest(tmp_path, [specs[0], specs[0]])
    with pytest.raises(ValueError, match="Generated release artifact"):
        build_release_manifest(tmp_path, [ArtifactSpec("r", "gone.csv", "release")])


def test_manifest_is_written_once_and_round_trips(tmp_path):
    good = _write(tmp_path, "a.csv", b"a\n")
    rows = build_release_manifest(tmp_path, [ArtifactSpec("a", good, "repository")])
    path = write_manifest(rows, tmp_path / "release" / "manifest.csv")
    assert read_manifest(path) == rows
    assert b"\r\n" not in path.read_bytes()
    with pytest.raises(FileExistsError):
        write_manifest(rows, path)


def test_verify_reports_every_change_since_freezing(tmp_path):
    files = {name: _write(tmp_path, f"{name}.csv", b"v1\n") for name in "abc"}
    specs = [ArtifactSpec(name, path, "repository") for name, path in files.items()]
    specs += [
        ArtifactSpec("d", "d.pth", "external", _digest(b"weights")),
        ArtifactSpec("e", "e.pth", "external", _digest(b"weights")),
        ArtifactSpec("f", "f.pth", "external", _digest(b"weights")),
        ArtifactSpec("g", "g.csv", "repository"),
    ]
    rows = build_release_manifest(tmp_path, specs)

    (tmp_path / "b.csv").write_bytes(b"v2\n")
    (tmp_path / "c.csv").unlink()
    _write(tmp_path, "e.pth", b"weights")
    _write(tmp_path, "f.pth", b"other weights")
    _write(tmp_path, "g.csv", b"new\n")
    results = {r["role"]: r["result"] for r in verify_release_manifest(tmp_path, rows)}
    assert results == {
        "a": "ok",
        "b": "changed",
        "c": "deleted",
        "d": "still_missing",
        "e": "restored",
        "f": "restored_mismatch",
        "g": "restored_unverifiable",
    }
    assert set(FAILURES) == {"changed", "deleted", "restored_mismatch"}


def _groups(labels, scores, prefix="g"):
    return pd.DataFrame(
        {
            "group_id": [f"{prefix}{i}" for i in range(len(labels))],
            "label": labels,
            "p_pneumonia": scores,
        }
    )


def test_lock_must_equal_published_threshold():
    oof = load_groups(_groups([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9]))
    lock = derive_locked_threshold(oof, 0.6, "a" * 64)
    assert lock.threshold == 0.6 and lock.oof_sha256 == "a" * 64
    with pytest.raises(ValueError, match="differs from published"):
        derive_locked_threshold(oof, 0.59, "a" * 64)


def test_counts_cells_and_bootstrap_use_the_fixed_threshold():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.5, 0.7, 0.4, 0.5, 0.9])
    lock = LockedThreshold(0.5, 0.97, 6, "b" * 64)
    assert confusion_counts(labels, lock.predict(scores)) == {
        "tn": 1,
        "fp": 2,
        "fn": 1,
        "tp": 2,
    }
    cells = group_decisions(load_groups(_groups(labels, scores)), lock)
    assert cells["cell"].tolist() == ["TN", "FP", "FP", "FN", "TP", "TP"]
    ci = stratified_bootstrap(labels, scores, lock, reps=500, seed=1)
    for name in ("sensitivity", "specificity", "roc_auc"):
        assert 0 <= ci[name]["low"] <= ci[name]["high"] <= 1
    with pytest.raises(ValueError):
        stratified_bootstrap(np.zeros(3), scores[:3], lock)


@pytest.mark.parametrize(
    ("release", "threshold"),
    [("v1", 0.5872680097818375), ("v2", 0.5022352002561092)],
)
def test_locked_replay_reproduces_release_and_never_overwrites(
    tmp_path, release, threshold
):
    expected = RELEASES[release].expected
    output = tmp_path / "metrics"
    document = run_final_evaluation(ROOT, output, reps=200, release=release)
    bench = document["benchmark"]
    assert {k: bench[k] for k in expected} == expected
    assert document["threshold"] == threshold
    assert bench["n_normal"] == 225 and bench["n_pneumonia"] == 203
    lock = json.loads((output / "locked_threshold.json").read_text(encoding="utf-8"))
    assert lock["source_sha256"] == document["input_sha256"][lock["source"]]
    decisions = pd.read_csv(output / "benchmark_group_decisions.csv")
    assert decisions["cell"].value_counts().to_dict() == {
        "TP": expected["tp"],
        "TN": expected["tn"],
        "FP": expected["fp"],
        "FN": expected["fn"],
    }
    for path in output.iterdir():
        assert b"\r\n" not in path.read_bytes()
    with pytest.raises(FileExistsError):
        run_final_evaluation(ROOT, output, reps=200, release=release)

    figures = make_figures(ROOT, output, tmp_path / "figures", release=release)
    assert len(figures) == 5
    for row in figures.itertuples():
        assert sha256_file(row.figure) == row.sha256
        assert row.sources


def test_v1_api_constants_still_describe_release_v1():
    assert EXPECTED_BENCHMARK == {"tn": 185, "fp": 40, "fn": 1, "tp": 202}
    assert [row[1] for row in repository_artifacts("v1")][3] == (
        "artifacts/final/provenance/frozen_input_manifest.csv"
    )


def test_release_labels_are_versioned():
    assert release_dir(ROOT, "v2") == ROOT / "artifacts/final/v2"
    for label in ("final", "v0", "../v1"):
        with pytest.raises(ValueError):
            release_dir(ROOT, label)


@pytest.mark.skipif(
    not (ROOT / "artifacts/final/v1/release_manifest.csv").is_file(),
    reason="release v1 not frozen yet",
)
def test_committed_release_v1_still_verifies():
    results = verify_release(ROOT, "v1")
    assert not [row for row in results if row["result"] in FAILURES]


@pytest.mark.skipif(
    not (ROOT / "artifacts/final/v2/release_manifest.csv").is_file(),
    reason="release v2 not frozen yet",
)
def test_committed_release_v2_still_verifies():
    rows = {
        row["path"]: row
        for row in read_manifest(ROOT / "artifacts/final/v2/release_manifest.csv")
    }
    failures = [
        row
        for row in verify_release(ROOT, "v2")
        if row["result"] in FAILURES
        # Checkpoints live outside Git (models/); only their absence is allowed.
        and not (row["result"] == "deleted" and rows[row["path"]]["tier"] == "external")
    ]
    assert not failures
