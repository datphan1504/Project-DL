"""RES-01 metrics, grouping, checkpoint hierarchy and immutable OOF locks."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.metrics import roc_auc_score

from src.dataset import parse_group_id
from src.evaluation.selection import (
    HSAS_TIE,
    SPECIFICITY_TIE,
    LockedThreshold,
    aggregate_group_predictions,
    better_checkpoint,
    exact_threshold_at_sensitivity,
    high_sensitivity_average_specificity,
    lock_threshold_from_oof,
    specificity_at_sensitivity,
)


@pytest.fixture
def image_oof() -> pd.DataFrame:
    """Unequal image counts and five held-out folds with real filename keys."""
    return pd.DataFrame(
        {
            "image_id": ["n1", "n2", "n3", "p1", "p2", "p3", "p4"],
            "filename": [
                "IM-0001-0001.jpeg",
                "IM-0001-0002.jpeg",
                "NORMAL2-IM-0002-0001.jpeg",
                "person1_bacteria_1.jpeg",
                "person1_bacteria_2.jpeg",
                "person1_virus_1.jpeg",
                "person2_virus_1.jpeg",
            ],
            "label": [0, 0, 0, 1, 1, 1, 1],
            "p_pneumonia": [0.1, 0.3, 0.6, 0.2, 1.0, 0.8, 0.9],
            "fold": [0, 0, 1, 2, 2, 3, 4],
            "original_split": ["train"] * 7,
            "split": ["val"] * 7,
        }
    )


def test_group_averages_use_filename_keys_and_preserve_fold(
    image_oof: pd.DataFrame,
) -> None:
    groups = aggregate_group_predictions(image_oof).set_index("group_id")
    assert len(groups) == 5
    assert groups.loc["normal:im:1", "p_pneumonia"] == pytest.approx(0.2)
    assert groups.loc["pneumonia:bacteria:1", "p_pneumonia"] == pytest.approx(0.6)
    assert groups.loc["pneumonia:bacteria:1", "n_images"] == 2
    assert groups.loc["pneumonia:bacteria:1", "fold"] == 2
    assert groups.loc["pneumonia:virus:1", "p_pneumonia"] == 0.8
    assert "normal:normal2:2" in groups.index


def test_grouping_is_order_invariant_and_does_not_mutate_input(
    image_oof: pd.DataFrame,
) -> None:
    original = image_oof.copy(deep=True)
    reference = aggregate_group_predictions(image_oof)
    shuffled = aggregate_group_predictions(image_oof.sample(frac=1, random_state=1))
    assert_frame_equal(reference, shuffled)
    assert_frame_equal(original, image_oof)


def test_grouping_accepts_manifest_and_prediction_export_schema(
    image_oof: pd.DataFrame,
) -> None:
    reference = aggregate_group_predictions(image_oof)
    export = image_oof.drop(columns="filename").assign(
        group_id=image_oof["filename"].map(parse_group_id)
    )
    assert_frame_equal(reference, aggregate_group_predictions(export))
    assert_frame_equal(
        reference,
        aggregate_group_predictions(export.rename(columns={"label": "class_id"})),
    )


def test_grouping_allows_a_single_class_subset(image_oof: pd.DataFrame) -> None:
    result = aggregate_group_predictions(image_oof[image_oof.label == 1])
    assert len(result) == 3


@pytest.mark.parametrize(
    ("column", "row", "value", "message"),
    [
        ("label", 1, 1, "Conflicting labels"),
        ("fold", 1, 1, "one OOF fold"),
        ("fold", 1, np.nan, "one OOF fold"),
        ("p_pneumonia", 0, np.nan, "finite"),
        ("p_pneumonia", 0, np.inf, "finite"),
        ("p_pneumonia", 0, -0.01, "Probabilities"),
        ("p_pneumonia", 0, 1.01, "Probabilities"),
        ("label", 0, 2, "binary"),
        ("filename", 0, "invalid.jpeg", "Unrecognized"),
    ],
)
def test_grouping_rejects_invalid_rows(
    image_oof: pd.DataFrame, column: str, row: int, value: object, message: str
) -> None:
    frame = image_oof.copy()
    frame.loc[row, column] = value
    with pytest.raises(ValueError, match=message):
        aggregate_group_predictions(frame)


def test_grouping_rejects_inconsistent_or_missing_metadata(
    image_oof: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="disagrees"):
        aggregate_group_predictions(image_oof.assign(group_id="wrong"))
    with pytest.raises(ValueError, match="disagrees"):
        aggregate_group_predictions(image_oof.assign(class_id=0))
    with pytest.raises(ValueError, match="Missing"):
        aggregate_group_predictions(image_oof.drop(columns="p_pneumonia"))
    with pytest.raises(ValueError, match="nonempty"):
        aggregate_group_predictions(image_oof.iloc[:0])
    with pytest.raises(ValueError, match="nonempty strings"):
        aggregate_group_predictions(
            image_oof.drop(columns="filename").assign(group_id="")
        )


def test_threshold_search_matches_exhaustive_oracle() -> None:
    rng = np.random.default_rng(42)
    for target in (0.5, 0.97, 1.0):
        labels = np.r_[np.zeros(35, int), np.ones(100, int)]
        # Rounding creates ties, including ties between the two classes.
        probs = np.round(rng.random(len(labels)), 2)
        feasible = [
            t for t in np.unique(probs) if (probs[labels == 1] >= t).mean() >= target
        ]
        threshold = exact_threshold_at_sensitivity(labels, probs, target)
        specificity, selected = specificity_at_sensitivity(labels, probs, target)
        assert threshold == selected == max(feasible)
        assert specificity == max((probs[labels == 0] < t).mean() for t in feasible)


def test_threshold_meets_exact_97_percent_and_includes_equal_scores() -> None:
    labels = np.r_[np.zeros(3, int), np.ones(100, int)]
    probs = np.r_[[0.123456, 0.123457, 0.9], np.full(3, 0.1), np.full(97, 0.123457)]
    specificity, threshold = specificity_at_sensitivity(labels, probs)
    assert threshold == 0.123457
    assert (probs[labels == 1] >= threshold).mean() == 0.97
    assert specificity == pytest.approx(1 / 3)


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_all_tied_scores_and_probability_endpoints(probability: float) -> None:
    specificity, threshold = specificity_at_sensitivity([0, 1], [probability] * 2)
    assert threshold == probability
    assert specificity == 0
    # The reference uses linear interpolation between envelope points.
    assert high_sensitivity_average_specificity(
        [0, 1], [probability] * 2
    ) == pytest.approx(0.015)


@pytest.mark.parametrize(
    ("labels", "probs"),
    [
        ([], []),
        ([0], [0.1]),
        ([1], [0.9]),
        ([0, 2], [0.2, 0.8]),
        ([0, 1], [0.2]),
        ([[0, 1]], [0.2, 0.8]),
        ([0, 1], [[0.2, 0.8]]),
        ([0, 1], [0.2, np.nan]),
        ([0, 1], [np.inf, 0.8]),
    ],
)
def test_metrics_reject_invalid_arrays(labels: list, probs: list) -> None:
    for metric in (
        exact_threshold_at_sensitivity,
        specificity_at_sensitivity,
        high_sensitivity_average_specificity,
    ):
        with pytest.raises(ValueError):
            metric(labels, probs)


@pytest.mark.parametrize("target", [0, -0.1, 1.01, np.nan, np.inf])
def test_invalid_sensitivity_is_rejected(target: float) -> None:
    for metric in (
        exact_threshold_at_sensitivity,
        specificity_at_sensitivity,
        high_sensitivity_average_specificity,
    ):
        with pytest.raises(ValueError, match="target"):
            metric([0, 1], [0.1, 0.9], target)


def test_hsas_rejects_zero_width_interval() -> None:
    with pytest.raises(ValueError, match="target"):
        high_sensitivity_average_specificity([0, 1], [0.1, 0.9], 1)


def test_hsas_uses_lower_envelope_and_linear_interpolation() -> None:
    # Distinct TPRs: [0, .5, 1]; cheapest FPRs: [0, 0, .5].
    # On [.5, 1], specificity falls linearly from 1 to .5.
    assert high_sensitivity_average_specificity(
        [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], 0.5
    ) == pytest.approx(0.75)
    assert high_sensitivity_average_specificity(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
    ) == pytest.approx(1)
    assert high_sensitivity_average_specificity(
        [0, 0, 1, 1], [0.8, 0.9, 0.1, 0.2]
    ) == pytest.approx(0)


def test_hsas_is_invariant_to_row_order_and_monotone_rescaling() -> None:
    rng = np.random.default_rng(5)
    labels = np.r_[np.zeros(200, int), np.ones(200, int)]
    probs = rng.random(len(labels))
    expected = high_sensitivity_average_specificity(labels, probs)
    order = rng.permutation(len(labels))
    assert high_sensitivity_average_specificity(
        labels[order], probs[order]
    ) == pytest.approx(expected)
    for mapped in (probs**3, np.log(probs), 5 * probs - 2):
        assert high_sensitivity_average_specificity(labels, mapped) == pytest.approx(
            expected
        )


def test_hsas_detects_local_damage_more_than_auc() -> None:
    labels = np.r_[np.zeros(400, int), np.ones(400, int)]
    probs = np.r_[np.linspace(0, 0.5, 400), np.linspace(0.5, 1, 400)]
    damaged = probs.copy()
    damaged[:8] = np.linspace(0.502, 0.512, 8)
    auc_drop = roc_auc_score(labels, probs) - roc_auc_score(labels, damaged)
    hsas_drop = high_sensitivity_average_specificity(labels, probs) - (
        high_sensitivity_average_specificity(labels, damaged)
    )
    assert auc_drop < 0.001
    assert hsas_drop > 10 * auc_drop


@pytest.mark.parametrize(
    ("changes", "decision", "reason"),
    [
        ({"specificity": 0.906, "hsas": 0.1, "nll": 2}, True, "specificity"),
        ({"specificity": 0.894, "hsas": 1, "nll": 0}, False, "specificity"),
        ({"specificity": 0.905, "hsas": 0.803}, True, "hsas"),
        ({"specificity": 0.895, "hsas": 0.803}, True, "hsas"),
        ({"hsas": 0.797, "nll": 0}, False, "hsas"),
        ({"hsas": 0.802, "nll": 0.1}, True, "nll"),
        ({"hsas": 0.798, "nll": 0.1}, True, "nll"),
        ({"nll": 0.2 - 5e-10}, False, "earlier_epoch"),
        ({}, False, "earlier_epoch"),
    ],
)
def test_checkpoint_hierarchy_and_inclusive_tie_bands(
    changes: dict[str, float], decision: bool, reason: str
) -> None:
    incumbent = {"specificity": 0.9, "hsas": 0.8, "nll": 0.2}
    assert better_checkpoint({**incumbent, **changes}, incumbent) == (decision, reason)
    assert SPECIFICITY_TIE == 0.005
    assert HSAS_TIE == 0.002


def test_first_checkpoint_and_invalid_metrics() -> None:
    metrics = {"specificity": 0.9, "hsas": 0.8, "nll": 0.2}
    assert better_checkpoint(metrics, None) == (True, "first")
    for bad in ({}, {**metrics, "hsas": np.nan}, {**metrics, "nll": np.inf}):
        with pytest.raises(ValueError, match="Finite"):
            better_checkpoint(bad, None)
    for tolerance in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="tolerances"):
            better_checkpoint(metrics, metrics, specificity_tie=tolerance)


def test_lock_uses_group_scores_not_individual_images(
    image_oof: pd.DataFrame,
    tmp_path: Path,
) -> None:
    lock = lock_threshold_from_oof(image_oof, tmp_path / "lock.json")
    assert lock.threshold == pytest.approx(0.6)
    assert lock.n_groups == 5
    assert lock.target == 0.97
    assert len(lock.oof_sha256) == 64
    assert exact_threshold_at_sensitivity(image_oof.label, image_oof.p_pneumonia) == 0.2


def test_lock_is_persistent_immutable_and_cannot_be_refitted(
    image_oof: pd.DataFrame,
    tmp_path: Path,
) -> None:
    path = tmp_path / "lock.json"
    lock = lock_threshold_from_oof(image_oof, path)
    original = path.read_bytes()
    restored = LockedThreshold.load(path)
    assert lock == restored
    with pytest.raises(FrozenInstanceError):
        lock.threshold = 0.1
    with pytest.raises(FileExistsError, match="already locked"):
        lock_threshold_from_oof(image_oof.assign(p_pneumonia=0.99), path)
    assert path.read_bytes() == original
    assert restored.predict([0.1, restored.threshold, 0.99]).tolist() == [0, 1, 1]


def test_benchmark_labels_and_batch_composition_cannot_change_lock(
    image_oof: pd.DataFrame,
    tmp_path: Path,
) -> None:
    path = tmp_path / "lock.json"
    lock = lock_threshold_from_oof(image_oof, path)
    benchmark = pd.DataFrame({"label": [0, 1, 1], "p": [0.2, 0.7, 0.9]})
    expected = lock.predict(benchmark.p)
    benchmark["label"] = 1 - benchmark.label
    np.testing.assert_array_equal(lock.predict(benchmark.p), expected)
    np.testing.assert_array_equal(
        np.concatenate([lock.predict(benchmark.p[:1]), lock.predict(benchmark.p[1:])]),
        expected,
    )
    assert LockedThreshold.load(path) == lock


def test_lock_is_invariant_to_input_order(
    image_oof: pd.DataFrame,
    tmp_path: Path,
) -> None:
    a = lock_threshold_from_oof(image_oof, tmp_path / "a.json")
    b = lock_threshold_from_oof(
        image_oof.sample(frac=1, random_state=42), tmp_path / "b.json"
    )
    assert a == b


def test_reselected_threshold_preserves_decisions_under_monotone_calibration() -> None:
    labels = np.r_[np.zeros(100, int), np.ones(100, int)]
    probs = np.random.default_rng(31).uniform(0.01, 0.99, len(labels))
    threshold = exact_threshold_at_sensitivity(labels, probs)
    calibrated = probs**3
    calibrated_threshold = exact_threshold_at_sensitivity(labels, calibrated)
    assert calibrated_threshold == pytest.approx(threshold**3)
    np.testing.assert_array_equal(
        probs >= threshold, calibrated >= calibrated_threshold
    )


def test_lock_provenance_distinguishes_adjacent_float_inputs(
    image_oof: pd.DataFrame,
    tmp_path: Path,
) -> None:
    first = lock_threshold_from_oof(image_oof, tmp_path / "first.json")
    changed = image_oof.copy()
    changed.loc[0, "p_pneumonia"] = np.nextafter(0.1, 1)
    second = lock_threshold_from_oof(changed, tmp_path / "second.json")
    assert first.oof_sha256 != second.oof_sha256


def test_benchmark_metadata_is_rejected_before_reading_its_labels(
    image_oof: pd.DataFrame,
    tmp_path: Path,
) -> None:
    frame = image_oof.assign(split="test", label="must-not-be-parsed")
    with pytest.raises(ValueError, match="OOF-only"):
        lock_threshold_from_oof(frame, tmp_path / "lock.json")


@pytest.mark.parametrize("column", ["split", "original_split", "split_original"])
def test_lock_refuses_benchmark_rows(
    image_oof: pd.DataFrame,
    tmp_path: Path,
    column: str,
) -> None:
    path = tmp_path / "lock.json"
    with pytest.raises(ValueError, match="OOF-only"):
        lock_threshold_from_oof(image_oof.assign(**{column: "test"}), path)
    assert not path.exists()


def test_lock_requires_unique_images_and_fold_provenance(
    image_oof: pd.DataFrame,
    tmp_path: Path,
) -> None:
    invalid = [
        image_oof.drop(columns="fold"),
        image_oof.assign(image_id="duplicate"),
        image_oof.assign(image_id=""),
        image_oof.assign(fold=-1),
        image_oof.assign(fold=0.5),
        image_oof.assign(fold=np.nan),
    ]
    path = tmp_path / "lock.json"
    for frame in invalid:
        with pytest.raises(ValueError):
            lock_threshold_from_oof(frame, path)
        assert not path.exists()


@pytest.mark.parametrize("probs", [[np.nan], [np.inf], [-0.1], [1.1], [[0.5]]])
def test_locked_prediction_rejects_invalid_probabilities(
    image_oof: pd.DataFrame,
    tmp_path: Path,
    probs: list,
) -> None:
    lock = lock_threshold_from_oof(image_oof, tmp_path / "lock.json")
    with pytest.raises(ValueError):
        lock.predict(probs)
