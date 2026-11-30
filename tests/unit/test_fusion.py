"""Unit tests for ml.models.fusion (fusion parcial PINN + reglas, F4-M6).

Todo sobre arrays pequenos escritos a mano: escala del residuo, agregado por maximo,
tau, s_pinn, score, override y calibracion del umbral (factible, no factible y sin
ningun umbral dentro del tope).
"""

from __future__ import annotations

import numpy as np
import pytest

from ml.models.fusion import (
    DEFAULT_SCORE_WEIGHT,
    ThresholdCalibration,
    aggregate_residual,
    alerts,
    calibrate_threshold,
    fit_residual_scale,
    fit_tau,
    fused_score,
    pinn_score,
    residuals,
)

NAN = np.nan


class TestResidualScale:
    """Per-sensor standard deviation on the calibration rows."""

    def test_residuals_keep_nan(self) -> None:
        """measured - predicted, NaN where there is no prediction."""
        out = residuals(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[NAN, NAN], [2.0, 5.0]]))
        assert np.isnan(out[0]).all()
        assert out[1].tolist() == [1.0, -1.0]

    def test_population_std_on_chosen_rows(self) -> None:
        """Only the chosen rows count; NaN cells are ignored."""
        residual = np.array([[1.0, 10.0], [-1.0, -10.0], [100.0, NAN], [NAN, 30.0]])
        rows = np.array([True, True, False, False])
        assert fit_residual_scale(residual, rows).tolist() == [1.0, 10.0]

    def test_no_rows_raises(self) -> None:
        """Calibration needs at least one row."""
        with pytest.raises(ValueError, match="no calibration rows"):
            fit_residual_scale(np.ones((2, 2)), np.zeros(2, dtype=bool))

    def test_constant_sensor_raises(self) -> None:
        """A zero scale would divide by zero: it names the column."""
        residual = np.array([[1.0, 2.0], [-1.0, 2.0]])
        with pytest.raises(ValueError, match=r"columns \[1\]"):
            fit_residual_scale(residual, np.ones(2, dtype=bool))


class TestAggregate:
    """Maximum of |residual| / scale across sensors."""

    def test_maximum_of_normalized_residual(self) -> None:
        """The flux-like column with a large scale does not dominate."""
        residual = np.array([[4.0, -3.0], [-1.0, 30.0], [NAN, NAN], [NAN, -2.0]])
        out = aggregate_residual(residual, np.array([1.0, 10.0]))
        assert out[:2].tolist() == [4.0, 3.0]
        assert np.isnan(out[2])
        assert out[3] == pytest.approx(0.2)


class TestTau:
    """Percentile of the aggregated residual."""

    def test_percentile_of_finite_chosen_rows(self) -> None:
        """NaN and unchosen rows are ignored; linear interpolation as numpy."""
        aggregated = np.array([1.0, 2.0, 3.0, 4.0, NAN, 100.0])
        rows = np.array([True, True, True, True, True, False])
        assert fit_tau(aggregated, rows, 100.0) == 4.0
        assert fit_tau(aggregated, rows, 50.0) == 2.5

    @pytest.mark.parametrize("percentile", [0.0, -1.0, 100.5])
    def test_percentile_out_of_range(self, percentile: float) -> None:
        """The percentile is in (0, 100]."""
        with pytest.raises(ValueError, match="percentile"):
            fit_tau(np.ones(3), np.ones(3, dtype=bool), percentile)

    def test_no_finite_rows(self) -> None:
        """Only NaN rows: nothing to fit."""
        with pytest.raises(ValueError, match="no finite"):
            fit_tau(np.array([NAN, NAN]), np.ones(2, dtype=bool), 99.0)

    def test_zero_tau(self) -> None:
        """A zero residual everywhere gives tau = 0, which is rejected."""
        with pytest.raises(ValueError, match="tau must be > 0"):
            fit_tau(np.zeros(3), np.ones(3, dtype=bool), 99.0)


class TestScores:
    """s_pinn, score and alert."""

    def test_pinn_score_saturates_and_zeroes_nan(self) -> None:
        """min(1, r / tau); NaN (first of run) becomes 0."""
        out = pinn_score(np.array([0.0, 5.0, 10.0, 30.0, NAN]), 10.0)
        assert out.tolist() == [0.0, 0.5, 1.0, 1.0, 0.0]

    @pytest.mark.parametrize("tau", [0.0, -1.0, float("inf"), float("nan")])
    def test_pinn_score_bad_tau(self, tau: float) -> None:
        """tau must be finite and positive."""
        with pytest.raises(ValueError, match="tau"):
            pinn_score(np.ones(2), tau)

    def test_fused_score(self) -> None:
        """0.5 s_pinn + 0.5 r by default; the weight moves both terms."""
        s_pinn = np.array([0.0, 0.4, 1.0, 0.2])
        rules = np.array([False, False, False, True])
        assert DEFAULT_SCORE_WEIGHT == 0.5
        assert fused_score(s_pinn, rules).tolist() == [0.0, 0.2, 0.5, 0.6]
        assert fused_score(s_pinn, rules, 0.75)[3] == pytest.approx(0.4)

    @pytest.mark.parametrize("weight", [0.0, 1.0, -0.1])
    def test_fused_score_bad_weight(self, weight: float) -> None:
        """The weight is in (0, 1)."""
        with pytest.raises(ValueError, match="weight"):
            fused_score(np.ones(1), np.zeros(1, dtype=bool), weight)

    def test_override(self) -> None:
        """A violated rule is an alert even with a low score."""
        score = np.array([0.1, 0.3, 0.1])
        rules = np.array([False, False, True])
        assert alerts(score, rules, 0.3).tolist() == [False, True, True]
        assert alerts(score, rules, 0.9).tolist() == [False, False, True]


def _case() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score, rules, CRITICAL and normal of a small calibration partition.

    CRITICAL: scores 0.5, 0.4, 0.3 and one by rule (score 0.5). Normal: 0.05 to
    0.35 (seven values) and a first-of-run instant with score 0.
    """
    critical_scores = [0.5, 0.4, 0.3, 0.5]
    normal_scores = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.0]
    score = np.array(critical_scores + normal_scores)
    rules = np.zeros(len(score), dtype=bool)
    rules[3] = True
    critical = np.zeros(len(score), dtype=bool)
    critical[:4] = True
    return score, rules, critical, ~critical


class TestCalibrateThreshold:
    """Highest threshold meeting the recall, or lowest within the false-positive cap."""

    def test_feasible_takes_the_highest_meeting_recall(self) -> None:
        """Recall 1 needs 0.3; at 0.3 two normals (0.3, 0.35) alert: 2/8 <= 0.25."""
        score, rules, critical, normal = _case()
        out = calibrate_threshold(score, rules, critical, normal, 1.0, 0.25)
        assert out == ThresholdCalibration(
            threshold=0.3,
            feasible=True,
            recall=1.0,
            false_positive_rate=0.25,
            n_candidates=10,
        )

    def test_lower_recall_allows_a_higher_threshold(self) -> None:
        """Recall 0.75 is met up to 0.4, where no normal alerts."""
        score, rules, critical, normal = _case()
        out = calibrate_threshold(score, rules, critical, normal, 0.75, 0.0)
        assert (out.threshold, out.feasible, out.recall, out.false_positive_rate) == (
            0.4,
            True,
            0.75,
            0.0,
        )

    def test_infeasible_takes_the_lowest_within_the_cap(self) -> None:
        """Recall 1 needs 2/8 false positives; with a cap of 1/8 the lowest is 0.35."""
        score, rules, critical, normal = _case()
        out = calibrate_threshold(score, rules, critical, normal, 1.0, 0.125)
        assert (out.threshold, out.feasible, out.recall, out.false_positive_rate) == (
            0.35,
            False,
            0.75,
            0.125,
        )

    def test_rules_alone_exceed_the_cap(self) -> None:
        """A normal flagged by a rule: no threshold is within a cap of 0; threshold 1."""
        score, rules, critical, normal = _case()
        rules[4] = True
        out = calibrate_threshold(score, rules, critical, normal, 1.0, 0.0)
        assert out.threshold == 1.0
        assert not out.feasible
        assert out.false_positive_rate == pytest.approx(1 / 8)
        assert out.recall == 0.25

    def test_threshold_is_never_zero(self) -> None:
        """Score 0 (first of run) is not a candidate: recall 1 with every score 0 fails."""
        score = np.zeros(4)
        critical = np.array([True, True, False, False])
        out = calibrate_threshold(score, np.zeros(4, dtype=bool), critical, ~critical, 1.0, 1.0)
        assert out.threshold == 1.0
        assert out.recall == 0.0
        assert not out.feasible
        assert out.n_candidates == 1

    @pytest.mark.parametrize(
        ("recall", "fpr", "match"),
        [(0.0, 0.1, "min_recall"), (1.1, 0.1, "min_recall"), (0.9, -0.1, "max_false")],
    )
    def test_bounds(self, recall: float, fpr: float, match: str) -> None:
        """Recall in (0, 1], false-positive cap in [0, 1]."""
        score, rules, critical, normal = _case()
        with pytest.raises(ValueError, match=match):
            calibrate_threshold(score, rules, critical, normal, recall, fpr)

    def test_needs_both_classes(self) -> None:
        """Without CRITICAL or without normal instants there is nothing to calibrate."""
        score, rules, critical, normal = _case()
        with pytest.raises(ValueError, match="CRITICAL and normal"):
            calibrate_threshold(score, rules, np.zeros_like(critical), normal, 0.9, 0.1)
        with pytest.raises(ValueError, match="CRITICAL and normal"):
            calibrate_threshold(score, rules, critical, np.zeros_like(normal), 0.9, 0.1)
