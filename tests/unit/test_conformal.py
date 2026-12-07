"""Unit tests for ml.models.conformal (F5-M3, D5-3 y T8.3).

Cubren el estadistico de orden con correccion de muestra finita (incluido el
redondeo de coma flotante y el rechazo del intervalo infinito), los cuantiles por
sensor solo sobre las filas de calibracion, el intervalo y su anchura, la cobertura
por sensor, agregada y conjunta, el umbral de anchura relativa y el flag; y una
referencia frente a MAPIE 1.x (SplitConformalRegressor prefit sobre el score
normalizado), que debe dar el mismo cuantil (hasta 1e-12, por la resta del limite).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from ml.models.conformal import (
    DEFAULT_ALPHA,
    DEFAULT_WIDTH_PERCENTILE,
    calibrate_width_threshold,
    conformal_rank,
    conformity_scores,
    coverage_summary,
    covered,
    fit_conformal,
    interval_width,
    intervals,
    relative_width,
    uncertainty_flag,
)

NAN = np.nan


class TestRank:
    """k = ceil((n + 1)(1 - alpha)), 1-based."""

    @pytest.mark.parametrize(
        ("n", "alpha", "expected"),
        [(19, 0.05, 19), (20, 0.05, 20), (100, 0.05, 96), (7000, 0.05, 6651), (9, 0.1, 9)],
    )
    def test_values(self, n: int, alpha: float, expected: int) -> None:
        """Integer products do not round up one rank (20 * 0.95 in float64)."""
        assert conformal_rank(n, alpha) == expected

    def test_matches_formula_on_a_grid(self) -> None:
        """Equals the exact rational ceil for many n and alpha."""
        for n in range(1, 400):
            for alpha_pct in (1, 4, 5, 10, 20, 50):
                exact = math.ceil((n + 1) * (100 - alpha_pct) / 100)
                if exact <= n:
                    assert conformal_rank(n, alpha_pct / 100) == exact

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
    def test_rejects_alpha(self, alpha: float) -> None:
        """alpha must be in (0, 1)."""
        with pytest.raises(ValueError, match="alpha"):
            conformal_rank(100, alpha)

    def test_rejects_empty(self) -> None:
        """No calibration score."""
        with pytest.raises(ValueError, match="at least one"):
            conformal_rank(0, 0.05)

    def test_rejects_infinite_interval(self) -> None:
        """18 scores are too few for alpha 0.05 (k = 19)."""
        with pytest.raises(ValueError, match="infinite"):
            conformal_rank(18, 0.05)


class TestScores:
    """|y - mu| / sigma."""

    def test_values_and_nan(self) -> None:
        """Absolute normalised error; NaN propagates."""
        out = conformity_scores(
            np.array([[1.0, 2.0], [NAN, 0.0]]),
            np.array([[0.0, 3.0], [0.0, 0.0]]),
            np.array([[0.5, 2.0], [1.0, NAN]]),
        )
        assert out[0].tolist() == [2.0, 0.5]
        assert np.isnan(out[1]).all()

    def test_rejects_shapes(self) -> None:
        """Shapes must match."""
        with pytest.raises(ValueError, match="share a shape"):
            conformity_scores(np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 3)))

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_rejects_non_positive_sigma(self, bad: float) -> None:
        """sigma must be > 0."""
        with pytest.raises(ValueError, match="> 0"):
            conformity_scores(np.zeros((1, 2)), np.zeros((1, 2)), np.array([[1.0, bad]]))


class TestFit:
    """Per-sensor quantile on the calibration rows."""

    def test_kth_order_statistic(self) -> None:
        """With n = 19 and alpha 0.05 the quantile is the largest score."""
        column = np.arange(19, dtype=np.float64)[::-1]
        scores = np.stack([column, 2.0 * column], axis=1)
        cal = fit_conformal(scores, np.ones(19, dtype=np.bool_))
        assert cal.alpha == DEFAULT_ALPHA
        assert cal.quantiles.tolist() == [18.0, 36.0]
        assert cal.n_calibration.tolist() == [19, 19]
        assert cal.ranks.tolist() == [19, 19]

    def test_not_the_higher_neighbour(self) -> None:
        """k-th score, not np.quantile(k / n, method='higher') (the (k + 1)-th)."""
        rng = np.random.default_rng(3)
        column = rng.uniform(size=101)
        cal = fit_conformal(column[:, None], np.ones(101, dtype=np.bool_), alpha=0.1)
        k = conformal_rank(101, 0.1)
        ordered = np.sort(column)
        assert cal.quantiles[0] == ordered[k - 1]
        assert cal.quantiles[0] < np.quantile(column, k / 101, method="higher")

    def test_only_chosen_rows_and_finite_cells(self) -> None:
        """Excluded rows and NaN cells do not count, per sensor."""
        scores = np.array(
            [[1.0, 1.0], [2.0, NAN], [3.0, 3.0], [100.0, 100.0]],
        )
        rows = np.array([True, True, True, False])
        cal = fit_conformal(scores, rows, alpha=0.5)
        assert cal.n_calibration.tolist() == [3, 2]
        assert cal.ranks.tolist() == [2, 2]
        assert cal.quantiles.tolist() == [2.0, 3.0]

    def test_rejects_bad_rows(self) -> None:
        """One flag per row and a 2-D matrix."""
        with pytest.raises(ValueError, match="2-D"):
            fit_conformal(np.zeros((3, 2)), np.ones(2, dtype=np.bool_))
        with pytest.raises(ValueError, match="2-D"):
            fit_conformal(np.zeros(3), np.ones(3, dtype=np.bool_))

    def test_rejects_too_few(self) -> None:
        """A sensor with too few finite scores."""
        scores = np.ones((20, 2))
        scores[5:, 1] = NAN
        with pytest.raises(ValueError, match="infinite"):
            fit_conformal(scores, np.ones(20, dtype=np.bool_))


class TestIntervals:
    """mu -+ q sigma, width and coverage."""

    def test_bounds_and_width(self) -> None:
        """Per-sensor quantile broadcast over rows."""
        mu = np.array([[0.0, 10.0], [1.0, NAN]])
        sigma = np.array([[1.0, 2.0], [0.5, 1.0]])
        q = np.array([2.0, 3.0])
        lower, upper = intervals(mu, sigma, q)
        assert lower[0].tolist() == [-2.0, 4.0]
        assert upper[0].tolist() == [2.0, 16.0]
        width = interval_width(sigma, q)
        assert width.tolist() == [[4.0, 12.0], [2.0, 6.0]]
        np.testing.assert_array_equal(upper[0] - lower[0], width[0])
        assert np.isnan(lower[1, 1]) and np.isnan(upper[1, 1])

    def test_covered_is_closed_and_false_on_nan(self) -> None:
        """Bounds included; NaN is not covered."""
        out = covered(
            np.array([[1.0, 3.0, NAN]]), np.array([[1.0, 0.0, 0.0]]), np.array([[2.0, 2.0, 1.0]])
        )
        assert out.tolist() == [[True, False, False]]

    def test_summary(self) -> None:
        """Per sensor, per reading and joint, on finite cells of chosen rows."""
        y = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, NAN], [9.0, 9.0]])
        lower = np.full((4, 2), -1.0)
        upper = np.full((4, 2), 1.0)
        rows = np.array([True, True, True, False])
        summary = coverage_summary(y, lower, upper, rows)
        assert summary.per_sensor == (2 / 3, 1.0)
        assert summary.overall == pytest.approx(4 / 5)
        assert summary.joint == pytest.approx(2 / 3)
        assert summary.n_rows == 3
        assert summary.n_cells == 5

    def test_summary_rejects_empty_sensor(self) -> None:
        """Every sensor needs finite cells."""
        y = np.array([[0.0, NAN]])
        with pytest.raises(ValueError, match="finite cells"):
            coverage_summary(y, np.zeros((1, 2)), np.ones((1, 2)), np.array([True]))

    def test_marginal_coverage_on_exchangeable_data(self) -> None:
        """Fresh exchangeable data: coverage close to 1 - alpha, never far below."""
        rng = np.random.default_rng(11)
        n_cal, n_test, n_sensors = 4000, 20000, 3
        scale = np.array([0.5, 1.0, 3.0])

        def draw(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            mu = rng.normal(size=(n, n_sensors))
            sigma = scale * rng.uniform(0.5, 2.0, size=(n, n_sensors))
            return mu + sigma * rng.standard_t(5, size=(n, n_sensors)), mu, sigma

        y_cal, mu_cal, s_cal = draw(n_cal)
        cal = fit_conformal(conformity_scores(y_cal, mu_cal, s_cal), np.ones(n_cal, dtype=np.bool_))
        y, mu, sigma = draw(n_test)
        lower, upper = intervals(mu, sigma, cal.quantiles)
        summary = coverage_summary(y, lower, upper, np.ones(n_test, dtype=np.bool_))
        for value in summary.per_sensor:
            assert 0.94 < value < 0.96


class TestWidthThreshold:
    """Relative width, threshold and flag."""

    def test_relative_width(self) -> None:
        """Max over finite sensors of width / reference; NaN without any."""
        width = np.array([[2.0, 3.0], [NAN, 9.0], [NAN, NAN]])
        out = relative_width(width, np.array([1.0, 3.0]))
        assert out[:2].tolist() == [2.0, 3.0]
        assert np.isnan(out[2])

    def test_calibrate_and_flag(self) -> None:
        """Reference = median per sensor; threshold = percentile of the aggregate."""
        width = np.array(
            [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [NAN, NAN], [100.0, 100.0]],
        )
        rows = np.array([True, True, True, True, False])
        cal = calibrate_width_threshold(width, rows)
        assert cal.percentile == DEFAULT_WIDTH_PERCENTILE
        assert cal.reference.tolist() == [2.0, 20.0]
        expected = float(np.percentile([0.5, 1.0, 1.5], 95.0))
        assert cal.threshold == expected
        flags = uncertainty_flag(width, cal)
        assert flags.tolist() == [False, False, True, False, True]

    def test_rate_on_calibration_rows(self) -> None:
        """About 5 % of the calibration rows are flagged by construction."""
        rng = np.random.default_rng(5)
        width = rng.lognormal(size=(10000, 4))
        rows = np.ones(10000, dtype=np.bool_)
        cal = calibrate_width_threshold(width, rows)
        assert uncertainty_flag(width, cal).mean() == pytest.approx(0.05, abs=1e-3)

    @pytest.mark.parametrize("percentile", [-1.0, 100.5])
    def test_rejects_percentile(self, percentile: float) -> None:
        """Percentile in [0, 100]."""
        with pytest.raises(ValueError, match="percentile"):
            calibrate_width_threshold(np.ones((2, 2)), np.ones(2, dtype=np.bool_), percentile)

    def test_rejects_no_rows(self) -> None:
        """No calibration row."""
        with pytest.raises(ValueError, match="no calibration rows"):
            calibrate_width_threshold(np.ones((2, 2)), np.zeros(2, dtype=np.bool_))

    def test_rejects_sensor_without_width(self) -> None:
        """A sensor with only NaN widths."""
        width = np.array([[1.0, NAN], [2.0, NAN]])
        with pytest.raises(ValueError, match="finite calibration width"):
            calibrate_width_threshold(width, np.ones(2, dtype=np.bool_))

    def test_rejects_zero_reference(self) -> None:
        """A zero median width."""
        with pytest.raises(ValueError, match="> 0"):
            calibrate_width_threshold(np.zeros((3, 1)), np.ones(3, dtype=np.bool_))


class TestMapieReference:
    """Same quantile as MAPIE 1.x split conformal on the normalised score."""

    @pytest.mark.parametrize(("n", "alpha"), [(401, 0.05), (1000, 0.1), (57, 0.2)])
    def test_matches_mapie(self, n: int, alpha: float) -> None:
        """MAPIE prefit on X = mu / sigma, y / sigma gives q per sensor (to 1e-12)."""
        mapie_regression = pytest.importorskip("mapie.regression")
        sklearn_base = pytest.importorskip("sklearn.base")

        class _Identity(sklearn_base.RegressorMixin, sklearn_base.BaseEstimator):  # type: ignore[misc,name-defined]
            def fit(self, x: np.ndarray, y: np.ndarray) -> _Identity:
                return self

            def predict(self, x: np.ndarray) -> np.ndarray:
                return np.asarray(x)[:, 0]

        rng = np.random.default_rng(n)
        n_sensors = 3
        mu = rng.normal(size=(n, n_sensors))
        sigma = rng.uniform(0.5, 2.0, size=(n, n_sensors))
        y = mu + sigma * rng.normal(size=(n, n_sensors))
        cal = fit_conformal(conformity_scores(y, mu, sigma), np.ones(n, dtype=np.bool_), alpha)
        for j in range(n_sensors):
            x = (mu[:, j] / sigma[:, j])[:, None]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                regressor = mapie_regression.SplitConformalRegressor(
                    _Identity().fit(x, y[:, j]), confidence_level=1.0 - alpha, prefit=True
                )
                regressor.conformalize(x, y[:, j] / sigma[:, j])
                _, bounds = regressor.predict_interval(x[:1])
            assert bounds[0, 1, 0] - x[0, 0] == pytest.approx(cal.quantiles[j], rel=0, abs=1e-12)
