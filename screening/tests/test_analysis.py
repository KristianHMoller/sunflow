from types import SimpleNamespace

import numpy as np
import pytest
from solarsteps_screening.analysis import (
    bootstrap_mean,
    indistinguishable_set,
    paired_difference,
    parameter_ranges,
    sunflow_settings,
)
from solarsteps_screening.space import GridInfo, ModelParams, scale_ratio_from_levels

GRID = GridInfo(ny=400, nx=490, pixel_km=3.2)


def result(key, per_sequence, win=31, levels=6):
    return SimpleNamespace(
        key=key,
        per_sequence=np.asarray(per_sequence, dtype=float),
        params=ModelParams(1, "local-SSFT", win, 21, levels),
    )


class TestBootstrap:
    def test_the_interval_contains_the_mean_and_narrows_with_more_data(self):
        rng = np.random.default_rng(0)
        small = rng.normal(0.2, 0.05, 20)
        large = rng.normal(0.2, 0.05, 2000)

        mean_s, low_s, high_s = bootstrap_mean(small)
        mean_l, low_l, high_l = bootstrap_mean(large)

        assert low_s < mean_s < high_s and low_l < mean_l < high_l
        assert (high_l - low_l) < (high_s - low_s)

    def test_a_constant_has_no_spread(self):
        mean, low, high = bootstrap_mean(np.full(30, 0.3))

        assert mean == low == high == pytest.approx(0.3)

    def test_the_resampling_is_reproducible(self):
        values = np.random.default_rng(1).random(50)

        assert bootstrap_mean(values, seed=3) == bootstrap_mean(values, seed=3)

    def test_pairing_removes_the_variation_shared_by_both_configurations(self):
        rng = np.random.default_rng(0)
        shared = rng.normal(0.2, 0.1, 200)  # sequences differ a lot in difficulty
        a, b = shared + 0.01, shared

        _, low, high = paired_difference(a, b)
        _, unpaired_low, unpaired_high = bootstrap_mean(a)

        assert low > 0  # the small, consistent difference is detected
        assert (high - low) < (unpaired_high - unpaired_low)


class TestIndistinguishable:
    def test_a_clearly_worse_configuration_is_excluded(self):
        rng = np.random.default_rng(0)
        base = rng.normal(0.2, 0.05, 100)
        best = result("best", base)
        close = result("close", base + rng.normal(0, 0.02, 100))
        worse = result("worse", base + 0.05)

        tied = indistinguishable_set([best, close, worse], best)

        assert {r.key for r in tied} == {"best", "close"}

    def test_the_best_is_always_included(self):
        best = result("best", np.full(10, 0.2))

        assert indistinguishable_set([best], best) == [best]

    def test_ranges_cover_the_tied_configurations(self):
        tied = [
            result("a", [0.2], win=21, levels=5),
            result("b", [0.2], win=41, levels=8),
        ]

        ranges = parameter_ranges(tied, GRID)

        assert ranges["noise_win_px"] == [21, 41]
        assert ranges["n_levels"] == [5, 8]
        assert ranges["noise_method"] == ["local-SSFT"]


class TestSunflowSettings:
    def test_the_ratio_and_windows_are_translated(self):
        params = ModelParams(1, "local-SSFT", 25, 15, 7)

        settings = sunflow_settings(params, GRID)

        assert settings["CASCADE_SCALE_RATIO"] == pytest.approx(
            scale_ratio_from_levels(GRID.largest, 7), abs=1e-3
        )
        assert settings["NOISE_WIN_SIZE (km)"] == pytest.approx(25 * 3.2)
        assert settings["NOISE_STD_WIN_SIZE (km)"] == pytest.approx(15 * 3.2)
        assert settings["NOISE_METHOD"] == "local-SSFT"

    def test_ssft_has_no_second_window(self):
        settings = sunflow_settings(ModelParams(1, "SSFT", 25, None, 7), GRID)

        assert not any("STD" in key for key in settings)


class TestEstimateCost:
    def test_the_cost_scales_with_the_study_size(self, campaign, manifest):
        from conftest import make_study
        from solarsteps_screening.analysis import estimate_cost

        small = estimate_cost(campaign, make_study(max_evals=10), manifest, samples=1)
        large = estimate_cost(campaign, make_study(max_evals=100), manifest, samples=1)

        assert small["seconds_per_sequence"] > 0
        ratio = (
            large["core_hours"]["tuning, one stage"]
            / small["core_hours"]["tuning, one stage"]
        )
        assert 5 < ratio < 20  # ten times the trials; the sampled timings differ a little
        assert small["core_hours_if_all_stages"] > small["core_hours_total_one_stage"]
