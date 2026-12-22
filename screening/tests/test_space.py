import math

import numpy as np
import pytest
from conftest import make_study
from solarsteps_screening.space import (
    MIN_LEVELS,
    MIN_WINDOW_PX,
    Bounds,
    EdgeFlag,
    GridInfo,
    ModelParams,
    contains,
    decode,
    edge_flags,
    extend,
    hyperopt_space,
    levels_from_scale_ratio,
    odd_pixels,
    params_from_reference,
    pixel_size_km,
    scale_ratio_from_levels,
)

GRID = GridInfo(ny=400, nx=490, pixel_km=3.2)


class TestGeometry:
    def test_the_papers_pixel_is_about_1_84_km(self):
        # 103 x 241 pixels at exactly 0.02 degrees from the paper's south-west corner
        size = pixel_size_km(103, 241, 45.73, 45.73 + 0.02 * 102, 5.73, 5.73 + 0.02 * 240)

        assert size == pytest.approx(1.84, abs=0.02)

    @pytest.mark.parametrize("km", [0.1, 9.0, 20.2, 55.5, 186.0, 5000.0])
    def test_windows_are_odd_and_inside_the_limits(self, km):
        pixels = odd_pixels(km, GRID)

        assert pixels % 2 == 1
        assert MIN_WINDOW_PX <= pixels <= GRID.max_window_px

    def test_windows_never_shrink_with_the_distance(self):
        sizes = [odd_pixels(km, GRID) for km in range(10, 400, 7)]

        assert sizes == sorted(sizes)

    def test_the_largest_window_fits_the_smaller_side(self):
        assert GridInfo(ny=40, nx=56, pixel_km=1.0).max_window_px == 39


class TestCascadeLevels:
    def test_levels_follow_the_scale_ratio(self):
        assert levels_from_scale_ratio(256, 2.0) == 7

    @pytest.mark.parametrize("levels", [4, 5, 6, 7, 8, 9])
    def test_the_papers_search_range_maps_to_a_ratio_range(self, levels):
        ratio = scale_ratio_from_levels(241, levels)

        assert levels_from_scale_ratio(241, ratio) == levels

    def test_the_papers_ends_are_the_documented_ratios(self):
        assert levels_from_scale_ratio(241, 1.70) == 9
        assert levels_from_scale_ratio(241, 3.31) == 4

    def test_a_larger_grid_needs_more_levels_for_the_same_ratio(self):
        assert levels_from_scale_ratio(500, 2.0) > levels_from_scale_ratio(241, 2.0)

    def test_the_result_is_clamped_to_what_pysteps_supports(self):
        assert levels_from_scale_ratio(6, 2.0) == MIN_LEVELS

    @pytest.mark.parametrize("ratio", [1.0, 0.9, float("nan")])
    def test_a_ratio_not_above_one_is_rejected(self, ratio):
        with pytest.raises(ValueError):
            levels_from_scale_ratio(241, ratio)


class TestBounds:
    def test_a_larger_grid_gives_a_higher_level_range(self):
        small = Bounds.from_study(make_study(), GridInfo(100, 241, 1.84))
        large = Bounds.from_study(make_study(), GRID)

        assert large.n_levels[0] > small.n_levels[0]
        assert large.n_levels[1] > small.n_levels[1]

    def test_a_range_too_narrow_for_the_grid_is_rejected(self):
        study = make_study(space={**make_study().space, "scale_ratio": [2.0, 2.01]})

        with pytest.raises(ValueError, match="widen"):
            Bounds.from_study(study, GRID)

    def test_a_window_range_that_collapses_on_the_grid_is_rejected(self):
        study = make_study(space={**make_study().space, "noise_win_km": [10, 12]})

        with pytest.raises(ValueError, match="single window size"):
            Bounds.from_study(study, GRID)

    def test_levels_can_be_given_directly(self):
        space = {k: v for k, v in make_study().space.items() if k != "scale_ratio"}
        bounds = Bounds.from_study(make_study(space={**space, "n_levels": [4, 9]}), GRID)

        assert bounds.n_levels == (4, 9)

    def test_json_round_trip(self):
        bounds = Bounds.from_study(make_study(), GRID)

        assert Bounds.from_json(bounds.to_json()) == bounds


class TestSampling:
    def test_every_sample_decodes_inside_the_bounds(self):
        from hyperopt.pyll.stochastic import sample

        bounds = Bounds.from_study(make_study(), GRID)
        space = hyperopt_space(bounds, GRID)
        rng = np.random.default_rng(0)

        for _ in range(200):
            params = decode(sample(space, rng=rng), bounds)
            assert params.noise_win_px % 2 == 1
            assert params.noise_std_win_px % 2 == 1
            assert contains(bounds, params, GRID)

    def test_ssft_has_no_second_window(self):
        space = {k: v for k, v in make_study().space.items() if k != "noise_std_win_km"}
        bounds = Bounds.from_study(make_study(noise_method="SSFT", space=space), GRID)

        assert "std_k" not in hyperopt_space(bounds, GRID)
        assert (
            decode({"ar_order": 1, "win_k": 6, "n_levels": 5}, bounds).noise_std_win_px
            is None
        )


def _params(win=31, std=31, levels=6):
    return ModelParams(1, "local-SSFT", win, std, levels)


class TestEdges:
    def setup_method(self):
        self.study = make_study()
        self.bounds = Bounds.from_study(self.study, GRID)
        self.low, self.high = self.bounds.window_px(GRID)
        self.n_low, self.n_high = self.bounds.n_levels

    def flags(self, ranked, top_k=1):
        return edge_flags(self.bounds, ranked, GRID, 0.1, top_k)

    def test_an_interior_optimum_is_not_flagged(self):
        middle = (self.low + self.high) // 2 | 1
        ranked = [_params(middle, middle, (self.n_low + self.n_high) // 2)]

        assert self.flags(ranked) == []

    def test_the_upper_level_bound_is_flagged(self):
        middle = (self.low + self.high) // 2 | 1
        flags = self.flags([_params(middle, middle, self.n_high)])

        assert [(f.parameter, f.side) for f in flags] == [("n_levels", "high")]

    def test_the_lower_window_bound_is_flagged(self):
        middle = (self.n_low + self.n_high) // 2
        flags = self.flags([_params(self.low, 31, middle)])

        assert ("noise_win", "low") in [(f.parameter, f.side) for f in flags]

    def test_a_cluster_of_good_trials_at_the_edge_counts_even_if_the_best_is_inside(self):
        middle = (self.low + self.high) // 2 | 1
        inside = (self.n_low + self.n_high) // 2
        ranked = [_params(middle, middle, inside)] + [
            _params(middle, middle, self.n_high) for _ in range(4)
        ]

        flags = self.flags(ranked, top_k=5)

        assert ("n_levels", "high") in [(f.parameter, f.side) for f in flags]

    def test_one_lucky_trial_at_the_edge_is_not_enough(self):
        middle = (self.low + self.high) // 2 | 1
        inside = (self.n_low + self.n_high) // 2
        ranked = [_params(middle, middle, self.n_high)] + [
            _params(middle, middle, inside) for _ in range(4)
        ]

        assert self.flags(ranked, top_k=5) == []

    def test_no_trials_gives_no_flags(self):
        assert self.flags([]) == []

    def test_extension_moves_the_flagged_bound_only(self):
        flags = [EdgeFlag("n_levels", "high", 1.0, False)]

        new, moved = extend(self.bounds, flags, self.study, GRID)

        assert moved
        assert new.n_levels == (self.n_low, self.n_high + self.study.extend_levels)
        assert new.win_km == self.bounds.win_km

    def test_window_extension_scales_by_the_factor(self):
        flags = [EdgeFlag("noise_win", "high", 1.0, False)]

        new, _ = extend(self.bounds, flags, self.study, GRID)

        limit = GRID.max_window_px * GRID.pixel_km
        expected = min(self.bounds.win_km[1] * self.study.extend_factor, limit)
        assert math.isclose(new.win_km[1], expected)

    def test_a_bound_at_its_hard_limit_is_not_moved(self):
        flags = [EdgeFlag("n_levels", "low", 0.0, True)]

        new, moved = extend(self.bounds, flags, self.study, GRID)

        assert not moved
        assert new == self.bounds

    def test_extension_stays_within_what_pysteps_supports(self):
        bounds = Bounds.from_json({**self.bounds.to_json(), "n_levels": [4, 23]})
        flags = [
            EdgeFlag("n_levels", "high", 1.0, False),
            EdgeFlag("n_levels", "low", 0.0, False),
        ]

        new, _ = extend(bounds, flags, self.study, GRID)

        assert new.n_levels == (MIN_LEVELS, 24)


class TestReferences:
    def test_km_and_ratio_are_converted_to_the_grid(self):
        reference = {
            "name": "r",
            "noise_win_km": 64.0,
            "noise_std_win_km": 28.0,
            "scale_ratio": 1.983,
        }

        params = params_from_reference(reference, "local-SSFT", GRID)

        assert params.noise_win_px == odd_pixels(64.0, GRID)
        assert params.n_levels == levels_from_scale_ratio(GRID.largest, 1.983)

    def test_pixels_and_levels_are_taken_as_given(self):
        reference = {
            "name": "r",
            "noise_win_px": 90,
            "noise_std_win_px": 15,
            "n_levels": 7,
        }

        params = params_from_reference(reference, "local-SSFT", GRID)

        assert (params.noise_win_px, params.noise_std_win_px, params.n_levels) == (
            90,
            15,
            7,
        )

    def test_ssft_references_have_no_second_window(self):
        reference = {"name": "r", "noise_win_km": 64.0, "n_levels": 9}

        assert params_from_reference(reference, "SSFT", GRID).noise_std_win_px is None

    def test_a_reference_without_a_cascade_setting_is_rejected(self):
        with pytest.raises(ValueError, match="n_levels or scale_ratio"):
            params_from_reference({"name": "r", "noise_win_km": 50}, "SSFT", GRID)
