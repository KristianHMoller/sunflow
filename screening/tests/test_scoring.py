import numpy as np
import pytest
from solarsteps_screening.scoring import crps_per_lead, nan_fraction


def ensemble(values, shape=(2, 3)):
    """(members, steps=1, ny, nx) with constant members."""
    return np.stack([np.full((1, *shape), v) for v in values])


class TestCrps:
    def test_a_single_member_scores_its_absolute_error(self):
        forecast = ensemble([0.8])
        observed = np.full((1, 2, 3), 0.5)

        assert crps_per_lead(forecast, observed) == pytest.approx([0.3])

    def test_a_perfect_ensemble_of_identical_members_scores_zero(self):
        forecast = ensemble([0.5, 0.5, 0.5])

        assert crps_per_lead(forecast, np.full((1, 2, 3), 0.5)) == pytest.approx([0.0])

    def test_a_spread_around_the_truth_beats_a_biased_ensemble(self):
        observed = np.full((1, 2, 3), 0.5)

        centred = crps_per_lead(ensemble([0.4, 0.5, 0.6]), observed)
        biased = crps_per_lead(ensemble([0.8, 0.9, 1.0]), observed)

        assert centred < biased

    def test_known_value_for_two_members(self):
        # CRPS = mean|x_i - y| - 0.5 * mean|x_i - x_j| = (0.1 + 0.3)/2 - 0.5 * 0.4/2
        forecast = ensemble([0.4, 0.8])

        assert crps_per_lead(forecast, np.full((1, 2, 3), 0.5)) == pytest.approx([0.1])

    def test_pixels_without_an_observation_are_left_out(self):
        forecast = ensemble([0.8])
        observed = np.full((1, 2, 3), 0.5)
        observed[0, 0, 0] = np.nan

        assert crps_per_lead(forecast, observed) == pytest.approx([0.3])

    def test_a_lead_without_valid_pixels_is_nan(self):
        forecast = ensemble([0.8])

        assert np.isnan(crps_per_lead(forecast, np.full((1, 2, 3), np.nan))).all()

    def test_every_lead_time_gets_its_own_score(self):
        forecast = np.concatenate([ensemble([0.6]), ensemble([0.9])], axis=1)
        observed = np.full((2, 2, 3), 0.5)

        assert crps_per_lead(forecast, observed) == pytest.approx([0.1, 0.4])

    def test_mismatched_shapes_are_rejected(self):
        with pytest.raises(ValueError, match="shape"):
            crps_per_lead(ensemble([0.5]), np.zeros((2, 2, 3)))


def test_nan_fraction_counts_missing_forecast_values():
    forecast = np.ones((2, 1, 2, 2))
    forecast[0, 0, 0, 0] = np.nan

    assert nan_fraction(forecast) == pytest.approx(1 / 8)
