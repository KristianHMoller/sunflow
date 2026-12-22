import numpy as np
import pytest
from solarsteps_screening.evaluate import Evaluator
from solarsteps_screening.model import run_forecast
from solarsteps_screening.space import ModelParams

PARAMS = ModelParams(1, "local-SSFT", 11, 11, 4)


@pytest.fixture
def maps():
    rows, cols = np.meshgrid(np.arange(32), np.arange(40), indexing="ij")
    return np.stack(
        [0.6 + 0.3 * np.sin((rows + cols - 2.0 * step) / 5.0) for step in range(4)]
    )


class TestModel:
    def test_forecast_has_the_requested_shape(self, maps):
        forecast = run_forecast(maps, PARAMS, n_steps=3, ensemble_members=2)

        assert forecast.shape == (2, 3, 32, 40)

    def test_the_same_seeds_give_the_same_forecast(self, maps):
        a = run_forecast(maps, PARAMS, 2, 2, seed_offset=7)
        b = run_forecast(maps, PARAMS, 2, 2, seed_offset=7)

        assert np.array_equal(a, b, equal_nan=True)

    def test_other_seeds_give_another_ensemble(self, maps):
        a = run_forecast(maps, PARAMS, 2, 2, seed_offset=0)
        b = run_forecast(maps, PARAMS, 2, 2, seed_offset=1000)

        assert not np.allclose(a, b, equal_nan=True)

    def test_members_differ_from_each_other(self, maps):
        forecast = run_forecast(maps, PARAMS, 2, 3)

        assert not np.allclose(forecast[0], forecast[1], equal_nan=True)

    @pytest.mark.parametrize(
        "params",
        [
            ModelParams(1, "local-SSFT", 11, 11, 4),
            ModelParams(2, "SSFT", 21, None, 3),
        ],
    )
    def test_the_serial_members_equal_the_librarys_own_ensemble(self, maps, params):
        # Guards the replacement of SolarSTEPS.ensemble_forecast (it opens its own Pool).
        from pysteps.motion.lucaskanade import dense_lucaskanade
        from solarsteps_screening.model import build_model, ensemble_forecast_serial

        motion = dense_lucaskanade(maps)
        seeds = np.arange(3)

        ours = ensemble_forecast_serial(build_model(params), maps, motion, 3, seeds)
        library = build_model(params).ensemble_forecast(maps, motion, 3, seeds=seeds)

        assert np.array_equal(ours, library, equal_nan=True)

    def test_a_member_does_not_depend_on_the_members_before_it(self, maps):
        both = run_forecast(maps, PARAMS, 2, 3, seed_offset=0)
        last_alone = run_forecast(maps, PARAMS, 2, 1, seed_offset=2)

        assert np.array_equal(both[2], last_alone[0], equal_nan=True)

    def test_the_input_is_not_modified(self, maps):
        before = maps.copy()

        run_forecast(maps, PARAMS, 2, 2)

        assert np.array_equal(maps, before)

    @pytest.mark.parametrize(
        "params",
        [
            ModelParams(2, "local-SSFT", 11, 15, 5),
            ModelParams(1, "SSFT", 21, None, 3),
        ],
    )
    def test_the_other_model_variants_run(self, maps, params):
        assert run_forecast(maps, params, 2, 2).shape == (2, 2, 32, 40)

    def test_maps_with_gaps_are_forecast_and_the_gaps_stay_missing(self, maps):
        # As where the sun is too low: no data in the northern part of the domain.
        gappy = maps.copy()
        gappy[:, :6, :] = np.nan

        forecast = run_forecast(gappy, PARAMS, 2, 2)

        assert forecast.shape == (2, 2, 32, 40)
        assert np.isnan(forecast[..., :6, :]).all()
        # Advection leaves NaN at the inflow edge, but most of the valid area is forecast.
        assert np.isfinite(forecast[..., 6:, :]).mean() > 0.8

    def test_the_motion_field_is_computed_on_the_raw_maps(self, maps, monkeypatch):
        # Gaps are filled for SolarSTEPS only, as in sunflow.
        import pysteps.motion.lucaskanade as lucaskanade

        seen = []
        original = lucaskanade.dense_lucaskanade
        monkeypatch.setattr(
            lucaskanade,
            "dense_lucaskanade",
            lambda frames, *a, **k: seen.append(np.isnan(frames).any())
            or original(frames, *a, **k),
        )
        gappy = maps.copy()
        gappy[:, :6, :] = np.nan

        run_forecast(gappy, PARAMS, 1, 1)

        assert seen == [True]

    def test_an_input_map_without_any_data_is_rejected(self, maps):
        empty = maps.copy()
        empty[-1] = np.nan

        with pytest.raises(ValueError):
            run_forecast(empty, PARAMS, 1, 1)

    def test_the_input_is_float64_whatever_its_type(self, maps):
        assert run_forecast(maps.astype("float32"), PARAMS, 1, 1).dtype == np.float64


class TestEvaluator:
    def test_the_result_has_one_row_per_sequence_and_lead(self, campaign, manifest):
        with Evaluator(campaign, manifest) as evaluator:
            result = evaluator.evaluate(PARAMS, "tuning")

        assert result.crps.shape == (4, 4)
        assert result.ok and np.isfinite(result.loss)
        assert result.loss == pytest.approx(
            np.mean(result.crps) / campaign.evaluation.csi_max
        )

    def test_a_forecast_beats_a_trivially_bad_one(self, campaign, manifest):
        # Synthetic clouds are smooth and advected, so scores must be well below the
        # normalised maximum of one; a broken scoring would not be.
        with Evaluator(campaign, manifest) as evaluator:
            result = evaluator.evaluate(PARAMS, "tuning")

        assert 0 < result.loss < 0.5

    def test_scores_are_cached_and_reused(self, campaign, manifest, monkeypatch):
        calls = []
        import solarsteps_screening.evaluate as module

        original = module._score_sequence
        monkeypatch.setattr(
            module, "_score_sequence", lambda t: calls.append(1) or original(t)
        )
        with Evaluator(campaign, manifest) as evaluator:
            first = evaluator.evaluate(PARAMS, "tuning")
            n_first = len(calls)
            second = evaluator.evaluate(PARAMS, "tuning")

        assert n_first == 4 and len(calls) == n_first
        assert np.array_equal(first.crps, second.crps)

    def test_a_new_evaluator_finds_earlier_results_on_disk(self, campaign, manifest):
        with Evaluator(campaign, manifest) as evaluator:
            first = evaluator.evaluate(PARAMS, "tuning")
        with Evaluator(campaign, manifest) as evaluator:
            second = evaluator.evaluate(PARAMS, "tuning")

        assert first.key == second.key and np.array_equal(first.crps, second.crps)

    def test_the_cache_key_separates_what_changes_the_score(self, campaign, manifest):
        evaluator = Evaluator(campaign, manifest)
        base = evaluator.key(PARAMS, "tuning", 3, 0)
        other_params = ModelParams(1, "local-SSFT", 13, 11, 4)

        assert base == evaluator.key(PARAMS, "tuning", 3, 0)
        assert base != evaluator.key(other_params, "tuning", 3, 0)
        assert base != evaluator.key(PARAMS, "confirmation", 3, 0)
        assert base != evaluator.key(PARAMS, "tuning", 5, 0)
        assert base != evaluator.key(PARAMS, "tuning", 3, 1000)

    def test_another_seed_set_changes_the_score_a_little(self, campaign, manifest):
        with Evaluator(campaign, manifest) as evaluator:
            a = evaluator.evaluate(PARAMS, "tuning", seed_offset=0)
            b = evaluator.evaluate(PARAMS, "tuning", seed_offset=1000)

        assert a.loss != b.loss
        assert abs(a.loss - b.loss) < 0.1

    def test_failures_are_reported_and_not_cached(self, campaign, manifest, monkeypatch):
        import solarsteps_screening.evaluate as module

        def broken(task):
            return None, float("nan"), 0.0, "RuntimeError: boom"

        with Evaluator(campaign, manifest) as evaluator:
            monkeypatch.setattr(module, "_score_sequence", broken)
            failed = evaluator.evaluate(PARAMS, "tuning")
            monkeypatch.undo()
            retried = evaluator.evaluate(PARAMS, "tuning")

        assert not failed.ok and failed.loss == float("inf") and len(failed.errors) == 4
        assert retried.ok

    def test_the_test_set_uses_the_test_ensemble_size(self, campaign, manifest):
        campaign.evaluation.test_ensemble_members = 4
        evaluator = Evaluator(campaign, manifest)

        with evaluator:
            tuning = evaluator.evaluate(PARAMS, "tuning")
            test = evaluator.evaluate(PARAMS, "test")

        assert tuning.key != test.key
        assert test.crps.shape[0] == len(manifest.sets["test"])
