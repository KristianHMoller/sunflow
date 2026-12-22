"""The staged search, tested with a stub evaluator whose loss surface is known."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import make_study
from solarsteps_screening.search import read_ledger, run_campaign, study_dir
from solarsteps_screening.space import Bounds, GridInfo

GRID = GridInfo(ny=400, nx=490, pixel_km=3.2)


class StubEvaluator:
    """Loss is the distance of the parameters to a chosen optimum."""

    def __init__(self, optimum_levels=None, optimum_window=None, campaign="a"):
        self.optimum_levels = optimum_levels
        self.optimum_window = optimum_window
        self.campaign = campaign
        self.calls = 0

    def signature(self):
        return {"campaign": self.campaign}

    def evaluate(self, params, set_name="tuning", **kwargs):
        self.calls += 1
        loss = 0.1
        if self.optimum_levels is not None:
            loss += 0.01 * abs(params.n_levels - self.optimum_levels)
        if self.optimum_window is not None:
            loss += 0.0001 * abs(params.noise_win_px - self.optimum_window)
        return SimpleNamespace(
            key=params.key(), loss=loss, ok=True, errors=[], forecast_nan=np.zeros(2)
        )


@pytest.fixture
def campaign_in(tmp_path):
    return SimpleNamespace(work=tmp_path)


def run(campaign, study, evaluator):
    return run_campaign(campaign, study, evaluator, GRID, log=lambda message: None)


class TestStages:
    def study(self, **overrides):
        return make_study(algorithm="random", max_evals=40, max_stages=3, **overrides)

    def test_an_interior_optimum_stops_after_one_stage(self, campaign_in):
        study = self.study()
        bounds = Bounds.from_study(study, GRID)
        middle = sum(bounds.n_levels) // 2
        evaluator = StubEvaluator(optimum_levels=middle)

        summaries = run(campaign_in, study, evaluator)

        assert len(summaries) == 1 and not summaries[0]["extended"]

    def test_an_optimum_beyond_the_range_extends_it(self, campaign_in):
        study = self.study()
        bounds = Bounds.from_study(study, GRID)
        evaluator = StubEvaluator(optimum_levels=bounds.n_levels[1] + 3)

        summaries = run(campaign_in, study, evaluator)

        assert len(summaries) >= 2
        first, second = (
            summaries[0]["bounds"]["n_levels"],
            summaries[1]["bounds"]["n_levels"],
        )
        assert second[1] == first[1] + study.extend_levels
        assert second[0] == first[0]
        assert any(
            f["parameter"] == "n_levels" and f["side"] == "high"
            for f in summaries[0]["edge_flags"]
        )

    def test_the_search_ends_when_the_optimum_is_inside_the_extended_range(
        self, campaign_in
    ):
        study = self.study()
        bounds = Bounds.from_study(study, GRID)
        evaluator = StubEvaluator(optimum_levels=bounds.n_levels[1] + 1)

        summaries = run(campaign_in, study, evaluator)

        assert not summaries[-1]["extended"]

    def test_the_number_of_stages_is_capped(self, campaign_in):
        study = make_study(algorithm="tpe", max_evals=25, max_stages=2)
        evaluator = StubEvaluator(optimum_levels=24)

        summaries = run(campaign_in, study, evaluator)

        assert len(summaries) == 2

    def test_a_hard_limit_is_not_chased(self, campaign_in):
        study = self.study(space={**make_study().space, "scale_ratio": [1.5, 3.3]})
        evaluator = StubEvaluator(optimum_levels=100)

        summaries = run(campaign_in, study, evaluator)

        final_bounds = summaries[-1]["bounds"]["n_levels"]
        assert final_bounds[1] <= 24

    def test_every_trial_is_written_to_the_ledger(self, campaign_in):
        study = self.study()
        evaluator = StubEvaluator(optimum_levels=6)

        run(campaign_in, study, evaluator)
        rows = read_ledger(study_dir(campaign_in, study))

        assert len(rows) == evaluator.calls
        assert {"stage", "key", "params", "described", "loss", "status"} <= set(rows[0])
        assert all(0 <= r["params"]["n_levels"] <= 24 for r in rows)

    def test_a_finished_study_resumes_without_new_evaluations(self, campaign_in):
        study = self.study()
        bounds = Bounds.from_study(study, GRID)
        first = StubEvaluator(optimum_levels=bounds.n_levels[1] + 3)
        run(campaign_in, study, first)

        second = StubEvaluator(optimum_levels=bounds.n_levels[1] + 3)
        run(campaign_in, study, second)

        assert second.calls == 0

    def test_a_study_folder_is_not_resumed_for_another_campaign(self, campaign_in):
        study = self.study()
        run(campaign_in, study, StubEvaluator(optimum_levels=6, campaign="denmark crop"))

        with pytest.raises(RuntimeError, match="another campaign"):
            run(
                campaign_in,
                study,
                StubEvaluator(optimum_levels=6, campaign="full domain"),
            )

    def test_results_of_an_older_version_are_not_adopted(self, campaign_in):
        study = self.study()
        directory = study_dir(campaign_in, study)
        (directory / "stage_0").mkdir(parents=True)
        (directory / "ledger.jsonl").write_text("{}\n")

        with pytest.raises(RuntimeError, match="older version"):
            run(campaign_in, study, StubEvaluator(optimum_levels=6))

    def test_stage_bounds_are_stored_for_the_report(self, campaign_in):
        study = self.study()
        run(campaign_in, study, StubEvaluator(optimum_levels=6))
        stored = json.loads(
            (study_dir(campaign_in, study) / "stage_0" / "bounds.json").read_text()
        )

        assert Bounds.from_json(stored) == Bounds.from_study(study, GRID)

    def test_failed_trials_are_recorded_and_ignored_by_the_optimiser(self, campaign_in):
        class Flaky(StubEvaluator):
            def evaluate(self, params, set_name="tuning", **kwargs):
                result = super().evaluate(params, set_name)
                if params.n_levels % 2:
                    result.ok, result.errors, result.loss = False, ["boom"], float("inf")
                return result

        study = self.study()
        run(campaign_in, study, Flaky(optimum_levels=6))
        rows = read_ledger(study_dir(campaign_in, study))

        assert {r["status"] for r in rows} == {"ok", "failed"}
        assert all(r["loss"] is None for r in rows if r["status"] == "failed")

    def test_the_search_is_reproducible(self, tmp_path):
        study = self.study()
        ledgers = []
        for name in ("a", "b"):
            campaign = SimpleNamespace(work=tmp_path / name)
            run(campaign, study, StubEvaluator(optimum_levels=6))
            ledgers.append([r["params"] for r in read_ledger(study_dir(campaign, study))])

        assert ledgers[0] == ledgers[1]

    @pytest.mark.parametrize("algorithm", ["tpe", "atpe", "random"])
    def test_all_algorithms_run_and_find_a_good_region(self, tmp_path, algorithm):
        study = make_study(algorithm=algorithm, max_evals=30, max_stages=1)
        bounds = Bounds.from_study(study, GRID)
        target = sum(bounds.n_levels) // 2
        campaign = SimpleNamespace(work=tmp_path)

        run(campaign, study, StubEvaluator(optimum_levels=target))
        best = min(read_ledger(study_dir(campaign, study)), key=lambda r: r["loss"])

        assert abs(best["params"]["n_levels"] - target) <= 1
