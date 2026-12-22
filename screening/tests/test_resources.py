import pytest
from conftest import make_study
from solarsteps_screening.evaluate import Evaluator, MemoryPlan, memory_plan
from solarsteps_screening.resources import (
    available_cpus,
    available_memory_gb,
    plan_workers,
    worker_memory_gb,
)
from solarsteps_screening.search import smallest_window_px
from solarsteps_screening.space import MIN_WINDOW_PX, GridInfo, ModelParams

ENV = ("SCREENING_CPUS", "NCPUS", "PBS_NCPUS", "SLURM_CPUS_PER_TASK")
MEMORY_ENV = ("SCREENING_MEMORY_GB", "SLURM_MEM_PER_NODE")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ENV + MEMORY_ENV:
        monkeypatch.delenv(name, raising=False)


class TestCpus:
    def test_pbs_ncpus_is_used(self, monkeypatch):
        monkeypatch.setenv("NCPUS", "128")

        assert available_cpus() == 128

    def test_the_explicit_setting_wins_over_the_scheduler(self, monkeypatch):
        monkeypatch.setenv("NCPUS", "128")
        monkeypatch.setenv("SCREENING_CPUS", "16")

        assert available_cpus() == 16

    def test_slurm_is_still_understood(self, monkeypatch):
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")

        assert available_cpus() == 8

    @pytest.mark.parametrize("bad", ["", "0", "-4", "many"])
    def test_unusable_values_are_ignored(self, monkeypatch, bad):
        monkeypatch.setenv("NCPUS", bad)

        assert available_cpus() >= 1

    def test_without_any_variable_the_machine_is_used(self):
        assert available_cpus() >= 1


class TestMemory:
    def proc(self, tmp_path, meminfo="MemAvailable:   20000000 kB\n", cgroup=None):
        proc = tmp_path / "proc"
        (proc / "self").mkdir(parents=True)
        (proc / "meminfo").write_text(meminfo)
        if cgroup is not None:
            (proc / "self" / "cgroup").write_text(cgroup)
        return proc

    def test_the_explicit_setting_wins(self, monkeypatch, tmp_path):
        monkeypatch.setenv("SCREENING_MEMORY_GB", "100")

        assert available_memory_gb(tmp_path, self.proc(tmp_path)) == 100

    def test_a_cgroup_v2_limit_is_used(self, tmp_path):
        job = tmp_path / "cg" / "pbs" / "job1"
        job.mkdir(parents=True)
        (job / "memory.max").write_text("243000000000\n")
        proc = self.proc(tmp_path, cgroup="0::/pbs/job1\n")

        assert available_memory_gb(tmp_path / "cg", proc) == pytest.approx(243)

    def test_the_tightest_limit_of_the_parents_counts(self, tmp_path):
        job = tmp_path / "cg" / "pbs" / "job1"
        job.mkdir(parents=True)
        (job / "memory.max").write_text("max\n")
        (job.parent / "memory.max").write_text("64000000000\n")
        proc = self.proc(tmp_path, cgroup="0::/pbs/job1\n")

        assert available_memory_gb(tmp_path / "cg", proc) == pytest.approx(64)

    def test_a_cgroup_v1_limit_is_used(self, tmp_path):
        job = tmp_path / "cg" / "memory" / "pbs" / "job1"
        job.mkdir(parents=True)
        (job / "memory.limit_in_bytes").write_text("128000000000\n")
        proc = self.proc(tmp_path, cgroup="4:cpu,memory:/pbs/job1\n")

        assert available_memory_gb(tmp_path / "cg", proc) == pytest.approx(128)

    def test_no_limit_falls_back_to_what_the_machine_has(self, tmp_path):
        job = tmp_path / "cg" / "job1"
        job.mkdir(parents=True)
        (job / "memory.max").write_text("max\n")
        proc = self.proc(tmp_path, cgroup="0::/job1\n")

        assert available_memory_gb(tmp_path / "cg", proc) == pytest.approx(20)

    def test_a_v1_unlimited_value_is_not_a_limit(self, tmp_path):
        job = tmp_path / "cg" / "memory" / "job1"
        job.mkdir(parents=True)
        (job / "memory.limit_in_bytes").write_text("9223372036854771712\n")
        proc = self.proc(tmp_path, cgroup="4:memory:/job1\n")

        assert available_memory_gb(tmp_path / "cg", proc) == pytest.approx(20)

    def test_slurm_memory_is_converted_from_megabytes(self, monkeypatch, tmp_path):
        monkeypatch.setenv("SLURM_MEM_PER_NODE", "64000")

        assert available_memory_gb(tmp_path, self.proc(tmp_path)) == pytest.approx(64)

    def test_nothing_known_gives_none(self, tmp_path):
        assert available_memory_gb(tmp_path, tmp_path / "nothing") is None


class TestWorkerMemory:
    """Against the measurements the estimate was calibrated on (10 members, 12 steps)."""

    MEASURED = {101: 0.45, 51: 0.47, 25: 0.54, 13: 0.72, 9: 1.02, 5: 2.46}

    @pytest.mark.parametrize("window, measured", MEASURED.items())
    def test_the_estimate_is_above_the_measured_peak_but_not_wildly(
        self, window, measured
    ):
        estimate = worker_memory_gb(180, 428, window, 10, 12)

        assert measured <= estimate <= 1.5 * measured

    def test_the_full_domain_at_25_pixels_is_predicted(self):
        assert 6.4 <= worker_memory_gb(552, 1070, 25, 10, 12) <= 9.0

    def test_the_papers_13_pixel_window_cannot_run_on_the_full_domain(self):
        assert worker_memory_gb(552, 1070, 13, 10, 12) > 16

    def test_the_denmark_domain_of_the_templates_runs_the_smallest_windows(self):
        # 248 x 498 pixels: 13 pixels needs about a core's share of a 243 GB / 128 core
        # node (1.9 GB); smaller windows are possible with fewer workers at once.
        assert worker_memory_gb(248, 498, 13, 10, 12) < 1.9
        assert worker_memory_gb(248, 498, 9, 10, 12) < 3.0
        assert worker_memory_gb(248, 498, 5, 10, 12) < 7.0

    def test_smaller_windows_need_more_memory(self):
        sizes = [worker_memory_gb(180, 428, w, 10, 12) for w in (101, 51, 25, 13, 9, 5)]

        assert sizes == sorted(sizes)

    def test_more_members_need_more_memory(self):
        assert worker_memory_gb(180, 428, 25, 40, 12) > worker_memory_gb(
            180, 428, 25, 10, 12
        )

    def test_a_larger_domain_needs_more_memory(self):
        assert worker_memory_gb(360, 856, 25, 10, 12) > worker_memory_gb(
            180, 428, 25, 10, 12
        )


class TestPlanWorkers:
    def test_enough_memory_keeps_all_cores(self):
        assert plan_workers(128, 243.0, 1.0) == 128

    def test_too_little_memory_limits_the_workers(self):
        # 243 GB x 0.85 / 2.5 GB
        assert plan_workers(128, 243.0, 2.5) == 82

    def test_at_least_one_worker_runs(self):
        assert plan_workers(128, 4.0, 10.0) == 1

    def test_without_a_memory_limit_all_cores_are_used(self):
        assert plan_workers(64, None, 5.0) == 64

    def test_never_more_workers_than_cores(self):
        assert plan_workers(8, 1000.0, 0.5) == 8


class TestMemoryPlan:
    DENMARK = dict(ny=248, nx=498, steps=12)  # the wider model domain of the templates

    def plan(self, cpus=128, memory_gb=243.0):
        return MemoryPlan(cpus=cpus, memory_gb=memory_gb, **self.DENMARK)

    def test_the_plan_is_made_from_the_manifest_and_the_environment(
        self, monkeypatch, campaign, manifest
    ):
        monkeypatch.setenv("SCREENING_CPUS", "64")
        monkeypatch.setenv("SCREENING_MEMORY_GB", "243")
        campaign.evaluation.workers = None

        plan = memory_plan(campaign, manifest)

        assert plan.cpus == 64 and plan.memory_gb == 243
        assert (plan.ny, plan.nx) == (manifest.grid["ny"], manifest.grid["nx"])
        assert plan.steps == manifest.n_output

    def test_the_configured_number_of_workers_is_the_ceiling(
        self, monkeypatch, campaign, manifest
    ):
        monkeypatch.setenv("SCREENING_CPUS", "128")
        campaign.evaluation.workers = 6

        assert memory_plan(campaign, manifest).cpus == 6

    def test_large_windows_let_every_worker_run(self):
        assert self.plan().concurrent(101, 10) == 128
        assert self.plan().concurrent(25, 10) == 128

    def test_small_windows_limit_how_many_run_at_once(self):
        plan = self.plan()

        assert plan.concurrent(9, 10) == 80
        assert plan.concurrent(5, 10) == 32

    def test_fewer_workers_run_as_the_window_shrinks(self):
        plan = self.plan()
        counts = [plan.concurrent(w, 10) for w in (101, 51, 25, 13, 9, 5)]

        assert counts == sorted(counts, reverse=True)

    def test_more_members_allow_fewer_workers(self):
        plan = self.plan()

        assert plan.concurrent(9, 40) < plan.concurrent(9, 10)

    def test_the_smallest_window_for_all_workers_is_found(self):
        plan = self.plan()

        window = plan.smallest_window_for_all(10)

        assert plan.concurrent(window, 10) == 128
        assert plan.concurrent(window - 2, 10) < 128

    def test_unknown_memory_lets_every_worker_run(self):
        plan = MemoryPlan(cpus=64, memory_gb=None, **self.DENMARK)

        assert plan.concurrent(5, 10) == 64
        assert "memory unknown" in plan.describe(5, 10)

    def test_the_description_says_where_the_limit_starts(self):
        text = self.plan().describe(5, 10)

        assert "128 workers" in text and "or more" in text
        assert "32 run at once" in text

    def test_the_description_says_when_nothing_is_limited(self):
        plan = MemoryPlan(cpus=8, memory_gb=243.0, **self.DENMARK)

        assert "every noise window of the study" in plan.describe(5, 10)


class TestEvaluatorConcurrency:
    PARAMS = dict(ar_order=1, noise_method="local-SSFT", noise_std_win_px=15, n_levels=7)

    def evaluator(self, campaign, manifest, workers):
        evaluator = Evaluator(campaign, manifest, workers=workers)
        evaluator.memory = MemoryPlan(
            cpus=workers, memory_gb=243.0, ny=248, nx=498, steps=12
        )
        return evaluator

    def test_the_evaluator_takes_the_given_number_of_workers(self, campaign, manifest):
        assert Evaluator(campaign, manifest, workers=3).workers == 3

    def test_each_configuration_gets_the_workers_its_window_allows(
        self, campaign, manifest
    ):
        evaluator = self.evaluator(campaign, manifest, 128)

        small = ModelParams(noise_win_px=5, **self.PARAMS)
        large = ModelParams(noise_win_px=101, **self.PARAMS)

        assert evaluator.concurrency_for(small, 10) == 32
        assert evaluator.concurrency_for(large, 10) == 128

    def test_never_more_than_the_pool(self, campaign, manifest):
        evaluator = self.evaluator(campaign, manifest, 8)

        assert (
            evaluator.concurrency_for(ModelParams(noise_win_px=101, **self.PARAMS), 10)
            == 8
        )

    def test_at_least_one_worker_always_runs(self, campaign, manifest):
        evaluator = self.evaluator(campaign, manifest, 4)
        evaluator.memory = MemoryPlan(cpus=4, memory_gb=0.1, ny=248, nx=498, steps=12)

        assert (
            evaluator.concurrency_for(ModelParams(noise_win_px=5, **self.PARAMS), 10) == 1
        )


class FakePool:
    """Runs a task when its result is fetched and records how many are outstanding."""

    def __init__(self):
        self.outstanding = 0
        self.most_outstanding = 0

    def apply_async(self, function, args):
        self.outstanding += 1
        self.most_outstanding = max(self.most_outstanding, self.outstanding)
        pool = self

        class Job:
            polls = 0

            def ready(self):
                self.polls += 1
                return self.polls >= 2

            def get(self):
                pool.outstanding -= 1
                return function(*args)

        return Job()


class TestBoundedRun:
    def run(self, campaign, manifest, monkeypatch, n_tasks, limit):
        import solarsteps_screening.evaluate as module

        monkeypatch.setattr(module, "_score_sequence", lambda task: task["n"] * 10)
        evaluator = Evaluator(campaign, manifest, workers=8)
        evaluator._pool = FakePool()
        results = evaluator._run_tasks([{"n": i} for i in range(n_tasks)], limit)
        return results, evaluator._pool

    def test_no_more_than_the_limit_run_at_once(self, campaign, manifest, monkeypatch):
        results, pool = self.run(campaign, manifest, monkeypatch, 12, 3)

        assert pool.most_outstanding == 3
        assert results == [i * 10 for i in range(12)]

    def test_the_results_keep_the_order_of_the_tasks(
        self, campaign, manifest, monkeypatch
    ):
        results, _ = self.run(campaign, manifest, monkeypatch, 7, 7)

        assert results == [i * 10 for i in range(7)]

    def test_a_limit_above_the_number_of_tasks_is_fine(
        self, campaign, manifest, monkeypatch
    ):
        results, pool = self.run(campaign, manifest, monkeypatch, 2, 50)

        assert pool.most_outstanding == 2 and results == [0, 10]

    def test_without_a_pool_the_tasks_run_in_turn(self, campaign, manifest, monkeypatch):
        import solarsteps_screening.evaluate as module

        monkeypatch.setattr(module, "_score_sequence", lambda task: task["n"] + 1)
        evaluator = Evaluator(campaign, manifest, workers=1)

        assert evaluator._run_tasks([{"n": 1}, {"n": 2}], 4) == [2, 3]


class TestSmallestWindow:
    GRID = GridInfo(ny=180, nx=428, pixel_km=2.41)

    def test_one_stage_gives_the_lower_bound_of_the_range(self):
        study = make_study(
            max_stages=1, space={**make_study().space, "noise_win_km": [20, 186]}
        )

        assert smallest_window_px(study, self.GRID) == 9  # 20 km at 2.41 km per pixel

    def test_further_stages_may_reach_smaller_windows(self):
        space = {**make_study().space, "noise_win_km": [20, 186]}
        one = smallest_window_px(make_study(max_stages=1, space=space), self.GRID)
        three = smallest_window_px(make_study(max_stages=3, space=space), self.GRID)

        assert three < one

    def test_the_hard_limit_is_not_passed(self):
        space = {**make_study().space, "noise_win_km": [20, 186]}

        study = make_study(max_stages=10, space=space)

        assert smallest_window_px(study, self.GRID) == MIN_WINDOW_PX
