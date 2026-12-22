"""Evaluating one parameter set on a set of sequences, in parallel and cached on disk."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass

import numpy as np

from .config import CampaignConfig
from .data import RatioCache, ratio_cache_dir
from .model import run_forecast
from .resources import available_cpus, available_memory_gb, plan_workers, worker_memory_gb
from .scoring import crps_per_lead, nan_fraction
from .sequences import Manifest
from .space import MIN_WINDOW_PX, ModelParams

# Bump when a change alters the scores, so stale cached results are not reused.
# 2: scores are computed on the verification region only.
# 3: the motion field is computed on the raw maps and gaps are restored in the forecast.
CODE_VERSION = "3"


@dataclass
class EvalResult:
    key: str
    params: ModelParams
    crps: np.ndarray  # (sequences, leads), NaN for failed sequences
    forecast_nan: np.ndarray  # (sequences,)
    seconds: np.ndarray  # (sequences,)
    errors: list[str]
    csi_max: float

    @property
    def ok(self) -> bool:
        return not self.errors and np.isfinite(self.crps).all()

    @property
    def per_sequence(self) -> np.ndarray:
        """Normalised CRPS per sequence, averaged over the lead times."""
        return np.nanmean(self.crps, axis=1) / self.csi_max

    @property
    def loss(self) -> float:
        """The paper's objective: nCRPS averaged over sequences and lead times."""
        return float(np.mean(self.per_sequence)) if self.ok else float("inf")


def _score_sequence(task: dict) -> tuple[np.ndarray | None, float, float, str | None]:
    started = time.perf_counter()
    try:
        cache = RatioCache(task["cache_dir"])
        maps = np.stack([cache.load(s) for s in task["stamps"]])
        n_input = task["n_input"]
        forecast = run_forecast(
            maps[:n_input],
            ModelParams(**task["params"]),
            n_steps=len(maps) - n_input,
            ensemble_members=task["members"],
            seed_offset=task["seed_offset"],
            input_noise=task["input_noise"],
        )
        crps = crps_per_lead(forecast, maps[n_input:], task["region"])
        return (
            crps,
            nan_fraction(forecast, task["region"]),
            time.perf_counter() - started,
            None,
        )
    except Exception as error:
        return (
            None,
            float("nan"),
            time.perf_counter() - started,
            f"{type(error).__name__}: {error}",
        )


@dataclass
class MemoryPlan:
    """The cores and memory of the job, and how many workers fit for a noise window.

    SolarSTEPS' memory per worker depends mostly on the noise window (see
    resources.worker_memory_gb), so the number of workers that may run at once is decided
    per configuration, not once for the study.
    """

    cpus: int
    memory_gb: float | None
    ny: int
    nx: int
    steps: int

    def per_worker_gb(self, window_px: int, members: int) -> float:
        return worker_memory_gb(self.ny, self.nx, window_px, members, self.steps)

    def concurrent(self, window_px: int, members: int) -> int:
        """How many workers can run at once on a configuration with this noise window."""
        return plan_workers(
            self.cpus, self.memory_gb, self.per_worker_gb(window_px, members)
        )

    def smallest_window_for_all(self, members: int) -> int:
        """The smallest noise window, in pixels, at which every worker fits at once."""
        window = MIN_WINDOW_PX
        while window < 201 and self.concurrent(window, members) < self.cpus:
            window += 2
        return window

    def describe(self, smallest_window_px: int, members: int) -> str:
        memory = "unknown" if self.memory_gb is None else f"{self.memory_gb:.0f} GB"
        text = f"{self.cpus} workers (cores {self.cpus}, memory {memory}): "
        full = self.smallest_window_for_all(members)
        fewest = self.concurrent(smallest_window_px, members)
        if full <= smallest_window_px:
            return text + "all run at once for every noise window of the study"
        return (
            text
            + f"all run at once for noise windows of {full} px or more; at "
            + f"{smallest_window_px} px, the smallest this study can reach, {fewest} run "
            + f"at once ({self.per_worker_gb(smallest_window_px, members):.1f} GB each)"
        )


def memory_plan(
    campaign: CampaignConfig, manifest: Manifest, cpus: int | None = None
) -> MemoryPlan:
    grid = manifest.grid
    return MemoryPlan(
        cpus=max(1, cpus or campaign.evaluation.workers or available_cpus()),
        memory_gb=available_memory_gb(),
        ny=grid["ny"],
        nx=grid["nx"],
        steps=manifest.n_output,
    )


def _single_thread_environment() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")


class Evaluator:
    """Holds a worker pool and the on-disk cache of scored parameter sets."""

    def __init__(
        self, campaign: CampaignConfig, manifest: Manifest, workers: int | None = None
    ):
        self.campaign = campaign
        self.manifest = manifest
        self.store = campaign.work / "evals"
        self.store.mkdir(parents=True, exist_ok=True)
        self.cache_dir = str(ratio_cache_dir(campaign.work, campaign.data))
        count = workers or campaign.evaluation.workers or available_cpus()
        self.workers = max(1, count)
        self.memory = memory_plan(campaign, manifest, self.workers)
        self._pool = None

    def concurrency_for(self, params: ModelParams, members: int) -> int:
        """Workers that may run at once on this configuration: all of them, unless the
        memory of the job cannot hold that many at the configuration's noise window."""
        limit = self.memory.concurrent(params.noise_win_px, members)
        return max(1, min(self.workers, limit))

    def _run_tasks(self, tasks: list[dict], limit: int) -> list:
        """Run the tasks, at most `limit` at a time, results in the order of the tasks."""
        if self._pool is None:
            return [_score_sequence(t) for t in tasks]
        results: list = [None] * len(tasks)
        waiting = list(enumerate(tasks))[::-1]
        running: dict = {}
        while waiting or running:
            while waiting and len(running) < limit:
                index, task = waiting.pop()
                running[index] = self._pool.apply_async(_score_sequence, (task,))
            finished = [i for i, job in running.items() if job.ready()]
            if not finished:
                time.sleep(0.02)
                continue
            for index in finished:
                results[index] = running.pop(index).get()
        return results

    def __enter__(self) -> Evaluator:
        if self.workers > 1:
            _single_thread_environment()
            self._pool = mp.get_context("spawn").Pool(self.workers)
        return self

    def __exit__(self, *exc) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def signature(self) -> dict:
        """What the scores of a study depend on, apart from the parameters. A study
        folder is only resumed when this is unchanged."""
        evaluation = self.campaign.evaluation
        return {
            "grid": self.manifest.grid,
            "verification": self.manifest.verification_bbox,
            "tuning_set": self.manifest.set_hash("tuning"),
            "inputs": self.manifest.n_input,
            "outputs": self.manifest.n_output,
            "members": evaluation.ensemble_members,
            "noise": evaluation.input_noise,
            "csi_max": evaluation.csi_max,
            "code": CODE_VERSION,
        }

    def key(
        self, params: ModelParams, set_name: str, members: int, seed_offset: int
    ) -> str:
        description = {
            "params": params.as_dict(),
            "set": self.manifest.set_hash(set_name),
            "members": members,
            "seed_offset": seed_offset,
            "noise": self.campaign.evaluation.input_noise,
            "inputs": self.manifest.n_input,
            "outputs": self.manifest.n_output,
            "grid": self.manifest.grid,
            "verification": self.manifest.verification_bbox,
            "code": CODE_VERSION,
        }
        return hashlib.sha1(json.dumps(description, sort_keys=True).encode()).hexdigest()[
            :20
        ]

    def evaluate(
        self,
        params: ModelParams,
        set_name: str = "tuning",
        members: int | None = None,
        seed_offset: int = 0,
    ) -> EvalResult:
        evaluation = self.campaign.evaluation
        if members is None:
            members = (
                evaluation.test_ensemble_members
                if set_name == "test"
                else evaluation.ensemble_members
            )
        key = self.key(params, set_name, members, seed_offset)
        path = self.store / f"{key}.npz"
        if path.exists():
            data = np.load(path, allow_pickle=False)
            return EvalResult(
                key,
                params,
                data["crps"],
                data["forecast_nan"],
                data["seconds"],
                json.loads(str(data["errors"])),
                evaluation.csi_max,
            )

        region = self.manifest.region()
        tasks = [
            {
                "cache_dir": self.cache_dir,
                "stamps": self.manifest.stamps(start),
                "n_input": self.manifest.n_input,
                "params": params.as_dict(),
                "members": members,
                "seed_offset": seed_offset,
                "input_noise": evaluation.input_noise,
                "region": region,
            }
            for start in self.manifest.starts(set_name)
        ]
        outputs = self._run_tasks(tasks, self.concurrency_for(params, members))

        n_leads = self.manifest.n_output
        crps = np.full((len(tasks), n_leads), np.nan)
        errors = []
        for i, (scores, _, _, error) in enumerate(outputs):
            if scores is None:
                errors.append(f"{self.manifest.sets[set_name][i]}: {error}")
            else:
                crps[i] = scores
        result = EvalResult(
            key=key,
            params=params,
            crps=crps,
            forecast_nan=np.array([o[1] for o in outputs]),
            seconds=np.array([o[2] for o in outputs]),
            errors=errors,
            csi_max=evaluation.csi_max,
        )
        if not errors:  # a failure may be transient, so it is not remembered
            np.savez(
                path.with_suffix(".tmp.npz"),
                crps=result.crps,
                forecast_nan=result.forecast_nan,
                seconds=result.seconds,
                errors=json.dumps(errors),
            )
            os.replace(path.with_suffix(".tmp.npz"), path)
        return result
