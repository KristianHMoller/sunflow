"""The optimisation: hyperopt over the paper's ranges, extended at edge hits."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .config import CampaignConfig, StudyConfig
from .evaluate import Evaluator
from .space import (
    MIN_WINDOW_PX,
    Bounds,
    GridInfo,
    ModelParams,
    decode,
    edge_flags,
    extend,
    hyperopt_space,
    odd_pixels,
)


def study_dir(campaign: CampaignConfig, study: StudyConfig) -> Path:
    return campaign.work / "studies" / study.name


def read_ledger(directory: Path) -> list[dict]:
    path = directory / "ledger.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append(directory: Path, row: dict) -> None:
    with open(directory / "ledger.jsonl", "a") as handle:
        handle.write(json.dumps(row) + "\n")


def _algorithm(name: str):
    from hyperopt import atpe, rand, tpe

    return {"atpe": atpe.suggest, "tpe": tpe.suggest, "random": rand.suggest}[name]


def run_stage(
    study: StudyConfig,
    bounds: Bounds,
    stage: int,
    evaluator: Evaluator,
    grid: GridInfo,
    directory: Path,
    log: Callable[[str], None] = print,
) -> None:
    """Run (or resume) one search stage over the given bounds."""
    from hyperopt import STATUS_FAIL, STATUS_OK, fmin

    stage_dir = directory / f"stage_{stage}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    def objective(sample: dict) -> dict:
        params = decode(sample, bounds)
        started = time.perf_counter()
        result = evaluator.evaluate(params, "tuning")
        row = {
            "stage": stage,
            "key": result.key,
            "params": params.as_dict(),
            "described": params.describe(grid),
            "loss": result.loss if result.ok else None,
            "status": "ok" if result.ok else "failed",
            "errors": result.errors[:3],
            "forecast_nan": float(np.nanmean(result.forecast_nan)),
            "seconds": time.perf_counter() - started,
        }
        _append(directory, row)
        log(
            f"[{study.name} stage {stage}] "
            f"{'loss %.5f' % result.loss if result.ok else 'FAILED'} "
            f"{params.describe(grid)} ({row['seconds']:.0f} s)"
        )
        if not result.ok:
            return {"status": STATUS_FAIL}
        return {"loss": result.loss, "status": STATUS_OK}

    # With trials=None hyperopt resumes from trials_save_file when it exists.
    trials_file = str(stage_dir / "trials.pkl")
    fmin(
        objective,
        hyperopt_space(bounds, grid),
        algo=_algorithm(study.algorithm),
        max_evals=study.max_evals,
        trials=None,
        trials_save_file=trials_file,
        rstate=np.random.default_rng(study.seed + 1000 * stage),  # reproducible per stage
        show_progressbar=False,
    )


def ranked_params(rows: list[dict], stage: int | None = None) -> list[ModelParams]:
    ok = [
        r for r in rows if r["status"] == "ok" and (stage is None or r["stage"] == stage)
    ]
    ok.sort(key=lambda r: r["loss"])
    return [ModelParams(**r["params"]) for r in ok]


def check_campaign(directory: Path, signature: dict) -> None:
    """Resume a study folder only for the campaign it was started with.

    Trials of another model domain, verification region or sequence set are not
    comparable, and hyperopt would otherwise continue from them without complaint.
    """
    marker = directory / "campaign.json"
    if marker.exists():
        if json.loads(marker.read_text()) != signature:
            raise RuntimeError(
                f"{directory} holds a study started with another campaign (model "
                "domain, verification region, sequences, ensemble size or code "
                "version changed). Use another study name or work directory."
            )
        return
    if any(directory.glob("stage_*")) or (directory / "ledger.jsonl").exists():
        raise RuntimeError(
            f"{directory} has results from an older version of the tool that cannot "
            "be matched to this campaign. Use another study name or work directory."
        )
    marker.write_text(json.dumps(signature, indent=1))


def smallest_window_px(study: StudyConfig, grid: GridInfo) -> int:
    """The smallest noise window any stage of the study can reach, in pixels.

    Every stage that hits the lower edge of the window range moves it down by
    extend_factor, so the worst case (the largest memory per worker) is several stages
    away. The hard limit of the range is MIN_WINDOW_PX.
    """
    bounds = Bounds.from_study(study, grid)
    lowest_km = bounds.win_km[0] / study.extend_factor ** (study.max_stages - 1)
    lowest_km = max(lowest_km, MIN_WINDOW_PX * grid.pixel_km)
    return min(odd_pixels(lowest_km, grid), bounds.window_px(grid)[0])


def run_campaign(
    campaign: CampaignConfig,
    study: StudyConfig,
    evaluator: Evaluator,
    grid: GridInfo,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Run stages until no optimum sits at the edge of its range (or max_stages)."""
    directory = study_dir(campaign, study)
    directory.mkdir(parents=True, exist_ok=True)
    check_campaign(directory, evaluator.signature())
    bounds = Bounds.from_study(study, grid)
    summaries: list[dict] = []

    for stage in range(study.max_stages):
        bounds_path = directory / f"stage_{stage}" / "bounds.json"
        if bounds_path.exists():
            bounds = Bounds.from_json(json.loads(bounds_path.read_text()))
        else:
            bounds_path.parent.mkdir(parents=True, exist_ok=True)
            bounds_path.write_text(json.dumps(bounds.to_json(), indent=1))

        log(f"=== {study.name}: stage {stage}, bounds {bounds.to_json()}")
        run_stage(study, bounds, stage, evaluator, grid, directory, log)

        ranked = ranked_params(read_ledger(directory), stage)
        flags = edge_flags(bounds, ranked, grid, study.edge_fraction, study.edge_top_k)
        new_bounds, moved = extend(bounds, flags, study, grid)
        summaries.append(
            {
                "stage": stage,
                "bounds": bounds.to_json(),
                "best": ranked[0].describe(grid) if ranked else None,
                "edge_flags": [vars(f) for f in flags],
                "extended": moved,
            }
        )
        (directory / "stages.json").write_text(json.dumps(summaries, indent=1))
        for flag in flags:
            note = "hard limit, cannot extend" if flag.at_hard_limit else "extending"
            log(f"  edge: {flag.parameter} at the {flag.side} end ({note})")
        if not moved:
            log(f"=== {study.name}: no extendable edge hit after stage {stage}")
            break
        bounds = new_bounds
    else:
        if summaries and summaries[-1]["extended"]:
            log(f"=== {study.name}: stopped at max_stages, optimum still at an edge")
    return summaries
