"""After the search: noise floor, tied configurations, confirmation and test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from .config import CampaignConfig, StudyConfig
from .evaluate import EvalResult, Evaluator
from .search import read_ledger, study_dir
from .space import (
    Bounds,
    GridInfo,
    ModelParams,
    decode,
    hyperopt_space,
    params_from_reference,
    scale_ratio_from_levels,
)


def bootstrap_mean(
    values: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and 95 % interval of the mean, resampling sequences."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    return float(values.mean()), *(float(v) for v in np.percentile(means, [2.5, 97.5]))


def paired_difference(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Mean of a - b and its 95 % interval, resampling the same sequences for both."""
    return bootstrap_mean(a - b, n_boot, seed)


def noise_floor(
    evaluator: Evaluator, params: ModelParams, repeats: int, set_name: str = "tuning"
) -> dict:
    """Spread of the loss when only the ensemble seeds change.

    Two configurations closer than this cannot be told apart from the optimisation alone.
    """
    losses = [
        evaluator.evaluate(params, set_name, seed_offset=1000 * i).loss
        for i in range(repeats)
    ]
    return {
        "repeats": repeats,
        "losses": losses,
        "mean": float(np.mean(losses)),
        "sd": float(np.std(losses, ddof=1)) if repeats > 1 else float("nan"),
    }


def indistinguishable_set(
    results: list[EvalResult], best: EvalResult, n_boot: int = 2000
) -> list[EvalResult]:
    """Configurations whose paired difference to the best does not exclude zero."""
    tied = []
    for result in results:
        if result.key == best.key:
            tied.append(result)
            continue
        _, low, _ = paired_difference(result.per_sequence, best.per_sequence, n_boot)
        if low <= 0:
            tied.append(result)
    return tied


def parameter_ranges(results: list[EvalResult], grid: GridInfo) -> dict[str, list[float]]:
    described = [r.params.describe(grid) for r in results]
    ranges: dict[str, list[float]] = {}
    for key in described[0]:
        values = [d[key] for d in described if key in d]
        if all(isinstance(v, (int, float)) for v in values):
            ranges[key] = [min(values), max(values)]
        else:
            ranges[key] = sorted(set(values), key=str)
    return ranges


def sunflow_settings(params: ModelParams, grid: GridInfo) -> dict:
    """The tuned values as sunflow settings. Windows are also given in km, because
    sunflow takes pixels and the pixel size differs between grids."""
    settings = {
        "CASCADE_SCALE_RATIO": round(
            scale_ratio_from_levels(grid.largest, params.n_levels), 3
        ),
        "N_CASCADE_LEVELS (on this grid)": params.n_levels,
        "NOISE_METHOD": params.noise_method,
        "NOISE_WIN_SIZE (px on this grid)": params.noise_win_px,
        "NOISE_WIN_SIZE (km)": round(params.noise_win_px * grid.pixel_km, 1),
        "AR order (sunflow fixes 1)": params.ar_order,
        "pixel_km of this grid": round(grid.pixel_km, 3),
    }
    if params.noise_std_win_px is not None:
        settings["NOISE_STD_WIN_SIZE (px on this grid)"] = params.noise_std_win_px
        settings["NOISE_STD_WIN_SIZE (km)"] = round(
            params.noise_std_win_px * grid.pixel_km, 1
        )
    return settings


def _summarise(
    name: str, result: EvalResult, grid: GridInfo, reference: EvalResult | None
):
    mean, low, high = bootstrap_mean(result.per_sequence)
    row = {
        "name": name,
        "key": result.key,
        "params": result.params.describe(grid),
        "loss": mean,
        "ci": [low, high],
        "by_lead": (np.nanmean(result.crps, axis=0) / result.csi_max).tolist(),
        "forecast_nan": float(np.nanmean(result.forecast_nan)),
    }
    if reference is not None and reference.key != result.key:
        diff, d_low, d_high = paired_difference(
            result.per_sequence, reference.per_sequence
        )
        row["diff_vs_reference"] = {"mean": diff, "ci": [d_low, d_high]}
    return row


def finalize(
    campaign: CampaignConfig,
    study: StudyConfig,
    evaluator: Evaluator,
    grid: GridInfo,
    top_k: int = 5,
    noise_repeats: int = 5,
    log: Callable[[str], None] = print,
) -> dict:
    """Noise floor, confirmation on disjoint days and test of the final candidates."""
    directory = study_dir(campaign, study)
    rows = [r for r in read_ledger(directory) if r["status"] == "ok"]
    if not rows:
        raise RuntimeError("No successful trials; run the search first")
    rows.sort(key=lambda r: r["loss"])

    tuning = []
    seen = set()
    for row in rows:
        if row["key"] not in seen:
            seen.add(row["key"])
            tuning.append(evaluator.evaluate(ModelParams(**row["params"]), "tuning"))
    best = tuning[0]
    log(f"best tuning loss {best.loss:.5f}: {best.params.describe(grid)}")

    floor = noise_floor(evaluator, best.params, noise_repeats)
    log(f"noise floor over {noise_repeats} seed sets: sd {floor['sd']:.5f}")
    tied = indistinguishable_set(tuning, best)

    references = {
        ref["name"]: params_from_reference(ref, study.noise_method, grid)
        for ref in study.references
    }
    candidates = {f"tuned_{i + 1}": r.params for i, r in enumerate(tuning[:top_k])}
    candidates.update({f"reference: {n}": p for n, p in references.items()})

    log(f"confirming {len(candidates)} configurations on the confirmation sequences")
    confirmed = {n: evaluator.evaluate(p, "confirmation") for n, p in candidates.items()}
    anchor = (
        confirmed.get("reference: " + study.references[0]["name"])
        if study.references
        else None
    )
    confirmation = [_summarise(n, r, grid, anchor) for n, r in confirmed.items()]
    tuned_confirmed = {n: r for n, r in confirmed.items() if n.startswith("tuned_")}
    chosen = min(tuned_confirmed, key=lambda n: tuned_confirmed[n].loss)

    test = []
    if campaign.sequences.test_days_of_month and campaign.sequences.n_test > 0:
        log("scoring the chosen configuration and the references on the test sequences")
        to_test = {chosen: candidates[chosen]}
        to_test.update({f"reference: {n}": p for n, p in references.items()})
        tested = {n: evaluator.evaluate(p, "test") for n, p in to_test.items()}
        anchor = (
            tested.get("reference: " + study.references[0]["name"])
            if study.references
            else None
        )
        test = [_summarise(n, r, grid, anchor) for n, r in tested.items()]

    final = {
        "study": study.name,
        "grid": {"ny": grid.ny, "nx": grid.nx, "pixel_km": grid.pixel_km},
        "verification": {
            "bbox": evaluator.manifest.verification_bbox,
            "pixels": evaluator.manifest.region_pixels(),
        },
        "best_tuning": _summarise("best", best, grid, None),
        "noise_floor": floor,
        "indistinguishable": {
            "count": len(tied),
            "of": len(tuning),
            "ranges": parameter_ranges(tied, grid),
        },
        "confirmation": confirmation,
        "chosen": chosen,
        "chosen_params": candidates[chosen].describe(grid),
        "test": test,
        "sunflow_settings": sunflow_settings(candidates[chosen], grid),
    }
    path = Path(directory) / "final.json"
    path.write_text(json.dumps(final, indent=1))
    log(f"chosen: {chosen} {final['chosen_params']} (written to {path})")
    return final


def estimate_cost(
    campaign: CampaignConfig,
    study: StudyConfig,
    manifest,
    samples: int = 3,
    top_k: int = 5,
    noise_repeats: int = 5,
    seed: int = 0,
) -> dict:
    """Time a few sampled configurations on one real sequence and extrapolate.

    The cost depends on the parameters (small windows are slower), so the mean over
    randomly sampled configurations of the first stage is used. Returns core-seconds;
    divide by the number of cores for the wall time.
    """
    import time

    from hyperopt.pyll.stochastic import sample

    from .data import RatioCache, ratio_cache_dir
    from .model import run_forecast
    from .scoring import crps_per_lead

    grid = manifest.grid_info()
    space = hyperopt_space(Bounds.from_study(study, grid), grid)
    rng = np.random.default_rng(seed)
    cache = RatioCache(ratio_cache_dir(campaign.work, campaign.data))
    stamps = manifest.stamps(manifest.starts("tuning")[0])
    maps = np.stack([cache.load(s) for s in stamps])
    n_input = manifest.n_input
    inputs, observed = maps[:n_input], maps[n_input:]
    evaluation = campaign.evaluation

    seconds = []
    for _ in range(samples):
        params = decode(sample(space, rng=rng), Bounds.from_study(study, grid))
        started = time.perf_counter()
        forecast = run_forecast(
            inputs,
            params,
            manifest.n_output,
            evaluation.ensemble_members,
            input_noise=evaluation.input_noise,
        )
        crps_per_lead(forecast, observed, manifest.region())
        seconds.append(time.perf_counter() - started)
    per_sequence = float(np.mean(seconds))

    n = {name: len(manifest.sets[name]) for name in manifest.sets}
    references = len(study.references)
    test_factor = evaluation.test_ensemble_members / evaluation.ensemble_members
    parts = {
        "tuning, one stage": study.max_evals * n["tuning"] * per_sequence,
        "noise floor": noise_repeats * n["tuning"] * per_sequence,
        "confirmation": (top_k + references) * n["confirmation"] * per_sequence,
        "test": (1 + references) * n["test"] * per_sequence * test_factor,
    }
    return {
        "seconds_per_sequence": per_sequence,
        "samples": seconds,
        "core_hours": {k: v / 3600 for k, v in parts.items()},
        "core_hours_total_one_stage": sum(parts.values()) / 3600,
        "core_hours_if_all_stages": (
            sum(parts.values()) + (study.max_stages - 1) * parts["tuning, one stage"]
        )
        / 3600,
    }
