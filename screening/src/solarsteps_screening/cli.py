"""Command line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_campaign, load_study


def _log(message: str) -> None:
    print(message, flush=True)


def _manifest(campaign):
    from .sequences import Manifest

    path = campaign.work / "manifest.json"
    if not path.exists():
        raise SystemExit(f"{path} not found; run the 'build' command first")
    return Manifest.load(path)


def cmd_synthetic(args) -> None:
    from .synthetic import write_synthetic_dataset

    days = [f"2026-06-{d:02d}" for d in range(1, args.days + 1)]
    files = write_synthetic_dataset(
        args.out, days, ny=args.ny, nx=args.nx, step_minutes=args.step
    )
    _log(f"wrote {len(files)} files to {args.out}")


def cmd_build(args) -> None:
    from .sequences import build_manifest

    build_manifest(load_campaign(args.campaign), _log)


def _plan(campaign, study, manifest, members):
    from .evaluate import memory_plan
    from .search import smallest_window_px

    window = smallest_window_px(study, manifest.grid_info())
    plan = memory_plan(campaign, manifest)
    _log(plan.describe(window, members))
    return plan


def cmd_search(args) -> None:
    from .evaluate import Evaluator
    from .search import run_campaign

    campaign, study = load_campaign(args.campaign), load_study(args.study)
    if args.max_evals:
        study.max_evals = args.max_evals
    manifest = _manifest(campaign)
    _plan(campaign, study, manifest, campaign.evaluation.ensemble_members)
    with Evaluator(campaign, manifest) as evaluator:
        run_campaign(campaign, study, evaluator, manifest.grid_info(), _log)


def cmd_finalize(args) -> None:
    from .analysis import finalize
    from .evaluate import Evaluator

    campaign, study = load_campaign(args.campaign), load_study(args.study)
    manifest = _manifest(campaign)
    evaluation = campaign.evaluation
    members = max(evaluation.ensemble_members, evaluation.test_ensemble_members)
    _plan(campaign, study, manifest, members)
    with Evaluator(campaign, manifest) as evaluator:
        finalize(
            campaign,
            study,
            evaluator,
            manifest.grid_info(),
            top_k=args.top_k,
            noise_repeats=args.noise_repeats,
            log=_log,
        )


def cmd_estimate(args) -> None:
    from .analysis import estimate_cost

    campaign, study = load_campaign(args.campaign), load_study(args.study)
    manifest = _manifest(campaign)
    plan = _plan(campaign, study, manifest, campaign.evaluation.ensemble_members)
    cost = estimate_cost(campaign, study, manifest, samples=args.samples)
    workers = plan.cpus
    _log(
        f"{cost['seconds_per_sequence']:.0f} s per sequence and configuration "
        f"(one core), from {args.samples} sampled configurations"
    )
    for name, hours in cost["core_hours"].items():
        _log(f"  {name}: {hours:,.1f} core-hours")
    _log(
        f"total for one stage: {cost['core_hours_total_one_stage']:,.0f} core-hours "
        f"({cost['core_hours_total_one_stage'] / workers:,.1f} h on {workers} cores)"
    )
    _log(
        f"if every one of {study.max_stages} stages is needed: "
        f"{cost['core_hours_if_all_stages']:,.0f} core-hours"
    )


def cmd_report(args) -> None:
    from .report import write_report

    campaign, study = load_campaign(args.campaign), load_study(args.study)
    manifest = _manifest(campaign)
    _log(f"report written to {write_report(campaign, study, manifest.step_minutes)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="solarsteps-screening", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    synthetic = sub.add_parser("synthetic", help="write a small synthetic dataset")
    synthetic.add_argument("--out", required=True)
    synthetic.add_argument("--days", type=int, default=6)
    synthetic.add_argument("--ny", type=int, default=48)
    synthetic.add_argument("--nx", type=int, default=64)
    synthetic.add_argument("--step", type=int, default=10)
    synthetic.set_defaults(func=cmd_synthetic)

    def with_campaign(name, help_text, func, study=False):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--campaign", required=True, type=Path)
        if study:
            p.add_argument("--study", required=True, type=Path)
        p.set_defaults(func=func)
        return p

    with_campaign("build", "choose sequences and cache their maps", cmd_build)
    search = with_campaign("search", "run (or resume) a study", cmd_search, study=True)
    search.add_argument("--max-evals", type=int, help="override max_evals of the study")
    final = with_campaign(
        "finalize", "noise floor, confirmation and test", cmd_finalize, study=True
    )
    final.add_argument("--top-k", type=int, default=5)
    final.add_argument("--noise-repeats", type=int, default=5)
    estimate = with_campaign(
        "estimate",
        "time a few configurations and estimate the cost",
        cmd_estimate,
        study=True,
    )
    estimate.add_argument("--samples", type=int, default=3)
    with_campaign("report", "write plots and a summary", cmd_report, study=True)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except ConfigError as error:
        sys.exit(f"configuration error: {error}")


if __name__ == "__main__":
    main()
