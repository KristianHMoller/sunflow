"""Plots and a markdown summary of a study."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from .config import CampaignConfig, StudyConfig
from .search import read_ledger, study_dir

PARAMETERS = [
    ("noise_win_km", "SSFT window (km)"),
    ("noise_std_win_km", "local window (km)"),
    ("scale_ratio", "scale ratio between levels"),
    ("n_levels", "cascade levels"),
    ("ar_order", "AR order"),
]


def _ok_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["status"] == "ok"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_convergence(rows: list[dict], path: Path) -> None:
    plt = _plt()
    rows = [r for r in rows if r["status"] == "ok"]
    losses = np.array([r["loss"] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 4))
    stages = np.array([r["stage"] for r in rows])
    for stage in sorted(set(stages)):
        mask = stages == stage
        ax.scatter(np.where(mask)[0], losses[mask], s=14, label=f"stage {stage}")
    ax.plot(np.minimum.accumulate(losses), color="k", lw=1, label="best so far")
    ax.set_xlabel("trial")
    ax.set_ylabel("nCRPS (tuning)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_response(rows: list[dict], bounds_by_stage: list[dict], path: Path) -> None:
    """Loss against each parameter; dashed lines are the first-stage bounds."""
    plt = _plt()
    rows = _ok_rows(rows)
    present = [(k, label) for k, label in PARAMETERS if k in rows[0]["described"]]
    fig, axes = plt.subplots(
        1, len(present), figsize=(3.4 * len(present), 3.6), squeeze=False
    )
    best = min(rows, key=lambda r: r["loss"])
    first = bounds_by_stage[0] if bounds_by_stage else {}
    first_lines = {
        "noise_win_km": first.get("win_km"),
        "noise_std_win_km": first.get("std_km"),
    }
    for ax, (key, label) in zip(axes[0], present):
        x = [r["described"][key] for r in rows]
        y = [r["loss"] for r in rows]
        stage = [r["stage"] for r in rows]
        ax.scatter(x, y, c=stage, s=12, cmap="viridis")
        ax.scatter(
            [best["described"][key]],
            [best["loss"]],
            s=70,
            facecolors="none",
            edgecolors="r",
        )
        for value in first_lines.get(key) or []:
            ax.axvline(value, ls="--", color="grey", lw=0.8)
        ax.set_xlabel(label)
    axes[0][0].set_ylabel("nCRPS (tuning)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pairs(rows: list[dict], path: Path) -> None:
    plt = _plt()
    rows = _ok_rows(rows)
    keys = [
        k
        for k in ("noise_win_km", "noise_std_win_km", "n_levels")
        if k in rows[0]["described"]
    ]
    pairs = list(itertools.combinations(keys, 2))
    fig, axes = plt.subplots(
        1, len(pairs), figsize=(4.4 * len(pairs), 3.8), squeeze=False
    )
    loss = [r["loss"] for r in rows]
    for ax, (a, b) in zip(axes[0], pairs):
        points = ax.scatter(
            [r["described"][a] for r in rows],
            [r["described"][b] for r in rows],
            c=loss,
            s=22,
            cmap="viridis_r",
        )
        ax.set_xlabel(a)
        ax.set_ylabel(b)
        fig.colorbar(points, ax=ax, label="nCRPS")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_leads(entries: list[dict], leads_minutes: int, path: Path, title: str) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for entry in entries:
        values = np.array(entry["by_lead"])
        ax.plot((np.arange(len(values)) + 1) * leads_minutes, values, label=entry["name"])
    ax.set_xlabel("lead time (min)")
    ax.set_ylabel("nCRPS")
    ax.set_title(title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fmt(value) -> str:
    """Numbers as they are read in a table: scores to 5 decimals, intervals as [a, b]."""
    if isinstance(value, float):
        return f"{value:.5f}"
    if isinstance(value, (list, tuple)) and all(isinstance(v, float) for v in value):
        return "[" + ", ".join(f"{v:.5f}" for v in value) + "]"
    if isinstance(value, dict) and set(value) == {"mean", "ci"}:
        return f"{_fmt(value['mean'])} {_fmt(value['ci'])}"
    return str(value)


def _table(rows: list[dict], columns: list[str]) -> list[str]:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(c, "")) for c in columns) + " |")
    return lines


def lead_table(entries: list[dict], lead_step_minutes: int) -> list[str]:
    """nCRPS per lead time (rows) for each configuration (columns); lowest in bold."""
    columns = [e["name"] for e in entries]
    values = np.array([e["by_lead"] for e in entries], dtype=float)  # (config, lead)
    lines = [
        "| lead (min) | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]

    def row(label: str, series: np.ndarray) -> str:
        best = np.nanargmin(series) if np.isfinite(series).any() else None
        cells = [
            f"**{v:.5f}**" if i == best else f"{v:.5f}" for i, v in enumerate(series)
        ]
        return f"| {label} | " + " | ".join(cells) + " |"

    for lead in range(values.shape[1]):
        lines.append(row(str((lead + 1) * lead_step_minutes), values[:, lead]))
    lines.append(row("mean", np.nanmean(values, axis=1)))
    return lines


def write_report(campaign: CampaignConfig, study: StudyConfig, step_minutes: int) -> Path:
    directory = study_dir(campaign, study)
    out = directory / "report"
    out.mkdir(exist_ok=True)
    rows = read_ledger(directory)
    ok = _ok_rows(rows)
    stages = (
        json.loads((directory / "stages.json").read_text())
        if (directory / "stages.json").exists()
        else []
    )
    final = (
        json.loads((directory / "final.json").read_text())
        if (directory / "final.json").exists()
        else None
    )

    lines = [f"# Study {study.name} ({study.noise_method})", ""]
    lines += [f"{len(ok)} successful and {len(rows) - len(ok)} failed trials.", ""]
    if final:
        region = final["verification"]
        where = (
            f"the box {region['bbox']} ({region['pixels']:,} pixels)"
            if region["bbox"]
            else "the whole model domain"
        )
        grid = final["grid"]
        lines += [
            f"The model ran on {grid['ny']} x {grid['nx']} pixels; all scores are "
            f"computed on {where}.",
            "",
        ]

    if ok:
        plot_convergence(rows, out / "convergence.png")
        plot_response(rows, [s["bounds"] for s in stages], out / "response.png")
        if (
            len(
                [
                    k
                    for k in ("noise_win_km", "noise_std_win_km", "n_levels")
                    if k in ok[0]["described"]
                ]
            )
            > 1
        ):
            plot_pairs(rows, out / "pairs.png")
        lines += ["![convergence](convergence.png)", "![response](response.png)", ""]
        best = min(ok, key=lambda r: r["loss"])
        lines += [f"Best tuning loss {best['loss']:.5f}: `{best['described']}`", ""]

    lines += ["## Stages and edge hits", ""]
    for stage in stages:
        flags = stage["edge_flags"]
        lines.append(
            f"- stage {stage['stage']}: bounds `{stage['bounds']}`; "
            f"best `{stage['best']}`"
        )
        for flag in flags:
            note = "hard limit" if flag["at_hard_limit"] else "range extended"
            lines.append(
                f"  - **edge**: {flag['parameter']} at the {flag['side']} end ({note})"
            )
        if not flags:
            lines.append("  - no optimum at an edge")
    lines.append("")

    if final:
        lines += ["## Reliability", ""]
        floor = final["noise_floor"]
        lines += [
            "- Seed-to-seed sd of the loss for the best configuration: "
            f"{floor['sd']:.5f} over {floor['repeats']} seed sets. Differences smaller "
            "than a few times this are not meaningful.",
            f"- {final['indistinguishable']['count']} of "
            f"{final['indistinguishable']['of']} "
            "trials cannot be told apart from the best (paired bootstrap, 95 %). "
            f"Their parameter ranges: `{final['indistinguishable']['ranges']}`.",
            "",
            "## Confirmation (days disjoint from tuning)",
            "",
        ]
        lines += _table(final["confirmation"], ["name", "loss", "ci", "params"])
        if all("by_lead" in e for e in final["confirmation"]):
            lines += ["", "nCRPS by lead time (confirmation):", ""]
            lines += lead_table(final["confirmation"], step_minutes)
        if final["test"]:
            lines += ["", "## Test", ""]
            lines += _table(
                final["test"], ["name", "loss", "ci", "diff_vs_reference", "params"]
            )
            lines += ["", "nCRPS by lead time (test):", ""]
            lines += lead_table(final["test"], step_minutes)
            lines += ["", "![test by lead](test_by_lead.png)"]
            plot_leads(final["test"], step_minutes, out / "test_by_lead.png", "Test set")
        lines += [
            "",
            f"## Chosen: {final['chosen']}",
            "",
            f"`{final['chosen_params']}`",
            "",
            "As sunflow settings:",
            "",
        ]
        lines += [f"- {k}: {v}" for k, v in final["sunflow_settings"].items()]
    path = out / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    return path
