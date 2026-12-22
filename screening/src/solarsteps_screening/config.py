"""Configuration of a screening campaign (data, evaluation) and of a study."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

NOISE_METHODS = ("SSFT", "local-SSFT")
ALGORITHMS = ("atpe", "tpe", "random")
SPACE_KEYS = {
    "ar_order",
    "noise_win_km",
    "noise_std_win_km",
    "scale_ratio",
    "n_levels",
}


class ConfigError(ValueError):
    pass


@dataclass
class DataConfig:
    root: str
    filename_format: str  # strftime tokens, UTC, relative to root (may contain '/')
    bbox: str  # model domain, "lon_min,lat_min,lon_max,lat_max"
    # Region the forecasts are verified on (and the sequences are chosen for): a box
    # inside bbox. None: the whole model domain. The model always runs on all of bbox.
    verification_bbox: str | None = None
    sds_var: str = "sds"
    sds_cs_var: str = "sds_cs"
    lon_coord: str = "x"
    lat_coord: str = "y"
    step_minutes: int | None = None  # None: inferred from the files


@dataclass
class SequenceConfig:
    n_input: int = 4
    # Forecast length: give either the number of lead times or the horizon in minutes
    # (which needs a multiple of the time step). The paper used 16 steps of 15 minutes.
    n_output: int | None = None
    horizon_minutes: int | None = None
    n_tuning: int = 500
    n_confirmation: int = 500
    n_test: int = 1000
    # Days of the month reserved for the test set (inclusive), None for no test set.
    test_days_of_month: tuple[int, int] | None = (5, 10)
    # Both at the centre of the verification region, for every scan of a sequence.
    min_sun_elevation_deg: float = 10.0
    # Missing share of the maps within the verification region. The model domain may
    # have more missing data (e.g. where the sun is low), which is filled before the
    # forecast; max_domain_nan_fraction can limit that (None: no limit).
    max_nan_fraction: float = 0.02
    max_domain_nan_fraction: float | None = None
    min_gap_steps: int = 4  # minimum distance between two sampled start times
    test_stride_steps: int = 8
    seed: int = 0


@dataclass
class EvalConfig:
    ensemble_members: int = 10  # during tuning (paper: 10)
    test_ensemble_members: int = 40  # final evaluation (paper: 40)
    csi_max: float = 1.2  # normalisation of the CRPS (paper: 1.2)
    input_noise: float = 1e-5  # uniform noise added to the inputs (authors' notebook)
    workers: int | None = None  # None: all cores; 1: run in the main process


@dataclass
class CampaignConfig:
    data: DataConfig
    sequences: SequenceConfig = field(default_factory=SequenceConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    workdir: str = "work"

    @property
    def work(self) -> Path:
        return Path(self.workdir)


@dataclass
class StudyConfig:
    name: str
    noise_method: str
    space: dict[str, Any]
    max_evals: int = 50
    algorithm: str = "atpe"
    max_stages: int = 3
    extend_factor: float = 1.5  # applied to the window bounds in km
    extend_levels: int = 2  # added to the cascade level bounds
    edge_fraction: float = 0.1  # share of the range counted as "at the edge"
    edge_top_k: int = 5  # an edge counts when half of this many best trials sit there
    seed: int = 0
    references: list[dict[str, Any]] = field(default_factory=list)

    def validate(self) -> None:
        if self.noise_method not in NOISE_METHODS:
            raise ConfigError(f"noise_method must be one of {NOISE_METHODS}")
        if self.algorithm not in ALGORITHMS:
            raise ConfigError(f"algorithm must be one of {ALGORITHMS}")
        unknown = set(self.space) - SPACE_KEYS
        if unknown:
            raise ConfigError(f"unknown space key(s): {sorted(unknown)}")
        for required in ("ar_order", "noise_win_km"):
            if required not in self.space:
                raise ConfigError(f"space.{required} is required")
        if ("scale_ratio" in self.space) == ("n_levels" in self.space):
            raise ConfigError("give exactly one of space.scale_ratio and space.n_levels")
        has_std = "noise_std_win_km" in self.space
        if self.noise_method == "local-SSFT" and not has_std:
            raise ConfigError("local-SSFT needs space.noise_std_win_km")
        if self.noise_method == "SSFT" and has_std:
            raise ConfigError("SSFT does not use noise_std_win_km; remove it")
        for key in ("noise_win_km", "noise_std_win_km", "scale_ratio", "n_levels"):
            if key in self.space:
                low, high = self.space[key]
                if not low < high:
                    raise ConfigError(f"space.{key} needs low < high, got {low}, {high}")
        if not set(self.space["ar_order"]) <= {1, 2}:
            raise ConfigError("space.ar_order may only contain 1 and 2")
        if self.max_evals < 1 or self.max_stages < 1:
            raise ConfigError("max_evals and max_stages must be at least 1")
        if not 0 < self.edge_fraction < 0.5:
            raise ConfigError("edge_fraction must be between 0 and 0.5")


def _build(cls, section: dict | None, name: str):
    try:
        return cls(**(section or {}))
    except TypeError as error:
        raise ConfigError(f"[{name}] {error}") from error


def _resolve(path: str, base: Path) -> str:
    candidate = Path(path).expanduser()
    return str(candidate if candidate.is_absolute() else (base / candidate).resolve())


def load_campaign(path: str | Path) -> CampaignConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    unknown = set(raw) - {"data", "sequences", "evaluation", "workdir"}
    if unknown:
        raise ConfigError(f"unknown section(s) in {path}: {sorted(unknown)}")
    if "data" not in raw:
        raise ConfigError(f"{path} needs a 'data' section")

    sequences = dict(raw.get("sequences") or {})
    if isinstance(sequences.get("test_days_of_month"), list):
        sequences["test_days_of_month"] = tuple(sequences["test_days_of_month"])

    base = path.resolve().parent
    config = CampaignConfig(
        data=_build(DataConfig, raw["data"], "data"),
        sequences=_build(SequenceConfig, sequences, "sequences"),
        evaluation=_build(EvalConfig, raw.get("evaluation"), "evaluation"),
        workdir=_resolve(raw.get("workdir", "work"), base),
    )
    config.data.root = _resolve(config.data.root, base)
    _validate_regions(config.data)
    seq = config.sequences
    if seq.n_input < 3:
        raise ConfigError("sequences need n_input >= 3 (AR order 2 uses three maps)")
    if seq.n_output is not None and seq.horizon_minutes is not None:
        raise ConfigError("give either sequences.n_output or sequences.horizon_minutes")
    if (seq.n_output is not None and seq.n_output < 1) or (
        seq.horizon_minutes is not None and seq.horizon_minutes < 1
    ):
        raise ConfigError("sequences.n_output and horizon_minutes must be positive")
    if seq.max_domain_nan_fraction is not None and not (
        0 <= seq.max_domain_nan_fraction <= 1
    ):
        raise ConfigError("sequences.max_domain_nan_fraction must be between 0 and 1")
    return config


def _validate_regions(data: DataConfig) -> None:
    from .data import bbox_inside, parse_bbox

    for name, value in (
        ("bbox", data.bbox),
        ("verification_bbox", data.verification_bbox),
    ):
        if value is None:
            continue
        try:
            parse_bbox(value)
        except ValueError as error:
            raise ConfigError(f"data.{name}: {error}") from error
    if data.verification_bbox and not bbox_inside(data.verification_bbox, data.bbox):
        raise ConfigError(
            f"data.verification_bbox ({data.verification_bbox}) must lie inside "
            f"data.bbox ({data.bbox})"
        )


def load_study(path: str | Path) -> StudyConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    study = _build(StudyConfig, raw, "study")
    study.validate()
    return study


def to_dict(config: Any) -> dict:
    return dataclasses.asdict(config)
