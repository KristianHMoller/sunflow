"""Search space of the screening, expressed in physical units where that makes sense.

The pysteps cascade filters are anchored at the domain size and at the Nyquist
wavelength (about two pixels), so the number of levels `n` only sets the factor
between the scales of adjacent levels, q = (L / 2) ** (1 / n) with L the largest
grid dimension in pixels. The noise windows are given in km and converted to
(odd) pixel counts for the grid at hand, so a study carries over to another grid.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any

from .config import StudyConfig

KM_PER_DEGREE = 111.195
MIN_WINDOW_PX = 5
MIN_LEVELS = 3  # pysteps' Gaussian filter needs at least three levels
MAX_LEVELS = 24


@dataclass(frozen=True)
class GridInfo:
    ny: int
    nx: int
    pixel_km: float

    @property
    def largest(self) -> int:
        return max(self.ny, self.nx)

    @property
    def max_window_px(self) -> int:
        smallest = min(self.ny, self.nx)
        return smallest if smallest % 2 else smallest - 1


def pixel_size_km(
    ny: int, nx: int, lat0: float, lat1: float, lon0: float, lon1: float
) -> float:
    """Geometric mean of the pixel height and width in km at the domain centre."""
    dlat = abs(lat1 - lat0) / max(ny - 1, 1)
    dlon = abs(lon1 - lon0) / max(nx - 1, 1)
    height = dlat * KM_PER_DEGREE
    width = dlon * KM_PER_DEGREE * math.cos(math.radians((lat0 + lat1) / 2))
    return math.sqrt(height * width)


def odd_pixels(km: float, grid: GridInfo) -> int:
    """Nearest odd window size in pixels, within the limits of the grid."""
    pixels = 2 * round((km / grid.pixel_km - 1) / 2) + 1
    return int(min(max(pixels, MIN_WINDOW_PX), grid.max_window_px))


def window_km(pixels: int, grid: GridInfo) -> float:
    return pixels * grid.pixel_km


def levels_from_scale_ratio(largest: int, scale_ratio: float) -> int:
    """Number of cascade levels giving (about) the wanted factor between levels."""
    if not scale_ratio > 1:
        raise ValueError(f"scale ratio must be greater than 1, got {scale_ratio}")
    levels = round(math.log(largest / 2) / math.log(scale_ratio))
    return int(min(max(levels, MIN_LEVELS), MAX_LEVELS))


def scale_ratio_from_levels(largest: int, levels: int) -> float:
    return (largest / 2) ** (1 / levels)


@dataclass(frozen=True)
class ModelParams:
    """Everything SolarSTEPS is tuned on, in the units SolarSTEPS takes."""

    ar_order: int
    noise_method: str
    noise_win_px: int
    noise_std_win_px: int | None  # only used by local-SSFT
    n_levels: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def key(self) -> str:
        return hashlib.sha1(
            json.dumps(self.as_dict(), sort_keys=True).encode()
        ).hexdigest()[:16]

    def describe(self, grid: GridInfo) -> dict[str, Any]:
        """Human-readable form: physical units next to the raw values."""
        out = {
            "ar_order": self.ar_order,
            "noise_method": self.noise_method,
            "noise_win_px": self.noise_win_px,
            "noise_win_km": round(window_km(self.noise_win_px, grid), 1),
            "n_levels": self.n_levels,
            "scale_ratio": round(scale_ratio_from_levels(grid.largest, self.n_levels), 3),
        }
        if self.noise_std_win_px is not None:
            out["noise_std_win_px"] = self.noise_std_win_px
            out["noise_std_win_km"] = round(window_km(self.noise_std_win_px, grid), 1)
        return out


def params_from_reference(
    reference: dict[str, Any], noise_method: str, grid: GridInfo
) -> ModelParams:
    """Build parameters from a study 'references' entry (km or px, ratio or levels)."""

    def pixels(key: str, default: int | None = None) -> int | None:
        if f"{key}_px" in reference:
            return int(reference[f"{key}_px"])
        if f"{key}_km" in reference:
            return odd_pixels(float(reference[f"{key}_km"]), grid)
        return default

    if "n_levels" in reference:
        levels = int(reference["n_levels"])
    elif "scale_ratio" in reference:
        levels = levels_from_scale_ratio(grid.largest, float(reference["scale_ratio"]))
    else:
        raise ValueError(
            f"reference {reference.get('name')!r} needs n_levels or scale_ratio"
        )
    window = pixels("noise_win")
    if window is None:
        raise ValueError(f"reference {reference.get('name')!r} needs noise_win_km or _px")
    std_window = pixels("noise_std_win", 15) if noise_method == "local-SSFT" else None
    return ModelParams(
        ar_order=int(reference.get("ar_order", 1)),
        noise_method=noise_method,
        noise_win_px=window,
        noise_std_win_px=std_window,
        n_levels=levels,
    )


@dataclass(frozen=True)
class Bounds:
    """Ranges of one search stage. Windows in km, levels as integers."""

    noise_method: str
    ar_orders: tuple[int, ...]
    win_km: tuple[float, float]
    std_km: tuple[float, float] | None
    n_levels: tuple[int, int]

    @classmethod
    def from_study(cls, study: StudyConfig, grid: GridInfo) -> Bounds:
        space = study.space
        if "scale_ratio" in space:
            q_low, q_high = space["scale_ratio"]
            n_low = levels_from_scale_ratio(grid.largest, q_high)
            n_high = levels_from_scale_ratio(grid.largest, q_low)
        else:
            n_low, n_high = (int(v) for v in space["n_levels"])
        n_low, n_high = max(n_low, MIN_LEVELS), min(n_high, MAX_LEVELS)
        if n_low >= n_high:
            raise ValueError(
                f"The cascade range gives {n_low}..{n_high} levels on a grid of "
                f"{grid.largest} points; widen space.scale_ratio."
            )
        std = space.get("noise_std_win_km")
        bounds = cls(
            noise_method=study.noise_method,
            ar_orders=tuple(int(v) for v in space["ar_order"]),
            win_km=tuple(float(v) for v in space["noise_win_km"]),
            std_km=tuple(float(v) for v in std) if std else None,
            n_levels=(n_low, n_high),
        )
        for name, pixels in (
            ("noise_win_km", bounds.window_px(grid)),
            ("noise_std_win_km", bounds.std_px(grid)),
        ):
            if pixels is not None and pixels[0] >= pixels[1]:
                raise ValueError(
                    f"space.{name} covers a single window size ({pixels[0]} px) on a "
                    f"grid with {grid.pixel_km:.1f} km pixels and at most "
                    f"{grid.max_window_px} px windows; widen the range."
                )
        return bounds

    def window_px(self, grid: GridInfo) -> tuple[int, int]:
        return odd_pixels(self.win_km[0], grid), odd_pixels(self.win_km[1], grid)

    def std_px(self, grid: GridInfo) -> tuple[int, int] | None:
        if self.std_km is None:
            return None
        return odd_pixels(self.std_km[0], grid), odd_pixels(self.std_km[1], grid)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Bounds:
        return cls(
            noise_method=data["noise_method"],
            ar_orders=tuple(data["ar_orders"]),
            win_km=tuple(data["win_km"]),
            std_km=tuple(data["std_km"]) if data["std_km"] else None,
            n_levels=tuple(data["n_levels"]),
        )


def hyperopt_space(bounds: Bounds, grid: GridInfo) -> dict[str, Any]:
    """Hyperopt space. Windows have 2k + 1 pixels (odd, as in the paper); k is sampled."""
    from hyperopt import hp

    low, high = bounds.window_px(grid)
    space: dict[str, Any] = {
        "ar_order": hp.choice("ar_order", list(bounds.ar_orders)),
        "win_k": hp.quniform("win_k", (low - 1) // 2, (high - 1) // 2, 1),
        "n_levels": hp.quniform("n_levels", *bounds.n_levels, 1),
    }
    std = bounds.std_px(grid)
    if std is not None:
        space["std_k"] = hp.quniform("std_k", (std[0] - 1) // 2, (std[1] - 1) // 2, 1)
    return space


def decode(sample: dict[str, Any], bounds: Bounds) -> ModelParams:
    std = None
    if bounds.std_km is not None:
        std = 2 * int(round(sample["std_k"])) + 1
    return ModelParams(
        ar_order=int(sample["ar_order"]),
        noise_method=bounds.noise_method,
        noise_win_px=2 * int(round(sample["win_k"])) + 1,
        noise_std_win_px=std,
        n_levels=int(round(sample["n_levels"])),
    )


def contains(bounds: Bounds, params: ModelParams, grid: GridInfo) -> bool:
    """Whether params lie inside the bounds (used to pool trials of several stages)."""
    low, high = bounds.window_px(grid)
    ok = low <= params.noise_win_px <= high
    ok &= bounds.n_levels[0] <= params.n_levels <= bounds.n_levels[1]
    ok &= params.ar_order in bounds.ar_orders
    std = bounds.std_px(grid)
    if std is not None and params.noise_std_win_px is not None:
        ok &= std[0] <= params.noise_std_win_px <= std[1]
    return bool(ok)


@dataclass(frozen=True)
class EdgeFlag:
    parameter: str
    side: str  # "low" or "high"
    position: float  # 0 at the low bound, 1 at the high bound (of the best trial)
    at_hard_limit: bool  # the bound cannot be moved further


def _position(value: float, low: float, high: float) -> float:
    return 0.5 if high == low else (value - low) / (high - low)


def edge_flags(
    bounds: Bounds,
    ranked: list[ModelParams],
    grid: GridInfo,
    edge_fraction: float,
    top_k: int,
) -> list[EdgeFlag]:
    """Parameters whose good values pile up at the edge of their range.

    `ranked` is ordered best first. A parameter is flagged when at least half of the
    top_k trials lie within edge_fraction of the same bound. Requiring several trials,
    not just the best one, keeps a lucky point on a flat or noisy landscape from
    triggering another stage.
    """
    if not ranked:
        return []
    top = ranked[: max(1, top_k)]
    needed = math.ceil(len(top) / 2)
    flags: list[EdgeFlag] = []

    def check(name, values, low, high, hard_low, hard_high, step):
        # The edge zone is at least one step wide, so a range of a few integers has one.
        zone = max(edge_fraction, step / (high - low)) if high > low else 1.0
        positions = [_position(v, low, high) for v in values]
        at_high = sum(p >= 1 - zone - 1e-9 for p in positions)
        at_low = sum(p <= zone + 1e-9 for p in positions)
        if max(at_high, at_low) < needed:
            return
        if at_high >= at_low:
            flags.append(
                EdgeFlag(name, "high", _position(values[0], low, high), hard_high)
            )
        else:
            flags.append(EdgeFlag(name, "low", _position(values[0], low, high), hard_low))

    win_low, win_high = bounds.window_px(grid)
    check(
        "noise_win",
        [p.noise_win_px for p in top],
        win_low,
        win_high,
        win_low <= MIN_WINDOW_PX,
        win_high >= grid.max_window_px,
        step=2,
    )
    std = bounds.std_px(grid)
    if std is not None:
        check(
            "noise_std_win",
            [p.noise_std_win_px for p in top],
            std[0],
            std[1],
            std[0] <= MIN_WINDOW_PX,
            std[1] >= grid.max_window_px,
            step=2,
        )
    check(
        "n_levels",
        [p.n_levels for p in top],
        *bounds.n_levels,
        bounds.n_levels[0] <= MIN_LEVELS,
        bounds.n_levels[1] >= MAX_LEVELS,
        step=1,
    )
    return flags


def extend(bounds: Bounds, flags: list[EdgeFlag], study: StudyConfig, grid: GridInfo):
    """Move the flagged bounds outwards. Returns (new bounds, whether anything moved)."""
    min_km = MIN_WINDOW_PX * grid.pixel_km
    max_km = grid.max_window_px * grid.pixel_km
    factor = study.extend_factor
    win, std, levels = list(bounds.win_km), bounds.std_km, list(bounds.n_levels)
    std = list(std) if std else None
    moved = False
    for flag in flags:
        if flag.at_hard_limit:
            continue
        moved = True
        if flag.parameter == "noise_win":
            if flag.side == "low":
                win[0] = max(win[0] / factor, min_km)
            else:
                win[1] = min(win[1] * factor, max_km)
        elif flag.parameter == "noise_std_win" and std is not None:
            if flag.side == "low":
                std[0] = max(std[0] / factor, min_km)
            else:
                std[1] = min(std[1] * factor, max_km)
        elif flag.parameter == "n_levels":
            if flag.side == "low":
                levels[0] = max(levels[0] - study.extend_levels, MIN_LEVELS)
            else:
                levels[1] = min(levels[1] + study.extend_levels, MAX_LEVELS)
    new = replace(
        bounds,
        win_km=tuple(win),
        std_km=tuple(std) if std else None,
        n_levels=tuple(levels),
    )
    return new, moved and new != bounds
