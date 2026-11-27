"""Experiment settings.

The defaults are the settings of the study and are listed in
`configs/default.yaml`. A YAML file may override any subset of them; unknown keys
are rejected so that a misspelt setting cannot be silently ignored. The
definitions that belong to the method itself are fixed in their modules: the
thresholds and hysteresis pairs of the candidate set in `postprocess`, the
crossing statistic of the energy rule in `topology` and the noise schedule with
T = 1000 steps in `diffusion`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 50_000
    batch_size: int = 32
    patch_size: int = 128
    base_width: int = 32
    learning_rate: float = 2e-4
    final_lr_fraction: float = 0.1
    warmup_steps: int = 1_000
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    mixed_precision: bool = True
    log_every: int = 50
    validate_every: int = 5_000
    validation_patches: int = 64
    validation_seed: int = 12_345
    checkpoint_every: int = 25_000


@dataclass(frozen=True)
class SamplingConfig:
    num_samples: int = 32
    num_steps: int = 50
    chunk: int = 32


@dataclass(frozen=True)
class SelectionConfig:
    operations: tuple = ("remove10", "remove30", "remove100", "close1", "close2", "remove30_close1")
    overlap_tolerance: float = 0.005
    reference_counts: tuple = (1, 2, 4, 8, 16)
    stability_subsets: int = 4
    energy_penalty: float = 1e-6
    control_references: int = 16


@dataclass(frozen=True)
class AnalysisConfig:
    bootstrap_resamples: int = 100_000
    overlap_tolerance: float = 0.005


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 20_261_121
    images_per_cell: int = 50
    sharing_rates: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    jitters: tuple = (0.0, 1.0)
    size: int = 128
    curves: int = 3
    walk_steps: int = 90
    turn_sd: float = 0.08
    border: int = 6
    samples: int = 32
    gaps: int = 2
    gap_radius: float = 2.5
    end_margin: int = 12
    min_separation: float = 8.0
    local_steps: int = 15
    gap_separation: float = 20.0
    smoothing: float = 6.0
    check_images: int = 16
    check_samples: int = 32
    check_jitters: tuple = (0.75, 1.0, 1.25, 1.5)
    check_seeds: tuple = (77, 78)


@dataclass(frozen=True)
class Config:
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


def _as_tuple(value):
    if isinstance(value, list):
        return tuple(_as_tuple(v) for v in value)
    return value


def _build(cls, values: dict):
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise KeyError(f"unknown settings for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        default = getattr(cls(), name)
        kwargs[name] = _build(type(default), value) if is_dataclass(default) else _as_tuple(value)
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> Config:
    """Default settings, overridden by the YAML file at `path` if given."""
    if path is None:
        return Config()
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return _build(Config, values)


def config_dict(config) -> dict:
    return asdict(config)
