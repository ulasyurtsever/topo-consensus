"""Locations of data and outputs, and run directories with their metadata."""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """Directory that contains the downloaded datasets (environment variable TOPO_DATA)."""
    return Path(os.environ.get("TOPO_DATA", PACKAGE_ROOT / "data" / "raw"))


def results_root() -> Path:
    """Directory for run outputs (environment variable TOPO_RESULTS)."""
    return Path(os.environ.get("TOPO_RESULTS", PACKAGE_ROOT / "runs"))


def splits_dir() -> Path:
    return PACKAGE_ROOT / "data" / "splits"


def environment() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for package in ("numpy", "scipy", "pandas", "scikit-image", "torch", "gudhi"):
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def read_metadata(name: str) -> dict:
    return json.loads((results_root() / name / "run.json").read_text(encoding="utf-8"))


class Run:
    """Output directory of one run, with a `run.json` file describing it.

    The file records the command, the settings, the software environment, the
    start and end times and whether the run completed. Existing directories are
    never overwritten.
    """

    def __init__(self, name: str, settings: dict):
        self.name = name
        self.dir = results_root() / name
        self.meta = {"name": name, "command": " ".join(sys.argv), "settings": settings,
                     "environment": environment()}

    def __enter__(self) -> "Run":
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta["started"] = dt.datetime.now().isoformat(timespec="seconds")
        self.meta["status"] = "running"
        self._t0 = time.perf_counter()
        self._write()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.meta["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        self.meta["seconds"] = round(time.perf_counter() - self._t0, 1)
        if exc_type is None:
            self.meta["status"] = "completed"
        else:
            self.meta["status"] = "failed"
            self.meta["error"] = "".join(traceback.format_exception(exc_type, exc, tb))[-4000:]
        self._write()
        return False

    def update(self, **fields) -> None:
        self.meta.update(fields)
        self._write()

    def _write(self) -> None:
        (self.dir / "run.json").write_text(json.dumps(self.meta, indent=2, default=str), encoding="utf-8")


def require_completed(name: str) -> dict:
    meta = read_metadata(name)
    if meta.get("status") != "completed":
        raise RuntimeError(f"run {name} has not completed")
    return meta


def timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")
