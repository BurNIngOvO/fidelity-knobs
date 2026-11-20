"""Output protection for the frozen archive (code audit 2026-09-24, plan v2 Phase 1.3).

Contract
--------
* The *frozen inventory* (``outputs/reviewer/20_code_audit_2026-09-23/work/frozen_inventory_2026-09-24.json``)
  names the existing scientific artefacts: the ``step3_v4`` / ``result_v4`` grids, ``paper_figures*``,
  the archived ``outputs/reviewer/NN_*`` campaign folders and the two ``outputs/_entry*`` producers.
  Nothing under those roots is ever opened for writing, replaced, deleted or extended by code that
  imports this module. There is no environment override.
* ``outputs/runs/`` and the audit work folder are the only writable output locations.
* Every script resolves its destinations through :func:`out_path` / :func:`new_run_dir`.
  As a safety net, importing this module installs a runtime guard on ``builtins.open`` /
  ``io.open`` (write modes), ``os.replace`` / ``os.rename`` / ``os.remove`` / ``os.unlink`` /
  ``os.rmdir`` / ``os.mkdir`` (new directories), ``shutil.copyfile`` / ``copy`` / ``copy2`` /
  ``move`` / ``rmtree`` and ``matplotlib.figure.Figure.savefig``: any of them aimed at a frozen
  path raises :class:`FrozenArchiveError`. Reading is unrestricted.
"""
from __future__ import annotations

import builtins
import functools
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
RUNS_ROOT = OUTPUTS_ROOT / "runs"
WORK_FOLDER = OUTPUTS_ROOT / "reviewer" / "20_code_audit_2026-09-23"
INVENTORY_FILE = WORK_FOLDER / "work" / "frozen_inventory_2026-09-24.json"

# Fallback if the inventory file is absent (fresh checkout): identical to make_inventory.FROZEN_ROOTS.
_BUILTIN_ROOTS = (
    "outputs/car_hacking/step3_v4", "outputs/mirgu/step3_v4", "outputs/road/step3_v4",
    "outputs/car_hacking/result_v4", "outputs/mirgu/result_v4", "outputs/road/result_v4",
    "outputs/paper_figures", "outputs/paper_figures_v4",
)
_BUILTIN_FILES = ("outputs/_entry13_predictive_validation.py", "outputs/_entry15_envelope_compute.py",
                  "outputs/_entry15_envelope_values.json")


class FrozenArchiveError(RuntimeError):
    """Raised when code tries to write, replace or delete inside the frozen archive."""


@functools.lru_cache(maxsize=1)
def _inventory():
    if INVENTORY_FILE.exists():
        return json.loads(INVENTORY_FILE.read_text(encoding="utf-8"))
    return None


def _resolve(path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = Path.cwd() / p
    try:
        return p.resolve(strict=False)
    except OSError:
        return p.absolute()


@functools.lru_cache(maxsize=1)
def frozen_roots() -> tuple:
    inv = _inventory()
    roots = inv["roots"] if inv else list(_BUILTIN_ROOTS)
    if inv is None:  # archived reviewer folders exist even without the manifest
        rev = OUTPUTS_ROOT / "reviewer"
        if rev.exists():
            roots += [f"outputs/reviewer/{d.name}" for d in sorted(rev.iterdir())
                      if d.is_dir() and not d.name.startswith("20_code_audit")]
    return tuple(_resolve(PROJECT_ROOT / r) for r in roots)


@functools.lru_cache(maxsize=1)
def frozen_files() -> frozenset:
    inv = _inventory()
    files = inv["extra_files"] if inv else list(_BUILTIN_FILES)
    return frozenset(_resolve(PROJECT_ROOT / f) for f in files)


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def is_frozen(path) -> bool:
    """True when *path* lies inside a frozen root or is a frozen file. Work folder and runs are exempt."""
    rp = _resolve(path)
    for exempt in (WORK_FOLDER, RUNS_ROOT):
        if _under(rp, _resolve(exempt)):
            return False
    if rp in frozen_files():
        return True
    return any(_under(rp, root) for root in frozen_roots())


def guard_write(path) -> Path:
    """Return the resolved path or raise :class:`FrozenArchiveError`."""
    rp = _resolve(path)
    if is_frozen(rp):
        raise FrozenArchiveError(f"refusing to write inside the frozen archive: {rp}")
    return rp


def out_path(base_dir, *parts, mkdir: bool = True) -> Path:
    """Validated output destination ``base_dir/parts``; parent directories are created."""
    rp = guard_write(Path(base_dir).joinpath(*parts))
    if mkdir:
        rp.parent.mkdir(parents=True, exist_ok=True)
    return rp


def _versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("numpy", "scipy", "sklearn", "pandas", "matplotlib", "torch"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - optional dependency
            out[mod] = None
    return out


def _git_revision() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=PROJECT_ROOT, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def new_run_dir(name: str, dataset: str | None = None, extra: dict | None = None) -> Path:
    """Create ``outputs/runs/<name>_<timestamp>[/<dataset>]`` with a ``manifest.json`` at the run root."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = RUNS_ROOT / f"{name}_{stamp}"
    n = 1
    while base.exists():
        base = RUNS_ROOT / f"{name}_{stamp}_{n}"
        n += 1
    run = base / dataset if dataset else base
    run.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 2, "name": name, "dataset": dataset,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv, "cwd": str(Path.cwd()), "git_revision": _git_revision(),
        "environment": _versions(), "frozen_inventory": str(INVENTORY_FILE) if INVENTORY_FILE.exists() else None,
    }
    if extra:
        manifest.update(extra)
    (base / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    return run


def default_out_dir(name: str, out_dir=None, dataset: str | None = None) -> Path:
    """``--out-dir`` helper: an explicit directory is validated, otherwise a new run directory is created."""
    if out_dir is not None:
        rp = guard_write(out_dir)
        rp.mkdir(parents=True, exist_ok=True)
        return rp
    return new_run_dir(name, dataset)


def sha256_file(path, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with builtins.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inventory(inventory_file=None) -> dict:
    """Recompute the inventory hashes; return ``{"n", "changed", "missing", "ok"}``."""
    inv_path = Path(inventory_file) if inventory_file else INVENTORY_FILE
    inv = json.loads(Path(inv_path).read_text(encoding="utf-8"))
    root = Path(inv.get("root", PROJECT_ROOT))
    changed, missing = [], []
    for row in inv["files"]:
        p = root / row["path"]
        if not p.exists():
            missing.append(row["path"])
        elif sha256_file(p) != row["sha256"]:
            changed.append(row["path"])
    return {"n": len(inv["files"]), "changed": changed, "missing": missing,
            "ok": not changed and not missing, "checked_utc": datetime.now(timezone.utc).isoformat()}


# ---------------------------------------------------------------------------
# Runtime guard (safety net; the explicit out_path() is the primary route)
# ---------------------------------------------------------------------------
_ORIGINAL: dict = {}
_WRITE_MODE_CHARS = set("wax+")


def _refuse(target, what: str):
    if isinstance(target, (str, bytes, os.PathLike)):
        t = os.fsdecode(target) if isinstance(target, bytes) else target
        if is_frozen(t):
            raise FrozenArchiveError(f"{what} refused on a frozen archive path: {_resolve(t)}")


def _guarded_open(file, mode="r", *args, **kwargs):
    if isinstance(mode, str) and _WRITE_MODE_CHARS.intersection(mode):
        _refuse(file, f"open(mode={mode!r})")
    return _ORIGINAL["open"](file, mode, *args, **kwargs)


def _guard_dst(fn_name, module, dst_index=1, new_dir_only=False):
    original = getattr(module, fn_name)

    def wrapper(*args, **kwargs):
        target = args[dst_index] if len(args) > dst_index else kwargs.get("dst", kwargs.get("path"))
        if target is not None:
            if new_dir_only:
                if not Path(os.fsdecode(target) if isinstance(target, bytes) else target).exists():
                    _refuse(target, fn_name)
            else:
                _refuse(target, fn_name)
        return original(*args, **kwargs)

    wrapper.__wrapped__ = original
    _ORIGINAL[f"{module.__name__}.{fn_name}"] = original
    setattr(module, fn_name, wrapper)


def enable_runtime_guard() -> None:
    if _ORIGINAL:
        return
    _ORIGINAL["open"] = builtins.open
    builtins.open = _guarded_open
    io.open = _guarded_open
    for name in ("remove", "unlink", "rmdir"):
        _guard_dst(name, os, dst_index=0)
    _guard_dst("mkdir", os, dst_index=0, new_dir_only=True)
    for name in ("replace", "rename"):
        _guard_dst(name, os, dst_index=1)
    for name in ("copyfile", "copy", "copy2", "move"):
        _guard_dst(name, shutil, dst_index=1)
    _guard_dst("rmtree", shutil, dst_index=0)
    try:  # matplotlib is optional
        import matplotlib.figure as _mfig
        orig_savefig = _mfig.Figure.savefig

        def savefig(self, fname, *a, **k):
            _refuse(fname, "Figure.savefig")
            return orig_savefig(self, fname, *a, **k)

        savefig.__wrapped__ = orig_savefig
        _ORIGINAL["matplotlib.figure.Figure.savefig"] = orig_savefig
        _mfig.Figure.savefig = savefig
    except Exception:  # noqa: BLE001
        pass


enable_runtime_guard()
