"""Plan/execute a fresh pipeline with explicit inputs and no archive fallback.

``python src/reproduce.py all --plan`` runs nothing and writes no outputs.
The pinned research environment needs Python >=3.11 (tested: 3.13.5).
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from configs.paths import PROJECT_ROOT, data_root_for, dataset_env_key

DATASETS = ("car_hacking", "mirgu", "road")


def _v4_seeds():
    # Extract the shared literal without importing research modules or their write guard.
    tree = ast.parse((PROJECT_ROOT / "src/step3/constants.py").read_text(encoding="utf-8"))
    selected = [node for node in tree.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id in {"DEFAULT_SEEDS_V4", "ROAD_SEEDS_V4"}
        for target in node.targets)]
    values = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "seed constants", "exec"),
         {"__builtins__": {}}, values)
    return list(values["DEFAULT_SEEDS_V4"]), list(values["ROAD_SEEDS_V4"])


def _dataset_paths(items):
    values = {}
    for item in items:
        ds, sep, value = item.partition("=")
        if not sep or ds not in DATASETS or not value or ds in values:
            raise ValueError(f"Expected a unique DATASET=PATH for {DATASETS}: {item!r}")
        values[ds] = Path(value).expanduser().resolve()
    return values


def build_plan(dataset="all", run_dir=None, data_roots=None, python=None,
               parallel_seeds=False, rng_profile="reconstruction"):
    """Return a JSON-serializable plan without creating files or subprocesses."""
    if dataset not in (*DATASETS, "all"):
        raise ValueError(f"Unknown dataset: {dataset}")
    selected = list(DATASETS) if dataset == "all" else [dataset]
    root = Path(run_dir).expanduser().resolve() if run_dir is not None else (
        PROJECT_ROOT / "outputs/runs" /
        (datetime.now(timezone.utc).strftime("reproduce_%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]))
    seeds, road_seeds = _v4_seeds()
    roots = {ds: data_root_for(ds, (data_roots or {}).get(ds)) for ds in selected}
    env, stages = {}, []
    results = {ds: root / ds / "step3_v4/step3_results.json" for ds in selected}
    step2 = {ds: root / ds / "result_v4/step2_results.json" for ds in selected}

    def stage(name, script, args, requires=(), expects=()):
        stages.append({"name": name, "argv": [str(python or sys.executable), "-B",
                                              str(PROJECT_ROOT / script), *map(str, args)],
                       "requires": list(map(str, requires)), "expects": list(map(str, expects))})

    for ds in selected:
        ds_out = root / ds
        env[dataset_env_key(ds, "data")] = str(roots[ds])
        env[dataset_env_key(ds, "output")] = str(ds_out)
        common = ["--dataset", ds, "--data-root", roots[ds], "--output-root", ds_out]
        stage(f"{ds}/step0-1", "src/run.py", [*common, "--step", 0, 1])
        stage(f"{ds}/step2", "src/run.py",
              [*common, "--step", 2, "--v4", "--seeds", *seeds[:5],
               "--step2-run-dir", step2[ds].parent], expects=[step2[ds]])
        stage(f"{ds}/step3", "src/run.py",
              [*common, "--step", 3, "--v4", "--mode", "fresh", "--seeds",
               *(road_seeds if ds == "road" else seeds), "--rng-profile", rng_profile,
               "--run-dir", results[ds].parent, *(["--parallel-seeds"] if parallel_seeds else [])],
              expects=[results[ds]])
        # Single-knob references resolve through config.output_root/step3_v4.
        # The child environment binds that root to this run, including auxiliary scripts.
        stage(f"{ds}/interaction", "src/step3/run_knob_interaction.py",
              ["--dataset", ds, "--seeds", *seeds[:5], "--rng-profile", "legacy",
               "--out-dir", ds_out / "interaction"], requires=[results[ds]],
              expects=[ds_out / "interaction/knob_interaction_results.json"])

    result_args = [part for ds, path in results.items() for part in ("--results", f"{ds}={path}")]
    dr = root / "post/dr/diagonal_ratio_summary_v4.json"
    stage("post/dr", "src/step3/compute_v4_dr.py", [*result_args, "--out-dir", dr.parent],
          requires=results.values(), expects=[dr])
    skipped = []
    if dataset == "all":
        stage("post/selectivity", "src/step3/compute_knob_validation.py",
              ["--rng-profile", "legacy", "--out-dir", root / "post/selectivity"],
              expects=[root / "post/selectivity/knob_validation_metrics.json"])
        step2_args = [part for ds, path in step2.items() for part in ("--step2-results", f"{ds}={path}")]
        stage("post/v4-figures", "src/step3/gen_v4_paper_figures.py",
              [*result_args, *step2_args, "--dr-summary", dr, "--out-dir", root / "post/v4_figures"],
              requires=[*results.values(), *step2.values(), dr],
              expects=[root / "post/v4_figures/figure_inputs.json"])
        stage("post/manuscript-figures", "src/step3/paper_figures_2026_09.py",
              [*result_args, "--out-dir", root / "post/manuscript_figures"],
              requires=results.values(), expects=[root / "post/manuscript_figures/provenance.json"])
    else:
        skipped = ["Three-dataset figures/selectivity require an all-dataset run; no archived datasets are substituted."]
    return {"schema_version": 1, "mode": "fresh", "archive_fallback": False,
            "run_dir": str(root), "datasets": selected,
            "data_roots": {ds: str(p) for ds, p in roots.items()}, "environment": env,
            "results": {ds: str(p) for ds, p in results.items()},
            "step2_results": {ds: str(p) for ds, p in step2.items()},
            "stages": stages, "skipped": skipped}


def execute_plan(plan, run_command=None):
    """Execute fresh stages and save input/output receipts; preserve earlier runs."""
    from core.paths import guard_write
    run_command = run_command or subprocess.run
    root = guard_write(plan["run_dir"])
    if root.exists():
        raise FileExistsError(f"Use a new run directory; earlier results are preserved: {root}")
    for path in plan["data_roots"].values():
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {path}; configure --data-root DATASET=PATH")
    for stage in plan["stages"]:
        for name in (*stage["requires"], *stage["expects"]):
            if not Path(name).resolve().is_relative_to(root):
                raise ValueError(f"Generated inputs and outputs must stay inside this fresh run: {name}")
    root.mkdir(parents=True, exist_ok=False)
    (root / "command_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(plan["environment"])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    receipt = {"status": "RUNNING", "run_dir": str(root), "completed": [],
               "scope": "New experimental execution, not historical result equality certification"}

    def save():
        (root / "pipeline_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        for stage in plan["stages"]:
            for name in stage["requires"]:
                if not Path(name).is_file():
                    raise FileNotFoundError(f"Missing output from this run before {stage['name']}: {name}")
            print(f"[{stage['name']}]", flush=True)
            run_command(stage["argv"], cwd=PROJECT_ROOT, env=env, check=True)
            for name in stage["expects"]:
                if not Path(name).is_file():
                    raise FileNotFoundError(f"Stage {stage['name']} did not produce its declared output: {name}")
            receipt["completed"].append({"name": stage["name"], "outputs": {
                name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in stage["expects"]}})
            save()
    except Exception as exc:
        receipt.update(status="FAILED", failed_stage=stage["name"], error=str(exc))
        save()
        raise
    receipt["status"] = "COMPLETE"
    save()
    print(f"Pipeline outputs and input bindings: {root}")
    for note in plan["skipped"]:
        print(note)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--run-dir", type=Path, default=os.environ.get("FIDELITY_REPRODUCE_RUN_DIR"))
    parser.add_argument("--data-root", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--parallel-seeds", action="store_true", default=os.environ.get("PARALLEL_SEEDS") == "1")
    parser.add_argument("--rng-profile", default=os.environ.get("RNG_PROFILE", "reconstruction"))
    parser.add_argument("--plan", action="store_true", help="Print exact JSON commands; run nothing and write no outputs")
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.dataset, args.run_dir, _dataset_paths(args.data_root),
                          parallel_seeds=args.parallel_seeds, rng_profile=args.rng_profile)
    except ValueError as exc:
        parser.error(str(exc))
    if args.plan:
        print(json.dumps(plan, indent=2))
    else:
        execute_plan(plan)


if __name__ == "__main__":
    main()
