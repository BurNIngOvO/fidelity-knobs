"""
Unified runner for the CAN bus dataset evaluation pipeline.

Usage:
    python src/run.py --dataset car_hacking --step 0
    python src/run.py --dataset car_hacking --step 1
    python src/run.py --dataset car_hacking --step 2
    python src/run.py --dataset car_hacking --step 3
    python src/run.py --dataset mirgu --step 0 1 2
    python src/run.py --dataset road --step 3 --knobs 1 4 --levels 0.0 0.5 1.0
    python src/run.py --dataset mirgu --step 3 --v4 --parallel-seeds

Recommended invocation (Windows, conda):
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/run.py --dataset car_hacking --step 3

Code audit 2026-09-24 (plan v2 Phases 1.3-1.4):
  * Step 3 never writes into the archived outputs/<ds>/step3_v4 folder. Every run writes to
    --run-dir (default: a new outputs/runs/step3_v4_<timestamp>/<dataset>/ with manifest.json).
  * --mode fresh    (default) computes every requested cell; no checkpoint reuse.
                    --compare-to <checkpoint|dir> diffs each computed cell against a reference
                    (e.g. the archived checkpoint) -> replay_report.json in the run dir.
    --mode resume   reuses rows from --resume-from <run dir|checkpoint> (never the archive
                    implicitly) and computes the rest.
    --mode assemble no fits: assembles step3_results.json from --resume-from (default: the
                    archived checkpoint, read-only) into the run dir.
  * Seeds default to the dataset-aware lists in step3/constants.py in every mode
    (ten seeds for Car-Hacking/MIRGU, five for ROAD under --v4).
"""

import argparse
import subprocess
import sys
import time as time_module
from pathlib import Path

# Add src/ to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.paths  # noqa: E402,F401  (frozen-archive write guard)


def get_config(dataset_name, data_root=None, output_root=None):
    """Instantiate the config for a dataset name."""
    if dataset_name == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        return CarHackingConfig(data_root=data_root, output_root=output_root)
    elif dataset_name == "mirgu":
        from configs.mirgu import MirguConfig
        return MirguConfig(data_root=data_root, output_root=output_root)
    elif dataset_name == "road":
        from configs.road import RoadConfig
        return RoadConfig(data_root=data_root, output_root=output_root)
    else:
        print(f"ERROR: Unknown dataset '{dataset_name}'")
        print("Available: car_hacking, mirgu, road")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="CAN bus dataset evaluation pipeline")
    parser.add_argument("--dataset", "-d", required=True,
                        choices=["car_hacking", "mirgu", "road"],
                        help="Dataset to process")
    parser.add_argument("--step", "-s", nargs='+', type=int, required=True,
                        choices=[0, 1, 2, 3],
                        help="Step(s) to run (0=repo discovery, 1=examination, "
                             "2=IDS baselines, 3=ablation)")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Dataset directory (default: FIDELITY_<DATASET>_DATA_ROOT or data/<dataset>)")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Dataset output root for Steps 0-1 and auxiliary paths")
    parser.add_argument("--step2-run-dir", type=Path, default=None,
                        help="Explicit Step 2 result directory; use with --run-dir for a complete pipeline")
    # Step 3 arguments
    parser.add_argument("--knobs", nargs='+', type=int, default=None,
                        help="Step 3: knob IDs to ablate (default: all applicable)")
    parser.add_argument("--levels", nargs='+', type=float, default=None,
                        help="Step 3: degradation levels (default: 0.0 0.25 0.5 0.75 1.0)")
    parser.add_argument("--attack-subset", nargs='+', type=str, default=None,
                        help="Step 3: attack type names for ablation (default: representative subset)")
    parser.add_argument("--burst-threshold", type=int, default=None,
                        help="Burst detection threshold in microseconds (default: dataset-dependent)")
    parser.add_argument("--step2-output", type=str, default="step2",
                        help="Output subdirectory name for Step 2 (default: step2)")
    parser.add_argument("--seeds", nargs='+', type=int, default=None,
                        help="Random seeds for Steps 2 and 3 (default: step3/constants.py -- "
                             "DEFAULT_SEEDS, or under --v4 DEFAULT_SEEDS_V4 / ROAD_SEEDS_V4)")
    parser.add_argument("--v4", action="store_true", default=False,
                        help="v4 baselines: include hybrid feature-group ablation variants "
                             "(hybrid_timing, hybrid_frequency, hybrid_payload). "
                             "Step 2 -> result_v4 layout; Step 3 -> ten probes.")
    parser.add_argument("--parallel-seeds", action="store_true", default=False,
                        help="Step 3: run each seed in a separate subprocess for parallelism. "
                             "After all seeds finish, merges the per-seed checkpoints, assembles "
                             "results and generates plots.")
    parser.add_argument("--mode", choices=["fresh", "resume", "assemble"], default="fresh",
                        help="Step 3 execution mode (see module docstring); default fresh")
    parser.add_argument("--run-dir", type=str, default=None,
                        help="Step 3 output folder (default: new outputs/runs/step3[_v4]_<ts>/<dataset>/)")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Step 3: run dir or checkpoint JSONL whose rows are reused (resume) "
                             "or assembled (assemble)")
    parser.add_argument("--compare-to", type=str, default=None,
                        help="Step 3 fresh mode: reference checkpoint (file or step3_v4 dir) to diff "
                             "every computed cell against -> replay_report.json")
    parser.add_argument("--rng-profile", type=str, default="current",
                        help="Step 3 operator RNG rule: current (default; round(level*10000)), legacy "
                             "(int(level*100)), reconstruction (per-cell archived rule with evidence, "
                             "configs/rng_reconstruction_2026-09.json) or a profile JSON path")
    parser.add_argument("--_cp-seed", type=int, default=None,
                        help=argparse.SUPPRESS)  # internal: per-seed checkpoint file

    args = parser.parse_args()

    config = get_config(args.dataset, data_root=args.data_root, output_root=args.output_root)

    # Dataset-specific defaults
    if args.dataset == "car_hacking":
        default_burst_us = 500  # Single-regime; high threshold shows the IAT mode
        primary_attack_for_payload = "RPM"  # Longest recording
        primary_benign_source = None  # Only one benign file
        max_benign_full = 999  # Only 1 benign file anyway
        max_benign_readiness = 999
    elif args.dataset == "mirgu":
        default_burst_us = 50  # Expected bimodal with valley ~50us
        primary_attack_for_payload = None  # Compute for all (different attack types)
        primary_benign_source = None  # Will use first benign file
        max_benign_full = 2  # Full timing+payload for 2 benign files (Day1 + Day2)
        max_benign_readiness = 4  # Readiness checks for 4 benign files
    elif args.dataset == "road":
        default_burst_us = 50  # ROAD expected bimodal with ~50us valley
        primary_attack_for_payload = None  # Compute for all
        primary_benign_source = None  # Use first ambient file
        max_benign_full = 3  # Full analysis for 3 ambient files (short+long+extended)
        max_benign_readiness = 6  # Readiness for 6 ambient files
    else:
        default_burst_us = 500
        primary_attack_for_payload = None
        primary_benign_source = None
        max_benign_full = 999
        max_benign_readiness = 999

    burst_us = args.burst_threshold if args.burst_threshold is not None else default_burst_us

    for step in sorted(args.step):
        if step == 0:
            from core.step0 import run_step0
            run_step0(config)
        elif step == 1:
            from core.step1 import run_step1
            run_step1(config,
                      primary_benign_source=primary_benign_source,
                      primary_attack_for_payload=primary_attack_for_payload,
                      burst_threshold_us=burst_us,
                      max_benign_full=max_benign_full,
                      max_benign_readiness=max_benign_readiness)
        elif step == 2:
            from step2.main import run_step2
            from step3.main import resolve_seeds
            subdir = args.step2_output
            if args.v4 and subdir == "step2":
                subdir = "result_v4"
            # Historical default for Step 2 under --v4 was the first five v4 seeds.
            step2_seeds = args.seeds if args.seeds is not None else (
                resolve_seeds(config, args.v4, None)[:5] if args.v4 else None)
            run_step2(config, output_subdir=subdir, seeds=step2_seeds, v4=args.v4,
                      out_dir=args.step2_run_dir)
        elif step == 3:
            from core.paths import new_run_dir, guard_write, out_path
            from step3.main import run_step3, resolve_seeds
            from step3.plots import generate_all_plots
            from step3.checkpoint import merge_seed_checkpoint_files

            all_seeds = resolve_seeds(config, args.v4, args.seeds)

            # One run folder for the whole invocation (parent + children share it).
            if args.run_dir:
                run_dir = guard_write(args.run_dir)
                run_dir.mkdir(parents=True, exist_ok=True)
            else:
                run_dir = new_run_dir("step3_v4" if args.v4 else "step3", dataset=config.name)

            if args.parallel_seeds and len(all_seeds) > 1 and args.mode != "assemble":
                if args.mode == "fresh" and any(p.stat().st_size for p in run_dir.glob("step3_checkpoint*.jsonl")):
                    raise ValueError("Fresh parallel execution requires a directory without existing checkpoints; "
                                     "use a new run directory or explicitly resume the original producer")
                # --- Parallel mode: one subprocess per seed, each writing its own
                # checkpoint file inside run_dir; the parent merges atomically. ---
                print(f"\n  Parallel-seeds mode: launching {len(all_seeds)} subprocesses...")
                python_exe = sys.executable
                base_cmd = [python_exe, str(Path(__file__).resolve()),
                            "--dataset", args.dataset, "--step", "3",
                            "--mode", args.mode, "--run-dir", str(run_dir),
                            "--data-root", str(config.data_root),
                            "--output-root", str(config.output_root),
                            "--rng-profile", args.rng_profile]
                if args.knobs:
                    base_cmd += ["--knobs"] + [str(k) for k in args.knobs]
                if args.levels:
                    base_cmd += ["--levels"] + [str(lv) for lv in args.levels]
                if args.attack_subset:
                    base_cmd += ["--attack-subset"] + args.attack_subset
                if args.v4:
                    base_cmd.append("--v4")
                if args.resume_from:
                    base_cmd += ["--resume-from", args.resume_from]
                if args.compare_to:
                    base_cmd += ["--compare-to", args.compare_to]

                procs = []
                log_files = []
                t_par_start = time_module.time()
                log_dir = run_dir / "logs"

                for seed in all_seeds:
                    cmd = base_cmd + ["--seeds", str(seed),
                                      "--_cp-seed", str(seed)]
                    print(f"    Launching seed={seed}")
                    log_path = out_path(log_dir, f"seed_{seed}.log")
                    lf = open(log_path, "w")
                    p = subprocess.Popen(cmd, stdout=lf,
                                         stderr=subprocess.STDOUT)
                    procs.append((seed, p))
                    log_files.append((seed, lf, log_path))

                # Wait for all subprocesses
                for seed, p in procs:
                    retcode = p.wait()
                    if retcode != 0:
                        print(f"  WARNING: seed={seed} exited with code "
                              f"{retcode}")
                    else:
                        print(f"    seed={seed} completed OK")

                # Close log files and report errors
                for seed, lf, log_path in log_files:
                    lf.close()
                    retcode = next(p.returncode for s, p in procs
                                   if s == seed)
                    if retcode != 0:
                        with open(log_path) as f:
                            lines = f.read().strip().split("\n")
                        print(f"  Last 20 lines from seed={seed} log:")
                        for line in lines[-20:]:
                            print(f"    {line}")
                    print(f"    Log: {log_path}")

                t_par_elapsed = time_module.time() - t_par_start
                print(f"\n  All seeds finished in {t_par_elapsed:.1f}s "
                      f"({t_par_elapsed/60:.1f} min)")

                failures = {seed: p.returncode for seed, p in procs if p.returncode != 0}
                if failures:
                    import json
                    failure_path = out_path(run_dir, "parallel_failure.json")
                    failure_path.write_text(json.dumps({
                        "status": "FAILED", "failed_seeds": failures,
                        "merge_performed": False, "assembly_performed": False,
                        "logs": {str(seed): str(path) for seed, _, path in log_files},
                    }, indent=2) + "\n", encoding="utf-8")
                    raise RuntimeError(f"Parallel Step 3 failed for seeds {failures}; "
                                       "logs and partial checkpoints retained; no merge or assembly performed")

                # Merge per-seed checkpoint files into the run's main checkpoint
                # (validated as a batch; divergent rows abort before anything is written).
                merged = merge_seed_checkpoint_files(
                    run_dir / "step3_checkpoint.jsonl",
                    [run_dir / f"step3_checkpoint_seed{s}.jsonl" for s in all_seeds])
                print(f"  Merged {merged['n_merged']} records from "
                      f"{len(all_seeds)} seed files "
                      f"({merged['n_identical_skipped']} identical rows skipped)")

                # Assembly pass over the run's own rows (+ the resume source, if any)
                print("\n  Running assembly pass...")
                results = run_step3(config, knobs=args.knobs,
                                    levels=args.levels, seeds=all_seeds,
                                    attack_subset=args.attack_subset,
                                    v4=args.v4, mode="assemble",
                                    run_dir=run_dir, resume_from=args.resume_from)
            elif getattr(args, '_cp_seed', None) is not None:
                # --- Subprocess mode: write to a per-seed checkpoint inside run_dir ---
                results = run_step3(config, knobs=args.knobs,
                                    levels=args.levels, seeds=args.seeds,
                                    attack_subset=args.attack_subset,
                                    v4=args.v4,
                                    checkpoint_seed=args._cp_seed,
                                    mode=args.mode, run_dir=run_dir,
                                    resume_from=args.resume_from,
                                    compare_to=args.compare_to,
                                    rng_profile=args.rng_profile)
            else:
                # --- Sequential mode ---
                results = run_step3(config, knobs=args.knobs,
                                    levels=args.levels, seeds=all_seeds,
                                    attack_subset=args.attack_subset,
                                    v4=args.v4, mode=args.mode, run_dir=run_dir,
                                    resume_from=args.resume_from,
                                    compare_to=args.compare_to,
                                    rng_profile=args.rng_profile)

            if results:
                generate_all_plots(results, run_dir, config.display_name)


if __name__ == "__main__":
    main()
