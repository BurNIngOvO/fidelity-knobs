"""Portable roots and fresh pipeline input routing; no detector fits or model loads."""
import builtins
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import reproduce
from configs.paths import data_root_for, output_root_for, dataset_env_key


def options(argv, option):
    return [argv[i + 1] for i, value in enumerate(argv[:-1]) if value == option]


@pytest.mark.parametrize("dataset,cls_name", [
    ("car_hacking", "CarHackingConfig"), ("mirgu", "MirguConfig"), ("road", "RoadConfig")])
def test_portable_roots_and_override_precedence(dataset, cls_name, tmp_path, monkeypatch):
    cls = getattr(importlib.import_module(f"configs.{dataset}"), cls_name)
    for kind in ("data", "output"):
        monkeypatch.delenv(dataset_env_key(dataset, kind), raising=False)
    monkeypatch.delenv("FIDELITY_DATA_DIR", raising=False)
    assert cls().data_root == PROJECT / "data" / dataset
    assert cls().output_root == PROJECT / "outputs" / dataset
    monkeypatch.setenv("FIDELITY_DATA_DIR", str(tmp_path / "corpora"))
    assert cls().data_root == tmp_path / "corpora" / dataset
    monkeypatch.setenv(dataset_env_key(dataset, "data"), str(tmp_path / "env data"))
    monkeypatch.setenv(dataset_env_key(dataset, "output"), str(tmp_path / "env out"))
    assert cls().data_root == tmp_path / "env data"
    assert cls().output_root == tmp_path / "env out"
    cfg = cls(data_root=tmp_path / "cli data", output_root=tmp_path / "cli out")
    assert cfg.data_root == tmp_path / "cli data"
    assert cfg.output_root == tmp_path / "cli out"


def test_plan_binds_every_downstream_input_to_this_run(tmp_path):
    root = tmp_path / "fresh pipeline"
    plan = reproduce.build_plan(run_dir=root, parallel_seeds=True)
    assert not root.exists()
    assert plan["archive_fallback"] is False
    for stage in plan["stages"]:
        assert all(Path(p).is_relative_to(root) for p in stage["requires"] + stage["expects"])
        if stage["name"].endswith("/step3"):
            ds = stage["name"].split("/")[0]
            assert options(stage["argv"], "--run-dir") == [str(Path(plan["results"][ds]).parent)]
            assert "--parallel-seeds" in stage["argv"]
        if stage["name"] in {"post/dr", "post/v4-figures", "post/manuscript-figures"}:
            assert dict(item.split("=", 1) for item in options(stage["argv"], "--results")) == plan["results"]
        if stage["name"] == "post/v4-figures":
            assert dict(item.split("=", 1) for item in options(stage["argv"], "--step2-results")) == plan["step2_results"]
            assert options(stage["argv"], "--dr-summary") == [str(root / "post/dr/diagonal_ratio_summary_v4.json")]
    for ds in reproduce.DATASETS:
        assert plan["environment"][dataset_env_key(ds, "output")] == str(root / ds)


def test_single_dataset_never_substitutes_old_datasets(tmp_path):
    plan = reproduce.build_plan("road", run_dir=tmp_path / "road run")
    assert set(plan["results"]) == {"road"}
    assert plan["skipped"]
    assert all(stage["name"] not in {"post/v4-figures", "post/manuscript-figures"}
               for stage in plan["stages"])
    assert all(value.startswith("road=") for stage in plan["stages"]
               for value in options(stage["argv"], "--results"))


def test_execute_plan_sentinels_and_output_receipts(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    plan = reproduce.build_plan(run_dir=tmp_path / "new run",
                                data_roots={ds: corpus for ds in reproduce.DATASETS})
    called = []

    def fake_producer(argv, *, cwd, env, check):
        stage = next(s for s in plan["stages"] if s["argv"] == argv)
        # The executor's real file hand-off and argv paths are exercised; training is replaced.
        for name in stage["requires"]:
            assert json.loads(Path(name).read_text())["origin"] == "THIS_RUN"
        for option in ("--results", "--step2-results"):
            for item in options(argv, option):
                assert json.loads(Path(item.split("=", 1)[1]).read_text())["origin"] == "THIS_RUN"
        for item in options(argv, "--dr-summary"):
            assert json.loads(Path(item).read_text())["origin"] == "THIS_RUN"
        for name in stage["expects"]:
            path = Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"origin": "THIS_RUN", "stage": stage["name"]}))
        called.append(stage["name"])

    receipt = reproduce.execute_plan(plan, run_command=fake_producer)
    assert receipt["status"] == "COMPLETE"
    assert called == [stage["name"] for stage in plan["stages"]]
    assert all(row["outputs"] or row["name"].endswith("/step0-1") for row in receipt["completed"])
    with pytest.raises(FileExistsError, match="earlier results are preserved"):
        reproduce.execute_plan(plan, run_command=fake_producer)


def test_missing_new_output_stops_before_postprocessing(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    plan = reproduce.build_plan("road", tmp_path / "new run", {"road": corpus})
    called = []
    with pytest.raises(FileNotFoundError, match="declared output"):
        reproduce.execute_plan(plan, run_command=lambda argv, **kwargs: called.append(argv))
    assert len(called) == 2  # Step 2 failed its output contract; no Step 3 or post stage ran.
    assert json.loads((Path(plan["run_dir"]) / "pipeline_manifest.json").read_text())["status"] == "FAILED"


def test_shell_plan_matches_python_entrypoint_and_writes_nothing(tmp_path):
    bash = shutil.which("bash")
    git = shutil.which("git")
    if git:
        candidate = Path(git).parent.parent / "bin/bash.exe"
        if candidate.is_file():
            bash = str(candidate)
    if not bash:
        pytest.skip("Bash unavailable; pure Python command plan tests still run")
    root = tmp_path / "uncreated plan"
    env = os.environ.copy()
    env["PYTHON"] = sys.executable.replace("\\", "/")
    command = [bash, str(PROJECT / "reproduce.sh"), "all", "--plan", "--run-dir", str(root)]
    completed = subprocess.run(command, cwd=PROJECT, env=env, text=True, capture_output=True, check=True)
    plan = json.loads(completed.stdout)
    assert plan["results"] == reproduce.build_plan(run_dir=root)["results"]
    assert not root.exists()


def test_unified_cli_passes_portable_paths_and_step2_destination(tmp_path, monkeypatch):
    import run
    import step2.main
    seen = {}
    monkeypatch.setattr(step2.main, "run_step2", lambda cfg, **kw: seen.update(cfg=cfg, **kw))
    monkeypatch.setattr(sys, "argv", ["run.py", "--dataset", "road", "--step", "2",
                        "--data-root", str(tmp_path / "raw"), "--output-root", str(tmp_path / "out"),
                        "--step2-run-dir", str(tmp_path / "step2")])
    run.main()
    assert seen["cfg"].data_root == tmp_path / "raw"
    assert seen["cfg"].output_root == tmp_path / "out"
    assert seen["out_dir"] == tmp_path / "step2"


def test_explicit_figures_read_only_supplied_step2_step3_and_dr(tmp_path, monkeypatch):
    from step3 import gen_v4_paper_figures as figs
    from step3 import data_utils
    results, step2 = {}, {}
    for ds in reproduce.DATASETS:
        results[ds] = tmp_path / f"new_{ds}.json"
        results[ds].write_text(json.dumps({"origin": "NEW_STEP3"}))
        step2[ds] = tmp_path / f"step2_{ds}.json"
        step2[ds].write_text(json.dumps({"results": {}}))
    dr = tmp_path / "new_dr.json"
    dr.write_text(json.dumps({"dr_with_ci": {}, "aggregate_dr": {}}))
    old = tmp_path / "old archive"
    old.mkdir()
    (old / "step3_results.json").write_text(json.dumps({"origin": "OLD_ARCHIVE"}))
    monkeypatch.setattr(data_utils, "DATASET_DIRS_V4", {ds: old for ds in reproduce.DATASETS})
    loaded = []
    real_open = builtins.open

    def traced_open(path, *args, **kwargs):
        assert Path(path) != old / "step3_results.json"
        loaded.append(Path(path).resolve())
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(figs, "open", traced_open, raising=False)
    monkeypatch.setattr(data_utils, "open", traced_open, raising=False)

    def curves(all_data, **kwargs):
        assert set(all_data) == set(reproduce.DATASETS)
        assert all(value["origin"] == "NEW_STEP3" for value in all_data.values())
        return {}

    monkeypatch.setattr(figs, "extract_curves", curves)
    monkeypatch.setattr(figs, "extract_per_attack_curves", lambda *a, **kw: {})
    monkeypatch.setattr(figs, "near_random_map", lambda *a, **kw: {})
    # Keep figure 7/8's real JSON reads; skip layout work for unrelated builders.
    for name in ("fig1_cross_dataset_heatmap", "fig2_feature_masking", "fig3_payload_spectrum",
                 "fig4_category_confound", "fig5_k2_frequency", "fig6_road_paradox", "fig9_key_findings",
                 "figS1_full_curves", "figS2_full_curves_mirgu", "figS3_full_curves_road", "figS4_baseline_auc0_table"):
        monkeypatch.setattr(figs, name, lambda *a, **kw: None)
    monkeypatch.setattr(figs, "save_pub", lambda *a, **kw: None)
    figs.main(tmp_path / "figures", results=results, step2_results=step2, dr_summary=dr)
    assert set(loaded) == {*(p.resolve() for p in results.values()), *(p.resolve() for p in step2.values()), dr.resolve()}
    manifest = json.loads((tmp_path / "figures/figure_inputs.json").read_text())
    assert manifest["archive_fallback"] is False
    assert len(manifest["inputs"]) == 7
    figs.plt.close("all")


def test_explicit_figures_reject_partial_or_missing_inputs_before_fallback(tmp_path, monkeypatch):
    from step3 import gen_v4_paper_figures as figs
    monkeypatch.setattr(figs, "load_all_results", lambda **kw: pytest.fail("No fallback read is allowed"))
    with pytest.raises(ValueError, match="archive fallback is disabled"):
        figs.main(tmp_path / "out", results={"road": tmp_path / "missing.json"})
    all_missing = {ds: tmp_path / f"{ds}.json" for ds in reproduce.DATASETS}
    with pytest.raises(FileNotFoundError, match="Explicit figure input"):
        figs.main(tmp_path / "out", results=all_missing, step2_results=all_missing, dr_summary=tmp_path / "dr.json")
    assert not (tmp_path / "out").exists()


def test_manuscript_figures_reject_partial_explicit_inputs_before_archive_read(tmp_path, monkeypatch):
    from step3 import paper_figures_2026_09 as figs
    monkeypatch.setattr(figs, "default_inputs", lambda: pytest.fail("Explicit mode must not read archive defaults"))
    with pytest.raises(ValueError, match="archive fallback is disabled"):
        figs.main(tmp_path / "out", inputs={"road": tmp_path / "new.json"})
    all_missing = {ds: tmp_path / f"{ds}.json" for ds in reproduce.DATASETS}
    with pytest.raises(FileNotFoundError, match="figure input not found"):
        figs.main(tmp_path / "out", inputs=all_missing)
    assert not (tmp_path / "out").exists()


def test_parallel_child_failure_preserves_evidence_and_never_merges(tmp_path, monkeypatch):
    import run
    from step3 import main as step3_main, checkpoint, plots
    output = tmp_path / "parallel failure"
    waited = []

    class FakeChild:
        def __init__(self, argv, stdout, stderr):
            self.seed = int(options(argv, "--_cp-seed")[0])
            self.returncode = None
            stdout.write(f"seed {self.seed}: synthetic child log\n")
            (output / f"step3_checkpoint_seed{self.seed}.jsonl").write_text("synthetic partial evidence\n")

        def wait(self):
            waited.append(self.seed)
            self.returncode = 7 if self.seed == 2 else 0
            return self.returncode

    monkeypatch.setattr(run.subprocess, "Popen", FakeChild)
    monkeypatch.setattr(checkpoint, "merge_seed_checkpoint_files", lambda *a, **kw: pytest.fail("Must not merge failed children"))
    monkeypatch.setattr(step3_main, "run_step3", lambda *a, **kw: pytest.fail("Must not assemble or fit after child failure"))
    monkeypatch.setattr(plots, "generate_all_plots", lambda *a, **kw: pytest.fail("Must not plot failed children"))
    monkeypatch.setattr(sys, "argv", ["run.py", "--dataset", "road", "--step", "3",
                        "--parallel-seeds", "--seeds", "1", "2", "--run-dir", str(output),
                        "--data-root", str(tmp_path / "data"), "--output-root", str(tmp_path / "out")])
    with pytest.raises(RuntimeError, match="no merge or assembly performed"):
        run.main()
    assert waited == [1, 2]
    receipt = json.loads((output / "parallel_failure.json").read_text())
    assert receipt["status"] == "FAILED" and receipt["failed_seeds"] == {"2": 7}
    assert receipt["merge_performed"] is False and receipt["assembly_performed"] is False
    assert all((output / f"logs/seed_{seed}.log").read_text() for seed in [1, 2])
    assert all((output / f"step3_checkpoint_seed{seed}.jsonl").read_text() for seed in [1, 2])
    assert not (output / "step3_checkpoint.jsonl").exists()
    assert not (output / "step3_results.json").exists()
