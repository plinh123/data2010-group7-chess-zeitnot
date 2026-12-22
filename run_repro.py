#!/usr/bin/env python3
"""
Phase 5 - Task #24 (Python): End-to-End Reproducibility Runner & Artifact Verifier.

Cross-platform Python pipeline orchestrator that:
  1. Loads random_seed (default 2010) from config/config.yaml and checks installed
     packages against requirements.txt.
  2. Executes Phase 2 -> Phase 3 -> Phase 4 -> Phase 5 Python modules in exact
     dependency order via `sys.executable -m <module>`, failing fast on errors.
  3. Verifies every expected output in data/processed/, reports/tables/, and
     reports/figures/ exists and is non-empty, recording file sizes, runtimes,
     and SHA-256 checksums to reports/tables/reproducibility_manifest.csv.

Examples (run from repo root):
    python run_repro.py --from-phase 2
    python run_repro.py --from-phase 5
    python run_repro.py --phases 2 3 5
    python run_repro.py --verify-only
    python run_repro.py --from-phase 2 --strict
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_REQUIREMENTS = PROJECT_ROOT / "requirements.txt"
DEFAULT_MANIFEST = PROJECT_ROOT / "reports" / "tables" / "reproducibility_manifest.csv"


@dataclass(frozen=True)
class PipelineStep:
    phase: int
    task_id: str
    module: str
    expected_outputs: tuple[str, ...]

    @property
    def script_path(self) -> Path:
        return PROJECT_ROOT.joinpath(*self.module.split(".")).with_suffix(".py")


PIPELINE_STEPS: tuple[PipelineStep, ...] = (
    # Phase 2: Cleaning & Null Handling
    PipelineStep(
        phase=2,
        task_id="Task #7-11",
        module="src.phase2_cleaning_py.01_audit_clean",
        expected_outputs=(
            "data/interim/moves_clean.parquet",
            "reports/tables/cleaning_audit.csv",
        ),
    ),
    PipelineStep(
        phase=2,
        task_id="Task #12",
        module="src.phase2_cleaning_py.02_handle_nulls",
        expected_outputs=(
            "data/processed/moves_nulls_handled.parquet",
            "reports/tables/null_handling_audit.csv",
        ),
    ),
    # Phase 3: Statistical Inference
    PipelineStep(
        phase=3,
        task_id="Task #14",
        module="src.phase3_inference_py.00_prep_inference_panels",
        expected_outputs=(
            "data/processed/survival_first_blunder.parquet",
            "data/processed/paired_blunder_times.parquet",
            "reports/tables/track3_descriptive_stats.csv",
        ),
    ),
    PipelineStep(
        phase=3,
        task_id="Task #15",
        module="src.phase3_inference_py.01_mixed_effects",
        expected_outputs=(
            "reports/tables/mixed_effects_results.csv",
            "reports/tables/mixed_effects_diagnostics.csv",
            "reports/figures/fig_defensive_asymmetry_zeitnot.png",
            "reports/figures/fig_mixed_effects_qq.png",
        ),
    ),
    PipelineStep(
        phase=3,
        task_id="Task #16",
        module="src.phase3_inference_py.02_cox_survival",
        expected_outputs=(
            "reports/tables/cox_results.csv",
            "reports/tables/cox_ph_diagnostics.csv",
            "reports/figures/fig_km_tilt_survival.png",
            "reports/figures/fig_cox_forest_hr.png",
        ),
    ),
    PipelineStep(
        phase=3,
        task_id="Task #17",
        module="src.phase3_inference_py.03_paired_wilcoxon",
        expected_outputs=(
            "reports/tables/wilcoxon_blunder_timing.csv",
            "reports/figures/fig_blunder_timing_shift.png",
        ),
    ),
    # Phase 4: Supervised ML & Exact TreeSHAP (Tasks #18-#21)
    PipelineStep(
        phase=4,
        task_id="Task #18",
        module="src.phase4_ml_py.cv_utils",
        expected_outputs=("reports/tables/ml_feature_schema.csv",),
    ),
    PipelineStep(
        phase=4,
        task_id="Task #19",
        module="src.phase4_ml_py.01_rq1_regression",
        expected_outputs=(
            "reports/tables/rq1_regression_cv_metrics.csv",
            "reports/figures/fig_rq1_model_comparison.png",
            "reports/figures/fig_rq1_time_complexity_surface.png",
            "outputs/models/xgb_rq1_reg.joblib",
        ),
    ),
    PipelineStep(
        phase=4,
        task_id="Task #20",
        module="src.phase4_ml_py.02_rq2_classification",
        expected_outputs=(
            "reports/tables/rq2_classification_cv_metrics.csv",
            "reports/tables/rq2_threshold_tradeoff.csv",
            "reports/figures/fig_rq2_pr_roc_calibration.png",
            "outputs/models/xgb_rq2_rhythm.joblib",
            "outputs/models/xgb_rq2_full.joblib",
        ),
    ),
    PipelineStep(
        phase=4,
        task_id="Task #21",
        module="src.phase4_ml_py.03_shap_panic_threshold",
        expected_outputs=(
            "reports/tables/shap_global_importance.csv",
            "reports/tables/panic_clock_thresholds.csv",
            "reports/figures/fig_shap_summary_rq1_rq2.png",
            "reports/figures/fig_shap_panic_clock_curve.png",
            "reports/figures/fig_shap_interaction_clock_complexity.png",
        ),
    ),
    # Phase 5: Behavioral Pacing Archetypes & Resilience
    PipelineStep(
        phase=5,
        task_id="Task #22",
        module="src.phase5_clustering_py.01_pacing_archetypes",
        expected_outputs=(
            "data/processed/player_archetypes.parquet",
            "reports/tables/clustering_model_selection.csv",
            "reports/figures/fig_archetype_pacing_curves.png",
        ),
    ),
    PipelineStep(
        phase=5,
        task_id="Task #23",
        module="src.phase5_clustering_py.02_archetype_resilience",
        expected_outputs=(
            "reports/tables/archetype_resilience_profile.csv",
            "reports/figures/fig_archetype_resilience.png",
        ),
    ),
)


def load_random_seed(config_path: Path) -> int:
    """Read cross_validation.random_seed from config/config.yaml (default 2010)."""
    seed = 2010
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        seed = int(cfg.get("cross_validation", {}).get("random_seed", seed))
    return seed


def check_requirements(req_path: Path, strict: bool) -> list[str]:
    """Verify distributions listed in requirements.txt are installed in active Python."""
    if not req_path.exists():
        print(f"[WARN] Requirements file not found: {req_path}")
        return []

    missing: list[str] = []
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        pkg = re.split(r"[<>=!~;\[]", line, maxsplit=1)[0].strip()
        if not pkg:
            continue
        try:
            importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            missing.append(pkg)

    if missing:
        msg = f"Missing packages from {req_path.name}: {', '.join(missing)}"
        if strict:
            raise RuntimeError(msg)
        print(f"[WARN] {msg}")
    else:
        print(f"[OK]   All packages in {req_path.name} are installed.")
    return missing


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_prerequisites(selected_phases: set[int]) -> None:
    """Ensure the entry-point dataset for the first selected phase exists."""
    first_phase = min(selected_phases)
    if first_phase == 2:
        req = PROJECT_ROOT / "data" / "interim" / "raw_moves.parquet"
    else:
        req = PROJECT_ROOT / "data" / "processed" / "moves_nulls_handled.parquet"
    if not req.exists():
        raise FileNotFoundError(
            f"Required input dataset for Phase {first_phase} not found: {req}"
        )


def run_step(step: PipelineStep, seed: int) -> float:
    """Execute one Python module via sys.executable -m and return elapsed seconds."""
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    # Allow full OpenMP multithreading for Phase 4 GBDT/TreeSHAP; cap to 1 thread
    # for Phases 2/3/5 to ensure BLAS determinism and avoid Windows KMeans MKL warnings.
    if step.phase == 4:
        env.pop("OMP_NUM_THREADS", None)
        env.pop("OPENBLAS_NUM_THREADS", None)
    else:
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")

    cmd = [sys.executable, "-m", step.module]
    print(f"\n[RUN]  Phase {step.phase} ({step.task_id}): {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Step {step.module} failed with exit code {proc.returncode} after {elapsed:.2f}s"
        )
    print(f"[DONE] Phase {step.phase} ({step.task_id}) finished in {elapsed:.2f}s", flush=True)
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-phase",
        type=int,
        choices=[2, 3, 4, 5],
        default=2,
        help="Start execution at this phase through Phase 5 (default: 2).",
    )
    parser.add_argument(
        "--phases",
        type=int,
        nargs="+",
        choices=[2, 3, 4, 5],
        help="Optional explicit list of phases to run/verify (overrides --from-phase).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip executing modules; only verify artifacts and write SHA-256 manifest.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any package in requirements.txt or Phase 2-5 script is missing.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--requirements", type=Path, default=DEFAULT_REQUIREMENTS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    selected_phases = set(args.phases) if args.phases else set(range(args.from_phase, 6))
    seed = load_random_seed(args.config)
    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print(f"=== DATA2010 Group 7 Reproducibility Runner (seed={seed}) ===")
    print(f"Python:   {sys.executable} ({sys.version.split()[0]})")
    print(f"Phases:   {sorted(selected_phases)} | verify_only={args.verify_only} | strict={args.strict}")

    check_requirements(args.requirements, strict=args.strict)
    verify_prerequisites(selected_phases)

    manifest_rows: list[dict[str, object]] = []
    steps_to_process = [s for s in PIPELINE_STEPS if s.phase in selected_phases]

    for step in steps_to_process:
        if not step.script_path.exists():
            msg = f"Phase {step.phase} ({step.task_id}) script not found: {step.script_path.relative_to(PROJECT_ROOT)}"
            if args.strict:
                raise FileNotFoundError(msg)
            print(f"[SKIP] {msg}")
            for rel_out in step.expected_outputs:
                manifest_rows.append(
                    {
                        "run_utc": run_ts,
                        "seed": seed,
                        "phase": step.phase,
                        "task_id": step.task_id,
                        "module": step.module,
                        "step_status": "SKIPPED_NOT_PRESENT",
                        "runtime_sec": "",
                        "artifact_path": rel_out,
                        "exists": False,
                        "size_bytes": 0,
                        "sha256": "",
                    }
                )
            continue

        if args.verify_only:
            elapsed_str = ""
            status = "VERIFIED"
        else:
            elapsed = run_step(step, seed=seed)
            elapsed_str = f"{elapsed:.2f}"
            status = "EXECUTED"

        for rel_out in step.expected_outputs:
            out_path = PROJECT_ROOT / rel_out
            exists = out_path.exists()
            size_bytes = out_path.stat().st_size if exists else 0
            if not exists or size_bytes == 0:
                raise RuntimeError(
                    f"Artifact check failed for {step.module}: missing or empty file {rel_out}"
                )
            digest = sha256_file(out_path)
            manifest_rows.append(
                {
                    "run_utc": run_ts,
                    "seed": seed,
                    "phase": step.phase,
                    "task_id": step.task_id,
                    "module": step.module,
                    "step_status": status,
                    "runtime_sec": elapsed_str,
                    "artifact_path": rel_out,
                    "exists": True,
                    "size_bytes": size_bytes,
                    "sha256": digest,
                }
            )

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_utc",
        "seed",
        "phase",
        "task_id",
        "module",
        "step_status",
        "runtime_sec",
        "artifact_path",
        "exists",
        "size_bytes",
        "sha256",
    ]
    with open(args.manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    n_ok = sum(1 for r in manifest_rows if r["exists"])
    n_skip = sum(1 for r in manifest_rows if r["step_status"] == "SKIPPED_NOT_PRESENT")
    print(f"\n=== SUMMARY ===")
    print(f"Verified artifacts: {n_ok} | Skipped (unmerged modules): {n_skip}")
    print(f"Manifest saved:     {args.manifest}")


if __name__ == "__main__":
    main()
