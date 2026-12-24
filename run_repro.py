#!/usr/bin/env python3
"""
Phase 5 - Task #24 (Python): End-to-End Reproducibility Runner & Artifact Verifier.

Cross-platform Python pipeline orchestrator that:
  1. Loads random_seed (default 2010) from config/config.yaml and performs
     phase-aware dependency checks before execution.
  2. Executes Phase 2 -> Phase 3 -> Phase 4 -> Phase 5 Python modules in exact
     dependency order via `sys.executable -m <module>` with UTF-8 unbuffered I/O
     and deterministic seeding, failing fast on errors.
  3. Verifies every expected output in data/processed/, reports/tables/, and
     reports/figures/ exists and is non-empty (plus gitignored .joblib model
     binaries during execution), recording file sizes, runtimes, and SHA-256
     checksums to reports/tables/reproducibility_manifest.csv.
  4. Optionally invokes generate_report.py via --with-report to regenerate
     report.md and docs/DATA2010_Group7_Final_Report.pdf in one command.

Examples (run from repo root):
    python run_repro.py --from-phase 2
    python run_repro.py --from-phase 2 --with-report
    python run_repro.py --phases 4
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

MANIFEST_FIELDS = [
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

# Required PyPI distributions per executed phase (Phase 1 API/SQL deps are not
# required to reproduce Phases 2-5 from the archived raw/processed Parquet).
PHASE_REQUIRED_PACKAGES: dict[int, tuple[str, ...]] = {
    2: ("numpy", "pandas", "pyarrow"),
    3: ("numpy", "pandas", "pyarrow", "scipy", "statsmodels", "lifelines", "matplotlib", "seaborn", "PyYAML"),
    4: ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "xgboost", "lightgbm", "joblib", "matplotlib", "seaborn", "PyYAML"),
    5: ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "matplotlib", "seaborn", "PyYAML"),
}


@dataclass(frozen=True)
class PipelineStep:
    phase: int
    task_id: str
    module: str
    expected_outputs: tuple[str, ...]
    # Gitignored runtime artifacts (e.g. .joblib model bundles): strictly required
    # when executing the pipeline, optional during --verify-only on a fresh clone.
    runtime_outputs: tuple[str, ...] = ()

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
        ),
        runtime_outputs=("outputs/models/xgb_rq1_reg.joblib",),
    ),
    PipelineStep(
        phase=4,
        task_id="Task #20",
        module="src.phase4_ml_py.02_rq2_classification",
        expected_outputs=(
            "reports/tables/rq2_classification_cv_metrics.csv",
            "reports/tables/rq2_threshold_tradeoff.csv",
            "reports/figures/fig_rq2_pr_roc_calibration.png",
        ),
        runtime_outputs=(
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


def _configure_stdio() -> None:
    """Prevent UnicodeEncodeError on Windows cp1252 terminals."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_random_seed(config_path: Path) -> int:
    """Read cross_validation.random_seed from config/config.yaml (default 2010)."""
    seed = 2010
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        seed = int(cfg.get("cross_validation", {}).get("random_seed", seed))
    return seed


def _is_installed(pkg: str) -> bool:
    try:
        importlib.metadata.version(pkg)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def check_requirements(
    req_path: Path,
    selected_phases: set[int],
    verify_only: bool,
    strict: bool,
) -> list[str]:
    """Check phase-required packages (fail fast on execution) and audit requirements.txt."""
    # 1. Fail fast before executing phases if required packages are missing
    if not verify_only:
        needed: set[str] = set()
        for ph in selected_phases:
            needed.update(PHASE_REQUIRED_PACKAGES.get(ph, ()))
        missing_exec = sorted(p for p in needed if not _is_installed(p))
        if missing_exec:
            raise RuntimeError(
                f"Missing required packages for Phase(s) {sorted(selected_phases)} "
                f"in {sys.executable}: {', '.join(missing_exec)}\n"
                f"Install with: \"{sys.executable}\" -m pip install {' '.join(missing_exec)}"
            )
        print(f"[OK]   All packages required for Phase(s) {sorted(selected_phases)} are installed.")

    # 2. Full requirements.txt audit (only enforces in --strict mode)
    if not req_path.exists():
        print(f"[WARN] Requirements file not found: {req_path}")
        return []

    missing_all: list[str] = []
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        pkg = re.split(r"[<>=!~;\[]", line, maxsplit=1)[0].strip()
        if not pkg:
            continue
        if not _is_installed(pkg):
            missing_all.append(pkg)

    if missing_all:
        msg = f"Optional / Phase-1 packages from {req_path.name} not installed: {', '.join(missing_all)}"
        if strict:
            raise RuntimeError(msg)
        print(f"[INFO] {msg}")
    else:
        print(f"[OK]   All packages in {req_path.name} are installed.")
    return missing_all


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
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    # Cap OpenMP/BLAS threads to 1 for Phase 5 KMeans to guarantee determinism
    # and prevent Windows MKL warnings; allow native multithreading for Phases 2-4.
    if step.phase == 5:
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
    else:
        env.pop("OMP_NUM_THREADS", None)
        env.pop("OPENBLAS_NUM_THREADS", None)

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


def merge_and_write_manifest(
    manifest_path: Path,
    new_rows: list[dict[str, object]],
    selected_phases: set[int],
) -> list[dict[str, object]]:
    """Write full manifest on full runs; merge by phase on partial runs so other phases are preserved."""
    all_phases = {s.phase for s in PIPELINE_STEPS}
    merged: list[dict[str, object]] = []

    if selected_phases != all_phases and manifest_path.exists():
        with open(manifest_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    row_phase = int(row.get("phase", 0))
                except ValueError:
                    continue
                if row_phase not in selected_phases:
                    merged.append(row)

    merged.extend(new_rows)
    step_order = {s.module: i for i, s in enumerate(PIPELINE_STEPS)}
    merged.sort(
        key=lambda r: (
            int(r["phase"]),
            step_order.get(str(r["module"]), 999),
            str(r["artifact_path"]),
        )
    )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(merged)
    return merged


def main() -> None:
    _configure_stdio()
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
        "--with-report",
        action="store_true",
        help="Also run generate_report.py at the end to regenerate report.md and PDF.",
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
    print(
        f"Phases:   {sorted(selected_phases)} | verify_only={args.verify_only} "
        f"| with_report={args.with_report} | strict={args.strict}"
    )

    check_requirements(
        args.requirements,
        selected_phases=selected_phases,
        verify_only=args.verify_only,
        strict=args.strict,
    )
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

        # 1. Verify required Git-tracked deliverables
        for rel_out in step.expected_outputs:
            out_path = PROJECT_ROOT / rel_out
            exists = out_path.exists()
            size_bytes = out_path.stat().st_size if exists else 0
            if not exists or size_bytes == 0:
                raise RuntimeError(
                    f"Artifact check failed for {step.module}: missing or empty file {rel_out}"
                )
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
                    "sha256": sha256_file(out_path),
                }
            )

        # 2. Verify gitignored runtime artifacts (.joblib bundles): mandatory after execution,
        #    non-fatal during --verify-only on a fresh GitHub clone.
        for rel_out in step.runtime_outputs:
            out_path = PROJECT_ROOT / rel_out
            exists = out_path.exists() and out_path.stat().st_size > 0
            if not exists:
                if not args.verify_only:
                    raise RuntimeError(
                        f"Runtime artifact check failed for {step.module}: missing or empty {rel_out}"
                    )
                print(f"[INFO] Gitignored runtime model not present locally (run --phases {step.phase} to rebuild): {rel_out}")
                manifest_rows.append(
                    {
                        "run_utc": run_ts,
                        "seed": seed,
                        "phase": step.phase,
                        "task_id": step.task_id,
                        "module": step.module,
                        "step_status": "OPTIONAL_GITIGNORED",
                        "runtime_sec": elapsed_str,
                        "artifact_path": rel_out,
                        "exists": False,
                        "size_bytes": 0,
                        "sha256": "",
                    }
                )
            else:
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
                        "size_bytes": out_path.stat().st_size,
                        "sha256": sha256_file(out_path),
                    }
                )

    final_rows = merge_and_write_manifest(args.manifest, manifest_rows, selected_phases)

    n_ok = sum(1 for r in manifest_rows if str(r["exists"]).lower() == "true")
    n_opt = sum(1 for r in manifest_rows if r["step_status"] == "OPTIONAL_GITIGNORED")
    n_skip = sum(1 for r in manifest_rows if r["step_status"] == "SKIPPED_NOT_PRESENT")
    print("\n=== SUMMARY ===")
    print(
        f"Verified artifacts (this run): {n_ok} | Optional gitignored absent: {n_opt} "
        f"| Skipped: {n_skip} | Total manifest rows: {len(final_rows)}"
    )
    print(f"Manifest saved:     {args.manifest}")

    if args.with_report:
        report_script = PROJECT_ROOT / "generate_report.py"
        if not report_script.exists():
            raise FileNotFoundError(f"Report generator not found: {report_script}")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        print(f"\n[RUN]  Report Builder: {sys.executable} {report_script.name}", flush=True)
        proc = subprocess.run([sys.executable, str(report_script)], cwd=str(PROJECT_ROOT), env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"generate_report.py failed with exit code {proc.returncode}")


if __name__ == "__main__":
    main()
