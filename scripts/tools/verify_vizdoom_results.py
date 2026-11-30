#!/usr/bin/env python3
"""Zero-retraining CPU verification & aggregation of VizdoomTakeCover-v0 results.

Rebuilds every Track A (own-world) and Track B (imported public world / R5-R42)
headline statistic directly from raw per-episode JSON artifacts, checks recorded
checkpoint/protocol/input SHA-256 hashes on disk, asserts seed disjointness and
exact (round, seed) pairing, and emits a compact self-contained summary JSON
(`docs/data/vizdoom_verified_results.json`) that can also be independently
re-verified without the gitignored `artifacts/` directory via `--verify-summary`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SOLVE_THRESHOLD = 750.0
PAPER_TARGET_MEAN = 1092.0
PAPER_TARGET_SD = 556.0
EPISODE_CAP = 2100
DEFAULT_BOOTSTRAP_REPLICATES = 50_000
INCUMBENT_BOOTSTRAP_SEED = 74_000
R5_COLOR_BOOTSTRAP_SEED = 74_121
POOLED_W0_BOOTSTRAP_SEED = 74_300
R18_R42_BOOTSTRAP_SEED = 74_420
PER_ROUND_BOOTSTRAP_SEED_BASE = 75_000

TRACK_A_INCUMBENT_COHORTS: list[dict[str, Any]] = [
    {
        "cohort_id": "cohort1_30k",
        "label": "Cohort 1 (Pre-registered 30k)",
        "round": "Refined Incumbent",
        "report": "doom_refined_selected_test100.json",
    },
    {
        "cohort_id": "cohort2_40k",
        "label": "Cohort 2 (Round 2 40k)",
        "round": "R2",
        "report": "doom_round2_incumbent_paired_test100.json",
    },
    {
        "cohort_id": "cohort3_80k",
        "label": "Cohort 3 (Round 3 80k)",
        "round": "R3",
        "report": "doom_vision_round3_incumbent_paired_test100.json",
    },
    {
        "cohort_id": "cohort4_110k",
        "label": "Cohort 4 (Round 4 110k)",
        "round": "R4",
        "report": "doom_frozen_transfer_round4_incumbent_paired_test100.json",
    },
    {
        "cohort_id": "cohort5_270k",
        "label": "Cohort 5 (Round 17 270k)",
        "round": "R17",
        "report": "doom_frozen_transfer_round17_incumbent_paired_test100.json",
    },
]

TRACK_B_PRE_R18_W0_COHORTS: list[dict[str, Any]] = [
    {
        "round": 5,
        "cohort_id": "R05_diag_120k",
        "label": "R5 Diag (120k, skill=4/RGB24)",
        "report": "doom_reference_round5_error_capture100.json",
        "paired_selected_report": None,
    },
    {
        "round": 5,
        "cohort_id": "R05_paired_140k",
        "label": "R5 Paired (140k)",
        "report": "doom_reference_round5_supplied_paired_test100.json",
        "paired_selected_report": "doom_reference_round5_selected_test100.json",
    },
    {
        "round": 7,
        "cohort_id": "R07_paired_160k",
        "label": "R7 Paired (160k)",
        "report": "doom_reference_round7_paired_control_test100.json",
        "paired_selected_report": "doom_reference_round7_selected_test100.json",
    },
    {
        "round": 15,
        "cohort_id": "R15_paired_240k",
        "label": "R15 Paired (240k)",
        "report": "doom_reference_round15_test_control.json",
        "paired_selected_report": "doom_reference_round15_test_selected.json",
    },
    {
        "round": 16,
        "cohort_id": "R16_paired_250k",
        "label": "R16 Paired (250k)",
        "report": "doom_reference_round16_test_control.json",
        "paired_selected_report": "doom_reference_round16_test_selected.json",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_repo_path(raw_path: str, repo_root: Path) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    # Handle absolute WSL/Linux paths recorded under a different root prefix
    parts = p.parts
    for anchor in ("artifacts", "checkpoints", "docs", "scripts", "src", "tests"):
        if anchor in parts:
            idx = parts.index(anchor)
            candidate = repo_root.joinpath(*parts[idx:])
            if candidate.exists():
                return candidate
    return repo_root / raw_path


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_basic_stats(scores: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(scores, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot compute stats on empty array")
    mean = float(np.mean(arr))
    std_pop = float(np.std(arr, ddof=0))
    std_sample = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = float(std_sample / math.sqrt(n)) if n > 1 else 0.0
    timeouts = int(np.sum(arr >= EPISODE_CAP))
    return {
        "episodes": n,
        "mean": round(mean, 6),
        "std_population": round(std_pop, 6),
        "std_sample": round(std_sample, 6),
        "se": round(se, 6),
        "min": int(np.min(arr)),
        "median": float(np.median(arr)),
        "max": int(np.max(arr)),
        "timeouts": timeouts,
        "deaths": n - timeouts,
    }


def bootstrap_mean_ci(
    scores: np.ndarray,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = 12345,
) -> list[float]:
    arr = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = arr.size
    # Chunked to keep peak RAM tiny even at 50k x 3000
    chunk = 5000
    means = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, chunk):
        m = min(chunk, replicates - start)
        idx = rng.integers(0, n, size=(m, n))
        means[start : start + m] = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def stratified_bootstrap_mean_ci(
    cohort_arrays: list[np.ndarray],
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = 74_000,
) -> list[float]:
    rng = np.random.default_rng(seed)
    total_n = sum(int(a.size) for a in cohort_arrays)
    chunk = 5000
    means = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, chunk):
        m = min(chunk, replicates - start)
        totals = np.zeros(m, dtype=np.float64)
        for arr in cohort_arrays:
            a = np.asarray(arr, dtype=np.float64)
            n = a.size
            idx = rng.integers(0, n, size=(m, n))
            totals += a[idx].sum(axis=1)
        means[start : start + m] = totals / total_n
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def extract_episode_records(
    report: dict[str, Any],
    report_path: Path,
    expected_episodes: int | None = 100,
) -> tuple[list[int], np.ndarray, dict[str, Any]]:
    details = report.get("episodes_detail")
    if not isinstance(details, list) or not details:
        raise ValueError(f"{report_path}: missing non-empty episodes_detail")
    if expected_episodes is not None and len(details) != expected_episodes:
        raise ValueError(
            f"{report_path}: expected {expected_episodes} episodes, got {len(details)}"
        )
    seeds = [int(ep["seed"]) for ep in details]
    scores = np.array([int(round(ep["survival_steps"])) for ep in details], dtype=np.int64)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{report_path}: duplicate seeds inside single report")
    # Verify contiguous seed ordering
    expected_seeds = list(range(seeds[0], seeds[0] + len(seeds)))
    if seeds != expected_seeds:
        raise ValueError(f"{report_path}: non-contiguous seeds {seeds[:5]}..{seeds[-5:]}")
    stats = compute_basic_stats(scores)
    # Cross-check recomputed mean/std against recorded summary fields
    if "mean" in report and report["mean"] is not None:
        if not math.isclose(stats["mean"], float(report["mean"]), abs_tol=1e-6):
            raise AssertionError(
                f"{report_path}: recomputed mean {stats['mean']} != recorded {report['mean']}"
            )
    if "std" in report and report["std"] is not None:
        if not math.isclose(stats["std_population"], float(report["std"]), abs_tol=1e-4):
            raise AssertionError(
                f"{report_path}: recomputed std {stats['std_population']} != recorded {report['std']}"
            )
    return seeds, scores, stats


class HashAudit:
    """Tracks on-disk SHA-256 verification of checkpoints, reference inputs, and protocols."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self._cache: dict[Path, str] = {}
        self.verified: dict[str, str] = {}
        self.missing: dict[str, str] = {}
        self.mismatches: list[dict[str, str]] = []

    def check(self, label: str, path: Path, expected_sha256: str) -> None:
        if not expected_sha256:
            return
        if not path.exists():
            self.missing[label] = expected_sha256
            return
        resolved = path.resolve()
        actual = self._cache.get(resolved)
        if actual is None:
            actual = sha256_file(resolved)
            self._cache[resolved] = actual
        if actual != expected_sha256:
            self.mismatches.append(
                {
                    "label": label,
                    "path": str(path),
                    "expected": expected_sha256,
                    "actual": actual,
                }
            )
        else:
            self.verified[label] = actual

    def check_report_hashes(self, report: dict[str, Any], report_path: Path) -> None:
        ckpt_dir_raw = report.get("checkpoint_dir")
        ckpt_hashes = report.get("checkpoint_sha256")
        if isinstance(ckpt_hashes, dict) and ckpt_hashes:
            base_dir = (
                resolve_repo_path(ckpt_dir_raw, self.repo_root)
                if ckpt_dir_raw
                else self.repo_root / "checkpoints" / "VizdoomTakeCover-v0"
            )
            for fname, expected in ckpt_hashes.items():
                self.check(
                    f"checkpoint:{base_dir.name}/{fname}",
                    base_dir / fname,
                    str(expected),
                )

        proto = report.get("protocol")
        if isinstance(proto, dict):
            input_hashes = proto.get("input_sha256")
            if isinstance(input_hashes, dict):
                for raw_p, expected in input_hashes.items():
                    resolved = resolve_repo_path(raw_p, self.repo_root)
                    rel = (
                        str(resolved.relative_to(self.repo_root))
                        if resolved.is_relative_to(self.repo_root)
                        else raw_p
                    )
                    self.check(f"input:{rel}", resolved, str(expected))

            ctrl_prov = proto.get("controller_provenance")
            if isinstance(ctrl_prov, dict):
                ctrl_path_raw = ctrl_prov.get("controller")
                ctrl_sha = ctrl_prov.get("controller_sha256")
                if ctrl_path_raw and ctrl_sha and isinstance(ctrl_path_raw, str):
                    resolved = resolve_repo_path(ctrl_path_raw, self.repo_root)
                    rel = (
                        str(resolved.relative_to(self.repo_root))
                        if resolved.is_relative_to(self.repo_root)
                        else ctrl_path_raw
                    )
                    self.check(f"controller:{rel}", resolved, str(ctrl_sha))

    def summary(self) -> dict[str, Any]:
        return {
            "verified_unique_files": len(self.verified),
            "missing_files": len(self.missing),
            "mismatches": len(self.mismatches),
            "mismatch_details": self.mismatches,
            "missing_sample": sorted(self.missing.keys())[:10],
        }


def paired_comparison(
    seeds_a: list[int],
    scores_a: np.ndarray,
    seeds_b: list[int],
    scores_b: np.ndarray,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if seeds_a != seeds_b:
        raise AssertionError(
            f"Seed mismatch in paired comparison: {seeds_a[:3]} != {seeds_b[:3]}"
        )
    diff = scores_a.astype(np.float64) - scores_b.astype(np.float64)
    n = int(diff.size)
    mean_diff = float(np.mean(diff))
    std_pop = float(np.std(diff, ddof=0))
    std_sample = float(np.std(diff, ddof=1))
    se = float(std_sample / math.sqrt(n))
    ci = bootstrap_mean_ci(diff, replicates=bootstrap_replicates, seed=bootstrap_seed)
    excludes_zero = bool(ci[0] > 0.0 or ci[1] < 0.0)
    return {
        "episodes": n,
        "seed_start": seeds_a[0],
        "seed_end": seeds_a[-1],
        "mean_delta": round(mean_diff, 6),
        "std_population": round(std_pop, 6),
        "std_sample": round(std_sample, 6),
        "se": round(se, 6),
        "bootstrap95_ci": ci,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
        "excludes_zero": excludes_zero,
        "a_wins": int(np.sum(diff > 0)),
        "b_wins": int(np.sum(diff < 0)),
        "ties": int(np.sum(diff == 0)),
    }


def extract_r18_r42_validation_info(
    art_dir: Path,
    round_num: int,
    hash_audit: HashAudit,
    repo_root: Path,
) -> dict[str, Any]:
    val_files = sorted(
        p
        for p in art_dir.glob(f"doom_reference_round{round_num}_val_*.json")
        if not p.name.endswith(".partial.json")
    )
    candidates: dict[str, dict[str, Any]] = {}
    val_episodes: int | None = None
    val_seed_start: int | None = None
    for vf in val_files:
        tag = vf.name.replace(f"doom_reference_round{round_num}_val_", "").replace(".json", "")
        dv = load_json(vf)
        ed = dv.get("episodes_detail") or []
        if ed:
            scores = np.array([int(round(e["survival_steps"])) for e in ed], dtype=np.int64)
            mean_val = float(np.mean(scores))
            if val_episodes is None:
                val_episodes = len(ed)
                val_seed_start = int(ed[0]["seed"])
        else:
            mean_val = float(dv["mean"])
        candidates[tag] = {
            "mean": round(mean_val, 4),
            "episodes": len(ed) if ed else int(dv.get("episodes", 0)),
        }

    # Parse selection file to get exact selected tag & check hashes
    sel_tag: str | None = None
    sel_val_mean: float | None = None
    for sname in (
        f"doom_reference_round{round_num}_validation_selection.json",
        f"doom_reference_round{round_num}_frozen_selection.json",
    ):
        sp = art_dir / sname
        if not sp.exists():
            continue
        ds = load_json(sp)
        if "protocol" in ds and "protocol_sha256" in ds:
            proto_p = resolve_repo_path(ds["protocol"], repo_root)
            hash_audit.check(f"protocol:R{round_num}", proto_p, ds["protocol_sha256"])
        if "selected_controller" in ds and "selected_controller_sha256" in ds:
            cp = resolve_repo_path(ds["selected_controller"], repo_root)
            hash_audit.check(f"controller:R{round_num}_selected", cp, ds["selected_controller_sha256"])
        if isinstance(ds.get("validation_report_sha256"), dict):
            for rp, rsha in ds["validation_report_sha256"].items():
                hash_audit.check(f"val_report:R{round_num}:{Path(rp).name}", resolve_repo_path(rp, repo_root), rsha)

        if ds.get("selected_tag"):
            sel_tag = str(ds["selected_tag"]).removeprefix("val_")
        elif isinstance(ds.get("selected"), dict) and ds["selected"].get("name"):
            sel_tag = str(ds["selected"]["name"]).removeprefix("val_")
        elif isinstance(ds.get("selected_candidate"), str):
            sel_tag = str(ds["selected_candidate"]).removeprefix("val_")
        elif isinstance(ds.get("best_candidate"), dict) and ds["best_candidate"].get("name"):
            sel_tag = str(ds["best_candidate"]["name"]).removeprefix("val_")
        elif isinstance(ds.get("best_candidate"), str):
            sel_tag = str(ds["best_candidate"]).removeprefix("val_")

        if ds.get("selected_validation_mean") is not None:
            sel_val_mean = float(ds["selected_validation_mean"])
        break

    non_supplied = {k: v["mean"] for k, v in candidates.items() if k != "supplied"}
    best_cand_tag, best_cand_mean = max(non_supplied.items(), key=lambda kv: kv[1])
    if sel_tag and sel_tag in candidates and sel_val_mean is None:
        sel_val_mean = candidates[sel_tag]["mean"]
    if sel_val_mean is None:
        sel_tag = best_cand_tag
        sel_val_mean = best_cand_mean

    supplied_val_mean = candidates["supplied"]["mean"] if "supplied" in candidates else None
    return {
        "validation_episodes": val_episodes,
        "validation_seed_start": val_seed_start,
        "candidate_count": len(non_supplied),
        "selected_tag": sel_tag,
        "selected_val_mean": round(float(sel_val_mean), 4),
        "best_candidate_tag": best_cand_tag,
        "best_candidate_val_mean": round(float(best_cand_mean), 4),
        "supplied_val_mean": round(float(supplied_val_mean), 4) if supplied_val_mean is not None else None,
        "val_delta_vs_supplied": (
            round(float(sel_val_mean - supplied_val_mean), 4)
            if supplied_val_mean is not None
            else None
        ),
    }


def build_from_artifacts(
    repo_root: Path,
    art_dir: Path,
    bootstrap_replicates: int,
    preserve_skeptic_checks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hash_audit = HashAudit(repo_root)

    def load_cohort(filename: str, expected_episodes: int | None = 100) -> tuple[dict[str, Any], list[int], np.ndarray, dict[str, Any]]:
        fp = art_dir / filename
        rep = load_json(fp)
        hash_audit.check_report_hashes(rep, fp)
        seeds, scores, stats = extract_episode_records(rep, fp, expected_episodes=expected_episodes)
        return rep, seeds, scores, stats

    # =========================================================================
    # TRACK A: Own-World Reproduction
    # =========================================================================
    orig30_rep, orig30_seeds, orig30_scores, orig30_stats = load_cohort("doom_original_matched30000.json")
    rand30_rep, rand30_seeds, rand30_scores, rand30_stats = load_cohort("doom_random_matched30000.json")
    orig20_rep, orig20_seeds, orig20_scores, orig20_stats = load_cohort("doom_original_nowarmup100.json")
    rand20_rep, rand20_seeds, rand20_scores, rand20_stats = load_cohort("doom_random_matched100.json")
    iter1_rep, iter1_seeds, iter1_scores, iter1_stats = load_cohort("doom_selected_test100.json")

    iter1_vs_orig20 = paired_comparison(
        iter1_seeds, iter1_scores, orig20_seeds, orig20_scores, bootstrap_replicates, 71_001
    )

    # Death-recall audit jump (Phase 31)
    audit_orig = load_json(art_dir / "doom_audit_original.json")
    audit_full = load_json(art_dir / "doom_audit_full_final.json")

    # Canonical Incumbent: 5 disjoint cohorts = 500 distinct seeds
    incumbent_cohorts_out: list[dict[str, Any]] = []
    incumbent_seed_set: set[int] = set()
    incumbent_score_arrays: list[np.ndarray] = []
    incumbent_ckpt_hashes_seen: list[dict[str, str]] = []
    incumbent_cohort_map: dict[str, tuple[list[int], np.ndarray]] = {}

    # Check report hashes recorded in 4-cohort summary
    four_cohort_summary_path = art_dir / "doom_incumbent_4_cohort_summary.json"
    if four_cohort_summary_path.exists():
        fcs = load_json(four_cohort_summary_path)
        for c in fcs.get("cohorts", []):
            hash_audit.check(
                f"report:{Path(c['report']).name}",
                resolve_repo_path(c["report"], repo_root),
                c["report_sha256"],
            )

    for idx, spec in enumerate(TRACK_A_INCUMBENT_COHORTS):
        rep, seeds, scores, stats = load_cohort(spec["report"])
        before = len(incumbent_seed_set)
        incumbent_seed_set.update(seeds)
        if len(incumbent_seed_set) - before != len(seeds):
            raise AssertionError(f"Overlapping seeds in Track A incumbent cohort {spec['cohort_id']}")
        incumbent_score_arrays.append(scores)
        incumbent_cohort_map[spec["cohort_id"]] = (seeds, scores)
        if rep.get("checkpoint_sha256"):
            incumbent_ckpt_hashes_seen.append(rep["checkpoint_sha256"])

        ci = bootstrap_mean_ci(scores, replicates=bootstrap_replicates, seed=INCUMBENT_BOOTSTRAP_SEED + 10 + idx)
        incumbent_cohorts_out.append(
            {
                "cohort_id": spec["cohort_id"],
                "label": spec["label"],
                "round": spec["round"],
                "report": f"artifacts/{spec['report']}",
                "report_sha256": sha256_file(art_dir / spec["report"]),
                "seed_start": seeds[0],
                "seed_end": seeds[-1],
                **stats,
                "bootstrap95_ci": ci,
                "survival_steps": [int(x) for x in scores.tolist()],
            }
        )

    assert len(incumbent_seed_set) == 500, f"Expected 500 distinct incumbent seeds, got {len(incumbent_seed_set)}"
    # Verify unchanged checkpoint SHA-256 across all 5 cohorts
    canonical_incumbent_sha256 = incumbent_ckpt_hashes_seen[0]
    for hdict in incumbent_ckpt_hashes_seen[1:]:
        if hdict != canonical_incumbent_sha256:
            raise AssertionError(f"Incumbent checkpoint SHA-256 drifted across cohorts: {hdict} != {canonical_incumbent_sha256}")

    incumbent_all_scores = np.concatenate(incumbent_score_arrays)
    incumbent_pooled_stats = compute_basic_stats(incumbent_all_scores)
    incumbent_strat_ci = stratified_bootstrap_mean_ci(
        incumbent_score_arrays,
        replicates=bootstrap_replicates,
        seed=INCUMBENT_BOOTSTRAP_SEED,
    )

    # Cohort 1 paired vs Nov 2025 baseline & random
    c1_seeds, c1_scores = incumbent_cohort_map["cohort1_30k"]
    c1_vs_orig30 = paired_comparison(c1_seeds, c1_scores, orig30_seeds, orig30_scores, bootstrap_replicates, 71_030)
    c1_vs_rand30 = paired_comparison(c1_seeds, c1_scores, rand30_seeds, rand30_scores, bootstrap_replicates, 71_031)

    # Own-world follow-ups: R2 (40k), R3 (80k), R4 (110k), R17 (270k)
    r2_rep, r2_seeds, r2_scores, r2_stats = load_cohort("doom_round2_selected_test100.json")
    r2_inc_seeds, r2_inc_scores = incumbent_cohort_map["cohort2_40k"]
    r2_paired = paired_comparison(r2_seeds, r2_scores, r2_inc_seeds, r2_inc_scores, bootstrap_replicates, 73_400)

    # R3 vision validation collapse summary (incumbent retained on 80k)
    r3_val_inc = load_json(art_dir / "doom_vision_round3_val_original_incumbent_mean.json")
    r3_val_c60 = [
        load_json(art_dir / f"doom_vision_round3_val_current60_s{s}_{inf}.json")["mean"]
        for s in (74, 75, 76)
        for inf in ("mean", "posterior")
    ]

    r4_rep, r4_seeds, r4_scores, r4_stats = load_cohort("doom_frozen_transfer_round4_selected_test100.json")
    r4_inc_seeds, r4_inc_scores = incumbent_cohort_map["cohort4_110k"]
    r4_paired = paired_comparison(r4_seeds, r4_scores, r4_inc_seeds, r4_inc_scores, bootstrap_replicates, 74_110)

    r17_proto = load_json(art_dir / "doom_frozen_transfer_round17_protocol.json")
    for raw_p, expected in (r17_proto.get("frozen_input_sha256") or {}).items():
        resolved = resolve_repo_path(raw_p, repo_root)
        rel = str(resolved.relative_to(repo_root)) if resolved.is_relative_to(repo_root) else raw_p
        hash_audit.check(f"r17_input:{rel}", resolved, str(expected))
    r17_rep, r17_seeds, r17_scores, r17_stats = load_cohort("doom_frozen_transfer_round17_selected_test100.json")
    r17_inc_seeds, r17_inc_scores = incumbent_cohort_map["cohort5_270k"]
    r17_paired = paired_comparison(r17_seeds, r17_scores, r17_inc_seeds, r17_inc_scores, bootstrap_replicates, 172_700)
    r17_ctrl_res = load_json(art_dir / "doom_frozen_transfer_round17_controllers_result.json")
    r17_early_stop = load_json(art_dir / "doom_packed_early_stop.json")
    r17_val_inc = load_json(art_dir / "doom_frozen_transfer_round17_val_original_incumbent_mean.json")
    r17_val_sel = load_json(art_dir / "doom_frozen_transfer_round17_val_packed255_sampled_posterior.json")

    track_a = {
        "solve_threshold": SOLVE_THRESHOLD,
        "death_recall_audit": {
            "original_nov2025_recall_at_0_5": round(float(audit_orig["death_recall_at_0.5"]), 6),
            "phase31_fixed_recall_at_0_5": round(float(audit_full["death_recall_at_0.5"]), 6),
            "sampled_episodes": int(audit_full["sampled_episodes"]),
            "original_predicted_reward_mean": round(float(audit_orig["predicted_reward"]["mean"]), 6),
        },
        "baselines": {
            "nov2025_broken_30k": {
                "report": "artifacts/doom_original_matched30000.json",
                "seed_start": orig30_seeds[0],
                "seed_end": orig30_seeds[-1],
                "dream_score": round(float(orig30_rep["controller_metadata"]["score"]), 4),
                **orig30_stats,
                "survival_steps": [int(x) for x in orig30_scores.tolist()],
            },
            "random_30k": {
                "report": "artifacts/doom_random_matched30000.json",
                "seed_start": rand30_seeds[0],
                "seed_end": rand30_seeds[-1],
                **rand30_stats,
                "survival_steps": [int(x) for x in rand30_scores.tolist()],
            },
            "nov2025_broken_20k_nowarmup": {
                "report": "artifacts/doom_original_nowarmup100.json",
                "seed_start": orig20_seeds[0],
                "seed_end": orig20_seeds[-1],
                **orig20_stats,
                "survival_steps": [int(x) for x in orig20_scores.tolist()],
            },
            "random_20k": {
                "report": "artifacts/doom_random_matched100.json",
                "seed_start": rand20_seeds[0],
                "seed_end": rand20_seeds[-1],
                **rand20_stats,
            },
        },
        "iteration_1": {
            "checkpoint": "checkpoints/VizdoomTakeCover-v0/reproduction_selected",
            "report": "artifacts/doom_selected_test100.json",
            "seed_start": iter1_seeds[0],
            "seed_end": iter1_seeds[-1],
            "dream_val_score": round(float(iter1_rep["controller_metadata"]["score"]), 4),
            "real_val20_mean": round(float(iter1_rep["controller_metadata"]["selected_validation_mean"]), 4),
            **iter1_stats,
            "paired_vs_nov2025_20k": iter1_vs_orig20,
            "survival_steps": [int(x) for x in iter1_scores.tolist()],
        },
        "canonical_incumbent": {
            "checkpoint": "checkpoints/VizdoomTakeCover-v0/reproduction_refined_selected",
            "checkpoint_sha256": canonical_incumbent_sha256,
            "dream_val_score": round(float(load_json(art_dir / "doom_refined_selected_test100.json")["controller_metadata"]["score"]), 4),
            "real_val20_mean": round(float(load_json(art_dir / "doom_refined_selected_test100.json")["controller_metadata"]["selected_validation_mean"]), 4),
            "cohort_count": len(incumbent_cohorts_out),
            "distinct_seeds": len(incumbent_seed_set),
            "pooled": {
                **incumbent_pooled_stats,
                "stratified_bootstrap95_ci": incumbent_strat_ci,
                "bootstrap_replicates": bootstrap_replicates,
                "bootstrap_seed": INCUMBENT_BOOTSTRAP_SEED,
                "lower_95_exceeds_750": bool(incumbent_strat_ci[0] > SOLVE_THRESHOLD),
                "caveat": (
                    "Seed uncertainty for one fixed checkpoint across 5 disjoint 100-game cohorts "
                    "(Cohort 2 at 40k scored 728.75); excludes training-run variance."
                ),
            },
            "cohort1_paired_vs_nov2025_30k": c1_vs_orig30,
            "cohort1_paired_vs_random_30k": c1_vs_rand30,
            "cohorts": incumbent_cohorts_out,
        },
        "followups": {
            "round2_tau130_40k": {
                "report": "artifacts/doom_round2_selected_test100.json",
                "seed_start": r2_seeds[0],
                "seed_end": r2_seeds[-1],
                "dream_val_score": round(float(r2_rep["controller_metadata"]["score"]), 4),
                "real_val20_mean": round(float(r2_rep["controller_metadata"]["selected_validation_mean"]), 4),
                **r2_stats,
                "paired_vs_incumbent": r2_paired,
                "survival_steps": [int(x) for x in r2_scores.tolist()],
            },
            "round3_vision_80k": {
                "outcome": "incumbent_retained",
                "incumbent_val100_mean": round(float(r3_val_inc["mean"]), 4),
                "current60_fresh_rnn_val100_range": [
                    round(float(min(r3_val_c60)), 4),
                    round(float(max(r3_val_c60)), 4),
                ],
                "incumbent_test100_mean": incumbent_cohorts_out[2]["mean"],
            },
            "round4_frozen_transfer_110k": {
                "report": "artifacts/doom_frozen_transfer_round4_selected_test100.json",
                "seed_start": r4_seeds[0],
                "seed_end": r4_seeds[-1],
                "dream_val_score": round(float(r4_rep["controller_metadata"]["score"]), 4),
                "real_val100_mean": round(float(r4_rep["controller_metadata"]["selected_validation_mean"]), 4),
                **r4_stats,
                "paired_vs_incumbent": r4_paired,
                "survival_steps": [int(x) for x in r4_scores.tolist()],
            },
            "round17_packed255_270k": {
                "report": "artifacts/doom_frozen_transfer_round17_selected_test100.json",
                "seed_start": r17_seeds[0],
                "seed_end": r17_seeds[-1],
                "dream_val_score_sampled": round(
                    float(r17_ctrl_res["results"]["packed255_sampled250"]["dream_validation_score"]), 4
                ),
                "dream_val_score_threshold": round(
                    float(r17_ctrl_res["results"]["packed255_threshold250"]["dream_validation_score"]), 4
                ),
                "epoch1_death_loss": round(float(r17_early_stop["best_validation"]["death_loss"]), 6),
                "epoch255_death_loss": round(float(r17_early_stop["latest"]["death_loss"]), 6),
                "real_val80_selected_mean": round(float(r17_val_sel["mean"]), 4),
                "real_val80_incumbent_mean": round(float(r17_val_inc["mean"]), 4),
                **r17_stats,
                "paired_vs_incumbent": r17_paired,
                "caveat": (
                    "Cohort transfer drop (-54.56) illustrates dream overfitting on this cohort, "
                    "while its 95% paired CI [-167.8, +55.4] crosses zero and does not prove statistically significant harm."
                ),
                "survival_steps": [int(x) for x in r17_scores.tolist()],
            },
        },
        "dream_vs_reality_progression": [
            {
                "stage": "Nov 2025 Broken",
                "dream_score": round(float(orig30_rep["controller_metadata"]["score"]), 2),
                "real_score": round(orig30_stats["mean"], 2),
                "real_se": round(orig30_stats["se"], 2),
                "real_n": 100,
                "cohort": "30000-30099",
            },
            {
                "stage": "Iter 1 (Phase 31)",
                "dream_score": round(float(iter1_rep["controller_metadata"]["score"]), 2),
                "real_score": round(iter1_stats["mean"], 2),
                "real_se": round(iter1_stats["se"], 2),
                "real_n": 100,
                "cohort": "20000-20099",
            },
            {
                "stage": "Refined Incumbent",
                "dream_score": round(float(load_json(art_dir / "doom_refined_selected_test100.json")["controller_metadata"]["score"]), 2),
                "real_score": round(incumbent_cohorts_out[0]["mean"], 2),
                "real_pooled_500": round(incumbent_pooled_stats["mean"], 2),
                "real_se": round(incumbent_cohorts_out[0]["se"], 2),
                "real_n": 100,
                "cohort": "30000-30099 (500-seed pooled: 804.75)",
            },
            {
                "stage": "R17 Sharper 255-ep RNN",
                "dream_score": round(float(r17_ctrl_res["results"]["packed255_sampled250"]["dream_validation_score"]), 2),
                "real_score": round(r17_stats["mean"], 2),
                "real_se": round(r17_stats["se"], 2),
                "real_n": 100,
                "cohort": "270000-270099",
            },
        ],
    }

    # =========================================================================
    # TRACK B: Imported Public World (fd982b9) + R5-R42
    # =========================================================================
    port_audit = load_json(art_dir / "doom_reference_round5_port_cpu_audit_checked.json")
    r5_s5_rep, r5_s5_seeds, r5_s5_scores, r5_s5_stats = load_cohort("doom_reference_round5_supplied_real100.json")
    r5_s4bgr_rep, r5_s4bgr_seeds, r5_s4bgr_scores, r5_s4bgr_stats = load_cohort(
        "doom_reference_round5_supplied_effective_skill4_real100.json"
    )
    r5_rgb_rep, r5_rgb_seeds, r5_rgb_scores, r5_rgb_stats = load_cohort(
        "doom_reference_round5_error_capture100.json"
    )

    skill_fix_paired = paired_comparison(
        r5_s4bgr_seeds, r5_s4bgr_scores, r5_s5_seeds, r5_s5_scores, bootstrap_replicates, 74_120
    )
    color_fix_paired = paired_comparison(
        r5_rgb_seeds, r5_rgb_scores, r5_s4bgr_seeds, r5_s4bgr_scores, bootstrap_replicates, R5_COLOR_BOOTSTRAP_SEED
    )
    total_port_fix_paired = paired_comparison(
        r5_rgb_seeds, r5_rgb_scores, r5_s5_seeds, r5_s5_scores, bootstrap_replicates, 74_122
    )

    # 30 disjoint 100-game w0 cohorts (3,000 distinct seeds)
    w0_cohorts_out: list[dict[str, Any]] = []
    w0_seed_set: set[int] = set()
    w0_score_arrays: list[np.ndarray] = []

    # All paired reference tests vs w0 (29 rounds: R5, R7, R15, R16, R18-R42) + R8 vs R7
    paired_vs_w0_all: list[dict[str, Any]] = []

    for spec in TRACK_B_PRE_R18_W0_COHORTS:
        w0_rep, w0_seeds, w0_scores, w0_stats = load_cohort(spec["report"])
        before = len(w0_seed_set)
        w0_seed_set.update(w0_seeds)
        if len(w0_seed_set) - before != len(w0_seeds):
            raise AssertionError(f"Overlapping w0 seeds in {spec['cohort_id']}")
        w0_score_arrays.append(w0_scores)
        w0_cohorts_out.append(
            {
                "cohort_id": spec["cohort_id"],
                "round": spec["round"],
                "label": spec["label"],
                "report": f"artifacts/{spec['report']}",
                "seed_start": w0_seeds[0],
                "seed_end": w0_seeds[-1],
                **w0_stats,
                "ge_1092": bool(w0_stats["mean"] >= PAPER_TARGET_MEAN),
                "survival_steps": [int(x) for x in w0_scores.tolist()],
            }
        )
        if spec["paired_selected_report"]:
            sel_rep, sel_seeds, sel_scores, sel_stats = load_cohort(spec["paired_selected_report"])
            pcomp = paired_comparison(
                sel_seeds,
                sel_scores,
                w0_seeds,
                w0_scores,
                bootstrap_replicates,
                PER_ROUND_BOOTSTRAP_SEED_BASE + spec["round"],
            )
            paired_vs_w0_all.append(
                {
                    "round": spec["round"],
                    "cohort_id": spec["cohort_id"],
                    "phase": "R5-R16",
                    "selected_report": f"artifacts/{spec['paired_selected_report']}",
                    "control_report": f"artifacts/{spec['report']}",
                    "seed_start": sel_seeds[0],
                    "seed_end": sel_seeds[-1],
                    "selected": sel_stats,
                    "control_w0": w0_stats,
                    "paired": pcomp,
                    "selected_survival_steps": [int(x) for x in sel_scores.tolist()],
                }
            )

    # Also verify R8 paired test (selected vs R7 control, NOT w0)
    r8_ctrl_rep, r8_ctrl_seeds, r8_ctrl_scores, r8_ctrl_stats = load_cohort(
        "doom_reference_round8_paired_control_test100.json"
    )
    r8_sel_rep, r8_sel_seeds, r8_sel_scores, r8_sel_stats = load_cohort(
        "doom_reference_round8_selected_test100.json"
    )
    r8_paired_vs_r7 = {
        "round": 8,
        "cohort_id": "R08_paired_170k_vs_R07",
        "control_kind": "R7_controller_not_w0",
        "selected_report": "artifacts/doom_reference_round8_selected_test100.json",
        "control_report": "artifacts/doom_reference_round8_paired_control_test100.json",
        "seed_start": r8_sel_seeds[0],
        "seed_end": r8_sel_seeds[-1],
        "selected": r8_sel_stats,
        "control_r7": r8_ctrl_stats,
        "paired": paired_comparison(
            r8_sel_seeds,
            r8_sel_scores,
            r8_ctrl_seeds,
            r8_ctrl_scores,
            bootstrap_replicates,
            PER_ROUND_BOOTSTRAP_SEED_BASE + 8,
        ),
        "selected_survival_steps": [int(x) for x in r8_sel_scores.tolist()],
        "control_survival_steps": [int(x) for x in r8_ctrl_scores.tolist()],
    }

    # Rounds 18-42: 25 disjoint 100-game paired cohorts (2,500 pairs)
    r18_r42_rounds_out: list[dict[str, Any]] = []
    r18_r42_sel_arrays: list[np.ndarray] = []
    r18_r42_w0_arrays: list[np.ndarray] = []
    r18_r42_diff_arrays: list[np.ndarray] = []
    r18_r42_pair_keys: set[tuple[int, int]] = set()
    r18_r42_seed_set: set[int] = set()

    for r in range(18, 43):
        w0_fname = f"doom_reference_round{r}_supplied_paired_test100.json"
        sel_fname = f"doom_reference_round{r}_selected_test100.json"
        w0_rep, w0_seeds, w0_scores, w0_stats = load_cohort(w0_fname)
        sel_rep, sel_seeds, sel_scores, sel_stats = load_cohort(sel_fname)

        # Match BOTH sides explicitly by (round, seed)
        if w0_seeds != sel_seeds:
            raise AssertionError(f"R{r}: seed mismatch between selected and w0")
        for s in w0_seeds:
            key = (r, s)
            if key in r18_r42_pair_keys:
                raise AssertionError(f"Duplicate (round, seed) pair: {key}")
            r18_r42_pair_keys.add(key)
        before_r = len(r18_r42_seed_set)
        r18_r42_seed_set.update(w0_seeds)
        if len(r18_r42_seed_set) - before_r != len(w0_seeds):
            raise AssertionError(f"R{r}: seed overlap across R18-R42 cohorts")

        before_w0 = len(w0_seed_set)
        w0_seed_set.update(w0_seeds)
        if len(w0_seed_set) - before_w0 != len(w0_seeds):
            raise AssertionError(f"R{r}: w0 seed overlap with earlier cohorts")

        w0_score_arrays.append(w0_scores)
        w0_cohorts_out.append(
            {
                "cohort_id": f"R{r:02d}_paired",
                "round": r,
                "label": f"R{r:02d} ({w0_seeds[0] // 1000}k)",
                "report": f"artifacts/{w0_fname}",
                "seed_start": w0_seeds[0],
                "seed_end": w0_seeds[-1],
                **w0_stats,
                "ge_1092": bool(w0_stats["mean"] >= PAPER_TARGET_MEAN),
                "survival_steps": [int(x) for x in w0_scores.tolist()],
            }
        )

        pcomp = paired_comparison(
            sel_seeds,
            sel_scores,
            w0_seeds,
            w0_scores,
            bootstrap_replicates,
            PER_ROUND_BOOTSTRAP_SEED_BASE + r,
        )
        val_info = extract_r18_r42_validation_info(art_dir, r, hash_audit, repo_root)

        r18_r42_sel_arrays.append(sel_scores)
        r18_r42_w0_arrays.append(w0_scores)
        r18_r42_diff_arrays.append(sel_scores.astype(np.float64) - w0_scores.astype(np.float64))

        entry = {
            "round": r,
            "cohort_id": f"R{r:02d}_paired",
            "phase": "R18-R42",
            "selected_report": f"artifacts/{sel_fname}",
            "control_report": f"artifacts/{w0_fname}",
            "seed_start": sel_seeds[0],
            "seed_end": sel_seeds[-1],
            "validation": val_info,
            "selected": sel_stats,
            "control_w0": w0_stats,
            "paired": pcomp,
            "selected_ge_1092": bool(sel_stats["mean"] >= PAPER_TARGET_MEAN),
            "selected_survival_steps": [int(x) for x in sel_scores.tolist()],
        }
        r18_r42_rounds_out.append(entry)
        paired_vs_w0_all.append(entry)

    # Assertions on exact totals
    assert len(w0_cohorts_out) == 30, f"Expected 30 w0 cohorts, got {len(w0_cohorts_out)}"
    assert len(w0_seed_set) == 3000, f"Expected 3000 distinct w0 seeds, got {len(w0_seed_set)}"
    assert len(r18_r42_pair_keys) == 2500, f"Expected 2500 (round, seed) pairs, got {len(r18_r42_pair_keys)}"
    assert len(r18_r42_seed_set) == 2500, f"Expected 2500 distinct R18-R42 seeds, got {len(r18_r42_seed_set)}"
    assert len(paired_vs_w0_all) == 29, f"Expected 29 paired tests vs w0, got {len(paired_vs_w0_all)}"

    # Pooled w0 stats across 3,000 games
    w0_all_scores = np.concatenate(w0_score_arrays)
    w0_pooled_stats = compute_basic_stats(w0_all_scores)
    w0_strat_ci = stratified_bootstrap_mean_ci(
        w0_score_arrays,
        replicates=bootstrap_replicates,
        seed=POOLED_W0_BOOTSTRAP_SEED,
    )
    w0_cohort_means = [c["mean"] for c in w0_cohorts_out]
    w0_min_cohort = min(w0_cohorts_out, key=lambda c: c["mean"])
    w0_max_cohort = max(w0_cohorts_out, key=lambda c: c["mean"])
    w0_ge_1092_cohorts = [c["cohort_id"] for c in w0_cohorts_out if c["ge_1092"]]

    # Pooled R18-R42 paired stats across 2,500 pairs
    r18_r42_sel_all = np.concatenate(r18_r42_sel_arrays)
    r18_r42_w0_all = np.concatenate(r18_r42_w0_arrays)
    r18_r42_diff_all = np.concatenate(r18_r42_diff_arrays)
    r18_r42_sel_stats = compute_basic_stats(r18_r42_sel_all)
    r18_r42_w0_stats = compute_basic_stats(r18_r42_w0_all)
    r18_r42_diff_stats = compute_basic_stats(r18_r42_diff_all)
    r18_r42_diff_ci = stratified_bootstrap_mean_ci(
        r18_r42_diff_arrays,
        replicates=bootstrap_replicates,
        seed=R18_R42_BOOTSTRAP_SEED,
    )
    r18_r42_cohort_wins = sum(1 for x in r18_r42_rounds_out if x["paired"]["mean_delta"] > 0)
    r18_r42_cohort_losses = sum(1 for x in r18_r42_rounds_out if x["paired"]["mean_delta"] < 0)
    r18_r42_ge_1092 = sum(1 for x in r18_r42_rounds_out if x["selected_ge_1092"])
    r18_r42_peak_val = max(r18_r42_rounds_out, key=lambda x: x["validation"]["selected_val_mean"])
    r18_r42_peak_test = max(r18_r42_rounds_out, key=lambda x: x["selected"]["mean"])

    # Multiple-testing summary across all 29 paired tests vs w0 (and all 30 incl. R8 vs R7)
    excl_zero_vs_w0 = [x["cohort_id"] for x in paired_vs_w0_all if x["paired"]["excludes_zero"]]
    excl_zero_pos_vs_w0 = [
        x["cohort_id"]
        for x in paired_vs_w0_all
        if x["paired"]["bootstrap95_ci"][0] > 0.0
    ]
    excl_zero_neg_vs_w0 = [
        x["cohort_id"]
        for x in paired_vs_w0_all
        if x["paired"]["bootstrap95_ci"][1] < 0.0
    ]
    excl_zero_incl_r8 = excl_zero_vs_w0 + (
        [r8_paired_vs_r7["cohort_id"]] if r8_paired_vs_r7["paired"]["excludes_zero"] else []
    )

    if hash_audit.mismatches:
        raise AssertionError(f"SHA-256 hash mismatches detected: {hash_audit.mismatches}")

    track_b = {
        "reference_commit": port_audit["reference_commit"],
        "paper_reported_mean": PAPER_TARGET_MEAN,
        "paper_reported_sd": PAPER_TARGET_SD,
        "port_numerical_verification": {
            "passed": bool(port_audit["passed"]),
            "recurrent_state_max_abs_128_steps": port_audit["errors"]["recurrent_state_max_abs_128_steps"],
            "controller_action_max_abs": port_audit["errors"]["controller_action_max_abs"],
            "decoder_max_abs": port_audit["errors"]["decoder_max_abs"],
        },
        "r5_compatibility_ladder": {
            "seed_start": r5_s5_seeds[0],
            "seed_end": r5_s5_seeds[-1],
            "episodes": 100,
            "skill5_bgr": {
                "label": "Literal modern skill=5 / BGR24",
                "report": "artifacts/doom_reference_round5_supplied_real100.json",
                **r5_s5_stats,
                "survival_steps": [int(x) for x in r5_s5_scores.tolist()],
            },
            "skill4_bgr": {
                "label": "Effective skill=4 / BGR24",
                "report": "artifacts/doom_reference_round5_supplied_effective_skill4_real100.json",
                **r5_s4bgr_stats,
                "survival_steps": [int(x) for x in r5_s4bgr_scores.tolist()],
            },
            "skill4_rgb24": {
                "label": "Effective skill=4 / RGB24",
                "report": "artifacts/doom_reference_round5_error_capture100.json",
                **r5_rgb_stats,
                "survival_steps": [int(x) for x in r5_rgb_scores.tolist()],
            },
            "paired_skill_fix_delta": skill_fix_paired,
            "paired_color_fix_delta": color_fix_paired,
            "paired_total_delta": total_port_fix_paired,
            "editorial_note": (
                "Own-world Track A wrapper already used skill=4 and RGB24; these two mismatches "
                "occurred specifically when porting legacy doom-py 0.0.15 / gym-doom recipes to ViZDoom 1.2.4."
            ),
        },
        "w0_30_cohorts": {
            "cohort_count": len(w0_cohorts_out),
            "distinct_seeds": len(w0_seed_set),
            "pooled": {
                **w0_pooled_stats,
                "stratified_bootstrap95_ci": w0_strat_ci,
                "bootstrap_replicates": bootstrap_replicates,
                "bootstrap_seed": POOLED_W0_BOOTSTRAP_SEED,
                "observed_gap_below_1092": round(PAPER_TARGET_MEAN - w0_pooled_stats["mean"], 4),
            },
            "cohort_mean_min": {"cohort_id": w0_min_cohort["cohort_id"], "mean": w0_min_cohort["mean"]},
            "cohort_mean_max": {"cohort_id": w0_max_cohort["cohort_id"], "mean": w0_max_cohort["mean"]},
            "cohorts_ge_1092_count": len(w0_ge_1092_cohorts),
            "cohorts_ge_1092": w0_ge_1092_cohorts,
            "cohorts": w0_cohorts_out,
        },
        "r18_r42_paired_2500": {
            "round_range": [18, 42],
            "round_count": len(r18_r42_rounds_out),
            "paired_episodes": len(r18_r42_pair_keys),
            "distinct_seeds": len(r18_r42_seed_set),
            "selected_pooled": r18_r42_sel_stats,
            "w0_pooled": r18_r42_w0_stats,
            "paired_delta_pooled": {
                "mean_delta": r18_r42_diff_stats["mean"],
                "std_population": r18_r42_diff_stats["std_population"],
                "std_sample": r18_r42_diff_stats["std_sample"],
                "se": r18_r42_diff_stats["se"],
                "stratified_bootstrap95_ci": r18_r42_diff_ci,
                "bootstrap_replicates": bootstrap_replicates,
                "bootstrap_seed": R18_R42_BOOTSTRAP_SEED,
                "z_stat": round(r18_r42_diff_stats["mean"] / r18_r42_diff_stats["se"], 4),
            },
            "cohort_wins": r18_r42_cohort_wins,
            "cohort_losses": r18_r42_cohort_losses,
            "cohort_ties": len(r18_r42_rounds_out) - r18_r42_cohort_wins - r18_r42_cohort_losses,
            "selected_ge_1092_count": r18_r42_ge_1092,
            "peak_validation": {
                "round": r18_r42_peak_val["round"],
                "tag": r18_r42_peak_val["validation"]["selected_tag"],
                "val_mean": r18_r42_peak_val["validation"]["selected_val_mean"],
                "reserved_test_mean": r18_r42_peak_val["selected"]["mean"],
                "reserved_test_delta": r18_r42_peak_val["paired"]["mean_delta"],
            },
            "peak_reserved_test": {
                "round": r18_r42_peak_test["round"],
                "selected_mean": r18_r42_peak_test["selected"]["mean"],
                "w0_mean": r18_r42_peak_test["control_w0"]["mean"],
                "paired_delta": r18_r42_peak_test["paired"]["mean_delta"],
            },
            "protocol_disclosure": (
                "R23-R42 used real-game validation screening and incorporated prior reserved test outcomes "
                "into candidate construction; R19 reused R16 fitness seeds 560000-560255. Despite this, "
                "pooled reserved-test lift across all 2,500 paired games remained indistinguishable from zero."
            ),
            "rounds": r18_r42_rounds_out,
        },
        "paired_reference_tests_r5_r42": {
            "total_paired_tests_vs_w0": len(paired_vs_w0_all),
            "excludes_zero_two_sided_vs_w0_count": len(excl_zero_vs_w0),
            "excludes_zero_two_sided_vs_w0_cohorts": excl_zero_vs_w0,
            "excludes_zero_positive_vs_w0_count": len(excl_zero_pos_vs_w0),
            "excludes_zero_positive_vs_w0_cohorts": excl_zero_pos_vs_w0,
            "excludes_zero_negative_vs_w0_count": len(excl_zero_neg_vs_w0),
            "excludes_zero_negative_vs_w0_cohorts": excl_zero_neg_vs_w0,
            "total_paired_tests_including_r8_vs_r7": len(paired_vs_w0_all) + 1,
            "excludes_zero_two_sided_including_r8_count": len(excl_zero_incl_r8),
            "r5_r16_paired_vs_w0": [x for x in paired_vs_w0_all if x["phase"] == "R5-R16"],
            "r8_paired_vs_r7": r8_paired_vs_r7,
        },
    }

    # =========================================================================
    # SKEPTIC CHECKS (Optional live w0 checks in artifacts/ or preserved)
    # =========================================================================
    skeptic_checks: dict[str, Any] = dict(preserve_skeptic_checks or {})

    unseeded_path = art_dir / "doom_reference_skeptic_unseeded_seq100.json"
    if unseeded_path.exists():
        u_rep = load_json(unseeded_path)
        u_details = u_rep.get("episodes_detail") or []
        if len(u_details) != 100:
            raise ValueError(f"{unseeded_path}: expected 100 episodes, got {len(u_details)}")
        u_scores = np.array([int(round(e["survival_steps"])) for e in u_details], dtype=np.int64)
        u_stats = compute_basic_stats(u_scores)
        u_ci = bootstrap_mean_ci(u_scores, replicates=bootstrap_replicates, seed=74_901)
        skeptic_checks["w0_unseeded_sequential_new_episode_100"] = {
            "report": "artifacts/doom_reference_skeptic_unseeded_seq100.json",
            "report_sha256": sha256_file(unseeded_path),
            "description": u_rep.get("description"),
            "difficulty": int(u_rep.get("difficulty", 4)),
            "color_order": str(u_rep.get("color_order", "rgb")),
            "inference": str(u_rep.get("inference", "posterior")),
            "workers": int(u_rep.get("workers", 1)),
            "per_episode_set_seed_called": bool(u_rep.get("per_episode_set_seed_called", False)),
            "policy_identity_max_diff": u_rep.get("policy_identity_max_diff"),
            "elapsed_seconds": u_rep.get("elapsed_seconds"),
            **u_stats,
            "bootstrap95_ci": u_ci,
            "bootstrap_replicates": bootstrap_replicates,
            "bootstrap_seed": 74_901,
            "delta_vs_w0_3000_pooled": round(u_stats["mean"] - w0_pooled_stats["mean"], 4),
            "survival_steps": [int(x) for x in u_scores.tolist()],
        }

    mean_inf_path = art_dir / "doom_reference_skeptic_mean_120k.json"
    if mean_inf_path.exists():
        m_rep, m_seeds, m_scores, m_stats = load_cohort("doom_reference_skeptic_mean_120k.json")
        m_ci = bootstrap_mean_ci(m_scores, replicates=bootstrap_replicates, seed=74_902)
        m_paired = paired_comparison(
            m_seeds,
            m_scores,
            r5_rgb_seeds,
            r5_rgb_scores,
            bootstrap_replicates,
            74_903,
        )
        skeptic_checks["w0_deterministic_mean_inference_120k"] = {
            "report": "artifacts/doom_reference_skeptic_mean_120k.json",
            "report_sha256": sha256_file(mean_inf_path),
            "paired_posterior_report": "artifacts/doom_reference_round5_error_capture100.json",
            "description": (
                "100-game deterministic VAE mean inference (eps=0) sweep of unmodified public "
                "weights (w0, fd982b9) on seeds 120000-120099, paired against posterior inference "
                "(991.20) on the exact same 100 seeds."
            ),
            "seed_start": m_seeds[0],
            "seed_end": m_seeds[-1],
            "difficulty": 4,
            "color_order": "rgb",
            "inference": "mean",
            "elapsed_seconds": m_rep.get("elapsed_seconds_this_attempt"),
            **m_stats,
            "bootstrap95_ci": m_ci,
            "bootstrap_replicates": bootstrap_replicates,
            "bootstrap_seed": 74_902,
            "paired_posterior_mean": r5_rgb_stats["mean"],
            "paired_vs_posterior": m_paired,
            "survival_steps": [int(x) for x in m_scores.tolist()],
        }

    script_path = Path(__file__).resolve()
    script_rel = (
        str(script_path.relative_to(repo_root))
        if script_path.is_relative_to(repo_root)
        else "scripts/tools/verify_vizdoom_results.py"
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_script": script_rel,
        "verification_script_sha256": sha256_file(script_path),
        "reproduce_commands": {
            "rebuild_from_artifacts": "python scripts/tools/verify_vizdoom_results.py",
            "standalone_verify_without_artifacts": (
                "python scripts/tools/verify_vizdoom_results.py "
                "--verify-summary docs/data/vizdoom_verified_results.json"
            ),
        },
        "bootstrap_replicates": bootstrap_replicates,
        "hash_audit": hash_audit.summary(),
        "track_a_own_world": track_a,
        "track_b_public_reference": track_b,
        "skeptic_checks": skeptic_checks,
    }
    return payload


def verify_summary_standalone(summary_path: Path, bootstrap_replicates: int | None = None) -> None:
    """Independently recompute & assert every headline stat from the committed summary JSON."""
    data = load_json(summary_path)
    reps = bootstrap_replicates or int(data["bootstrap_replicates"])

    # 1. Track A: 500 distinct incumbent seeds + stratified bootstrap
    ta = data["track_a_own_world"]
    inc = ta["canonical_incumbent"]
    seen_a: set[int] = set()
    inc_arrays: list[np.ndarray] = []
    for c in inc["cohorts"]:
        arr = np.asarray(c["survival_steps"], dtype=np.int64)
        st = compute_basic_stats(arr)
        assert math.isclose(st["mean"], c["mean"], abs_tol=1e-5), f"Track A mean mismatch in {c['cohort_id']}"
        assert math.isclose(st["std_population"], c["std_population"], abs_tol=1e-4)
        seeds = range(c["seed_start"], c["seed_end"] + 1)
        assert len(list(seeds)) == len(arr) == 100
        seen_a.update(seeds)
        inc_arrays.append(arr)
    assert len(seen_a) == 500, f"Expected 500 unique Track A seeds, got {len(seen_a)}"
    pooled_a = compute_basic_stats(np.concatenate(inc_arrays))
    assert math.isclose(pooled_a["mean"], inc["pooled"]["mean"], abs_tol=1e-5)
    assert math.isclose(pooled_a["se"], inc["pooled"]["se"], abs_tol=1e-5)
    ci_a = stratified_bootstrap_mean_ci(inc_arrays, replicates=reps, seed=inc["pooled"]["bootstrap_seed"])
    assert ci_a == inc["pooled"]["stratified_bootstrap95_ci"], f"CI mismatch: {ci_a} != {inc['pooled']['stratified_bootstrap95_ci']}"

    # 2. Track B: R5 ladder
    tb = data["track_b_public_reference"]
    lad = tb["r5_compatibility_ladder"]
    s4bgr = np.asarray(lad["skill4_bgr"]["survival_steps"], dtype=np.float64)
    s4rgb = np.asarray(lad["skill4_rgb24"]["survival_steps"], dtype=np.float64)
    color_delta = float(np.mean(s4rgb - s4bgr))
    assert math.isclose(color_delta, lad["paired_color_fix_delta"]["mean_delta"], abs_tol=1e-5)

    # 3. Track B: 30 disjoint w0 cohorts = 3,000 distinct seeds
    w0 = tb["w0_30_cohorts"]
    seen_w0: set[int] = set()
    w0_arrays: list[np.ndarray] = []
    ge_1092 = 0
    for c in w0["cohorts"]:
        arr = np.asarray(c["survival_steps"], dtype=np.int64)
        st = compute_basic_stats(arr)
        assert math.isclose(st["mean"], c["mean"], abs_tol=1e-5)
        if st["mean"] >= PAPER_TARGET_MEAN:
            ge_1092 += 1
        seeds = range(c["seed_start"], c["seed_end"] + 1)
        assert len(list(seeds)) == len(arr) == 100
        seen_w0.update(seeds)
        w0_arrays.append(arr)
    assert len(seen_w0) == 3000, f"Expected 3000 unique w0 seeds, got {len(seen_w0)}"
    assert ge_1092 == w0["cohorts_ge_1092_count"]
    pooled_w0 = compute_basic_stats(np.concatenate(w0_arrays))
    assert math.isclose(pooled_w0["mean"], w0["pooled"]["mean"], abs_tol=1e-5)
    assert math.isclose(pooled_w0["std_population"], w0["pooled"]["std_population"], abs_tol=1e-4)
    assert math.isclose(pooled_w0["se"], w0["pooled"]["se"], abs_tol=1e-5)

    # 4. Track B: R18-R42 2,500 paired games matched by (round, seed)
    r18 = tb["r18_r42_paired_2500"]
    w0_by_round = {c["round"]: c for c in w0["cohorts"] if c["round"] >= 18}
    diffs_all: list[np.ndarray] = []
    sel_all: list[np.ndarray] = []
    w0_all: list[np.ndarray] = []
    pair_keys: set[tuple[int, int]] = set()
    for entry in r18["rounds"]:
        r = int(entry["round"])
        w0_c = w0_by_round[r]
        assert entry["seed_start"] == w0_c["seed_start"] and entry["seed_end"] == w0_c["seed_end"]
        sel_arr = np.asarray(entry["selected_survival_steps"], dtype=np.float64)
        w0_arr = np.asarray(w0_c["survival_steps"], dtype=np.float64)
        assert sel_arr.size == w0_arr.size == 100
        for s in range(entry["seed_start"], entry["seed_end"] + 1):
            pair_keys.add((r, s))
        diff = sel_arr - w0_arr
        assert math.isclose(float(np.mean(diff)), entry["paired"]["mean_delta"], abs_tol=1e-5)
        diffs_all.append(diff)
        sel_all.append(sel_arr)
        w0_all.append(w0_arr)
    assert len(pair_keys) == 2500
    pooled_diff = compute_basic_stats(np.concatenate(diffs_all))
    assert math.isclose(pooled_diff["mean"], r18["paired_delta_pooled"]["mean_delta"], abs_tol=1e-5)
    assert math.isclose(pooled_diff["se"], r18["paired_delta_pooled"]["se"], abs_tol=1e-5)
    assert math.isclose(float(np.mean(np.concatenate(sel_all))), r18["selected_pooled"]["mean"], abs_tol=1e-5)
    assert math.isclose(float(np.mean(np.concatenate(w0_all))), r18["w0_pooled"]["mean"], abs_tol=1e-5)

    # 5. Optional Skeptic Checks standalone verification
    sc = data.get("skeptic_checks") or {}
    sc_msgs: list[str] = []
    if "w0_unseeded_sequential_new_episode_100" in sc:
        u = sc["w0_unseeded_sequential_new_episode_100"]
        u_arr = np.asarray(u["survival_steps"], dtype=np.int64)
        u_st = compute_basic_stats(u_arr)
        assert u_st["episodes"] == 100
        assert math.isclose(u_st["mean"], u["mean"], abs_tol=1e-5)
        assert math.isclose(u_st["std_population"], u["std_population"], abs_tol=1e-4)
        sc_msgs.append(
            f"  Skeptic Check 1 (w0 unseeded seq100): {u_st['mean']:.2f} +/- {u_st['std_population']:.2f} "
            f"(SE {u_st['se']:.2f}, CI {u['bootstrap95_ci']})"
        )
    if "w0_deterministic_mean_inference_120k" in sc:
        m = sc["w0_deterministic_mean_inference_120k"]
        m_arr = np.asarray(m["survival_steps"], dtype=np.int64)
        m_st = compute_basic_stats(m_arr)
        assert m_st["episodes"] == 100
        assert math.isclose(m_st["mean"], m["mean"], abs_tol=1e-5)
        p_delta = float(np.mean(m_arr.astype(np.float64) - s4rgb))
        assert math.isclose(p_delta, m["paired_vs_posterior"]["mean_delta"], abs_tol=1e-5)
        sc_msgs.append(
            f"  Skeptic Check 2 (w0 mean-inf 120k):   {m_st['mean']:.2f} +/- {m_st['std_population']:.2f} "
            f"(paired vs posterior {m['paired_posterior_mean']:.2f}: {p_delta:+.2f}, "
            f"CI {m['paired_vs_posterior']['bootstrap95_ci']})"
        )

    extra = ("\n" + "\n".join(sc_msgs)) if sc_msgs else ""
    print(
        f"[OK] Standalone verification passed on {summary_path}:\n"
        f"  Track A incumbent: {pooled_a['mean']:.2f} +/- {pooled_a['std_population']:.2f} "
        f"(SE {pooled_a['se']:.2f}, 500 distinct seeds, strat 95% CI {ci_a})\n"
        f"  Track B w0 (30 cohorts): {pooled_w0['mean']:.2f} +/- {pooled_w0['std_population']:.2f} "
        f"(SE {pooled_w0['se']:.2f}, 3000 distinct seeds, >=1092: {ge_1092}/30)\n"
        f"  Track B R18-R42 (2500 pairs): delta {pooled_diff['mean']:+.2f} +/- {pooled_diff['se']:.2f} SE "
        f"(selected {r18['selected_pooled']['mean']:.2f} vs w0 {r18['w0_pooled']['mean']:.2f}){extra}"
    )


def print_report(data: dict[str, Any]) -> None:
    ha = data["hash_audit"]
    ta = data["track_a_own_world"]
    inc = ta["canonical_incumbent"]
    tb = data["track_b_public_reference"]
    lad = tb["r5_compatibility_ladder"]
    w0 = tb["w0_30_cohorts"]
    r18 = tb["r18_r42_paired_2500"]
    pt = tb["paired_reference_tests_r5_r42"]

    print("=== VizdoomTakeCover-v0 Zero-Retraining Verification Report ===")
    print(
        f"Hash audit: {ha['verified_unique_files']} verified on disk, "
        f"{ha['missing_files']} missing, {ha['mismatches']} mismatches"
    )
    print("\n--- Track A (Own-World JAX Reproduction) ---")
    b30 = ta["baselines"]["nov2025_broken_30k"]
    r30 = ta["baselines"]["random_30k"]
    i1 = ta["iteration_1"]
    print(f"  Nov 2025 broken (30k): {b30['mean']:.2f} +/- {b30['std_population']:.2f} (dream {b30['dream_score']:.2f})")
    print(f"  Random (30k):          {r30['mean']:.2f} +/- {r30['std_population']:.2f}")
    print(
        f"  Iter 1 (20k):          {i1['mean']:.2f} +/- {i1['std_population']:.2f} "
        f"(dream {i1['dream_val_score']:.2f}, paired vs Nov25: {i1['paired_vs_nov2025_20k']['mean_delta']:+.2f} "
        f"{i1['paired_vs_nov2025_20k']['bootstrap95_ci']})"
    )
    print(
        f"  Canonical Incumbent (5 cohorts, {inc['distinct_seeds']} distinct seeds): "
        f"{inc['pooled']['mean']:.2f} +/- {inc['pooled']['std_population']:.2f} "
        f"(SE {inc['pooled']['se']:.2f}, min {inc['pooled']['min']}, med {inc['pooled']['median']:.1f}, "
        f"max {inc['pooled']['max']}, timeouts {inc['pooled']['timeouts']}, "
        f"strat 95% CI {inc['pooled']['stratified_bootstrap95_ci']})"
    )
    for c in inc["cohorts"]:
        print(
            f"    - {c['cohort_id']:14s} ({c['seed_start']}..{c['seed_end']}): "
            f"{c['mean']:6.2f} +/- {c['std_population']:6.2f} (timeouts={c['timeouts']})"
        )
    r2 = ta["followups"]["round2_tau130_40k"]
    r4 = ta["followups"]["round4_frozen_transfer_110k"]
    r17 = ta["followups"]["round17_packed255_270k"]
    print(
        f"  R2 (40k):  {r2['mean']:.2f} vs inc {inc['cohorts'][1]['mean']:.2f} "
        f"({r2['paired_vs_incumbent']['mean_delta']:+.2f}, CI {r2['paired_vs_incumbent']['bootstrap95_ci']})"
    )
    print(
        f"  R4 (110k): {r4['mean']:.2f} vs inc {inc['cohorts'][3]['mean']:.2f} "
        f"({r4['paired_vs_incumbent']['mean_delta']:+.2f}, CI {r4['paired_vs_incumbent']['bootstrap95_ci']})"
    )
    print(
        f"  R17 (270k): {r17['mean']:.2f} vs inc {inc['cohorts'][4]['mean']:.2f} "
        f"({r17['paired_vs_incumbent']['mean_delta']:+.2f}, CI {r17['paired_vs_incumbent']['bootstrap95_ci']}, "
        f"dream {r17['dream_val_score_sampled']:.2f})"
    )

    print("\n--- Track B (Imported Public World fd982b9 & R5-R42) ---")
    print(
        f"  R5 Compatibility Ladder (120k, n=100): "
        f"skill5/BGR {lad['skill5_bgr']['mean']:.2f} -> "
        f"skill4/BGR {lad['skill4_bgr']['mean']:.2f} -> "
        f"skill4/RGB24 {lad['skill4_rgb24']['mean']:.2f} "
        f"(color-fix {lad['paired_color_fix_delta']['mean_delta']:+.2f}, "
        f"CI {lad['paired_color_fix_delta']['bootstrap95_ci']})"
    )
    print(
        f"  w0 Pooled ({w0['cohort_count']} cohorts, {w0['distinct_seeds']} distinct seeds): "
        f"{w0['pooled']['mean']:.2f} +/- {w0['pooled']['std_population']:.2f} "
        f"(SE {w0['pooled']['se']:.2f}, min {w0['pooled']['min']}, med {w0['pooled']['median']:.1f}, "
        f"max {w0['pooled']['max']}, timeouts {w0['pooled']['timeouts']}, "
        f"strat 95% CI {w0['pooled']['stratified_bootstrap95_ci']})"
    )
    print(
        f"    Cohort means: [{w0['cohort_mean_min']['mean']:.2f} ({w0['cohort_mean_min']['cohort_id']}), "
        f"{w0['cohort_mean_max']['mean']:.2f} ({w0['cohort_mean_max']['cohort_id']})], "
        f">=1092: {w0['cohorts_ge_1092_count']}/30 ({w0['cohorts_ge_1092']})"
    )
    print(
        f"  R18-R42 Paired ({r18['paired_episodes']} pairs, {r18['distinct_seeds']} distinct seeds): "
        f"selected {r18['selected_pooled']['mean']:.2f} vs w0 {r18['w0_pooled']['mean']:.2f}, "
        f"delta {r18['paired_delta_pooled']['mean_delta']:+.2f} +/- {r18['paired_delta_pooled']['se']:.2f} SE "
        f"(strat 95% CI {r18['paired_delta_pooled']['stratified_bootstrap95_ci']}), "
        f"wins {r18['cohort_wins']}/{r18['round_count']}, >=1092: {r18['selected_ge_1092_count']}/{r18['round_count']}"
    )
    print(
        f"  Paired reference tests excluding zero (R5-R42): "
        f"{pt['excludes_zero_two_sided_vs_w0_count']}/{pt['total_paired_tests_vs_w0']} two-sided vs w0 "
        f"({pt['excludes_zero_positive_vs_w0_count']} positive {pt['excludes_zero_positive_vs_w0_cohorts']}, "
        f"{pt['excludes_zero_negative_vs_w0_count']} negative {pt['excludes_zero_negative_vs_w0_cohorts']}); "
        f"{pt['excludes_zero_two_sided_including_r8_count']}/{pt['total_paired_tests_including_r8_vs_r7']} incl. R8 vs R7"
    )
    sc = data.get("skeptic_checks") or {}
    if sc:
        print("\n--- Skeptic Checks (Zero-Retraining w0 Controls) ---")
        if "w0_unseeded_sequential_new_episode_100" in sc:
            u = sc["w0_unseeded_sequential_new_episode_100"]
            print(
                f"  Check 1 (unseeded sequential new_episode, n=100): "
                f"{u['mean']:.2f} +/- {u['std_population']:.2f} (SE {u['se']:.2f}, "
                f"min {u['min']}, med {u['median']:.1f}, max {u['max']}, timeouts {u['timeouts']}, "
                f"CI {u['bootstrap95_ci']})"
            )
        if "w0_deterministic_mean_inference_120k" in sc:
            m = sc["w0_deterministic_mean_inference_120k"]
            mp = m["paired_vs_posterior"]
            print(
                f"  Check 2 (deterministic --inference mean, 120k, n=100): "
                f"{m['mean']:.2f} +/- {m['std_population']:.2f} (SE {m['se']:.2f}, "
                f"min {m['min']}, med {m['median']:.1f}, max {m['max']}, timeouts {m['timeouts']}, "
                f"paired vs posterior {m['paired_posterior_mean']:.2f}: {mp['mean_delta']:+.2f}, CI {mp['bootstrap95_ci']})"
            )


def format_compact_json(obj: Any, indent: int = 2) -> str:
    """Pretty-print JSON while keeping numeric arrays compact on single lines."""
    import re

    raw = json.dumps(obj, indent=indent)
    # Collapse lists of pure numbers onto a single line for compact, readable git diffs
    compact = re.sub(
        r"\[\s+((?:-?\d+(?:\.\d+)?,\s*)+-?\d+(?:\.\d+)?)\s+\]",
        lambda m: "[" + re.sub(r"\s+", " ", m.group(1)).replace(" ,", ",") + "]",
        raw,
    )
    return compact + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Path to raw artifacts directory (default: <repo-root>/artifacts)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output summary JSON path (default: <repo-root>/docs/data/vizdoom_verified_results.json)",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPLICATES,
        help="Number of bootstrap resamples (default: 50000)",
    )
    parser.add_argument(
        "--verify-summary",
        type=Path,
        default=None,
        help="Verify an existing summary JSON without requiring artifacts/",
    )
    parser.add_argument(
        "--merge-skeptic-checks",
        type=Path,
        default=None,
        help="Optional JSON file with skeptic_checks to merge into the output",
    )
    args = parser.parse_args()

    if args.verify_summary is not None:
        verify_summary_standalone(args.verify_summary, bootstrap_replicates=args.bootstrap_replicates)
        return 0

    repo_root = args.repo_root.resolve()
    art_dir = (args.artifacts_dir or (repo_root / "artifacts")).resolve()
    out_path = (args.output or (repo_root / "docs" / "data" / "vizdoom_verified_results.json")).resolve()

    existing_skeptic: dict[str, Any] | None = None
    if args.merge_skeptic_checks is not None:
        existing_skeptic = load_json(args.merge_skeptic_checks)
    elif out_path.exists():
        try:
            prev = load_json(out_path)
            if isinstance(prev.get("skeptic_checks"), dict) and prev["skeptic_checks"]:
                existing_skeptic = prev["skeptic_checks"]
        except Exception:
            existing_skeptic = None

    data = build_from_artifacts(
        repo_root=repo_root,
        art_dir=art_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        preserve_skeptic_checks=existing_skeptic,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_compact_json(data, indent=2), encoding="utf-8")
    print_report(data)
    print(f"\nWrote verified summary to {out_path} ({out_path.stat().st_size:,} bytes)")
    # Immediately self-verify the written summary using standalone mode!
    verify_summary_standalone(out_path, bootstrap_replicates=args.bootstrap_replicates)
    return 0


if __name__ == "__main__":
    sys.exit(main())
