"""Partial reproduction of SEC on UCI Optdigits.

Compares K-means, spectral clustering, SEC/SC, and SEC/LR on a 60/40
seen-unseen split. The main table fixes mu at the Optdigits values in
Table IV of Nie et al. (mu = 1e-6 for SEC/SC, mu = 1e-3 for SEC/LR).
A separate sweep varies mu on the first split only.

Plain spectral clustering is SEC/SC with mu = 0. Its unseen labels still
use the linear map W, b, which is the paper's SEC/SC (mu -> 0) extension.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sec import (
    clustering_accuracy,
    embed_and_assign,
    global_linearity_matrix,
    kmeans_labels,
    knn_affinity,
    load_optdigits,
    local_regression_laplacian,
    normalized_laplacian,
    seen_unseen_split,
    self_check,
)

N_CLUSTERS = 10
N_NEIGHBORS = 5
GAMMA = 1.0
SEC_SC_MU = 1e-6
SEC_LR_MU = 1e-3
SWEEP_MUS = (1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9)

# Published Optdigits accuracies, in percent.
# Unseen spectral clustering is Table III's SEC/SC (mu -> 0), not Nyström.
PAPER = {
    "kmeans": {"seen": 85.3, "seen_std": 0.8, "unseen": 85.4, "unseen_std": 0.5},
    "sc": {"seen": 86.4, "seen_std": 2.8, "unseen": 85.8, "unseen_std": 2.8},
    "sec_sc": {"seen": 86.6, "seen_std": 2.9, "unseen": 86.0, "unseen_std": 2.7},
    "sec_lr": {"seen": 90.5, "seen_std": 1.8, "unseen": 90.0, "unseen_std": 1.8},
}
METHOD_ORDER = ("kmeans", "sc", "sec_sc", "sec_lr")
METHOD_LABELS = {
    "kmeans": "K-means",
    "sc": "Spectral clustering",
    "sec_sc": "SEC/SC",
    "sec_lr": "SEC/LR",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("optdigits.tra"))
    parser.add_argument("--test", type=Path, default=Path("optdigits.tes"))
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rotation-inits", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def graph_matrices(seen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    affinity = knn_affinity(seen, n_neighbors=N_NEIGHBORS)
    normalized = normalized_laplacian(affinity)
    linearity = global_linearity_matrix(seen, gamma=GAMMA)
    local = local_regression_laplacian(seen, n_neighbors=N_NEIGHBORS, gamma=GAMMA)
    return normalized, linearity, local


def evaluate_split(
    seen: np.ndarray,
    seen_labels: np.ndarray,
    unseen: np.ndarray,
    unseen_labels: np.ndarray,
    normalized: np.ndarray,
    linearity: np.ndarray,
    local: np.ndarray,
    seed: int,
    rotation_inits: int,
) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {}

    started = time.perf_counter()
    pred_seen, pred_unseen = kmeans_labels(seen, unseen, N_CLUSTERS, seed=seed)
    scores["kmeans"] = {
        "seen": clustering_accuracy(seen_labels, pred_seen),
        "unseen": clustering_accuracy(unseen_labels, pred_unseen),
        "seconds": time.perf_counter() - started,
    }

    spectral_targets = {
        "sc": normalized,
        "sec_sc": normalized + SEC_SC_MU * linearity,
        "sec_lr": local + SEC_LR_MU * linearity,
    }
    for name, matrix in spectral_targets.items():
        started = time.perf_counter()
        pred_seen, pred_unseen = embed_and_assign(
            matrix,
            seen,
            unseen,
            n_clusters=N_CLUSTERS,
            gamma=GAMMA,
            n_init=rotation_inits,
            seed=seed,
        )
        scores[name] = {
            "seen": clustering_accuracy(seen_labels, pred_seen),
            "unseen": clustering_accuracy(unseen_labels, pred_unseen),
            "seconds": time.perf_counter() - started,
        }
    return scores


def mu_sweep(
    seen: np.ndarray,
    seen_labels: np.ndarray,
    unseen: np.ndarray,
    unseen_labels: np.ndarray,
    normalized: np.ndarray,
    linearity: np.ndarray,
    local: np.ndarray,
    seed: int,
    rotation_inits: int,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    bases = {"sec_sc": normalized, "sec_lr": local}
    for method, base in bases.items():
        for mu in SWEEP_MUS:
            started = time.perf_counter()
            pred_seen, pred_unseen = embed_and_assign(
                base + mu * linearity,
                seen,
                unseen,
                n_clusters=N_CLUSTERS,
                gamma=GAMMA,
                n_init=rotation_inits,
                seed=seed,
            )
            rows.append(
                {
                    "method": method,
                    "mu": mu,
                    "seen": clustering_accuracy(seen_labels, pred_seen),
                    "unseen": clustering_accuracy(unseen_labels, pred_unseen),
                    "seconds": time.perf_counter() - started,
                }
            )
            print(
                f"  sweep {METHOD_LABELS[method]} mu={mu:.0e} "
                f"seen={100 * rows[-1]['seen']:.1f} "
                f"unseen={100 * rows[-1]['unseen']:.1f} "
                f"({rows[-1]['seconds']:.1f}s)",
                flush=True,
            )
    return rows


def write_split_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    fieldnames = ["split", "seed", "method", "seen", "unseen", "seconds"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_sweep_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    fieldnames = ["method", "mu", "seen", "unseen", "seconds"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, float | int | str]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for method in METHOD_ORDER:
        seen = np.array([float(row["seen"]) for row in rows if row["method"] == method])
        unseen = np.array([float(row["unseen"]) for row in rows if row["method"] == method])
        summary[method] = {
            "seen_mean": float(seen.mean() * 100),
            "seen_std": float(seen.std(ddof=1) * 100) if len(seen) > 1 else 0.0,
            "unseen_mean": float(unseen.mean() * 100),
            "unseen_std": float(unseen.std(ddof=1) * 100) if len(unseen) > 1 else 0.0,
            "paper_seen": PAPER[method]["seen"],
            "paper_unseen": PAPER[method]["unseen"],
        }
    return summary


def plot_comparison(summary: dict[str, dict[str, float]], path: Path) -> None:
    labels = [METHOD_LABELS[method] for method in METHOD_ORDER]
    x = np.arange(len(labels))
    width = 0.18
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    ours_seen = [summary[method]["seen_mean"] for method in METHOD_ORDER]
    ours_unseen = [summary[method]["unseen_mean"] for method in METHOD_ORDER]
    paper_seen = [summary[method]["paper_seen"] for method in METHOD_ORDER]
    paper_unseen = [summary[method]["paper_unseen"] for method in METHOD_ORDER]
    seen_err = [summary[method]["seen_std"] for method in METHOD_ORDER]
    unseen_err = [summary[method]["unseen_std"] for method in METHOD_ORDER]
    axis.bar(x - 1.5 * width, ours_seen, width, yerr=seen_err, label="Ours, seen", capsize=3)
    axis.bar(x - 0.5 * width, paper_seen, width, label="Paper, seen")
    axis.bar(x + 0.5 * width, ours_unseen, width, yerr=unseen_err, label="Ours, unseen", capsize=3)
    axis.bar(x + 1.5 * width, paper_unseen, width, label="Paper, unseen")
    axis.set_xticks(x, labels)
    axis.set_ylabel("Clustering accuracy (%)")
    axis.set_ylim(0, 100)
    axis.set_title("Optdigits: our splits versus Nie et al. Tables II and III")
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_sweep(rows: list[dict[str, float | str]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    for method in ("sec_sc", "sec_lr"):
        subset = [row for row in rows if row["method"] == method]
        axis.plot(
            [float(row["mu"]) for row in subset],
            [100 * float(row["seen"]) for row in subset],
            marker="o",
            label=METHOD_LABELS[method],
        )
    axis.set_xscale("log")
    axis.set_xlabel("Linearity weight mu")
    axis.set_ylabel("Seen-set accuracy (%)")
    axis.set_title("Optdigits in-sample accuracy as mu varies (one split)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    print("Running formula checks...", flush=True)
    self_check()
    print("Formula checks passed.", flush=True)
    if args.check_only:
        return

    features, labels = load_optdigits(str(args.train), str(args.test))
    print(
        f"Pooled Optdigits: {features.shape[0]} points, {features.shape[1]} features, "
        f"{len(np.unique(labels))} classes",
        flush=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split_rows: list[dict[str, float | int | str]] = []
    first_matrices: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    for split in range(args.splits):
        seed = args.seed + split
        print(f"Split {split + 1}/{args.splits} (seed {seed})", flush=True)
        seen, seen_y, unseen, unseen_y = seen_unseen_split(features, labels, seed=seed)
        started = time.perf_counter()
        normalized, linearity, local = graph_matrices(seen)
        print(f"  built Laplacians in {time.perf_counter() - started:.1f}s", flush=True)
        scores = evaluate_split(
            seen,
            seen_y,
            unseen,
            unseen_y,
            normalized,
            linearity,
            local,
            seed=seed,
            rotation_inits=args.rotation_inits,
        )
        for method in METHOD_ORDER:
            row = {"split": split, "seed": seed, "method": method, **scores[method]}
            split_rows.append(row)
            print(
                f"  {METHOD_LABELS[method]:22s} "
                f"seen={100 * scores[method]['seen']:.1f}  "
                f"unseen={100 * scores[method]['unseen']:.1f}  "
                f"({scores[method]['seconds']:.1f}s)",
                flush=True,
            )
        if split == 0:
            first_matrices = (seen, seen_y, unseen, unseen_y, normalized, linearity, local)

    write_split_csv(args.output_dir / "optdigits_splits.csv", split_rows)
    summary = summarize(split_rows)
    plot_comparison(summary, args.output_dir / "optdigits_comparison.png")

    sweep_rows: list[dict[str, float | str]] = []
    if not args.skip_sweep:
        if first_matrices is None:
            raise RuntimeError("mu sweep needs the first split")
        print("Mu sweep on split 0", flush=True)
        seen, seen_y, unseen, unseen_y, normalized, linearity, local = first_matrices
        sweep_rows = mu_sweep(
            seen,
            seen_y,
            unseen,
            unseen_y,
            normalized,
            linearity,
            local,
            seed=args.seed,
            rotation_inits=args.rotation_inits,
        )
        write_sweep_csv(args.output_dir / "optdigits_mu_sweep.csv", sweep_rows)
        plot_sweep(sweep_rows, args.output_dir / "optdigits_mu_sweep.png")

    payload = {
        "dataset": "optdigits",
        "n_points": int(features.shape[0]),
        "n_features": int(features.shape[1]),
        "seen_ratio": 0.6,
        "n_splits": args.splits,
        "rotation_inits": args.rotation_inits,
        "k": N_NEIGHBORS,
        "gamma": GAMMA,
        "sec_sc_mu": SEC_SC_MU,
        "sec_lr_mu": SEC_LR_MU,
        "summary_percent": summary,
    }
    (args.output_dir / "optdigits_summary.json").write_text(json.dumps(payload, indent=2))
    print("Wrote results to", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
