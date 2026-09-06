"""
Split creation for the AI-generated image detection project.

Why this file exists (and isn't just `sklearn.train_test_split`):

1. LEAKAGE ACROSS SPLITS. Datasets like GenImage/AI-GenBench/Synthbuster
   often contain multiple images derived from the same source real photo
   (e.g. an inpainted / re-generated variant) or multiple crops/renders of
   the same underlying scene. If sibling images land in both train and
   test, the model can memorize scene identity instead of learning
   generator artifacts, inflating reported accuracy. We split by a
   `group_id` (source image / scene), never by raw filename.

2. UNSEEN-GENERATOR EVALUATION. Your synopsis's expected outcome list
   includes "evaluate performance on images from unseen AI generators."
   That needs a *held-out generator* test set, separate from the normal
   in-distribution test set - so this script produces both.

3. REPRODUCIBLE, INSPECTABLE MANIFESTS. Instead of re-scanning folders at
   train time, we write CSV manifests once. Every downstream script
   (dataset.py, trainer.py, evaluator.py) reads the same manifest, so a
   split can be diffed/version-controlled and re-used across baseline and
   multi-domain experiments.

Expected input: datasets/metadata/labels.csv and
datasets/metadata/generator_info.csv (per the project's dataset layout),
with at least these columns in labels.csv:
    path, label, dataset_source, group_id
label: 0 = real, 1 = ai_generated
generator_info.csv adds:
    dataset_source, generator_name

Output (written to datasets/metadata/splits/):
    train.csv, val.csv, test.csv, test_unseen_generators.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SplitConfig:
    labels_csv: Path
    generator_info_csv: Path
    output_dir: Path
    val_frac: float = 0.10
    test_frac: float = 0.15
    # Generators entirely withheld from train/val and routed into
    # test_unseen_generators.csv, to measure generalization.
    holdout_generators: tuple[str, ...] = ()
    seed: int = 42


def _assign_groups_to_splits(
    group_ids: np.ndarray, val_frac: float, test_frac: float, seed: int
) -> dict[str, str]:
    """Shuffle unique group_ids once and cut into train/val/test.

    Splitting at the group level (not the row level) is what actually
    prevents leakage - two rows sharing a group_id always land in the
    same split.
    """
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(group_ids)
    rng.shuffle(unique_groups)

    n = len(unique_groups)
    n_val = int(round(n * val_frac))
    n_test = int(round(n * test_frac))

    val_groups = set(unique_groups[:n_val])
    test_groups = set(unique_groups[n_val : n_val + n_test])
    train_groups = set(unique_groups[n_val + n_test :])

    assignment: dict[str, str] = {}
    for g in train_groups:
        assignment[g] = "train"
    for g in val_groups:
        assignment[g] = "val"
    for g in test_groups:
        assignment[g] = "test"
    return assignment


def build_splits(cfg: SplitConfig) -> dict[str, pd.DataFrame]:
    labels = pd.read_csv(cfg.labels_csv)
    required = {"path", "label", "dataset_source", "group_id"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"labels.csv is missing required columns: {missing}")

    gen_info = pd.read_csv(cfg.generator_info_csv)
    df = labels.merge(gen_info, on="dataset_source", how="left")
    df["generator_name"] = df["generator_name"].fillna("real")

    # 1. Carve out held-out generators BEFORE splitting the rest, so their
    #    images never leak into train/val via shared group_ids.
    is_holdout = df["generator_name"].isin(cfg.holdout_generators)
    holdout_df = df[is_holdout].copy()
    remaining_df = df[~is_holdout].copy()

    # 2. Split the remaining data by group_id.
    assignment = _assign_groups_to_splits(
        remaining_df["group_id"].to_numpy(),
        cfg.val_frac,
        cfg.test_frac,
        cfg.seed,
    )
    remaining_df["split"] = remaining_df["group_id"].map(assignment)

    splits = {
        "train": remaining_df[remaining_df["split"] == "train"].drop(columns="split"),
        "val": remaining_df[remaining_df["split"] == "val"].drop(columns="split"),
        "test": remaining_df[remaining_df["split"] == "test"].drop(columns="split"),
        "test_unseen_generators": holdout_df,
    }
    return splits


def _print_report(splits: dict[str, pd.DataFrame]) -> None:
    print("\nSplit summary (rows | real | ai_generated | unique generators)")
    for name, d in splits.items():
        if len(d) == 0:
            print(f"  {name:24s}: 0 rows (skipped)")
            continue
        n_real = int((d["label"] == 0).sum())
        n_fake = int((d["label"] == 1).sum())
        n_gen = d["generator_name"].nunique()
        print(f"  {name:24s}: {len(d):6d} | {n_real:6d} | {n_fake:6d} | {n_gen}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", type=Path, default=Path("datasets/metadata/labels.csv"))
    parser.add_argument(
        "--generator-info-csv", type=Path, default=Path("datasets/metadata/generator_info.csv")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/metadata/splits"))
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument(
        "--holdout-generators",
        type=str,
        nargs="*",
        default=[],
        help="Generator names to withhold entirely, e.g. --holdout-generators midjourney-v6 flux-1",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = SplitConfig(
        labels_csv=args.labels_csv,
        generator_info_csv=args.generator_info_csv,
        output_dir=args.output_dir,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        holdout_generators=tuple(args.holdout_generators),
        seed=args.seed,
    )

    splits = build_splits(cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        out_path = cfg.output_dir / f"{name}.csv"
        d.to_csv(out_path, index=False)
        print(f"Wrote {len(d)} rows -> {out_path}")

    _print_report(splits)


if __name__ == "__main__":
    main()