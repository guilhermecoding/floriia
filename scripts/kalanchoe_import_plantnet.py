"""CLI entry point for incremental, resumable Pl@ntNet flower curation blocks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kalanchoe_ai.plantnet import run_plantnet_blocks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run resumable multi-core Pl@ntNet Kalanchoe blossfeldiana flower curation blocks."
    )
    parser.add_argument("--block-size", type=int, default=1000, help="Candidates per block.")
    parser.add_argument("--num-blocks", type=int, default=3, help="How many blocks to execute in this run.")
    parser.add_argument(
        "--target-verified",
        type=int,
        default=0,
        help="Optional early stop once cumulative verified images reaches this count (0 = run all num-blocks).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Optional per-class cap (0 = unlimited, keep all valid flowers).",
    )
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--cpu-workers", type=int, default=6)
    parser.add_argument("--reset-all", action="store_true", help="Reset previous Pl@ntNet import state and start from Block 1.")
    args = parser.parse_args()

    audit = run_plantnet_blocks(
        import_root=ROOT / "data" / "kalanchoe" / "plantnet_import",
        existing_dataset_dir=ROOT / "data" / "kalanchoe" / "dataset",
        existing_metadata_csv=ROOT / "data" / "kalanchoe" / "metadata.csv",
        checkpoint_path=ROOT / "checkpoints" / "kalanchoe" / "best.pt",
        mapping_path=ROOT / "configs" / "kalanchoe_mapping.json",
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        target_verified=args.target_verified,
        max_per_class=args.max_per_class,
        download_workers=args.download_workers,
        cpu_workers=args.cpu_workers,
        reset_all=args.reset_all,
        qc_grid_out=ROOT / "outputs" / "kalanchoe" / "plantnet_color_qc_grid.png",
    )
    print("\n=== PLANTNET CUMULATIVE AUDIT ===")
    print(json.dumps(audit["curation_run_summary"], indent=2))
    print("Annotations:", json.dumps(audit["individual_flower_annotations"], indent=2))


if __name__ == "__main__":
    main()
