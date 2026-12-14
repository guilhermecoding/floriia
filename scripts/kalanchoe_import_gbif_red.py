"""CLI entry point for FloriIA GBIF Kalanchoe blossfeldiana Red Flower Curation.

Usage:
    python scripts/kalanchoe_import_gbif_red.py
    python scripts/kalanchoe_import_gbif_red.py --allow-non-commercial
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kalanchoe_ai.gbif import run_gbif_red_curation


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and validate red Kalanchoe blossfeldiana flowers from GBIF.")
    parser.add_argument(
        "--collection-root",
        default=str(ROOT / "data" / "kalanchoe" / "gbif_import" / "GBIF_Kalanchoe_blossfeldiana_Red_Flowers"),
        help="Target collection root directory.",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Allow CC BY-NC / CC BY-NC-SA licenses (default: False, commercial-safe licenses only).",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force fresh API query to GBIF instead of reusing cached metadata.",
    )
    args = parser.parse_args()

    summary = run_gbif_red_curation(
        collection_root=args.collection_root,
        existing_dataset_root=ROOT / "data" / "kalanchoe" / "dataset",
        checkpoint_path=ROOT / "checkpoints" / "kalanchoe" / "best.pt",
        mapping_path=ROOT / "configs" / "kalanchoe_mapping.json",
        allow_non_commercial=bool(args.allow_non_commercial),
        strict_accepted_name_only=True,
        exclude_herbarium_specimens=True,
        force_refresh_api=bool(args.force_refresh),
    )
    print("\n=== GBIF RED KALANCHOE CURATION SUMMARY ===")
    print(json.dumps(summary["counts"], indent=2))
    print("\n=== LICENSE DISTRIBUTION ===")
    print(json.dumps(summary["license_distribution"], indent=2))
    print("\n=== QC SHEETS ===")
    print(json.dumps(summary["qc_sheets"], indent=2))


if __name__ == "__main__":
    main()
