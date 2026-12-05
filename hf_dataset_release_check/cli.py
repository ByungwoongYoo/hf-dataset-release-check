from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from .check import CardError, Inventory, differences, inspect


def print_inventory(inventory: Inventory, title: str) -> None:
    print(title)
    for split in inventory.splits:
        print(f"  {split.config}/{split.name}: {len(split.files)} Parquet file(s), {split.rows} rows")
        for shard in split.files:
            schema = ", ".join(f"{name}: {dtype}" for name, dtype in shard.fields.items())
            print(f"    {shard.path} ({shard.rows} rows) [{schema}]")
    for item in inventory.diagnostics:
        print(f"  {item.severity.upper()} {item.code} [{item.config}/{item.split}] {item.detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a local Hugging Face Parquet release.")
    parser.add_argument("directory", type=Path, help="Dataset folder containing README.md")
    parser.add_argument("--baseline", type=Path, help="Previous local release folder to compare")
    parser.add_argument("--json", action="store_true", help="Emit a JSON report")
    args = parser.parse_args(argv)
    try:
        current = inspect(args.directory)
        baseline = inspect(args.baseline) if args.baseline is not None else None
    except (CardError, OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=True))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    changes = differences(baseline, current) if baseline is not None else None
    if args.json:
        current_report = asdict(current)
        for split, report in zip(current.splits, current_report["splits"]):
            report["rows"] = split.rows
        print(json.dumps({
            **current_report,
            "baseline_diagnostics": [asdict(item) for item in baseline.diagnostics] if baseline else None,
            "changes": changes,
        }, ensure_ascii=True, indent=2))
    else:
        print_inventory(current, "Current release")
        if changes is not None:
            print("Changes from baseline")
            if not changes:
                print("  No differences in the inspected metadata.")
            for item in changes:
                print(f"  {item['config']}/{item['split']}: rows {item['rows_before']} -> {item['rows_after']}")
                if item["patterns_before"] != item["patterns_after"]:
                    print(f"    Paths: {item['patterns_before']} -> {item['patterns_after']}")
                for file in item["added_files"]:
                    print(f"    Added {file}")
                for file in item["removed_files"]:
                    print(f"    Removed {file}")
                for file in item["changed_files"]:
                    print(f"    Changed {file['path']}: rows {file['rows_before']} -> {file['rows_after']}")
                    for name in sorted(file["fields_before"].keys() | file["fields_after"].keys()):
                        before = file["fields_before"].get(name, "(absent)")
                        after = file["fields_after"].get(name, "(absent)")
                        if before != after:
                            print(f"      {name}: {before} -> {after}")
            for item in baseline.diagnostics:
                print(f"  BASELINE {item.severity.upper()} {item.code} [{item.config}/{item.split}] {item.detail}")
    return int(current.invalid or (baseline is not None and baseline.invalid))
