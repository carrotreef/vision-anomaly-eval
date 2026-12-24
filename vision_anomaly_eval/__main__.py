"""Command line entry point."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

from .core import InputError, evaluate, gates, read_rows


def demo_rows(seed=42):
    """Reproducible stand-in scores to demonstrate evaluation (no model/data)."""
    rng = random.Random(seed)
    rows = [{"id": f"train-{i:02d}", "split": "train", "group": f"train-{i:02d}"}
            for i in range(8)]
    for i in range(40):
        rows.append({"id": f"cal-{i:02d}", "split": "calibration",
                     "group": f"cal-{i:02d}", "label": 0,
                     "score": round(rng.uniform(0.05, 0.55), 3)})
    for i in range(60):
        label = i % 2
        category = "surface" if (i // 2) % 2 else "assembly"
        mask = [[0, 0, 0], [0, label, 0], [0, 0, 0]]
        scores = [[round(rng.uniform(0, 0.42), 3) for _ in range(3)] for _ in range(3)]
        if label:
            scores[1][1] = round(rng.uniform(0.3, 0.95), 3)
        image = round(rng.uniform(0.2, 0.9) if label else rng.uniform(0.05, 0.65), 3)
        rows.append({"id": f"test-{i:02d}", "split": "test", "group": f"test-{i:02d}",
                     "category": category, "label": label, "score": image,
                     "mask": mask, "score_map": scores})
    return rows


def _csv_rows(report):
    columns = ("count", "positives", "negatives", "auroc", "average_precision",
               "tp", "tn", "fp", "fn", "precision", "recall", "f1", "fpr",
               "aupro", "aupro_fpr_limit", "connectivity", "regions", "categories")
    values = [("image", "", report["image"])]
    if report["pixel"] is not None:
        values.append(("pixel", "", report["pixel"]))
    values.extend(("image_category", name, info) for name, info in report["by_category"].items())
    values.extend(("pixel_category", name, info) for name, info in report["pixel_by_category"].items())
    for scope in ("image_category_macro", "pixel_category_macro"):
        if report[scope] is not None:
            values.append((scope, "", report[scope]))
    for scope, category, info in values:
        merged = {**info, **info.get("at_threshold", {})}
        # Spreadsheet formulas in user-supplied category labels are text.
        if category.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
            category = "'" + category
        yield {"scope": scope, "category": category, **{key: merged.get(key) for key in columns}}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vision-anomaly-eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="generate stand-in evaluation input")
    demo.add_argument("output", type=Path)
    demo.add_argument("--seed", type=int, default=42)
    ev = sub.add_parser("evaluate", help="evaluate precomputed anomaly scores")
    ev.add_argument("input", type=Path, help="JSONL or CSV")
    ev.add_argument("--target-fpr", type=float, default=0.05)
    ev.add_argument("--require-groups", action="store_true")
    ev.add_argument("--json", type=Path, dest="json_path", help="write JSON report (default stdout)")
    ev.add_argument("--csv", type=Path, dest="csv_path", help="write metrics CSV")
    ev.add_argument("--connectivity", type=int, choices=(4, 8), default=8,
                    help="GT component connectivity for AUPRO (default 8)")
    ev.add_argument("--pixel-threshold", type=float,
                    help="externally calibrated fixed cutoff for pixel error diagnostics")
    ev.add_argument("--min-pixel-aupro", type=float, help="CI AUPRO@0.30 gate")
    ev.add_argument("--min-image-auroc", type=float, help="CI acceptance gate")
    ev.add_argument("--max-test-fpr", type=float, help="CI acceptance gate")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            with args.output.open("x", encoding="utf-8", newline="\n") as handle:
                for row in demo_rows(args.seed):
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            return 0
        outputs = [path for path in (args.json_path, args.csv_path) if path]
        resolved = [path.resolve() for path in [args.input, *outputs]]
        if len(set(resolved)) != len(resolved):
            raise InputError("input and report paths must be distinct")
        # Prevent overwriting input via existing hard links as well as symlinks.
        existing = [path for path in [args.input, *outputs] if path.exists()]
        if any(a.samefile(b) for i, a in enumerate(existing) for b in existing[i+1:]):
            raise InputError("input and report paths must be distinct")
        report = evaluate(read_rows(args.input), target_fpr=args.target_fpr,
                          require_groups=args.require_groups, connectivity=args.connectivity,
                          pixel_threshold=args.pixel_threshold)
        report["gates"] = gates(report, min_image_auroc=args.min_image_auroc,
                                max_test_fpr=args.max_test_fpr, min_pixel_aupro=args.min_pixel_aupro)
        serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.json_path:
            args.json_path.write_text(serialized, encoding="utf-8")
        else:
            print(serialized, end="")
        if args.csv_path:
            rows = list(_csv_rows(report))
            with args.csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return 0 if report["gates"]["pass"] else 1
    except (InputError, OSError, UnicodeError, csv.Error) as exc:
        # Avoid echoing arbitrary local file paths in console diagnostics.
        detail = str(exc) if isinstance(exc, InputError) else type(exc).__name__
        print(f"vision-anomaly-eval: {detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
