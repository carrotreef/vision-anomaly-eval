"""Command line entry point."""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

from .core import InputError, compare, evaluate, gates, read_rows_with_sha256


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
    if "comparison" in report:
        comparison = report["comparison"]
        values.append(("image_delta", "", comparison["image"]))
        if comparison["pixel"] is not None:
            values.append(("pixel_delta", "", comparison["pixel"]))
        for name, result in comparison["by_category"].items():
            values.append(("image_category_delta", name, result["image"]))
            if result["pixel"] is not None:
                values.append(("pixel_category_delta", name, result["pixel"]))
        for scope in ("image_category_macro", "pixel_category_macro"):
            if comparison[scope] is not None:
                values.append((scope + "_delta", "", comparison[scope]))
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
    ev.add_argument("--min-image-recall", type=float, help="minimum recall at frozen image threshold")
    ev.add_argument("--min-image-ap", type=float, help="minimum image average precision")
    ev.add_argument("--max-test-fn", type=int, help="maximum missed anomalous test images")
    ev.add_argument("--baseline-scores", type=Path, help="matched baseline JSONL/CSV, not a report")
    ev.add_argument("--bootstrap-resamples", type=int, help="paired group resamples (default 1000; 0 disables)")
    ev.add_argument("--bootstrap-seed", type=int, help="paired group bootstrap seed (default 42)")
    ev.add_argument("--max-category-auroc-drop", type=float, help="CI worst per-category AUROC drop gate")
    ev.add_argument("--run-tag", help="optional public-safe run label, no paths or credentials")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            with args.output.open("x", encoding="utf-8", newline="\n") as handle:
                for row in demo_rows(args.seed):
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            return 0
        if args.run_tag is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.run_tag):
            raise InputError("run_tag must be a 1-64 character simple label")
        if args.baseline_scores is None and any(value is not None for value in
                (args.bootstrap_resamples, args.bootstrap_seed, args.max_category_auroc_drop)):
            raise InputError("bootstrap and category drop options require baseline scores")
        inputs = [args.input] + ([args.baseline_scores] if args.baseline_scores else [])
        outputs = [path for path in (args.json_path, args.csv_path) if path]
        # Both inputs may name the same valid score file for an identity check;
        # neither input nor another output may be overwritten by a report.
        for i, output in enumerate(outputs):
            for protected in [*inputs, *outputs[:i]]:
                if (output.resolve() == protected.resolve()
                        or (output.exists() and protected.exists() and output.samefile(protected))):
                    raise InputError("input and report paths must be distinct")
        rows, sha = read_rows_with_sha256(args.input)
        options = dict(target_fpr=args.target_fpr, require_groups=args.require_groups,
                       connectivity=args.connectivity, pixel_threshold=args.pixel_threshold)
        if args.baseline_scores:
            baseline, baseline_sha = read_rows_with_sha256(args.baseline_scores)
            report = compare(rows, baseline, **options,
                             bootstrap_resamples=(1000 if args.bootstrap_resamples is None
                                                  else args.bootstrap_resamples),
                             bootstrap_seed=42 if args.bootstrap_seed is None else args.bootstrap_seed)
            report["comparison"]["baseline_input_sha256"] = baseline_sha
        else:
            report = evaluate(rows, **options)
        report["input_sha256"] = sha
        report["run_tag"] = args.run_tag
        report["gates"] = gates(report, min_image_auroc=args.min_image_auroc,
                                max_test_fpr=args.max_test_fpr, min_pixel_aupro=args.min_pixel_aupro,
                                min_image_recall=args.min_image_recall, min_image_ap=args.min_image_ap,
                                max_test_fn=args.max_test_fn, max_category_auroc_drop=args.max_category_auroc_drop)
        serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.json_path:
            args.json_path.write_text(serialized, encoding="utf-8")
        else:
            print(serialized, end="")
        if args.csv_path:
            rows = list(_csv_rows(report))
            with args.csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        return 1 if report["gates"]["pass"] is False else 0
    except (InputError, OSError, UnicodeError, csv.Error) as exc:
        # Avoid echoing arbitrary local file paths in console diagnostics.
        detail = str(exc) if isinstance(exc, InputError) else type(exc).__name__
        print(f"vision-anomaly-eval: {detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
