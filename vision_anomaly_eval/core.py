"""Model-independent anomaly scores, validation, and evaluation."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


class InputError(ValueError):
    """Invalid evaluation input."""


_FIELDS = {"id", "split", "group", "category", "label", "score", "mask", "score_map"}
_SPLITS = {"train", "calibration", "test"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError("duplicate JSON key")
        result[key] = value
    return result


class _HashReader(io.RawIOBase):
    """Hash precisely the original bytes consumed by the parser."""
    def __init__(self, raw, digest):
        self.raw = raw
        self.digest = digest

    def readable(self):
        return True

    def readinto(self, buffer):
        n = self.raw.readinto(buffer)
        if n:
            self.digest.update(memoryview(buffer)[:n])
        return n


def _parse_rows(path, handle):
    if path.suffix.lower() == ".csv":
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise InputError("duplicate CSV column")
        if not {"id", "split"} <= set(fields) or set(fields) - (_FIELDS - {"mask", "score_map"}):
            raise InputError("invalid CSV header (required: id, split)")
        rows = []
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise InputError(f"CSV row {line}: wrong field count")
            item = {k: v for k, v in row.items() if v != ""}
            try:
                if "label" in item:
                    item["label"] = int(item["label"])
                if "score" in item:
                    item["score"] = float(item["score"])
            except ValueError:
                raise InputError(f"CSV row {line}: invalid label or score") from None
            rows.append(item)
        return rows
    if path.suffix.lower() != ".jsonl":
        raise InputError("use a .jsonl or .csv file")
    rows = []
    for line, raw in enumerate(handle, 1):
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw, object_pairs_hook=_unique_object))
        except (ValueError, TypeError):
            raise InputError(f"JSONL line {line}: invalid JSON or duplicate key") from None
    return rows


def read_rows_with_sha256(path: Path):
    """Return input rows and the SHA-256 of the same consumed byte stream."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as raw:
        with io.TextIOWrapper(io.BufferedReader(_HashReader(raw, digest)),
                              encoding="utf-8-sig", newline="") as handle:
            rows = _parse_rows(path, handle)
    return rows, digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read JSONL (including optional maps) or CSV (image scores only)."""
    return read_rows_with_sha256(path)[0]


def _label(value: Any) -> int:
    if type(value) is not int or value not in (0, 1):
        raise InputError("label/mask values must be integers 0 or 1")
    return value


def _score(value: Any) -> float:
    if type(value) not in (int, float):
        raise InputError("score must be a finite number")
    try:
        value = float(value)
    except OverflowError:
        raise InputError("score must be a finite number") from None
    if not math.isfinite(value):
        raise InputError("score must be a finite number")
    return value


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise InputError(f"{name} must be a nonempty string without surrounding whitespace")
    return value


def _maps(mask, scores):
    if not isinstance(mask, list) or not mask or not isinstance(scores, list) or len(mask) != len(scores):
        raise InputError("mask and score_map must be nonempty rectangular arrays of equal shape")
    width = len(mask[0]) if isinstance(mask[0], list) else 0
    if not width:
        raise InputError("empty or malformed mask row")
    labels, values = [], []
    for mr, sr in zip(mask, scores):
        if not isinstance(mr, list) or not isinstance(sr, list) or len(mr) != width or len(sr) != width:
            raise InputError("mask and score_map must be nonempty rectangular arrays of equal shape")
        labels.extend(_label(v) for v in mr)
        values.extend(_score(v) for v in sr)
    return labels, values, (len(mask), width)


def validate(rows: list[dict[str, Any]], *, require_groups=False):
    if not isinstance(rows, list) or not rows:
        raise InputError("empty evaluation input")
    ids = set()
    groups = {}
    group_count = 0
    categories = 0
    partitions = defaultdict(list)
    for index, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict) or set(row) - _FIELDS:
                raise InputError("expected an object using documented fields")
            sample_id = _identifier(row.get("id"), "id")
            if sample_id in ids:
                raise InputError("duplicate sample id")
            ids.add(sample_id)
            split = row.get("split")
            if not isinstance(split, str) or split not in _SPLITS:
                raise InputError("split must be train, calibration or test")
            item = {"id": sample_id}
            if "group" in row:
                group = _identifier(row["group"], "group")
                group_count += 1
                if group in groups and groups[group] != split:
                    raise InputError("group crosses split boundary")
                groups[group] = split
                item["group"] = group
            if split == "train":
                if set(row) - {"id", "split", "group"}:
                    raise InputError("train rows only record id/split/group provenance")
            else:
                item["label"] = _label(row.get("label"))
                item["score"] = _score(row.get("score"))
                if split == "calibration":
                    if item["label"] != 0:
                        raise InputError("calibration rows must be normal (label 0)")
                    if "mask" in row or "score_map" in row:
                        raise InputError("maps are accepted only for test rows")
                elif "mask" in row or "score_map" in row:
                    if not {"mask", "score_map"} <= set(row):
                        raise InputError("mask and score_map must be supplied together")
                    pixels, values, shape = _maps(row["mask"], row["score_map"])
                    if int(any(pixels)) != item["label"]:
                        raise InputError("image label disagrees with mask")
                    item.update(pixel_labels=pixels, pixel_scores=values, pixel_shape=shape)
                if "category" in row:
                    item["category"] = _identifier(row["category"], "category")
                    if split == "test":
                        categories += 1
            partitions[split].append(item)
        except InputError as exc:
            raise InputError(f"row {index}: {exc}") from None
    if not partitions["calibration"] or not partitions["test"]:
        raise InputError("at least one calibration and test row required")
    if (require_groups or group_count) and group_count != len(rows):
        raise InputError("group is required on every row when group checking is enabled")
    if categories and categories != len(partitions["test"]):
        raise InputError("category is required on every test row when provided")
    map_count = sum("pixel_labels" in row for row in partitions["test"])
    if map_count and map_count != len(partitions["test"]):
        raise InputError("pixel maps must cover every test row or none")
    return partitions, group_count, len(groups)


def ranking_metrics(labels, scores):
    """Tie-aware AUROC and non-interpolated average precision.

    Undefined metrics are represented by None; AUROC requires both labels,
    AP requires at least one positive. Larger scores indicate anomalies.
    """
    if len(labels) != len(scores) or not labels:
        raise InputError("metrics require equally sized nonempty labels and scores")
    by_score = defaultdict(lambda: [0, 0])
    for label, score in zip(labels, scores):
        by_score[_score(score)][_label(label)] += 1
    positives = sum(labels)
    negatives = len(labels) - positives
    neg_below = negatives
    tp = fp = 0
    wins = ap = 0.0
    for score in sorted(by_score, reverse=True):
        n, p = by_score[score]
        neg_below -= n
        wins += p * (neg_below + n / 2)
        tp += p
        fp += n
        if positives:
            ap += (p / positives) * tp / (tp + fp)
    return {"count": len(labels), "positives": positives, "negatives": negatives,
            "auroc": wins / (positives * negatives) if positives and negatives else None,
            "average_precision": ap if positives else None}


def threshold_metrics(labels, scores, cutoff):
    tp = tn = fp = fn = 0
    for label, score in zip(labels, scores):
        alarm = score > cutoff
        if label and alarm:
            tp += 1
        elif label:
            fn += 1
        elif alarm:
            fp += 1
        else:
            tn += 1
    def ratio(a, b):
        return a / b if b else None
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "fpr": ratio(fp, fp + tn)}


def _image_metrics(rows, threshold):
    y = [row["label"] for row in rows]
    s = [row["score"] for row in rows]
    return {**ranking_metrics(y, s), "at_threshold": threshold_metrics(y, s, threshold)}


def _components(labels, shape, connectivity):
    """Yield each nonempty, per-image positive component as flat indices."""
    height, width = shape
    visited = bytearray(len(labels))
    offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for index, label in enumerate(labels):
        if not label or visited[index]:
            continue
        stack = [index]
        visited[index] = 1
        region = []
        while stack:
            current = stack.pop()
            region.append(current)
            r, c = divmod(current, width)
            for dr, dc in offsets:
                rr, cc = r + dr, c + dc
                if 0 <= rr < height and 0 <= cc < width:
                    neighbor = rr * width + cc
                    if labels[neighbor] and not visited[neighbor]:
                        visited[neighbor] = 1
                        stack.append(neighbor)
        yield region


def _pro_metrics(rows, connectivity, limit=0.30):
    """Exact distinct-score sweep; region-size-weighted increments by score.

    PRO weights each ground-truth connected component equally. The FPR
    denominator includes *all* negative pixels (test normal images and
    background of anomalous test images).
    """
    negative_by_score = defaultdict(int)
    positive_by_score = defaultdict(lambda: defaultdict(int))
    n_regions = n_negative = n_positive = 0
    for row in rows:
        labels, scores = row["pixel_labels"], row["pixel_scores"]
        for label, score in zip(labels, scores):
            if not label:
                negative_by_score[score] += 1
                n_negative += 1
        for region in _components(labels, row["pixel_shape"], connectivity):
            n_regions += 1
            size = len(region)
            n_positive += size
            for index in region:
                positive_by_score[scores[index]][size] += 1

    result = {
        "aupro": None, "aupro_fpr_limit": limit, "connectivity": connectivity,
        "regions": n_regions, "negative_pixels": n_negative,
        "pro_at_fpr_limit_interpolated": None,
        "attainable_at_fpr_limit": None, "aupro_undefined_reason": None,
    }
    if not n_regions or not n_negative:
        result["aupro_undefined_reason"] = ("no_positive_regions" if not n_regions
                                           else "no_negative_pixels")
        return result

    # Begin above the maximum score, predicting no pixels. Every unique score
    # is included as a whole: no arbitrary tie order or sampled thresholds.
    previous_fpr = previous_pro = area = cumulative_overlap = 0.0
    fp = tp = 0
    attainable = {"fpr": 0.0, "pro": 0.0, "pixel_recall": 0.0}
    interpolated = None
    for score in sorted(negative_by_score.keys() | positive_by_score.keys(), reverse=True):
        counts = positive_by_score.get(score, {})
        fp += negative_by_score.get(score, 0)
        tp += sum(counts.values())
        # Counts are integers; grouping by region size makes this independent
        # of the input ordering of images or components.
        cumulative_overlap += math.fsum(count / size for size, count in counts.items())
        fpr = fp / n_negative
        pro = min(1.0, cumulative_overlap / n_regions)
        if fpr <= limit:
            attainable = {"fpr": fpr, "pro": pro, "pixel_recall": tp / n_positive}
            area += (fpr - previous_fpr) * (previous_pro + pro) / 2
            if fpr == limit:
                interpolated = pro
            previous_fpr, previous_pro = fpr, pro
            # Continue through same-FPR vertical points at the exact limit;
            # they have zero area but are valid better operating points.
            continue
        if previous_fpr < limit:
            # Cut at the requested FPR exactly via linear interpolation.
            interpolated = previous_pro + (pro - previous_pro) * (
                (limit - previous_fpr) / (fpr - previous_fpr))
            area += (limit - previous_fpr) * (previous_pro + interpolated) / 2
        break

    result.update(aupro=min(1.0, max(0.0, area / limit)),
                  pro_at_fpr_limit_interpolated=interpolated,
                  attainable_at_fpr_limit=attainable)
    return result


def _pixel_metrics(rows, connectivity, pixel_threshold):
    py, ps = [], []
    for row in rows:
        py.extend(row["pixel_labels"])
        ps.extend(row["pixel_scores"])
    result = {**ranking_metrics(py, ps), "images_with_maps": len(rows),
              **_pro_metrics(rows, connectivity)}
    if pixel_threshold is not None:
        normal_counts = []
        for row in rows:
            if row["label"] == 0:
                scores = row["pixel_scores"]
                normal_counts.append((sum(s > pixel_threshold for s in scores), len(scores)))
        rates = [fp / total for fp, total in normal_counts]
        result["fixed_pixel_threshold"] = {
            "threshold": pixel_threshold, "comparison": "score > threshold",
            "at_threshold": threshold_metrics(py, ps, pixel_threshold),
            "normal_image_fpr": {
                "images": len(rates), "macro_mean": math.fsum(rates) / len(rates) if rates else None,
                "max": max(rates) if rates else None,
                "pooled_fpr": (sum(fp for fp, _ in normal_counts) / sum(n for _, n in normal_counts))
                              if rates else None,
                "images_with_any_fp": sum(rate > 0 for rate in rates),
            },
        }
    return result


def _category_macro(category_reports, *, pixel=False):
    """Mean of defined per-category metrics; keep denominators visible."""
    if not category_reports:
        return None
    metrics = ("auroc", "average_precision", "aupro") if pixel else ("auroc", "average_precision", "fpr")
    result = {"categories": len(category_reports), "defined_categories": {}}
    for metric in metrics:
        values = [(row["at_threshold"]["fpr"] if metric == "fpr" else row.get(metric))
                  for row in category_reports.values()]
        defined = [v for v in values if v is not None]
        result[metric] = math.fsum(defined) / len(defined) if defined else None
        result["defined_categories"][metric] = len(defined)
    return result


def _evaluation_options(target_fpr, connectivity, pixel_threshold):
    if type(connectivity) is not int or connectivity not in (4, 8):
        raise InputError("connectivity must be 4 or 8")
    if pixel_threshold is not None:
        pixel_threshold = _score(pixel_threshold)
    target_fpr = _score(target_fpr)
    if not 0 < target_fpr < 1:
        raise InputError("target_fpr must be between 0 and 1")
    return target_fpr, pixel_threshold


def evaluate(rows, *, target_fpr=0.05, require_groups=False, connectivity=8,
             pixel_threshold=None):
    """Evaluate using calibration-only image cutoff; pixel cutoff is external."""
    target_fpr, pixel_threshold = _evaluation_options(target_fpr, connectivity, pixel_threshold)
    validated = validate(rows, require_groups=require_groups)
    return _evaluate_validated(*validated, target_fpr, connectivity, pixel_threshold)


def _evaluate_validated(parts, group_count, unique_groups, target_fpr, connectivity, pixel_threshold):
    normals = sorted(row["score"] for row in parts["calibration"])
    # A strict '>' at the (n-floor(n*alpha))-th ascending score makes
    # the observed calibration FPR <= alpha, including score ties.
    rank = len(normals) - math.floor(len(normals) * target_fpr)
    threshold = normals[rank - 1]
    cal_alarms = sum(v > threshold for v in normals)
    tests = parts["test"]
    categories = defaultdict(list)
    for row in tests:
        if "category" in row:
            categories[row["category"]].append(row)
    report = {
        "schema_version": 2,
        "split_audit": {
            "counts": {name: len(parts[name]) for name in ("train", "calibration", "test")},
            "unique_ids": True,
            "groups_checked": bool(group_count),
            "unique_groups": unique_groups if group_count else None,
        },
        "calibration": {
            "target_fpr": target_fpr, "normal_count": len(normals),
            "threshold": threshold, "comparison": "score > threshold",
            "observed_fpr": cal_alarms / len(normals),
        },
        "image": _image_metrics(tests, threshold),
        "pixel": None,
        "by_category": {name: _image_metrics(items, threshold)
                        for name, items in sorted(categories.items())},
    }
    report["image_category_macro"] = _category_macro(report["by_category"])
    report["pixel_by_category"] = {}
    report["pixel_category_macro"] = None
    if "pixel_labels" in tests[0]:
        report["pixel"] = _pixel_metrics(tests, connectivity, pixel_threshold)
        report["pixel_by_category"] = {name: _pixel_metrics(items, connectivity, pixel_threshold)
                                       for name, items in sorted(categories.items())}
        report["pixel_category_macro"] = _category_macro(report["pixel_by_category"], pixel=True)
    elif pixel_threshold is not None:
        raise InputError("fixed pixel threshold requires test maps")
    return report




def _match_splits(candidate, baseline):
    """Require strictly matching provenance/ground truth; score values may differ."""
    counts = {}
    paired = []
    for split in ("train", "calibration", "test"):
        a = {item["id"]: item for item in candidate[split]}
        b = {item["id"]: item for item in baseline[split]}
        if a.keys() != b.keys():
            raise InputError(f"baseline {split} sample IDs do not match")
        counts[split] = len(a)
        for sample_id in sorted(a):
            item, ref = a[sample_id], b[sample_id]
            for key in ("label", "category", "group"):
                if item.get(key) != ref.get(key):
                    raise InputError(f"baseline {split} {key} does not match")
            if split == "test":
                if ("pixel_labels" in item) != ("pixel_labels" in ref):
                    raise InputError("baseline test map coverage does not match")
                if (item.get("pixel_shape") != ref.get("pixel_shape")
                        or item.get("pixel_labels") != ref.get("pixel_labels")):
                    raise InputError("baseline test mask shape or values do not match")
                paired.append((item, ref))
    return counts, paired


def _difference(new, old):
    return new - old if new is not None and old is not None else None


def _metric_deltas(candidate, baseline, metrics):
    if candidate is None or baseline is None:
        return None
    return {key: _difference(candidate.get(key), baseline.get(key)) for key in metrics}


def _image_deltas(candidate, baseline):
    result = _metric_deltas(candidate, baseline, ("auroc", "average_precision"))
    result["at_threshold"] = _metric_deltas(candidate["at_threshold"], baseline["at_threshold"],
                                            ("tp", "tn", "fp", "fn", "precision", "recall", "f1", "fpr"))
    return result


def _pixel_deltas(candidate, baseline):
    # Pixel threshold operations require independent model-specific cutoffs.
    # Compare ranking metrics only; never apply the candidate cutoff to baseline.
    return _metric_deltas(candidate, baseline, ("auroc", "average_precision", "aupro"))


def _percentile(values, level):
    ordered = sorted(values)
    at = level * (len(ordered) - 1)
    low = math.floor(at)
    high = math.ceil(at)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def _bootstrap(pairs, resamples, seed):
    groups = defaultdict(list)
    for candidate, baseline in pairs:
        if "group" in candidate:
            groups[candidate["group"]].append((candidate["label"], candidate["score"], baseline["score"]))
    metrics = ("auroc", "average_precision")
    values = {metric: [] for metric in metrics}
    reason = None
    attempted = 0
    if resamples == 0:
        reason = "not_configured"
    elif len(groups) < 2:
        reason = "fewer_than_two_test_groups"
    else:
        # Stable ordering makes the pairing and seeded sampling independent of
        # input row order. All views in each sampled group move together.
        clusters = [groups[key] for key in sorted(groups)]
        rng = random.Random(seed)
        for _ in range(resamples):
            sampled = [item for _ in range(len(clusters))
                       for item in clusters[rng.randrange(len(clusters))]]
            labels, new, old = zip(*sampled)
            candidate = ranking_metrics(labels, new)
            baseline = ranking_metrics(labels, old)
            attempted += 1
            for metric in metrics:
                delta = _difference(candidate[metric], baseline[metric])
                if delta is not None:
                    values[metric].append(delta)
    result = {"configured": resamples > 0, "method": "paired_group_percentile",
              "confidence": 0.95, "seed": seed, "cluster_count": len(groups),
              "requested_resamples": resamples, "attempted_resamples": attempted,
              "metrics": {}}
    for metric in metrics:
        samples = values[metric]
        valid = len(samples)
        result["metrics"][metric] = {
            "valid_resamples": valid, "invalid_resamples": attempted - valid,
            "ci95": [_percentile(samples, .025), _percentile(samples, .975)]
                    if valid >= 2 else None,
            "undefined_reason": reason or ("fewer_than_two_valid_resamples" if valid < 2 else None),
            "low_valid_resamples": attempted > 0 and valid < 100,
        }
    return result


def compare(candidate_rows, baseline_rows, *, target_fpr=0.05, require_groups=False,
            connectivity=8, pixel_threshold=None, bootstrap_resamples=1000, bootstrap_seed=42):
    """Evaluate candidate and matched baseline; deltas are candidate minus baseline.

    Image cutoffs are calibrated separately on the same normal sample IDs.
    Bootstrap resamples whole matched test groups, never calibration samples.
    """
    if type(bootstrap_resamples) is not int or not 0 <= bootstrap_resamples <= 10000:
        raise InputError("bootstrap_resamples must be an integer in [0, 10000]")
    if type(bootstrap_seed) is not int:
        raise InputError("bootstrap_seed must be an integer")
    target_fpr, pixel_threshold = _evaluation_options(target_fpr, connectivity, pixel_threshold)
    groups_required = require_groups or bootstrap_resamples > 0
    valid = validate(candidate_rows, require_groups=groups_required)
    ref = validate(baseline_rows, require_groups=groups_required)
    counts, pairs = _match_splits(valid[0], ref[0])
    candidate = _evaluate_validated(*valid, target_fpr, connectivity, pixel_threshold)
    baseline = _evaluate_validated(*ref, target_fpr, connectivity, None)
    candidate["comparison"] = {
        "delta_convention": "candidate_minus_baseline",
        "matched_splits": counts,
        "baseline_calibration": baseline["calibration"],
        "image": _image_deltas(candidate["image"], baseline["image"]),
        "pixel": _pixel_deltas(candidate["pixel"], baseline["pixel"]),
        "by_category": {
            name: {
                "image": _image_deltas(info, baseline["by_category"][name]),
                "pixel": _pixel_deltas(candidate["pixel_by_category"].get(name),
                                       baseline["pixel_by_category"].get(name)),
            }
            for name, info in candidate["by_category"].items()
        },
        "image_category_macro": _metric_deltas(candidate["image_category_macro"],
                                               baseline["image_category_macro"],
                                               ("auroc", "average_precision", "fpr")),
        "pixel_category_macro": _metric_deltas(candidate["pixel_category_macro"],
                                               baseline["pixel_category_macro"],
                                               ("auroc", "average_precision", "aupro")),
        "bootstrap": _bootstrap(pairs, bootstrap_resamples, bootstrap_seed),
    }
    return candidate


def gates(report, *, min_image_auroc=None, max_test_fpr=None, min_pixel_aupro=None,
          min_image_recall=None, min_image_ap=None, max_test_fn=None,
          max_category_auroc_drop=None):
    results = {}
    image = report["image"]
    for name, limit, measured, meets in (
        ("min_image_auroc", min_image_auroc, image["auroc"], lambda x, l: x >= l),
        ("max_test_fpr", max_test_fpr, image["at_threshold"]["fpr"], lambda x, l: x <= l),
        ("min_pixel_aupro", min_pixel_aupro, (report.get("pixel") or {}).get("aupro"), lambda x, l: x >= l),
        ("min_image_recall", min_image_recall, image["at_threshold"]["recall"], lambda x, l: x >= l),
        ("min_image_ap", min_image_ap, image["average_precision"], lambda x, l: x >= l),
    ):
        if limit is not None:
            limit = _score(limit)
            if not 0 <= limit <= 1:
                raise InputError(f"{name} must be in [0, 1]")
            results[name] = {"limit": limit, "value": measured,
                             "pass": measured is not None and meets(measured, limit)}
    if max_test_fn is not None:
        if type(max_test_fn) is not int or max_test_fn < 0:
            raise InputError("max_test_fn must be a nonnegative integer")
        # No anomalous test images is not evidence of zero missed defects.
        measured = image["at_threshold"]["fn"] if image["positives"] else None
        results["max_test_fn"] = {"limit": max_test_fn, "value": measured,
                                  "pass": measured is not None and measured <= max_test_fn}
    if max_category_auroc_drop is not None:
        limit = _score(max_category_auroc_drop)
        if not 0 <= limit <= 1:
            raise InputError("max_category_auroc_drop must be in [0, 1]")
        if "comparison" not in report:
            raise InputError("max_category_auroc_drop requires baseline scores")
        deltas = [row["image"]["auroc"] for row in report["comparison"]["by_category"].values()]
        defined = [value for value in deltas if value is not None]
        measured = max(0.0, -min(defined)) if deltas and len(defined) == len(deltas) else None
        results["max_category_auroc_drop"] = {
            "limit": limit, "value": measured, "categories": len(deltas),
            "defined_categories": len(defined),
            "pass": measured is not None and measured <= limit,
        }
    return {"checks": results, "configured": bool(results),
            "pass": all(row["pass"] for row in results.values()) if results else None}
