import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from vision_anomaly_eval import InputError, evaluate, read_rows, gates
from vision_anomaly_eval.core import ranking_metrics
from vision_anomaly_eval.__main__ import demo_rows


def fixture(test_scores=(0.2, 0.3, 0.8, 0.9)):
    rows = [{"id": f"c{i}", "split": "calibration", "group": f"g-c{i}",
             "label": 0, "score": x} for i, x in enumerate([0.1, 0.2, 0.3, 0.4])]
    rows.extend({"id": f"t{i}", "split": "test", "group": f"g-t{i}",
                 "label": int(i >= 2), "score": x} for i, x in enumerate(test_scores))
    return rows


class TestMetrics(unittest.TestCase):
    def test_tied_ranking(self):
        result = ranking_metrics([0, 1, 0, 1], [0, 1, 1, 2])
        self.assertAlmostEqual(result["auroc"], 0.875)
        self.assertAlmostEqual(result["average_precision"], 5/6)
        self.assertEqual(ranking_metrics([0, 1], [7, 7])["auroc"], 0.5)
        self.assertEqual(ranking_metrics([0, 1], [7, 7])["average_precision"], 0.5)

    def test_perfect_and_reversed(self):
        self.assertEqual(ranking_metrics([0, 1], [0, 1])["auroc"], 1.0)
        self.assertEqual(ranking_metrics([0, 1], [1, 0])["auroc"], 0.0)
        self.assertEqual(ranking_metrics([0, 1], [1, 0])["average_precision"], 0.5)

    def test_threshold_calibration_not_test(self):
        first = evaluate(fixture(), target_fpr=0.25)
        second = evaluate(fixture(test_scores=(50, 50, 50, 50)), target_fpr=0.25)
        self.assertEqual(first["calibration"], second["calibration"])
        self.assertEqual(first["calibration"]["threshold"], 0.3)
        self.assertEqual(first["calibration"]["observed_fpr"], 0.25)
        self.assertEqual(first["calibration"]["comparison"], "score > threshold")
        self.assertEqual(first["image"]["at_threshold"]["tn"], 2)
        self.assertEqual(first["image"]["at_threshold"]["tp"], 2)
        self.assertEqual(first["image"]["at_threshold"]["fpr"], 0)
        self.assertEqual(second["image"]["at_threshold"]["fp"], 2)
        self.assertEqual(evaluate(fixture(), target_fpr=0.01)["calibration"]["threshold"], 0.4)

    def test_calibration_ties_strict(self):
        rows = fixture()
        rows[3]["score"] = 0.3
        r = evaluate(rows, target_fpr=0.25)
        self.assertEqual(r["calibration"]["observed_fpr"], 0.0)
        self.assertEqual(r["image"]["at_threshold"]["fp"], 0)

    def test_single_class_metrics_null(self):
        rows = fixture()
        for row in rows[4:]:
            row["label"] = 0
        result = evaluate(rows)
        self.assertIsNone(result["image"]["auroc"])
        self.assertIsNone(result["image"]["average_precision"])
        self.assertFalse(gates(result, min_image_auroc=0.0)["pass"])
        self.assertEqual(ranking_metrics([1, 1], [0, 1])["average_precision"], 1.0)

    def test_pixel_masks_and_category_diagnostics(self):
        rows = fixture()
        for i, row in enumerate(rows[4:]):
            row.update(category="two" if i >= 2 else "one",
                       mask=[[0, row["label"]]],
                       score_map=[[0.0, float(row["label"])]])
        report = evaluate(rows, require_groups=True)
        self.assertEqual(report["pixel"]["count"], 8)
        self.assertEqual(report["pixel"]["images_with_maps"], 4)
        self.assertEqual(report["pixel"]["auroc"], 1.0)
        self.assertEqual(report["pixel"]["average_precision"], 1.0)
        self.assertEqual(report["by_category"]["one"]["count"], 2)
        self.assertIsNone(report["by_category"]["two"]["at_threshold"]["fpr"])
        self.assertTrue(report["split_audit"]["groups_checked"])

    def test_gates(self):
        result = evaluate(fixture())
        self.assertTrue(gates(result, min_image_auroc=1, max_test_fpr=0)["pass"])
        self.assertFalse(gates(evaluate(fixture((0.9, 0.8, 0.2, 0.3))),
                              min_image_auroc=0.8)["pass"])
        with self.assertRaises(InputError):
            gates(result, max_test_fpr=-1)


class TestValidation(unittest.TestCase):
    def test_no_groups_and_require_groups(self):
        rows = fixture()
        for row in rows:
            del row["group"]
        self.assertFalse(evaluate(rows)["split_audit"]["groups_checked"])
        with self.assertRaisesRegex(InputError, "group is required"):
            evaluate(rows, require_groups=True)

    def test_cross_split_train_and_calibration(self):
        rows = fixture()
        rows.append({"id": "train-1", "split": "train", "group": rows[0]["group"]})
        with self.assertRaisesRegex(InputError, "group crosses"):
            evaluate(rows)

    def test_duplicate_ids(self):
        rows = fixture()
        rows[1]["id"] = rows[0]["id"]
        with self.assertRaisesRegex(InputError, "duplicate sample"):
            evaluate(rows)

    def test_group_same_split_valid(self):
        rows = fixture()
        rows[1]["group"] = rows[0]["group"]
        self.assertEqual(evaluate(rows)["split_audit"]["unique_groups"], len(rows)-1)
        del rows[1]["group"]
        with self.assertRaisesRegex(InputError, "group is required"):
            evaluate(rows)

    def test_positive_calibration_rejected(self):
        rows = fixture()
        rows[0]["label"] = 1
        with self.assertRaisesRegex(InputError, "normal"):
            evaluate(rows)

    def test_invalid_scores(self):
        for value in [float("nan"), float("inf"), "0.2", True, 10**500]:
            with self.subTest(value_type=type(value).__name__):
                rows = fixture()
                rows[0]["score"] = value
                with self.assertRaisesRegex(InputError, "finite number"):
                    evaluate(rows)

    def test_invalid_targets(self):
        for value in [0, 1, -0.1, float("nan"), "x"]:
            with self.assertRaises(InputError):
                evaluate(fixture(), target_fpr=value)

    def test_missing_split(self):
        with self.assertRaisesRegex(InputError, "calibration and test"):
            evaluate(fixture()[:4])

    def test_invalid_row_and_split(self):
        for value in [[], {"id": "new", "split": []}, {"id": "new", "split": "x"},
                      {"id": " ", "split": "train"}, {"id": "new", "split": "train", "score": 2}]:
            with self.subTest(value=value):
                with self.assertRaises(InputError):
                    evaluate(fixture() + [value])

    def test_maps_must_match(self):
        for updates, reason in [
            ({"mask": [[0, 0]]}, "supplied together"),
            ({"mask": [[0, 0]], "score_map": [[0]]}, "equal shape"),
            ({"mask": [[0, 0], [0]], "score_map": [[0, 0], [0]]}, "equal shape"),
            ({"mask": [[1]], "score_map": [[0]]}, "disagrees"),
            ({"mask": [[2]], "score_map": [[0]]}, "integers"),
            ({"mask": [[0]], "score_map": [[float("inf")]]}, "finite number"),
            ({"mask": [[0]], "score_map": [[0.1]]}, "cover every"),
        ]:
            with self.subTest(reason=reason):
                rows = fixture()
                rows[4].update(updates)
                with self.assertRaisesRegex(InputError, reason):
                    evaluate(rows)

    def test_partial_categories_rejected(self):
        rows = fixture()
        rows[-1]["category"] = "only-one"
        with self.assertRaisesRegex(InputError, "every test"):
            evaluate(rows)


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "vision_anomaly_eval", *map(str, args)],
                              capture_output=True, text=True, check=False)

    def test_demo_evaluate_and_report(self):
        with tempfile.TemporaryDirectory() as work:
            d = Path(work)
            source = d / "fixture.jsonl"
            result_json = d / "report.json"
            result_csv = d / "report.csv"
            self.assertEqual(self.run_cli("demo", source).returncode, 0)
            result = self.run_cli("evaluate", source, "--require-groups", "--json", result_json, "--csv", result_csv)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result_json.read_text(encoding="utf-8"))
            self.assertEqual(report["split_audit"]["counts"], {"train": 8, "calibration": 40, "test": 60})
            self.assertEqual(report["pixel"]["count"], 540)
            with result_csv.open() as f:
                metrics = list(csv.DictReader(f))
            self.assertEqual([m["scope"] for m in metrics],
                             ["image", "pixel", "image_category", "image_category", "pixel_category", "pixel_category", "image_category_macro", "pixel_category_macro"])
            self.assertEqual(int(metrics[0]["count"]), 60)
            self.assertEqual(self.run_cli("demo", source).returncode, 2)
            self.assertEqual(len(read_rows(source)), 108)

    def test_csv_image_only(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "scores.csv"
            source.write_text("id,split,group,label,score\n"
                              "tr,train,a,,\nc,calibration,b,0,0.4\n"
                              "n,test,c,0,0.1\na,test,d,1,0.7\n", encoding="utf-8")
            result = self.run_cli("evaluate", source, "--require-groups", "--min-image-auroc", 1.0)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIsNone(json.loads(result.stdout)["pixel"])

    def test_gate_failure_produces_report(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "fixture.jsonl"
            self.assertEqual(self.run_cli("demo", source).returncode, 0)
            result = self.run_cli("evaluate", source, "--min-image-auroc", 1)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse(json.loads(result.stdout)["gates"]["pass"])

    def test_alias_and_invalid_rows_do_not_overwrite_input(self):
        with tempfile.TemporaryDirectory() as work:
            src = Path(work) / "input.jsonl"
            src.write_text('{"id":"a","id":"b"}\n', encoding="utf-8")
            alias = Path(work) / "alias.jsonl"
            os.link(src, alias)
            result = self.run_cli("evaluate", src, "--json", alias)
            self.assertEqual(result.returncode, 2)
            self.assertIn("distinct", result.stderr)
            self.assertEqual(src.read_text(), '{"id":"a","id":"b"}\n')
            result = self.run_cli("evaluate", src)
            self.assertEqual(result.returncode, 2)
            self.assertIn("duplicate key", result.stderr)

    def test_csv_formula_escaped(self):
        with tempfile.TemporaryDirectory() as work:
            src = Path(work) / "score.jsonl"
            report_csv = Path(work) / "r.csv"
            rows = fixture()
            for row in rows[4:]:
                row["category"] = "=formula"
            src.write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = self.run_cli("evaluate", src, "--csv", report_csv)
            self.assertEqual(result.returncode, 0, result.stderr)
            with report_csv.open() as f:
                data = list(csv.DictReader(f))
            self.assertEqual(data[1]["category"], "'=formula")


if __name__ == "__main__":
    unittest.main()
