"""Hand-computed region metrics and actual CLI checks."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from vision_anomaly_eval import InputError, evaluate, gates


def maps(*items):
    rows = [{"id": "cal", "split": "calibration", "label": 0, "score": .25}]
    for i, (mask, values, category) in enumerate(items):
        label = int(any(any(row) for row in mask))
        row = {"id": f"test-{i}", "split": "test", "label": label,
               "score": .9 if label else .2, "mask": mask, "score_map": values}
        if category is not None:
            row["category"] = category
        rows.append(row)
    return rows


class TestAUPRO(unittest.TestCase):
    def test_perfect_and_reversed(self):
        perfect = evaluate(maps(([[1,0]], [[1,0]], None)))["pixel"]
        reverse = evaluate(maps(([[1,0]], [[0,1]], None)))["pixel"]
        self.assertEqual(perfect["aupro"], 1)
        self.assertEqual(reverse["aupro"], 0)
        self.assertEqual(perfect["aupro_fpr_limit"], .3)

    def test_equal_region_weight(self):
        # One of two pixels of region A and all of region B: PRO=.75,
        # but pixel recall=2/3. First FP has FPR=1/3 above the limit.
        pixel = evaluate(maps(([[1,1,0,1,0,0]], [[.9,.1,.8,.9,.7,.6]], None)))["pixel"]
        self.assertEqual(pixel["regions"], 2)
        self.assertAlmostEqual(pixel["aupro"], .75)
        self.assertEqual(pixel["attainable_at_fpr_limit"]["fpr"], 0)
        self.assertAlmostEqual(pixel["attainable_at_fpr_limit"]["pixel_recall"], 2/3)

    def test_tied_first_group_interpolation(self):
        # Tie endpoints (0,0)->(.5,.5), interpolated PRO(.3)=.3,
        # truncated area .045 / .3=.15. No achievable partial tie.
        pixel = evaluate(maps(([[1,0,1,0]], [[.9,.9,.8,.1]], None)))["pixel"]
        self.assertAlmostEqual(pixel["aupro"], .15)
        self.assertAlmostEqual(pixel["pro_at_fpr_limit_interpolated"], .3)
        self.assertEqual(pixel["attainable_at_fpr_limit"],
                         {"fpr":0.0,"pro":0.0,"pixel_recall":0.0})

    def test_constant_predictions(self):
        pixel = evaluate(maps(([[1,0,0,0,0]], [[.2]*5], None)))["pixel"]
        self.assertEqual(pixel["auroc"], .5)
        self.assertEqual(pixel["average_precision"], .2)
        self.assertAlmostEqual(pixel["aupro"], .15)

    def test_connectivity(self):
        data = maps(([[1,0,0,0],[0,1,0,1]],
                     [[.9,.8,.8,.8],[.8,.9,.8,.1]], None))
        four = evaluate(data, connectivity=4)["pixel"]
        eight = evaluate(data, connectivity=8)["pixel"]
        self.assertEqual((four["regions"],eight["regions"]),(3,2))
        self.assertAlmostEqual(four["aupro"], 2/3)
        self.assertAlmostEqual(eight["aupro"], .5)
        self.assertEqual(four["auroc"], eight["auroc"])

    def test_no_cross_image_or_row_component(self):
        p = evaluate(maps(([[0,1]], [[.5,.9]], None),
                          ([[1,1,0]], [[.1,.1,.5]], None)))["pixel"]
        self.assertEqual(p["regions"], 2)
        self.assertAlmostEqual(p["aupro"], .5)
        wrapped = maps(([[0,0,1],[1,0,0]],[[.5,.5,.9],[.1,.5,.5]],None))
        self.assertEqual(evaluate(wrapped)["pixel"]["regions"], 2)

    def test_micro_negative_denominator(self):
        p = evaluate(maps(([[1,0]],[[.9,.8]],None),
                          ([[0,0,0]],[[.1,.1,.1]],None)))["pixel"]
        self.assertEqual(p["negative_pixels"],4)
        self.assertEqual(p["attainable_at_fpr_limit"]["fpr"],.25)
        self.assertAlmostEqual(p["aupro"],1)

    def test_endpoint_vertical(self):
        p = evaluate(maps(([[0]*10+[1]],[[.9]*3+[.1]*7+[.6]],None)))["pixel"]
        self.assertEqual(p["aupro"],0)
        self.assertEqual(p["attainable_at_fpr_limit"]["fpr"],.3)
        self.assertEqual(p["attainable_at_fpr_limit"]["pro"],1)
        self.assertEqual(p["pro_at_fpr_limit_interpolated"],1)

    def test_undefined(self):
        n = evaluate(maps(([[0,0]],[[.2,.3]],None)))["pixel"]
        p = evaluate(maps(([[1,1]],[[.2,.3]],None)))["pixel"]
        self.assertIsNone(n["aupro"])
        self.assertEqual(n["aupro_undefined_reason"],"no_positive_regions")
        self.assertIsNone(p["aupro"])
        self.assertEqual(p["aupro_undefined_reason"],"no_negative_pixels")
        self.assertFalse(gates(evaluate(maps(([[0]],[[.1]],None))),min_pixel_aupro=0)["pass"])

    def test_order_invariant(self):
        data = maps(([[1,1,0,1]],[[.9,.1,.5,.9]],None),
                    ([[0,1],[0,0]],[[.1,.5],[.5,.1]],None))
        self.assertEqual(evaluate(data)["pixel"],
                         evaluate([data[0],*reversed(data[1:])])["pixel"])

    def test_category_macro(self):
        r = evaluate(maps(([[0]],[[.1]],"normal-only"),
                          ([[1,0]],[[.9,.1]],"positive-only")))
        self.assertEqual(r["image"]["auroc"],1)
        self.assertIsNone(r["image_category_macro"]["auroc"])
        self.assertEqual(r["pixel_category_macro"]["defined_categories"]["aupro"],1)
        self.assertEqual(r["pixel_category_macro"]["categories"],2)
        self.assertEqual(r["pixel_category_macro"]["aupro"],1)

    def test_fixed_pixel_normal_quality(self):
        data = maps(([[0]],[[.9]],None),([[0,0,0]],[[.1,.2,.3]],None),
                    ([[1,0]],[[.8,.9]],None))
        result=evaluate(data,pixel_threshold=.5)["pixel"]
        fixed=result["fixed_pixel_threshold"]
        self.assertEqual(fixed["normal_image_fpr"],{
            "images":2,"macro_mean":.5,"max":1.0,"pooled_fpr":.25,
            "images_with_any_fp":1})
        self.assertEqual(fixed["at_threshold"]["fpr"],.4)
        self.assertNotIn("fixed_pixel_threshold",evaluate(data)["pixel"])

    def test_invalid_connectivity_and_missing_maps(self):
        data=maps(([[1,0]],[[.9,.1]],None))
        with self.assertRaisesRegex(InputError,"connectivity"):
            evaluate(data,connectivity=6)
        no_maps=[{k:v for k,v in row.items() if k not in ("mask","score_map")} for row in data]
        with self.assertRaisesRegex(InputError,"requires test maps"):
            evaluate(no_maps,pixel_threshold=.5)
        self.assertFalse(gates(evaluate(no_maps),min_pixel_aupro=0)["pass"])

    def test_cli_connectivity_gate_and_threshold(self):
        data = maps(([[1,0,0,0],[0,1,0,1]],
                     [[.9,.8,.8,.8],[.8,.9,.8,.1]],None))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"scores.jsonl"
            path.write_text("".join(json.dumps(row)+"\n" for row in data))
            for conn, status in [(4,0),(8,1)]:
                call=subprocess.run([sys.executable,"-m","vision_anomaly_eval","evaluate",
                     str(path),"--connectivity",str(conn),"--min-pixel-aupro",".6",
                     "--pixel-threshold",".7"],capture_output=True,text=True)
                self.assertEqual(call.returncode,status,call.stderr)
                report=json.loads(call.stdout)
                self.assertEqual(report["pixel"]["connectivity"],conn)
                self.assertEqual(report["gates"]["pass"],not status)
                self.assertEqual(report["pixel"]["fixed_pixel_threshold"]["threshold"],.7)


if __name__ == "__main__":
    unittest.main()
