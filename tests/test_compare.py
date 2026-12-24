"""Release-comparison contract, including clustered paired uncertainty."""
import copy
import csv
import math
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from vision_anomaly_eval import InputError, evaluate, gates


def scores():
    rows = [
        {"id":"train-private", "split":"train", "group":"ref-private"},
        {"id":"cal-private", "split":"calibration", "group":"cal-group-private",
         "label":0, "score":.5, "category":"surface"},
    ]
    tests = [
        ("n1-private","n-group-private",0,.1,[[0]],[[.1]]),
        ("n2-private","n-group-private",0,.2,[[0,0]],[[.2,.1]]),
        ("p1-private","p-group-private",1,.8,[[1,0]],[[.8,.1]]),
        ("p2-private","p-group-private",1,.9,[[1]],[[.9]]),
    ]
    for i,g,y,s,m,p in tests:
        rows.append({"id":i,"split":"test","group":g,"category":"surface",
                     "label":y,"score":s,"mask":m,"score_map":p})
    return rows


class TestReleaseGates(unittest.TestCase):
    def test_recall_and_fn_fail_high_ranking(self):
        rows=scores()
        rows[1]["score"]=1
        result=evaluate(rows)
        self.assertEqual(result["image"]["auroc"],1)
        self.assertEqual(result["image"]["at_threshold"]["recall"],0)
        self.assertEqual(result["image"]["at_threshold"]["fn"],2)
        g=gates(result,min_image_auroc=1,min_image_recall=.5,min_image_ap=1,max_test_fn=1)
        self.assertFalse(g["pass"])
        self.assertTrue(g["checks"]["min_image_ap"]["pass"])
        self.assertFalse(g["checks"]["min_image_recall"]["pass"])
        self.assertFalse(g["checks"]["max_test_fn"]["pass"])

    def test_no_gates_not_configured(self):
        g=gates(evaluate(scores()))
        self.assertFalse(g["configured"])
        self.assertIsNone(g["pass"])

    def test_undefined_and_invalid_gate(self):
        rows=scores()[:4]
        result=evaluate(rows)
        g=gates(result,min_image_recall=0,min_image_ap=0,max_test_fn=0)
        self.assertFalse(g["pass"])
        self.assertFalse(g["checks"]["max_test_fn"]["pass"])
        for limit in [-1, .5, True]:
            with self.assertRaises(InputError):
                gates(result,max_test_fn=limit)


class TestMatching(unittest.TestCase):
    def compare(self,*args,**kwargs):
        from vision_anomaly_eval import compare
        return compare(*args,**kwargs)

    def test_scores_may_change_rows_reordered_but_threshold_separate(self):
        new=scores()
        old=copy.deepcopy(new)
        old[1]["score"]=.2
        for row in old[2:]:
            row["score"]=1-row["score"]
            row["score_map"]=[[1-v for v in line] for line in row["score_map"]]
        result=self.compare(new,list(reversed(old)),bootstrap_resamples=100,bootstrap_seed=19)
        c=result["comparison"]
        self.assertEqual(c["image"]["auroc"],1)
        self.assertAlmostEqual(c["pixel"]["aupro"],1)
        self.assertEqual(c["by_category"]["surface"]["image"]["auroc"],1)
        self.assertEqual(c["matched_splits"],{"train":1,"calibration":1,"test":4})
        self.assertEqual(result["calibration"]["threshold"],.5)
        self.assertEqual(c["baseline_calibration"]["threshold"],.2)
        self.assertEqual(c["bootstrap"]["cluster_count"],2)
        encoded=json.dumps(result)
        for row in new:
            self.assertNotIn(row["id"],encoded)
            self.assertNotIn(row["group"],encoded)

    def test_incompatible_ground_truth_or_identity_rejected(self):
        base=scores()
        mutations=[
            lambda x:x.pop(), lambda x:x[0].update(id="different"),
            lambda x:x[1].update(group="other"), lambda x:x[1].update(category="different"),
            lambda x:x[2].update(label=1,mask=[[1]]),
            lambda x:x[2].update(id="changed"),
            lambda x:x[2].update(group="different"),
            lambda x:x[2].update(category="other"),
            lambda x:x[4].update(mask=[[0,1]]),
            lambda x:x[4].update(mask=[[1],[0]],score_map=[[.1],[.8]]),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                altered=copy.deepcopy(base)
                mutate(altered)
                with self.assertRaises(InputError):
                    self.compare(base,altered,bootstrap_resamples=0)

    def test_maps_coverage_and_undefined(self):
        a=scores()
        b=[{k:v for k,v in row.items() if k not in ("mask","score_map")} for row in a]
        with self.assertRaises(InputError):
            self.compare(a,b,bootstrap_resamples=0)
        r=self.compare(b[:4],b[:4],bootstrap_resamples=20)
        self.assertIsNone(r["comparison"]["pixel"])
        self.assertIsNone(r["comparison"]["image"]["auroc"])
        self.assertIsNone(r["comparison"]["bootstrap"]["metrics"]["auroc"]["ci95"])
        self.assertFalse(gates(r,max_category_auroc_drop=0)["pass"])

    def test_category_gate_fails_actual_drop_one_category(self):
        old=scores()
        new=copy.deepcopy(old)
        for row in new[2:]:
            row["score"]=1-row["score"]
        r=self.compare(new,old,bootstrap_resamples=0)
        self.assertFalse(gates(r,max_category_auroc_drop=.1)["pass"])
        self.assertEqual(gates(r,max_category_auroc_drop=1)["checks"]["max_category_auroc_drop"]["value"],1)
        with self.assertRaises(InputError):
            gates(evaluate(new),max_category_auroc_drop=1)

    def test_group_bootstrap_exact_valid_replicates_seeded(self):
        candidate=scores()
        base=copy.deepcopy(candidate)
        for row in base[2:]:
            row["score"]=1-row["score"]
        rng=random.Random(7)
        mixed=has_positive=0
        for _ in range(200):
            picks=[rng.randrange(2) for _ in range(2)]
            mixed+=len(set(picks))==2
            has_positive+=1 in picks
        r=self.compare(candidate,base,bootstrap_resamples=200,bootstrap_seed=7)
        report=r["comparison"]["bootstrap"]
        self.assertEqual(report["cluster_count"],2)
        self.assertEqual(report["metrics"]["auroc"]["valid_resamples"],mixed)
        self.assertEqual(report["metrics"]["average_precision"]["valid_resamples"],has_positive)
        self.assertEqual(report["metrics"]["auroc"]["ci95"],[1,1])
        other=self.compare(list(reversed(candidate)),list(reversed(base)),
                           bootstrap_resamples=200,bootstrap_seed=7)
        self.assertEqual(report,other["comparison"]["bootstrap"])

    def test_one_group_cannot_estimate_between_group_uncertainty(self):
        rows=scores()
        for row in rows[2:]:
            row["group"]="one-group"
        r=self.compare(rows,rows,bootstrap_resamples=100)["comparison"]["bootstrap"]
        self.assertEqual(r["cluster_count"],1)
        self.assertEqual(r["attempted_resamples"],0)
        self.assertIsNone(r["metrics"]["auroc"]["ci95"])
        self.assertEqual(r["metrics"]["auroc"]["undefined_reason"],"fewer_than_two_test_groups")

    def test_worst_category_gate_fails_even_one_undefined(self):
        rows=scores()
        rows[2]["category"]="only-normal"
        r=self.compare(rows,rows,bootstrap_resamples=0)
        check=gates(r,max_category_auroc_drop=1)["checks"]["max_category_auroc_drop"]
        self.assertEqual(check["categories"],2)
        self.assertEqual(check["defined_categories"],1)
        self.assertIsNone(check["value"])
        self.assertFalse(check["pass"])

    def test_bootstrap_matches_brute_force_paired_cluster_oracle(self):
        new=scores()
        old=copy.deepcopy(new)
        new[3]["group"]=old[3]["group"]="mixed-group"
        new[4]["group"]=old[4]["group"]="mixed-group"
        for row,x in zip(old[2:],[.6,.1,.5,.7]):
            row["score"]=x
        # Cluster order matches specified alphabetical group order; unequal
        # composition ensures image-level resampling would differ.
        clusters=[[(0,.2,.1),(1,.8,.5)],[(0,.1,.6)],[(1,.9,.7)]]
        rng=random.Random(13)
        all_deltas=[]
        for _ in range(80):
            sample=[item for _ in range(3) for item in clusters[rng.randrange(3)]]
            positives=[item for item in sample if item[0]]
            negatives=[item for item in sample if not item[0]]
            if positives and negatives:
                def auc(index):
                    return sum(1 if p[index]>n[index] else .5 if p[index]==n[index] else 0
                               for p in positives for n in negatives)/(len(positives)*len(negatives))
                all_deltas.append(auc(1)-auc(2))
        all_deltas.sort()
        def percentile(q):
            k=(len(all_deltas)-1)*q
            a,b=math.floor(k),math.ceil(k)
            return all_deltas[a]+(all_deltas[b]-all_deltas[a])*(k-a)
        r=self.compare(new,old,bootstrap_resamples=80,bootstrap_seed=13)
        got=r["comparison"]["bootstrap"]["metrics"]["auroc"]
        self.assertEqual(got["valid_resamples"],len(all_deltas))
        self.assertAlmostEqual(got["ci95"][0],percentile(.025))
        self.assertAlmostEqual(got["ci95"][1],percentile(.975))

    def test_missing_groups_explicit_point_only(self):
        rows=[{k:v for k,v in r.items() if k!="group"} for r in scores()]
        with self.assertRaises(InputError):
            self.compare(rows,rows)
        r=self.compare(rows,rows,bootstrap_resamples=0)
        self.assertFalse(r["comparison"]["bootstrap"]["configured"])


class TestCLICompare(unittest.TestCase):
    def run_cli(self,*args):
        return subprocess.run([sys.executable,"-m","vision_anomaly_eval","evaluate",*map(str,args)],
                              capture_output=True,text=True)

    def test_hash_provenance_gate_and_no_path(self):
        with tempfile.TemporaryDirectory() as w:
            root=Path(w)
            first=root/"private-new.jsonl"
            second=root/"private-old.jsonl"
            data=scores()
            payload="".join(json.dumps(row)+"\n" for row in data)
            first.write_bytes(payload.encode())
            second.write_bytes((payload+"\n").encode())
            cli=self.run_cli(first,"--baseline-scores",second,"--bootstrap-resamples",20,
                             "--run-tag","candidate-v3","--min-image-recall",1,"--max-test-fn",0)
            self.assertEqual(cli.returncode,0,cli.stderr)
            r=json.loads(cli.stdout)
            self.assertEqual(r["input_sha256"],hashlib.sha256(first.read_bytes()).hexdigest())
            self.assertEqual(r["comparison"]["baseline_input_sha256"],
                             hashlib.sha256(second.read_bytes()).hexdigest())
            self.assertEqual(r["run_tag"],"candidate-v3")
            self.assertNotIn(str(root),cli.stdout)
            self.assertNotIn("n1-private",cli.stdout)
            self.assertNotIn("private-new.jsonl",cli.stdout)
            blocked=self.run_cli(first,"--baseline-scores",second,"--json",second)
            self.assertEqual(blocked.returncode,2)
            self.assertEqual(second.read_bytes(),(payload+"\n").encode())
            plain=self.run_cli(first)
            self.assertEqual(plain.returncode,0)
            self.assertIsNone(json.loads(plain.stdout)["gates"]["pass"])
            bad=self.run_cli(first,"--run-tag","/secret/private")
            self.assertEqual(bad.returncode,2)
            self.assertNotIn("/secret/private",bad.stderr)

    def test_baseline_alias_and_csv_bom_hash(self):
        with tempfile.TemporaryDirectory() as w:
            root=Path(w)
            src=root/"scores.csv"
            raw=(b"\xef\xbb\xbfid,split,group,label,score\r\n"
                 b"c,calibration,a,0,0.2\r\nn,test,b,0,0.1\r\n"
                 b"p,test,c,1,0.9\r\n")
            src.write_bytes(raw)
            report=root/"report.csv"
            call=self.run_cli(src,"--baseline-scores",src,"--bootstrap-resamples",0,"--csv",report)
            self.assertEqual(call.returncode,0,call.stderr)
            r=json.loads(call.stdout)
            self.assertEqual(r["input_sha256"],hashlib.sha256(raw).hexdigest())
            self.assertEqual(r["input_sha256"],r["comparison"]["baseline_input_sha256"])
            with report.open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([row["scope"] for row in rows],["image","image_delta"])
            self.assertEqual(float(rows[1]["auroc"]),0)
            alias=root/"alias.csv"
            try:
                alias.hardlink_to(src)
            except OSError:
                self.skipTest("hardlink creation unavailable")
            self.assertEqual(self.run_cli(src,"--baseline-scores",src,"--json",alias).returncode,2)
            self.assertEqual(src.read_bytes(),raw)


if __name__=="__main__":
    unittest.main()
