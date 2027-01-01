"""Offline registry checks. Neither the corpus nor the training stack is needed."""

import csv
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.summarize_mile_study import summarize


def _score(ce):
    parts = [[2, ce, 1], [0, None, None], [0, None, None]]
    return dict(
        n=2,
        ce=ce,
        entropy=1,
        ess_fraction=1,
        squared_logit_grad_ratio=1,
        accuracy=0.5,
        confidence=0.6,
        frequency=parts,
        context=parts,
    )


class TestRegistry(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw, self.out = Path(tmp.name) / "raw", Path(tmp.name) / "tables"

    def trial(self, arm, scores, folder="", source="a", **config):
        design = dict(
            protocol=1,
            corpus="c" * 64,
            train_bytes=1000,
            engine="dense",
            impl="dense-autograd",
            shape=[16, 128, 128, 256],
            steps=max(scores),
            lr=0.001,
            optimizer="AdamW-fused-0.01",
            model="ByteLM-v1",
            precision="bf16",
            arm=arm,
            seed=17,
        )
        design.update(config)
        canonical = json.dumps(design, separators=(",", ":"), sort_keys=True).encode()
        key = hashlib.sha256(canonical).hexdigest()
        path = self.raw / folder / (key + ".json")
        path.parent.mkdir(exist_ok=True, parents=True)
        env = dict(source=source * 64, torch="2", cuda="13", gpu="test")
        data = {str(step): _score(score) for step, score in scores.items()}
        path.write_text(json.dumps(dict(design=design, env=env, key=key, scores=data)))
        return path

    def read(self, name):
        with (self.out / (name + ".csv")).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_overlapping_horizons_once_per_seed_with_paired_deltas(self):
        for seed, offset in ((17, -0.25), (53, 0.125)):
            for arm, delta in (("CE", 0), ("F2", offset)):
                self.trial(arm, {3520: 2 + delta}, seed=seed)
                self.trial(arm, {3520: 2 + delta, 7040: 1.5 + delta}, seed=seed)
        self.trial("CE", {3520: 2}, folder="copy")
        summarize(self.raw, self.out)
        index = self.read("trials")
        self.assertEqual(len(index), 8)
        for row in index:
            raw = (self.raw / row["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["sha256"])
        self.assertEqual(len(self.read("checkpoints")), 4)
        for row in self.read("checkpoints"):
            self.assertEqual(row["seeds"], "17 53")
            if row["arm"] == "F2":
                self.assertEqual(row["wins"], "1")
                self.assertEqual(float(row["delta_ce"]), -0.0625)
        self.assertEqual([r["step"] for r in self.read("final")], ["7040", "7040"])
        previous = {p: p.read_bytes() for p in self.out.glob("*.csv")}
        summarize(self.raw, self.out)
        self.assertEqual(previous, {p: p.read_bytes() for p in self.out.glob("*.csv")})

    def test_half_budget_switch_and_protocols_stay_separate(self):
        self.trial("CE", {2: 2, 4: 1})
        self.trial("A2", {2: 1})
        self.trial("A2", {2: 3, 4: 2})
        self.trial("CE", {2: 8}, folder="new", protocol=2)
        self.trial("A2", {2: 7}, folder="new", protocol=2)
        summarize(self.raw, self.out)
        results = {
            (r["protocol"], r["schedule_steps"]): float(r["delta_ce"])
            for r in self.read("final")
            if r["arm"] == "A2"
        }
        self.assertEqual(results, {("1", "2"): -1, ("1", "4"): 1, ("2", "2"): -1})

    def test_source_change_requires_review_and_remains_visible(self):
        self.trial("CE", {1: 2})
        self.trial("R2", {1: 1}, source="b")
        with self.assertRaisesRegex(ValueError, "Source change"):
            summarize(self.raw, self.out)
        summarize(self.raw, self.out, allow_source_change=True)
        row = next(r for r in self.read("final") if r["arm"] == "R2")
        self.assertEqual((row["source"], row["ce_source"]), ("b" * 64, "a" * 64))
        self.assertEqual(row["mixed_source"], "1")

    def test_proper_scores_and_saturated_control_have_nullable_diagnostics(self):
        for arm in ("CE", "PB2", "B01", "B1"):
            path = self.trial(arm, {1: 0})
            item = json.loads(path.read_bytes())
            score = item["scores"]["1"]
            score["squared_logit_grad_ratio"] = None
            if arm != "CE":
                score["ess_fraction"] = None
                for name in ("frequency", "context"):
                    score[name][0][2] = None
            path.write_text(json.dumps(item))
        summarize(self.raw, self.out)
        self.assertEqual([r["ties"] for r in self.read("final")], ["1"] * 4)

    def test_no_pairing_across_design_or_seed(self):
        self.trial("CE", {1: 2})
        for diff in (dict(seed=53), dict(lr=0.01), dict(engine="cce", impl="cce_exact")):
            with self.subTest(diff=diff):
                trial = self.trial("M1", {1: 2}, **diff)
                with self.assertRaisesRegex(ValueError, "Missing paired CE"):
                    summarize(self.raw, self.out)
                trial.unlink()

    def test_conflicting_trial_or_prefix(self):
        self.trial("CE", {1: 2})
        copy = self.trial("CE", {1: 3}, folder="copy")
        with self.assertRaisesRegex(ValueError, "Conflicting copies"):
            summarize(self.raw, self.out)
        copy.unlink()
        self.trial("CE", {1: 3, 2: 1})
        with self.assertRaisesRegex(ValueError, "Conflicting checkpoint"):
            summarize(self.raw, self.out)

    def test_reject_corrupt_incomplete_and_unknown_records_before_writing(self):
        path = self.trial("CE", {1: 2})
        item = json.loads(path.read_bytes())
        for changes in (
            dict(key="a" * 64),
            dict(scores={}),
            dict(scores={"1": _score(float("nan"))}),
            dict(scores={"1": {**_score(1), "context": []}}),
        ):
            with self.subTest(changes=changes):
                path.write_text(json.dumps({**item, **changes}))
                with self.assertRaises(ValueError):
                    summarize(self.raw, self.out)
                self.assertFalse(self.out.exists())
        path.write_text(json.dumps(item))
        self.trial("UNREGISTERED", {1: 1})
        with self.assertRaisesRegex(ValueError, "unknown arm"):
            summarize(self.raw, self.out)
