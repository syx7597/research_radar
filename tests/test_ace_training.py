"""Small offline fixtures for the E intervention and the worker's admission gates."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from experiments.agent_feedback import recovery
from experiments.recovery_ace import training as e
from tests import test_agent_feedback_recovery as helpers


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.ref = helpers.RecoveryTest()
        self.ref.setUp()
        self.addCleanup(self.ref.doCleanups)

    def pair(self, extra):
        rollout = self.ref.rollout([helpers.step("Find", ["Alpha"]),
                                    helpers.step("Find", ["Beta"]), extra])
        return recovery.make_pair(self.ref.executor, rollout, self.ref.gold)["recovery"]

    def test_duplicate_replays_the_last_shared_step_and_preserves_the_suffix(self):
        c = self.pair(helpers.step("Find", ["Gamma"]))
        old = deepcopy(c)
        counts = Counter()
        d = e.duplicate(c, self.ref.executor, counts)
        self.assertEqual(c, old)
        self.assertEqual(d["messages"][6], d["messages"][4])
        self.assertEqual(d["events"][2]["observation"], {**c["events"][1]["observation"], "handle": 2})
        self.assertEqual(d["events"][3:], c["events"][3:])
        self.assertEqual(d["messages"][8:], c["messages"][8:])
        self.assertEqual(d["supervise"], c["supervise"])
        self.assertEqual(counts["e_replays_ok"], 1)

    def test_rejected_error_is_preserved_without_new_execution(self):
        c = self.pair(helpers.step("Count", dependencies=[99]))
        counts = Counter()
        self.assertIs(e.duplicate(c, None, counts), c)
        self.assertEqual(counts, {"rejections_unmodified": 1})

    def test_true_duplicate_is_retained(self):
        c = self.pair(helpers.step("Find", ["Beta"]))
        counts = Counter()
        self.assertEqual(e.duplicate(c, self.ref.executor, counts), c)
        self.assertEqual(counts["repeat_equals_real_action"], 1)

    def test_cannot_change_suffix_or_intervention_mask(self):
        for corruption in ("mask", "suffix", "prediction"):
            c = self.pair(helpers.step("Find", ["Gamma"]))
            if corruption == "mask":
                c["supervise"][6] = True
            elif corruption == "suffix":
                c["events"][3]["observation"]["handle"] = 27
            else:
                c["prediction"] = "0"
            with self.assertRaises(ValueError):
                e.duplicate(c, self.ref.executor, Counter())


class AdmissionTests(unittest.TestCase):
    def test_match_allows_extra_masked_context_only(self):
        c = dict(id="row0", kind="paired_suffix", pool_cycle=0, source_id="train:1",
                 supervised_token_cap=2, supervised_tokens=2, input_ids=[1, 2, 3], labels=[-100, 2, 3])
        d = dict(c, input_ids=[9, 1, 2, 3], labels=[-100, -100, 2, 3])
        e.match(c, d)
        for change in [dict(id="row1"), dict(source_id="train:2"), dict(kind="ordinary"),
                       dict(pool_cycle=1), dict(supervised_token_cap=1), dict(labels=[-100,-100,3,2]),
                       dict(input_ids=[0]*8193, labels=[-100]*8191+[2, 3])]:
            with self.assertRaises(ValueError):
                e.match(c, {**d, **change})
        with self.assertRaises(ValueError):
            e.match({**c, "kind":"ordinary"}, {**d, "kind":"ordinary"})

    def test_wrong_seed_and_wrong_identity_never_reach_training(self):
        with self.assertRaises(ValueError):
            e.train_args(Path("train"), 1, Path("run"))
        with TemporaryDirectory() as temp, patch.object(e, "run_frozen") as launch:
            base = Path(temp)
            e.save(base/"manifest.json", {"arm":"C"})
            with patch.object(e, "inputs", return_value={}), patch.object(e, "manifest", return_value={"arm":"E"}):
                with self.assertRaises(ValueError):
                    e.train(base, 20261003, base/"out")
            self.assertFalse((base/"out").exists())
            launch.assert_not_called()

    def test_resealing_altered_jsonl_is_not_permitted(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            path = base/"E.jsonl"
            path.write_text("[]")
            m = {"arm":"E", "E":e.SPEC}
            e.save(base/"manifest.json", m)
            with patch.object(e, "manifest", return_value=m), self.assertRaises(ValueError):
                e.validate_data(base, {})

    def test_config_matches_one_epoch_continuation(self):
        for seed in e.SEEDS:
            args = e.train_args(Path("data_e"), seed, Path("fresh_run"))
            self.assertIn("--pretokenized", args)
            for key, value in {"--model": str(e.MODEL), "--adapter":str(e.ADAPTER),
                    "--data":"data_e/E.jsonl", "--continuation-manifest":"data_e/manifest.json",
                    "--seed":str(seed), "--epochs":"1.0", "--batch-size":"2", "--accumulation":"8",
                    "--learning-rate":"0.0001", "--max-length":"8192"}.items():
                self.assertEqual(args[args.index(key)+1], value)

    def test_single_process_and_fresh_paths(self):
        with TemporaryDirectory() as temp, patch.object(e, "run_frozen") as launch:
            base = Path(temp)
            with self.assertRaises(ValueError):
                e.train(base, 20261003, base)
            with patch.dict("os.environ", WORLD_SIZE="2"), self.assertRaises(ValueError):
                e.train(base, 20261003, base/"other")
            with patch.object(e, "ROOT", base.resolve()):
                folder = base.resolve()/"fresh"
                e.new_dir(folder)
                with self.assertRaises(FileExistsError):
                    e.new_dir(folder)
                link = base.resolve()/"alias"
                link.symlink_to(folder)
                with self.assertRaises(ValueError):
                    e.new_dir(link/"other")
            launch.assert_not_called()

    def test_completed_training_requires_actual_budget_and_new_weights(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            model = out/"model"
            model.mkdir()
            (model/"adapter_config.json").write_text("{}")
            weights = model/"adapter_model.safetensors"
            weights.write_text("fixture-initial")
            m = {"continuation":{"arm":"E", "manifest_sha256":"fixed",
                 "adapter_weights_sha256": e.digest(weights)}, "token_cache_sha256":e.E_SHA256}
            r = {"seed":20261004, "data_sha256":e.E_SHA256, "status":"completed", "gpu_count":1,
                 "actual_input_tokens":9674986, "actual_supervised_tokens":788534, "microbatches":2886,
                 "metrics":{"epoch":1.0,"train_loss":0.012}, "script_sha256":e.digest(e.SFT)}
            e.save(out/"input_manifest.json", m)
            e.save(out/"run_result.json", r)
            with self.assertRaises(ValueError):
                e.complete(out, 20261004, "fixed")
            weights.write_text("fixture-updated")
            with self.assertRaises(ValueError):
                e.complete(out, 20261003, "fixed")
            with self.assertRaises(ValueError):
                e.complete(out, 20261004, "wrong")
            self.assertFalse((out/"complete.json").exists())
            e.complete(out, 20261004, "fixed")
            mark = e.json_at(out/"complete.json")
            self.assertEqual(mark["arm"], "E")
            self.assertEqual(mark["files_sha256"]["model/adapter_model.safetensors"], e.digest(weights))


if __name__ == "__main__":
    unittest.main()
