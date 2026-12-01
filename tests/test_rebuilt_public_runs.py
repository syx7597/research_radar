"""CPU-only synthetic files; no real questions, answers, predictions, checkpoints or GPU."""
from contextlib import contextmanager, ExitStack, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import io
import json
import os
import fcntl
from pathlib import Path
import subprocess
import sys
import threading
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.agent_feedback import rebuilt_public_runs as runs
from experiments.agent_feedback.environment import Episode, call_message, compact, prompt_messages


class RebuiltPublicFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.previous = Path.cwd()
        os.chdir(self.temporary.name)
        self.addCleanup(os.chdir, self.previous)
        self.addCleanup(self.temporary.cleanup)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(runs, "PROJECT", Path.cwd()))
        self.root = runs.REBUILD / "public_recheck_cpu_fixture"
        self.plan_path = runs.REBUILD / "plan.json"
        self.budget_path = runs.REBUILD / "budget_review_fixture.json"
        self.protocol_path = self.root / "protocol.json"
        self.runtime = {"user": "yxsong", "uid": 1001, "python_executable": "/cpu_fixture/python",
                        "python_realpath": "/cpu_fixture/python", "versions": dict(runs.CORE_VERSIONS)}
        self.executor = SimpleNamespace(engine=SimpleNamespace(
            entities={}, concepts={}, FindAll=lambda deps, inputs: ([], None),
            Count=lambda deps, inputs: len(deps[0][0])))
        self.raw_gold = {}
        self.split = {"source_sha256": {}, "splits": {"train": {"ids": ["cpu_fixture:train"]}}}
        for name, count in (("dev", 8), ("holdout", 4)):
            ids = [f"cpu_fixture:{name}:{i}" for i in range(count)]
            questions = [{"id": ident, "question": "CPU fixture count"} for ident in ids]
            gold = [{"id": ident, "answer": "0", "program": [{"function": "FindAll"}, {"function": "Count"}],
                     "evidence_kind": "cpu_fixture"} for ident in ids]
            qpath = Path(f"data/agent_feedback/{name}.questions.jsonl")
            gpath = Path(f"data/agent_feedback/{name}.gold.jsonl")
            self.jsonl(qpath, questions)
            self.raw_gold[name] = "".join(json.dumps(row) + "\n" for row in gold)
            self.split["splits"][name] = {"count": count, "ids": ids,
                "questions": {"path": str(qpath), "sha256": runs.digest(qpath, allow_deferred=True)},
                "gold": {"path": str(gpath), "sha256": hashlib.sha256(self.raw_gold[name].encode()).hexdigest()}}
        self.write(runs.KB, {"evidence_kind": "cpu_fixture"})
        self.split["source_sha256"]["kb.json"] = runs.digest(runs.KB)
        self.write(runs.SPLIT, self.split)
        for path in runs.sources():
            p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text("# cpu_fixture source\n")
        lock = Path("reports/server_restore_20261130/requirements-linux.lock")
        lock.parent.mkdir(parents=True); lock.write_text("# cpu_fixture dependencies\n")
        self.plan = {"schema": "adapter_recreation_plan_v1", "account": "yxsong", "remote_project": str(Path.cwd()),
                     "output_root": str(runs.REBUILD), "documented_prior_gpu_hours": 1,
                     "agent_ledger_baseline_gpu_seconds": 50,
                     "implementation_sha256": {}, "inputs_sha256": {str(runs.SPLIT): runs.digest(runs.SPLIT),
                     str(lock): runs.digest(lock), "experiments/agent_feedback/train_sft.py": "f" * 64}, "tasks": []}
        for file in ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]:
            path = runs.BASE / file; path.parent.mkdir(parents=True, exist_ok=True); path.write_text("cpu_fixture base " + file)
            self.plan["inputs_sha256"][str(path)] = runs.digest(path)
        manifests = {}
        initial_weight = None
        for name in ("I", *runs.ROLE_LABELS):
            out = runs.REBUILD / name
            seed = 20261004 if name in ("A2", "C2") else 20261003
            cfg = {"model": str(runs.BASE), "output": f"historical_fixture/{name}",
                   "data": "data/cpu_fixture_train.jsonl", "adapter": None if name == "I" else "historical_fixture/I/model",
                   "seed": seed, "pretokenized": name != "I", "epochs": 2 if name == "I" else 1}
            original = Path(f"results/agent_feedback/original_fixture_{name}/input_manifest.json")
            self.write(original, {"config": cfg})
            self.plan["inputs_sha256"][str(original)] = runs.digest(original)
            actual_cfg = {**cfg, "output": str(out), "adapter": None if name == "I" else str(runs.REBUILD / "I/model")}
            inputs = {"examples": 2, "input_tokens": 10, "supervised_tokens": 4, "token_cache_sha256": "b" * 64,
                      "config": actual_cfg, "versions": {k: runs.CORE_VERSIONS[k] for k in ("torch", "transformers", "peft", "accelerate", "trl")},
                      "evidence_kind": "cpu_fixture"}
            if name != "I":
                inputs["continuation"] = {"adapter_weights_sha256": initial_weight, "manifest_sha256": "c" * 64}
            result = {"status": "completed", "gpu_count": 1, "seed": seed, "metrics": {"train_loss": 1.0},
                      "actual_supervised_tokens": 8 if name == "I" else 4,
                      "actual_input_tokens": 20 if name == "I" else 10,
                      "script_sha256": "f" * 64, "data_sha256": "d" * 64, "evidence_kind": "cpu_fixture"}
            self.write(out / "input_manifest.json", inputs); self.write(out / "run_result.json", result)
            weight, config = out / "model/adapter_model.safetensors", out / "model/adapter_config.json"
            weight.parent.mkdir(parents=True); weight.write_bytes(("cpu_fixture adapter " + name).encode()); self.write(config, {"cpu_fixture": True})
            if name == "I": initial_weight = runs.digest(weight)
            files = [weight, config, out / "input_manifest.json", out / "run_result.json"]
            artifact = {"schema": "recreated_adapter_artifact_v1", "model": name, "output": str(out),
                        "training_result_validated": True, "new_adapter_sha256": runs.digest(weight),
                        "files": [{"path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": runs.digest(p)} for p in files],
                        "evidence_kind": "cpu_fixture"}
            self.write(out / "artifact_manifest.json", artifact)
            self.write(runs.REBUILD / f"backup_acks/{name}.json", {"model": name, "verified": True,
                       "verified_files": len(files), "artifact_manifest_sha256": runs.digest(out / "artifact_manifest.json")})
            task = {"name": name, "output": str(out), "data": cfg["data"], "original_input_manifest": str(original),
                    "old_adapter_sha256": "0" * 64, "job_name": f"cpu_fixture_train_{name}", "command": ["cpu_fixture_train", name],
                    "expected": {k: inputs[k] for k in ("examples", "input_tokens", "supervised_tokens", "token_cache_sha256")}}
            task["expected"].update({k: result[k] for k in ("actual_supervised_tokens", "actual_input_tokens")})
            self.plan["tasks"].append(task)
            self.write(runs.JOBS / (task["job_name"] + ".json"), {"name": task["job_name"], "command": task["command"],
                       "status": "completed", "returncode": 0, "finished_at": 110, "started_at": 100,
                       "gpus": [0], "gpu_seconds": 10, "user": "yxsong", "evidence_kind": "cpu_fixture"})
            manifests[name] = {"status": "completed", "local_backup_verified": True}
        self.plan["inputs_sha256"].update({"data/cpu_fixture_train.jsonl": "d" * 64,
                                        "results/agent_feedback/continuation_data.json": "c" * 64})
        self.write(self.plan_path, self.plan)
        self.write(runs.REBUILD / "controller_status.json", {"status": "completed", "models": manifests,
                   "plan_sha256": runs.digest(self.plan_path), "evidence_kind": "cpu_fixture"})
        self.review = {"schema": "rebuilt_public_budget_review_v1", "status": "reviewed",
                       "source_rebuild_plan_sha256": runs.digest(self.plan_path),
                       "documented_anchor_gpu_hours": 1, "agent_ledger_anchor_seconds": 50,
                       "outside_ledger_delta_gpu_hours": 0, "reserved_followup_gpu_hours": runs.FOLLOWUP_RESERVATION_HOURS,
                       "reviewed_at": time.time(), "evidence_kind": "cpu_fixture"}
        self.write(self.budget_path, self.review)
        identities, hashes = runs.source_identity_map(self.plan, self.splits(), allow_fixture=True)
        hashes[str(self.budget_path)] = runs.digest(self.budget_path)
        self.protocol = runs.build_protocol(self.root, self.plan_path, self.plan, self.splits(), self.runtime,
                                           identities, hashes, self.review, self.budget_path, fixture=True)
        self.seal(self.protocol)
        self.calls = []

    def write(self, path, value):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))

    def jsonl(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def splits(self):
        return runs.split_metadata(self.split, fixture=True)

    def seal(self, protocol):
        self.write(self.protocol_path, protocol)
        self.write(self.root / "freeze_record.json", {"protocol_sha256": runs.digest(self.protocol_path),
                   "gold_opened": False, "evidence_kind": "cpu_fixture"})

    @contextmanager
    def forbid_gold(self):
        gold = {Path(self.split["splits"][s]["gold"]["path"]).resolve() for s in ("dev", "holdout")}
        original_builtin, original_io = open, io.open
        def guard(fn):
            def wrapped(file, *a, **kw):
                if isinstance(file, (str, os.PathLike)) and (Path(file).resolve() in gold or
                    Path(file).exists() and any(p.exists() and os.path.samefile(file, p) for p in gold)):
                    raise AssertionError("CPU sentinel: premature gold access")
                return fn(file, *a, **kw)
            return wrapped
        with patch("builtins.open", guard(original_builtin)), patch("io.open", guard(original_io)):
            yield

    def trajectory(self, question):
        episode, messages = Episode(self.executor), prompt_messages(question["question"])
        for tool, arguments in [("step", {"function": "FindAll", "inputs": [], "dependencies": []}),
                                ("step", {"function": "Count", "inputs": [], "dependencies": [0]}),
                                ("finish", {"answer_handle": 1})]:
            action = call_message(tool, arguments); observation = runs.inference.execute_response(episode, action["content"])
            messages.extend([action, {"role": "tool", "content": compact(observation)}])
        return {"id": question["id"], "messages": messages, "events": episode.events, "selected_handle": 1,
                "prediction": "0", "calls": 3, "invalid_calls": 0, "input_tokens": 20,
                "generated_tokens": 5, "total_tokens": 25, "stop_reason": "finished", "evidence_kind": "cpu_fixture"}

    def fake_job(self, protocol, spec, stage, gpu, protocol_path):
        self.calls.append((stage, spec["label"], gpu))
        questions = runs.require_questions(protocol, stage)
        rows = [self.trajectory(q) for q in questions]
        pred, runtime, job = runs.output_paths(protocol, spec, stage)
        self.jsonl(pred, rows)
        self.write(runtime, {"status": "completed", "seconds": .01, "evidence_kind": "cpu_fixture",
                   "source_questions": protocol["splits"]["dev" if stage == "probe" else "holdout"]["count"],
                   "selected_questions": len(rows), "config": runs.generation_config(protocol, spec, stage),
                   "totals": {"questions": len(rows), **{k: sum(r[k] for r in rows) for k in
                   ("calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")}}})
        started = runs.read(self.root / f"{stage}.started.json")["started_at"]
        self.write(job, {"name": runs.job_name(protocol, stage, spec["label"]), "status": "completed",
                   "returncode": 0, "user": "yxsong", "uid": 1001, "gpus": [gpu],
                   "started_at": started, "finished_at": started + .01, "gpu_seconds": .01,
                   "evidence_kind": "cpu_fixture", "cap_gpu_seconds": runs.CAP_SECONDS[stage],
                   "protocol_sha256": runs.digest(protocol_path),
                   "command": runs.child_command(protocol, stage, spec["label"], protocol_path)})

    def stage(self, name, **kwargs):
        with patch.object(runs, "require_runtime"), patch.object(runs, "idle_gpu"), self.forbid_gold():
            runs.run_stage(self.protocol_path, name, [0, 1, 2, 3], launcher=kwargs.pop("launcher", self.fake_job),
                           executor_factory=lambda _: self.executor, allow_fixture=True, **kwargs)

    def test_fixture_is_explicit_and_production_reader_rejects_it(self):
        with self.assertRaisesRegex(ValueError, "real frozen"):
            runs.read_protocol(self.protocol_path)
        self.assertFalse(runs.read_protocol(self.protocol_path, allow_fixture=True)["ready"])

    def test_incomplete_checkpoint_or_missing_backup_prevents_identity(self):
        state = runs.read(runs.REBUILD / "controller_status.json")
        state["models"]["C2"]["status"] = "running"; self.write(runs.REBUILD / "controller_status.json", state)
        with self.forbid_gold(), self.assertRaises(ValueError): runs.checkpoint_identity(self.plan, self.splits(), allow_fixture=True)
        state["models"]["C2"]["status"] = "completed"; self.write(runs.REBUILD / "controller_status.json", state)
        (runs.REBUILD / "backup_acks/A1.json").unlink()
        with self.forbid_gold(), self.assertRaises(FileNotFoundError): runs.checkpoint_identity(self.plan, self.splits(), allow_fixture=True)

    def test_new_weights_are_allowed_but_actual_binding_is_required(self):
        value = runs.read_protocol(self.protocol_path, allow_fixture=True)
        self.assertTrue(all(not x["weight_bytes_match_old"] for x in value["models"]))
        changed = deepcopy(self.protocol); changed["models"][0]["adapter_weight_sha256"] = "a" * 64; self.seal(changed)
        with self.assertRaisesRegex(ValueError, "bindings"):
            runs.read_protocol(self.protocol_path, allow_fixture=True)

    def test_resealed_semantic_tampering_does_not_pass(self):
        cases = [lambda p: p.update(inputs_sha256={}),
                 lambda p: p["budget_review"].update(reserved_followup_gpu_hours=0),
                 lambda p: p.update(job_prefix="other_"),
                 lambda p: p["models"][0].update(adapter=str(runs.REBUILD / "C1/model")),
                 lambda p: p["splits"]["holdout"]["ids"].reverse()]
        for mutate in cases:
            p = deepcopy(self.protocol); mutate(p); self.seal(p)
            with self.subTest(case=mutate), self.forbid_gold(), self.assertRaises(ValueError):
                runs.read_protocol(self.protocol_path, allow_fixture=True)

    def test_dynamic_executor_and_comparator_sources_are_bound(self):
        for name in ["external/kqa_pro_baselines/Program/executor_rule.py", "external/kqa_pro_baselines/evaluate.py"]:
            p = Path(name); original = p.read_text(); p.write_text(original + "changed")
            with self.assertRaises(ValueError): runs.read_protocol(self.protocol_path, allow_fixture=True)
            p.write_text(original)

    def test_gold_aliases_rejected_before_any_read(self):
        target = Path(self.split["splits"]["holdout"]["gold"]["path"]); target.write_text(self.raw_gold["holdout"])
        alias = runs.REBUILD / "review_alias.json"; alias.symlink_to(target.resolve())
        hardlink = runs.REBUILD / "review_hardlink.json"; os.link(target, hardlink)
        for path in [target, alias, hardlink]:
            with self.subTest(path=path), self.forbid_gold(), self.assertRaises(ValueError): runs.read(path)
            with self.forbid_gold(), self.assertRaises(ValueError): runs.check_hashes({str(path): "a" * 64}, runs.DEFERRED)

    def test_question_hardlink_to_gold_is_blocked_before_read(self):
        question = Path(self.split["splits"]["dev"]["questions"]["path"])
        gold = Path(self.split["splits"]["holdout"]["gold"]["path"])
        gold.write_text(self.raw_gold["holdout"]); question.unlink(); os.link(gold, question)
        with self.forbid_gold(), self.assertRaisesRegex(ValueError, "hardlink"):
            runs.require_questions(self.protocol, "probe")

    def test_prediction_hardlink_to_gold_is_blocked_before_read(self):
        self.stage("probe")
        spec = self.protocol["models"][0]
        prediction = runs.output_paths(self.protocol, spec, "probe")[0]
        gold = Path(self.split["splits"]["holdout"]["gold"]["path"])
        gold.write_text(self.raw_gold["holdout"]); prediction.unlink(); os.link(gold, prediction)
        started = runs.read(self.root / "probe.started.json")
        with self.forbid_gold(), self.assertRaisesRegex(ValueError, "hardlink"):
            runs.validate_output(self.protocol, spec, "probe", started, self.protocol_path)

    def test_four_arm_stage_completion_is_exact_and_gold_free(self):
        self.stage("probe"); self.stage("generate")
        self.assertEqual(len(self.calls), 8)
        complete = runs.read(self.root / "generate.complete.json")
        self.assertEqual(len(complete["outputs_sha256"]), 12)
        self.assertFalse(complete["gold_opened"])
        self.assertFalse(Path(self.split["splits"]["holdout"]["gold"]["path"]).exists())
        with self.assertRaises(FileExistsError): self.stage("generate")

    def test_partial_output_never_gets_completion_or_gold(self):
        def bad(*args):
            self.fake_job(*args)
            protocol, spec, stage, _, _ = args
            if spec["label"] == runs.LABELS[0]:
                p = runs.output_paths(protocol, spec, stage)[0]
                rows = runs.read_jsonl(p); self.jsonl(p, rows[:-1])
        with self.assertRaisesRegex(ValueError, "Complete ordered"):
            self.stage("probe", launcher=bad)
        self.assertTrue((self.root / "probe.started.json").exists())
        self.assertFalse((self.root / "probe.complete.json").exists())
        with patch.object(runs, "require_runtime"), self.forbid_gold(), self.assertRaises(FileNotFoundError):
            runs.analyze(self.protocol_path, executor_factory=lambda _: self.executor, allow_fixture=True)

    def test_busy_or_insufficient_budget_prevents_start(self):
        for target in ["idle_gpu", "budget_state"]:
            with patch.object(runs, "require_runtime"), patch.object(runs, "idle_gpu"), \
                 patch.object(runs, target, side_effect=RuntimeError("blocked")), self.forbid_gold(), self.assertRaises(RuntimeError):
                runs.run_stage(self.protocol_path, "probe", [0], launcher=self.fake_job,
                               executor_factory=lambda _: self.executor, allow_fixture=True)
            self.assertFalse((self.root / "probe.started.json").exists())
        self.assertEqual(self.calls, [])

    def test_unresolved_job_blocks_reservation(self):
        self.write(runs.JOBS / "cpu_fixture_unresolved.json", {"started_at": time.time(), "finished_at": None, "gpus": [0]})
        with self.assertRaisesRegex(RuntimeError, "unresolved"): self.stage("probe")
        self.assertFalse((self.root / "probe.started.json").exists())

    def test_shared_budget_lease_is_held_through_all_four_jobs(self):
        def locked_job(*args):
            with (runs.JOBS / "budget.lock").open("a") as separate:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(separate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return self.fake_job(*args)
        self.stage("probe", launcher=locked_job)
        with (runs.JOBS / "budget.lock").open("a") as separate:
            fcntl.flock(separate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertEqual(len(self.calls), 4)

    def test_supervisor_cpu_fixture_completes_and_never_overwrites(self):
        spec = self.protocol["models"][0]
        command = [sys.executable, "-c", "print('cpu_fixture: bounded subprocess only')"]
        with patch.object(runs, "child_command", return_value=command), self.forbid_gold():
            runs.supervise_job(self.protocol, spec, "probe", 0, self.protocol_path)
            path = runs.JOBS / (runs.job_name(self.protocol, "probe", spec["label"]) + ".json")
            before = path.read_bytes()
            row = runs.read(path)
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["evidence_kind"], "cpu_fixture")
            self.assertEqual(row["command"], command)
            self.assertGreaterEqual(row["gpu_seconds"], 0)
            with self.assertRaises(FileExistsError):
                runs.supervise_job(self.protocol, spec, "probe", 0, self.protocol_path)
            self.assertEqual(path.read_bytes(), before)

    def test_initial_job_publish_is_atomic_for_parallel_ledger_readers(self):
        path = runs.JOBS / "cpu_fixture_atomic.json"
        entered, proceed = threading.Event(), threading.Event()
        original = json.dump
        def paused_dump(value, handle, **kwargs):
            handle.write("{"); handle.flush(); entered.set()
            if not proceed.wait(timeout=5): raise RuntimeError("CPU fixture writer did not resume")
            handle.seek(0); handle.truncate(); return original(value, handle, **kwargs)
        row = {"started_at": time.time(), "finished_at": None, "gpus": [0], "evidence_kind": "cpu_fixture"}
        with patch.object(runs.json, "dump", side_effect=paused_dump), ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(runs.write_new, path, row)
            try:
                self.assertTrue(entered.wait(timeout=5))
                self.assertFalse(path.exists())
                self.assertEqual(runs.ledger_state(time.time())[1], [])
            finally:
                proceed.set()
            future.result()
        self.assertEqual(runs.read(path), row)
        self.assertEqual(runs.ledger_state(time.time())[1], [str(path)])

    def test_supervisor_deadline_stops_only_its_own_cpu_process(self):
        spec = self.protocol["models"][0]
        command = [sys.executable, "-c", "import time; time.sleep(30)"]
        unrelated = subprocess.Popen(command, start_new_session=True)
        self.addCleanup(unrelated.wait)
        self.addCleanup(unrelated.terminate)
        with patch.object(runs, "child_command", return_value=command), \
             patch.dict(runs.CAP_SECONDS, {"probe": 34}), self.forbid_gold(), \
             self.assertRaisesRegex(RuntimeError, "Bounded inference job failed"):
            runs.supervise_job(self.protocol, spec, "probe", 0, self.protocol_path)
        row = runs.read(runs.JOBS / (runs.job_name(self.protocol, "probe", spec["label"]) + ".json"))
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["stop_reason"], "per_job_cap")
        self.assertEqual(row["evidence_kind"], "cpu_fixture")
        self.assertIsNone(unrelated.poll())

    def test_budget_edges_and_nonfinite_rejected(self):
        p = deepcopy(self.protocol)
        p["budget_review"]["documented_anchor_gpu_hours"] = 72 - runs.FOLLOWUP_RESERVATION_HOURS - 1
        runs.budget_state(p, 3600, ledger_seconds=50)
        with self.assertRaises(RuntimeError): runs.budget_state(p, 3600.01, ledger_seconds=50)
        for bad in [True, float("nan"), float("inf"), -1]:
            with self.assertRaises(ValueError): runs.budget_state(p, bad, ledger_seconds=50)

    def test_job_elapsed_limit_uid_and_stage_time_are_checked(self):
        self.stage("probe")
        spec = self.protocol["models"][0]; paths = runs.output_paths(self.protocol, spec, "probe")
        original = runs.read(paths[2]); started = runs.read(self.root / "probe.started.json")
        for change in [{"uid": 2000}, {"finished_at": original["started_at"] + 301, "gpu_seconds": 301},
                       {"started_at": started["started_at"] - 1, "finished_at": started["started_at"], "gpu_seconds": 1}]:
            self.write(paths[2], {**original, **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                runs.validate_output(self.protocol, spec, "probe", started, self.protocol_path)

    def test_replay_error_preserved_and_blocks_gold(self):
        self.stage("probe"); self.stage("generate")
        with patch.object(runs, "require_runtime"), patch.object(runs, "replay_four", return_value={"audit_passed": False, "mismatch_count": 1}), \
             self.forbid_gold(), self.assertRaisesRegex(ValueError, "Replay failed"):
            runs.analyze(self.protocol_path, executor_factory=lambda _: self.executor, allow_fixture=True)
        self.assertTrue((self.root / "analysis/execution_audit.json").exists())
        self.assertFalse((self.root / "analysis/summary.json").exists())

    def test_change_during_replay_is_caught_before_gold(self):
        self.stage("probe"); self.stage("generate")
        original = runs.replay_four
        def changed(*args):
            value = original(*args)
            p = Path("external/kqa_pro_baselines/evaluate.py"); p.write_text(p.read_text() + "changed")
            return value
        with patch.object(runs, "require_runtime"), patch.object(runs, "replay_four", side_effect=changed), \
             self.forbid_gold(), self.assertRaises(ValueError):
            runs.analyze(self.protocol_path, executor_factory=lambda _: self.executor, allow_fixture=True)

    def test_analysis_outputs_are_fixture_marked_and_not_overwritten(self):
        self.stage("probe"); self.stage("generate")
        Path(self.split["splits"]["holdout"]["gold"]["path"]).write_text(self.raw_gold["holdout"])
        with patch.object(runs, "require_runtime"), \
             patch.object(runs, "compare_answers", side_effect=lambda a, b: b is not None and str(a) == b), \
             patch("experiments.agent_feedback.compare.compare_answers", side_effect=lambda a, b: b is not None and str(a) == b), redirect_stdout(io.StringIO()):
            runs.analyze(self.protocol_path, executor_factory=lambda _: self.executor, allow_fixture=True)
        report = runs.read(self.root / "analysis/summary.json")
        self.assertEqual(report["evidence_kind"], "cpu_fixture")
        self.assertEqual(report["questions"], 4)
        self.assertEqual(set(report["arms"]), set(runs.LABELS))
        self.assertNotIn("practical_gain_at_least_2pp", report["primary"])
        with patch.object(runs, "require_runtime"), self.assertRaises(FileExistsError):
            runs.analyze(self.protocol_path, executor_factory=lambda _: self.executor, allow_fixture=True)


if __name__ == "__main__":
    unittest.main()
