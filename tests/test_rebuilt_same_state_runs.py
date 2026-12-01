"""CPU-only diagnostic lifecycle fixtures; all files/checkpoints/data are synthetic."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from experiments.agent_feedback import rebuilt_same_state_runs as runs
from experiments.agent_feedback import rebuilt_same_state_inference as resume
from experiments.agent_feedback.same_state import build_states
from tests import test_rebuilt_public_runs as public_fixture
from tests import test_agent_feedback_recovery as recovery_fixture

step, finish = recovery_fixture.step, recovery_fixture.finish


class Tokenizer:
    eos_token_id, pad_token_id = 99, 0
    def __init__(self): self.actions = {}
    def apply_chat_template(self, messages, **kwargs):
        return [7] * (10 * len(messages) + (5 if kwargs["add_generation_prompt"] else 0))
    def decode(self, ids, **kwargs): return self.actions[ids[0]]


class RebuiltSameStateRunsTest(unittest.TestCase):
    def setUp(self):
        self.base = public_fixture.RebuiltPublicFixture(); self.base.setUp(); self.addCleanup(self.base.doCleanups)
        self.support = recovery_fixture.RecoveryTest(); self.support.setUp(); self.addCleanup(self.support.doCleanups)
        self.executor = self.support.executor
        self.write, self.jsonl = self.base.write, self.base.jsonl
        self.root = runs.REBUILD / "same_state_recheck_cpu_fixture"
        self.path = self.root / "plan.json"
        for p in (runs.CONTROLLER_FILE, runs.INFERENCE_FILE, "experiments/agent_feedback/same_state.py",
                  "experiments/agent_feedback/same_state_inference.py", "experiments/agent_feedback/same_state_cohort.py",
                  "experiments/agent_feedback/same_state_analysis.py"):
            Path(p).parent.mkdir(parents=True, exist_ok=True); Path(p).write_text("# cpu_fixture\n")
        self.gold, self.rollouts = [], []
        for i in range(4):
            gold = dict(deepcopy(self.support.gold), id=f"cpu_fixture:pool:{i}")
            row = self.support.rollout([step("Find", ["Alpha"]), step("Find", ["Beta"]),
                step("Find", ["Gamma"]), step("Count", dependencies=[2]), finish(3)], gold)
            row.update(selected_handle=3, invalid_calls=0, input_tokens=50, generated_tokens=10,
                       total_tokens=60, stop_reason="finished", evidence_kind="cpu_fixture")
            self.gold.append(gold); self.rollouts.append(row)
        questions = [{"id": r["id"], "question": r["question"]} for r in self.gold]
        self.jsonl(runs.QUESTIONS, questions); self.jsonl(runs.GOLD, self.gold)
        self.pool = {"schema": "same_state_pool_v1", "seed": 20261018, "questions": 4,
            "ids": [r["id"] for r in self.gold], "historical_overlap": 0, "no_adaptive_expansion": True,
            "artifacts": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (runs.QUESTIONS, runs.GOLD)},
            "inputs_sha256": {}, "source_sha256": {"kb.json": runs.digest(runs.public.KB)}}
        self.write(runs.POOL, self.pool)
        self.write(runs.DESIGN, {"models": list(runs.ARMS), "pool": {"manifest_sha256": runs.digest(runs.POOL)},
                                "inputs_sha256": {"experiments/agent_feedback/same_state.py": runs.digest("experiments/agent_feedback/same_state.py")}})
        states, _, _ = build_states(self.executor, self.rollouts[:1], self.gold[:1])
        self.jsonl(runs.DEV_STATES, states); self.jsonl(runs.DEV_GOLD, self.gold[:1]); self.jsonl(runs.DEV_PREDICTIONS, self.rollouts[:1])
        self.write(runs.DEV_REPLAY, {"code_sha256": runs.digest("experiments/agent_feedback/same_state.py"),
            "state_file_sha256": hashlib.sha256(runs.DEV_STATES.read_bytes()).hexdigest(),
            "inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (runs.DEV_GOLD, runs.DEV_PREDICTIONS)}})
        self.write(runs.DEV_TOKENS, {"implementation_sha256": runs.digest("experiments/agent_feedback/same_state.py"), "all_within_budgets": True})
        review_path = runs.REBUILD / "same_state_budget_fixture.json"
        review = {"schema": "rebuilt_same_state_budget_v1", "status": "reviewed",
            "rebuild_plan_sha256": runs.digest(runs.REBUILD / "plan.json"), "documented_anchor_gpu_hours": 1,
            "agent_ledger_anchor_seconds": 50, "outside_ledger_delta_gpu_hours": 0,
            "reserved_followup_gpu_hours": 8, "reviewed_at": time.time(), "evidence_kind": "cpu_fixture"}
        self.write(review_path, review)
        identities, hashes, design, pool = runs.source_inventory(self.base.plan, fixture=True)
        hashes[str(review_path)] = runs.digest(review_path)
        self.plan = runs.make_plan(self.root, self.base.runtime, self.base.plan, identities, hashes, design, pool, review, review_path, fixture=True)
        self.seal(self.plan)
        self.calls = []

    def seal(self, plan):
        self.write(self.path, plan)
        self.write(self.root / "freeze_record.json", {"plan_sha256": runs.digest(self.path), "raw_data_opened": False})

    @contextmanager
    def no_pool_gold(self):
        original_open, original_io = open, io.open
        def guard(fn):
            def wrapped(file, *args, **kwargs):
                if isinstance(file, (str, os.PathLike)) and Path(file).exists() and os.path.samefile(file, runs.GOLD):
                    raise AssertionError("CPU sentinel: premature pool gold read")
                return fn(file, *args, **kwargs)
            return wrapped
        with patch("builtins.open", guard(original_open)), patch("io.open", guard(original_io)):
            yield

    def prepare(self):
        with patch.object(runs.public, "require_runtime"), self.no_pool_gold():
            runs.prepare_probe(self.path, fixture=True, executor_factory=lambda _: self.executor, tokenizer_factory=Tokenizer)

    def fake_job(self, plan, binding, task, gpu, plan_path):
        with (runs.public.JOBS / "budget.lock").open("a") as other:
            with self.assertRaises(BlockingIOError): fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.calls.append((task["stage"], task["key"]))
        output, runtime, job = runs.task_paths(task)
        if task["stage"] == "collect":
            config = runs.collector_config(plan, int(task["key"]))
            rows = self.rollouts[config["offset"]:config["offset"] + config["limit"]]
            meta = {"status": "completed", "config": config, "selected_questions": len(rows), "source_questions": 4,
                    "totals": {"questions": len(rows), **{k: sum(r[k] for r in rows) for k in (
                        "calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")}}}
        else:
            states = runs.load_states(binding, binding["states_path"])
            tokenizer = Tokenizer(); outputs = []
            for state in states:
                n = state["prefix_calls"]
                for action in (step("Or", dependencies=[0, 1]), step("Count", dependencies=[n]), finish(n + 1)):
                    token = 100 + len(outputs); tokenizer.actions[token] = action; outputs.append(token)
            actions = iter(outputs)
            rows = list(resume.resume_rows(self.executor, tokenizer, lambda ids, allowance: ids + [next(actions), 99], states, task["key"]))
            meta = {"status": "completed", "arm": task["key"], "states": len(states), "versions": plan["versions"],
                    "binding_sha256": runs.digest(runs.binding_path(plan, task["stage"]))}
        self.jsonl(output, rows)
        if task["stage"] != "collect": meta["predictions_sha256"] = runs.digest(output)
        self.write(runtime, {**meta, "seconds": .01, "evidence_kind": "cpu_fixture"})
        marker = runs.read(self.root / f"{task['stage']}.started.json")
        start = marker["started_at"]
        self.write(job, {"name": task["name"], "status": "completed", "returncode": 0, "user": "yxsong", "uid": 1001,
            "gpus": [gpu], "command": runs.child_command(plan, task["stage"], task["key"], plan_path),
            "started_at": start, "finished_at": start + .01, "gpu_seconds": .01,
            "plan_sha256": runs.digest(plan_path), "cap_gpu_seconds": task["cap_seconds"], "evidence_kind": "cpu_fixture"})

    def launch(self, stage, launcher=None):
        with patch.object(runs.public, "require_runtime"), patch.object(runs.public, "idle_gpu"), self.no_pool_gold():
            runs.launch(self.path, stage, [0, 1, 2, 3], fixture=True, launcher=launcher or self.fake_job)

    def collected(self):
        self.prepare(); self.launch("probe")
        with patch.object(runs.public, "require_runtime"), self.no_pool_gold():
            runs.freeze_collection(self.path, fixture=True, executor_factory=lambda _: self.executor)
        self.launch("collect")

    def make_cohort(self):
        with patch.object(runs.public, "require_runtime"):
            runs.cohort(self.path, fixture=True, executor_factory=lambda _: self.executor, tokenizer_factory=Tokenizer)

    def test_fixture_rejected_by_production_reader(self):
        with self.assertRaises(ValueError): runs.read_plan(self.path)
        with self.no_pool_gold(): self.assertFalse(runs.read_plan(self.path, fixture=True)["ready"])

    def test_fixed_design_models_pool_and_source_bindings_cannot_be_resealed(self):
        changes = [lambda p: p["pool_metadata"]["ids"].reverse(), lambda p: p["collector_I"].update(adapter="other"),
            lambda p: p["models"]["C_20261003"].update(adapter=p["models"]["A_20261003"]["adapter"]),
            lambda p: p.update(round_cap_seconds=40000), lambda p: p.update(inputs_sha256={})]
        for mutate in changes:
            value = deepcopy(self.plan); mutate(value); self.seal(value)
            with self.subTest(change=mutate), self.no_pool_gold(), self.assertRaises(ValueError): runs.read_plan(self.path, fixture=True)

    def test_task_caps_and_mapping_preserve_original_total(self):
        tasks = [t for stage in runs.CAPS for t in runs.tasks(self.plan, stage)]
        self.assertEqual(len(tasks), 7); self.assertEqual(sum(t["cap_seconds"] for t in tasks), 32700)
        self.assertEqual(runs.collector_config(self.plan, 0)["adapter"], str(runs.REBUILD / "I/model"))
        self.assertEqual({self.plan["models"][a]["role"] for a in runs.ARMS}, {"A1", "C1", "A2", "C2"})

    def test_full_pipeline_keeps_all_pairs_and_reuses_original_statistics(self):
        self.collected(); self.make_cohort(); self.launch("resume")
        binding = runs.read_execution_binding(runs.binding_path(self.plan, "resume"), fixture=True)
        self.assertNotIn(str(runs.GOLD), binding["inputs_sha256"])
        self.assertNotIn(str(runs.DEV_GOLD), binding["inputs_sha256"])
        self.assertEqual(len(runs.load_states(binding, binding["states_path"])), 8)
        with patch.object(runs.public, "require_runtime"), \
             patch.object(runs.same_state_analysis, "compare_answers", side_effect=lambda a, b: str(a) == b), redirect_stdout(io.StringIO()):
            runs.analyze(self.path, fixture=True, executor_factory=lambda _: self.executor)
        report = runs.read(self.root / "analysis/summary.json")
        self.assertEqual(report["evidence_kind"], "cpu_fixture")
        self.assertEqual(report["questions"], 4)
        self.assertEqual(report["bootstrap"]["seed"], 20261018)
        self.assertEqual(len(self.calls), 7)
        with patch.object(runs.public, "require_runtime"), self.assertRaises(FileExistsError):
            runs.analyze(self.path, fixture=True)

    def test_partial_collection_prevents_gold_and_cohort(self):
        self.prepare(); self.launch("probe")
        with patch.object(runs.public, "require_runtime"):
            runs.freeze_collection(self.path, fixture=True, executor_factory=lambda _: self.executor)
        def partial(*args):
            self.fake_job(*args)
            if args[2]["key"] == "1": self.jsonl(Path(args[2]["output"]), [])
        with self.assertRaises(ValueError): self.launch("collect", partial)
        with patch.object(runs.public, "require_runtime"), self.no_pool_gold(), self.assertRaises(FileNotFoundError):
            runs.cohort(self.path, fixture=True, executor_factory=lambda _: self.executor, tokenizer_factory=Tokenizer)
        self.assertFalse(runs.binding_path(self.plan, "resume").exists())

    def test_pool_gold_alias_blocked_before_question_or_metadata_read(self):
        alias = self.root / "metadata_alias.json"; os.link(runs.GOLD, alias)
        with self.no_pool_gold(), self.assertRaises(ValueError): runs.read(alias)
        runs.QUESTIONS.unlink(); os.link(runs.GOLD, runs.QUESTIONS)
        with self.no_pool_gold(), self.assertRaises(ValueError):
            runs.load_jsonl(runs.QUESTIONS, self.pool["artifacts"][str(runs.QUESTIONS)], allowed=[runs.QUESTIONS])

    def test_shared_controller_hardlink_to_pool_gold_is_guarded(self):
        path = runs.REBUILD / "controller_status.json"; path.unlink(); os.link(runs.GOLD, path)
        with self.no_pool_gold(), self.assertRaises(ValueError): runs.source_inventory(self.base.plan, fixture=True)

    def test_cannot_drop_a_pair_and_reseal_only_execution_binding(self):
        self.collected(); self.make_cohort()
        path = runs.binding_path(self.plan, "resume"); binding = runs.read(path)
        states = runs.load_states(binding, binding["states_path"])
        removed = states[0]["id"]
        self.jsonl(Path(binding["states_path"]), states[2:])
        binding["states_sha256"] = runs.digest(binding["states_path"])
        binding["inputs_sha256"][binding["states_path"]] = binding["states_sha256"]
        binding["initial_prompt_ids_sha256"].pop(removed)
        self.write(path, binding)
        with self.no_pool_gold(), self.assertRaisesRegex(ValueError, "Cohort selection"):
            runs.read_execution_binding(path, fixture=True)

    def test_busy_and_budget_gate_leave_no_started_artifacts(self):
        self.prepare()
        for name in ("idle_gpu", "budget_state"):
            owner = runs.public if name == "idle_gpu" else runs
            with patch.object(runs.public, "require_runtime"), patch.object(runs.public, "idle_gpu"), \
                 patch.object(owner, name, side_effect=RuntimeError("blocked")), self.no_pool_gold(), self.assertRaises(RuntimeError):
                runs.launch(self.path, "probe", [0], fixture=True, launcher=self.fake_job)
            self.assertFalse((self.root / "probe.started.json").exists())
        self.assertEqual(self.calls, [])

    def test_original_round_and_total_budget_edges(self):
        plan = deepcopy(self.plan)
        plan["budget_review"]["documented_anchor_gpu_hours"] = 72 - 8 - runs.ROUND_SECONDS / 3600
        runs.budget_state(plan, runs.ROUND_SECONDS, ledger_seconds=50)
        for amount in (runs.ROUND_SECONDS + 1, float("nan"), float("inf"), True, -1):
            with self.subTest(amount=amount), self.assertRaises((ValueError, RuntimeError)):
                runs.budget_state(plan, amount, ledger_seconds=50)
        with self.assertRaises(ValueError): runs.budget_state(plan, 0, ledger_seconds=49)

    def test_missing_one_of_four_arms_blocks_final_gold(self):
        self.collected(); self.make_cohort(); self.launch("resume")
        Path(runs.tasks(self.plan, "resume")[-1]["output"]).unlink()
        with patch.object(runs.public, "require_runtime"), self.no_pool_gold(), self.assertRaises(FileNotFoundError):
            runs.analyze(self.path, fixture=True, executor_factory=lambda _: self.executor)
        self.assertFalse((self.root / "analysis.started.json").exists())

    def test_binding_omission_and_state_target_leak_rejected(self):
        self.prepare(); path = runs.binding_path(self.plan, "probe")
        original = runs.read(path)
        value = deepcopy(original); value["inputs_sha256"].pop(str(self.root / "old_dev_preflight.json")); self.write(path, value)
        with self.assertRaises(ValueError): runs.read_execution_binding(path, fixture=True)
        self.write(path, original)
        states = runs.load_states(original, original["states_path"]); states[0]["answer"] = "leak"
        self.jsonl(Path(original["states_path"]), states)
        original["states_sha256"] = runs.digest(original["states_path"])
        with self.assertRaises(ValueError): runs.load_states(original, original["states_path"])

    def test_failed_replay_blocks_gold_and_analysis(self):
        self.collected(); self.make_cohort(); self.launch("resume")
        with patch.object(runs.public, "require_runtime"), self.no_pool_gold(), \
             patch.object(runs.same_state_analysis, "validate_resumes", side_effect=ValueError("CPU replay rejected")), self.assertRaises(ValueError):
            runs.analyze(self.path, fixture=True, executor_factory=lambda _: self.executor)
        self.assertFalse((self.root / "analysis/summary.json").exists())

    def test_no_eligible_cohort_has_no_binding_and_no_expansion(self):
        self.collected()
        ledger = [{"id": i, "construction": {"free_run_failed": False}} for i in self.pool["ids"]]
        report = {"AC_predictions_used": False, "all_source_questions_accounted_for": True, "evaluation_possible": False}
        with patch.object(runs, "construct_cohort", return_value=([], ledger, report)), redirect_stdout(io.StringIO()): self.make_cohort()
        self.assertFalse(runs.binding_path(self.plan, "resume").exists())
        self.assertTrue((self.root / "cohort.json").exists())


if __name__ == "__main__": unittest.main()
