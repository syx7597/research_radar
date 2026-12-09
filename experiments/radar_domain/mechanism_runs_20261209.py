"""One bounded four-arm KoPL mechanism evaluation; no training or gold input."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from . import restarted_runs as shared, discovery_tail_runs_20261208 as previous
from .table_job_budget import ROUND_LEDGER_PATH
from experiments.agent_feedback import rebuilt_same_state_inference as inference
from experiments.agent_feedback.same_state import object_sha
from experiments.agent_feedback.same_state_inference import validate_inventory
from experiments.agent_feedback.inference import response_tokens
from experiments.agent_feedback.same_state_completion_runs import ledger_snapshot

public = shared.public
read, sha, check, hashes = shared.read, shared.sha, shared.check, shared.hashes
ROOT = Path("results/radar_domain/mechanism_20261209_v1")
DATA = Path("data/radar_domain_mechanism_20261209/prepared_v1")
PREPARATION = ROOT/"preparation.json"
CPU_REVIEW, REVIEW = ROOT/"linux_cpu_review.json", ROOT/"independent_review.json"
RUNTIME_REVIEW = ROOT/"independent_runtime_review.json"
NATIVE_REVIEW = ROOT/"native_state_review.json"
NATIVE_HELPER = "experiments/radar_domain/mechanism_runtime_state_20261209.py"
MODELS = Path("results/agent_feedback/rebuild_20261130_v2/same_state_final_20261202_v3/plan.json")
SELF = Path("experiments/radar_domain/mechanism_runs_20261209.py")
EVALUATOR = Path("experiments/radar_domain/mechanism_evaluation_20261209.py")
SCORING_CONTRACT = ROOT/"scoring_contract.json"
MODULE = "experiments.radar_domain.mechanism_runs_20261209"
ARMS = ("A_20261003", "C_20261003", "A_20261004", "C_20261004")
CAP, TOTAL_CAP, PRIOR = 1800, 7200, 11750.053972005844
CODE = [SELF, NATIVE_HELPER, "experiments/agent_feedback/rebuilt_same_state_inference.py", "experiments/agent_feedback/same_state.py",
        "experiments/agent_feedback/same_state_inference.py", "experiments/agent_feedback/environment.py",
        "experiments/agent_feedback/inference.py", "experiments/condition_consistency/executor.py"]


def require(ok, message):
    if not ok: raise ValueError(message)


def rows(path):
    import json
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def arm_specs():
    return {arm: {"gpu_index": i, "output_path": str(ROOT/"arms"/(arm+".jsonl")),
        "runtime_path": str(ROOT/"arms"/(arm+".runtime.json")),
        "outer_job": str(public.JOBS/("radar_kopl_mechanism_20261209_"+arm+".json"))} for i, arm in enumerate(ARMS)}


def old_jobs():
    tails = read(previous.ROOT/"plan.json")
    return previous.OLD_JOBS + [Path(s["outer_job"]) for s in tails["segments"].values()]


def preparation():
    prep = read(PREPARATION)
    require(prep.get("status") == "cpu_prepared" and prep.get("questions") == 21 and prep["states"].get("rows") == 42,
            "Only the fixed 21-question/42-state CPU preparation is admitted")
    require(Path(prep["states"]["path"]).resolve() == (DATA/"states.jsonl").resolve()
            and Path(prep["kb"]["path"]).resolve() == (DATA/"kb.json").resolve(), "Registered states and bridge KB required")
    generation = prep["generation_inputs_sha256"]
    require(prep["references"]["path"] not in generation and not any("eligibility" in p or "references.jsonl" in p
            or Path(p).name in {"labels.jsonl", "gold.jsonl"} for p in generation),
            "Generation inputs cannot contain reference labels or eligibility ledgers")
    require(generation.get(prep["states"]["path"]) == prep["states"]["sha256"]
            and generation.get(prep["kb"]["path"]) == prep["kb"]["sha256"], "KB and states must be bound generation inputs")
    return prep


def native_metadata(prep, cpu):
    """Validate safe native-state metadata without opening oracle/reference files."""
    spec, bound = cpu["runtime_states"], cpu["native_state_review"]
    require(Path(spec["path"]).resolve() == (DATA/"states.linux.jsonl").resolve() and spec.get("rows") == 42
            and bound["path"] == str(NATIVE_REVIEW), "Use separately stored complete Linux-native states")
    check({bound["path"]: bound["sha256"]})
    proof = read(bound["path"])
    require(proof.get("schema") == "radar_kopl_native_state_binding_v1" and proof.get("status") == "passed"
            and proof.get("source_states") == prep["states"] and proof.get("runtime_states") == spec
            and proof.get("kb") == prep["kb"]
            and all(proof.get(k) is True for k in ("all_non_hash_fields_identical", "all_visible_histories_replayed",
                "logical_states_match", "all_42_oracle_observations_and_answers_match"))
            and proof.get("executor_modified") is False and proof.get("model_runs") == 0 and proof.get("gpu_used") is False,
            "Complete order-only portability and native oracle evidence required")
    expected = [(identity, condition) for identity in prep["question_ids"] for condition in ("clean", "divergent")]
    require([(r["id"], r["condition"]) for r in proof["state_mappings"]] == expected,
            "Native mapping must cover all ordered 42 states")
    return proof


def native_generation_inputs(prep, cpu):
    """Replace the opaque source-state binding; do not expand audit gold inputs."""
    result = dict(prep["generation_inputs_sha256"])
    result.pop(prep["states"]["path"])
    result[cpu["runtime_states"]["path"]] = cpu["runtime_states"]["sha256"]
    result[cpu["native_state_review"]["path"]] = cpu["native_state_review"]["sha256"]
    result[NATIVE_HELPER] = sha(NATIVE_HELPER)
    return result


def verify_native_pairs(prep, cpu, proof):
    source, native = rows(prep["states"]["path"]), rows(cpu["runtime_states"]["path"])
    require(len(source) == len(native) == 42, "Complete source/native state inventory required")
    for original, rebound, mapping in zip(source, native, proof["state_mappings"]):
        require({k: v for k, v in original.items() if k != "state_sha256"} ==
                {k: v for k, v in rebound.items() if k != "state_sha256"}
                and original["state_sha256"] == mapping["source_ordered_state_sha256"]
                and rebound["state_sha256"] == mapping["native_ordered_state_sha256"],
                "Native rebinding may change only the ordered opaque state fingerprint")


def cpu_check():
    """Linux-only history replay and exact tokenizer preflight; no model loaded."""
    if CPU_REVIEW.exists(): raise FileExistsError("Preserve earlier Linux preflight")
    prep = preparation(); check(prep["inputs_sha256"]); check(prep["generation_inputs_sha256"])
    identity = public.runtime_identity()
    from .mechanism_runtime_state_20261209 import bind_linux_states
    native = bind_linux_states(prep)
    rebound = {"runtime_states": native, "native_state_review": {"path": str(NATIVE_REVIEW), "sha256": sha(NATIVE_REVIEW)}}
    proof = native_metadata(prep, rebound); verify_native_pairs(prep, rebound, proof)
    from transformers import AutoTokenizer
    from experiments.condition_consistency.executor import KoPLExecutor
    tokenizer = AutoTokenizer.from_pretrained(public.BASE, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    states = rows(native["path"]); require(len(states) == 42, "Exactly 42 complete states required")
    inference.validate_initial_states(KoPLExecutor(prep["kb"]["path"]), tokenizer, states, prep["initial_prompt_ids_sha256"])
    ids = [s["id"] for s in states[::2]]
    require(ids == prep["question_ids"] and len(set(ids)) == 21, "Ordered selected question identity differs")
    inputs = {**native_generation_inputs(prep, rebound), **hashes([PREPARATION, *CODE])}
    public.write_new(CPU_REVIEW, {"schema": "radar_kopl_mechanism_linux_cpu_v1", "status": "passed", "questions": 21,
        "states": 42, "runtime": identity, "question_ids": ids, "initial_prompt_ids_sha256": prep["initial_prompt_ids_sha256"],
        **rebound,
        "inputs_sha256": inputs, "state_replay_passed": True, "token_accounting_verified": True,
        "model_loaded": False, "model_generation_calls": 0})


def budget(value, reserves=None):
    reserves = {} if reserves is None else reserves
    require(not set(reserves)-set(ARMS) and all(public.finite(v) for v in reserves.values()), "Named nonnegative GPU reservations required")
    snap = ledger_snapshot(); check(value["old_outer_sha256"])
    require(all(p in snap["rows"] and snap["rows"][p].get("finished_at") is not None for p in value["old_outer_sha256"]), "Historical jobs must be terminal")
    old = sum(snap["charges"][p] for p in value["old_outer_sha256"])
    require(math.isclose(old, PRIOR, abs_tol=.001), "Historical domain fees changed")
    names = {a: s["outer_job"] for a, s in value["arms"].items()}
    if set(snap["active"])-set(names.values()): raise RuntimeError("Another project job remains active")
    require(snap["total_seconds"] >= shared.ANCHOR_SECONDS, "Project ledger regressed")
    current = {a: snap["charges"].get(path, 0) for a, path in names.items()}
    project = shared.ANCHOR_HOURS+(snap["total_seconds"]-shared.ANCHOR_SECONDS)/3600+shared.OUTSIDE_HOURS
    charged, reserve = sum(current.values()), sum(reserves.values())
    if (any(current[a]+reserves.get(a, 0) > CAP+1e-6 for a in ARMS) or charged+reserve > TOTAL_CAP+1e-6
            or old+charged+reserve > 8*3600 or project+reserve/3600 > 72):
        raise RuntimeError("Mechanism arm, two-hour, domain or project allowance exhausted")
    return {"prior_domain_gpu_seconds": old, "arms_gpu_seconds": current, "additional_gpu_seconds": charged,
            "domain_gpu_seconds": old+charged, "project_gpu_hours": project}


def freeze():
    if any((ROOT/p).exists() for p in ("plan.json", "freeze_record.json", "started.json")): raise FileExistsError("Keep existing mechanism registration")
    prep = preparation(); cpu, reviewed, runtime_review = read(CPU_REVIEW), read(REVIEW), read(RUNTIME_REVIEW)
    scoring = read(SCORING_CONTRACT)
    require(scoring.get("schema") == "radar_kopl_mechanism_scoring_contract_v1"
            and scoring.get("required_value_field") == "value_text"
            and scoring.get("primary_terminal_functions") == ["QueryAttr", "QueryAttrUnderCondition"]
            and scoring.get("requires_exact_target_reading") is True
            and scoring.get("gpu_limit_seconds") == TOTAL_CAP,
            "Freeze the explicit source-value support scoring contract before model runs")
    check(prep["inputs_sha256"]); check(cpu["inputs_sha256"])
    review_inputs = reviewed.get("source_files_sha256", reviewed.get("inputs_sha256", {}))
    require(all(review_inputs.get(path) == expected for path, expected in {
        str(PREPARATION): sha(PREPARATION), prep["states"]["path"]: prep["states"]["sha256"],
        prep["kb"]["path"]: prep["kb"]["sha256"]}.items()), "Independent review must bind this preparation, states and KB")
    check(review_inputs)
    native = native_metadata(prep, cpu); verify_native_pairs(prep, cpu, native)
    runtime_inputs = runtime_review.get("source_files_sha256", runtime_review.get("inputs_sha256", {}))
    require(runtime_review.get("status") == "passed" and all(runtime_inputs.get(path) == expected for path, expected in {
        str(CPU_REVIEW): sha(CPU_REVIEW), cpu["runtime_states"]["path"]: cpu["runtime_states"]["sha256"],
        cpu["native_state_review"]["path"]: cpu["native_state_review"]["sha256"]}.items()),
        "Independent runtime review must bind this CPU check, native states and native proof")
    check(runtime_inputs)
    require(cpu.get("status") == reviewed.get("status") == "passed" and cpu.get("states") == 42
            and cpu.get("questions") == 21 and cpu.get("state_replay_passed") is True
            and cpu.get("token_accounting_verified") is True and cpu.get("initial_prompt_ids_sha256") == prep["initial_prompt_ids_sha256"],
            "Matching Linux CPU and independent review are required")
    public.require_runtime(cpu)
    source = read(MODELS); models = {a: source["models"][a] for a in ARMS}
    base_files = shared.runtime.model_files(public.BASE)
    model_files = {}
    for arm, model in models.items():
        adapter = Path(model["adapter"])
        files = {str(adapter/"adapter_model.safetensors"): model["adapter_weight_sha256"],
                 str(adapter/"adapter_config.json"): model["adapter_config_sha256"]}
        check(files); require(model.get("local_backup_verified") is True, "Use previously backed-up public checkpoints")
        model_files[arm] = {**base_files, **files}
    generation_inputs = {**native_generation_inputs(prep, cpu), **hashes([PREPARATION, CPU_REVIEW, REVIEW, RUNTIME_REVIEW, MODELS, *CODE])}
    snapshot = read(ROUND_LEDGER_PATH)
    value = {"schema": "radar_kopl_mechanism_execution_v1", "ready": True, "evidence_kind": "real_model",
        "runtime": cpu["runtime"], "versions": source["versions"], "states": cpu["runtime_states"], "source_states": prep["states"], "kb": prep["kb"],
        "preparation": {"path": str(PREPARATION), "sha256": sha(PREPARATION)},
        "linux_cpu_review": {"path": str(CPU_REVIEW), "sha256": sha(CPU_REVIEW)},
        "native_state_review": cpu["native_state_review"],
        "independent_runtime_review": {"path": str(RUNTIME_REVIEW), "sha256": sha(RUNTIME_REVIEW)},
        "independent_review": {"path": str(REVIEW), "sha256": sha(REVIEW)}, "question_ids": prep["question_ids"],
        "initial_prompt_ids_sha256": prep["initial_prompt_ids_sha256"], "models": models, "model_files_sha256": model_files,
        "questions": 21, "states_per_arm": 42, "seed": 20261003, "decoding": "greedy", "batch_size": 1,
        "budgets": {"context_tokens": 8192, "per_turn_generated_tokens": 192, "total_generated_tokens": 2048, "max_calls": 24},
        "arms": arm_specs(), "generation_inputs_sha256": generation_inputs, "old_outer_sha256": hashes(old_jobs()),
        "evaluation_implementation_sha256": hashes([EVALUATOR, SCORING_CONTRACT]),
        "legacy_inner_entries": {r["job_id"]: shared.object_sha(r) for r in snapshot["jobs"]},
        "per_arm_cap_seconds": CAP, "aggregate_cap_gpu_seconds": TOTAL_CAP, "prior_domain_gpu_seconds": PRIOR,
        "domain_cap_hours": 8, "project_cap_hours": 72, "training": False, "gold_opened_by_generation": False,
        "automatic_retry": False, "automatic_followup": False, "budget_accounting": "owned outer GPU supervisors only"}
    previous.previous.legacy_entries(value); budget(value, {a: CAP for a in ARMS})
    public.write_new(ROOT/"inner_ledger_before.json", snapshot)
    generation_inputs[str(ROOT/"inner_ledger_before.json")] = sha(ROOT/"inner_ledger_before.json")
    public.write_new(ROOT/"plan.json", value); public.write_new(ROOT/"freeze_record.json", {"plan_sha256": sha(ROOT/"plan.json")})


def plan():
    value = read(ROOT/"plan.json")
    require(value.get("schema") == "radar_kopl_mechanism_execution_v1" and value.get("ready") is True
            and value.get("evidence_kind") == "real_model" and value.get("arms") == arm_specs()
            and value.get("per_arm_cap_seconds") == CAP and value.get("aggregate_cap_gpu_seconds") == TOTAL_CAP
            and value.get("prior_domain_gpu_seconds") == PRIOR and value.get("domain_cap_hours") == 8
            and value.get("project_cap_hours") == 72 and value.get("questions") == 21 and value.get("states_per_arm") == 42
            and value.get("seed") == 20261003 and value.get("decoding") == "greedy" and value.get("batch_size") == 1
            and value.get("budgets") == {"context_tokens": 8192, "per_turn_generated_tokens": 192, "total_generated_tokens": 2048, "max_calls": 24}
            and value.get("training") is False and value.get("gold_opened_by_generation") is False
            and value.get("automatic_retry") is False and value.get("automatic_followup") is False
            and read(ROOT/"freeze_record.json").get("plan_sha256") == sha(ROOT/"plan.json"), "Fixed real-model mechanism plan required")
    check(value["generation_inputs_sha256"]); previous.previous.legacy_entries(value)
    cpu = read(value["linux_cpu_review"]["path"])
    prep = read(value["preparation"]["path"])
    require(value["states"] == cpu["runtime_states"] and value["source_states"] == prep["states"]
            and value["native_state_review"] == cpu["native_state_review"]
            and value["initial_prompt_ids_sha256"] == cpu["initial_prompt_ids_sha256"] == prep["initial_prompt_ids_sha256"]
            and value["source_states"]["path"] not in value["generation_inputs_sha256"], "Native state and original prompt identity differ")
    native_metadata(prep, cpu)
    require(value["legacy_inner_entries"] == {r["job_id"]: shared.object_sha(r) for r in read(ROOT/"inner_ledger_before.json")["jobs"]},
            "All prior inner reservations must remain unchanged")
    return value


def captured_resume_rows(executor, tokenizer, generate_tokens, states, arm, *, evidence_kind="cpu_fixture"):
    """Reuse the unchanged resume loop and retain exact callback token evidence."""
    turns = []
    def capture(ids, allowance):
        output = list(generate_tokens(ids, allowance)); raw = output[len(ids):]
        counted, _ = response_tokens(raw, tokenizer.eos_token_id, tokenizer.pad_token_id)
        turns.append({"input_tokens": len(ids), "granted_tokens": allowance,
                      "generated_token_ids": raw, "generated_tokens": len(counted)})
        return output
    for row in inference.resume_rows(executor, tokenizer, capture, states, arm, evidence_kind=evidence_kind):
        require(len(turns) == row["continuation_calls"] and sum(t["input_tokens"] for t in turns) == row["input_tokens"]
                and sum(t["generated_tokens"] for t in turns) == row["generated_tokens"], "Callback and continuation token accounting differ")
        yield {**row, "turn_tokens": turns}
        turns = []


def command(value, arm):
    return [value["runtime"]["python_executable"], "-u", "-m", MODULE, "worker", "--arm", arm]


def worker(arm):
    import json
    value = plan(); public.require_runtime(value); spec = value["arms"][arm]; job = read(spec["outer_job"])
    require(job.get("supervisor_pid") == os.getppid() and job.get("child_pid") == os.getpid()
            and job.get("uid") == os.geteuid() and job.get("user") == "yxsong" and job.get("command") == command(value, arm)
            and job.get("gpus") == [spec["gpu_index"]] and job.get("plan_sha256") == sha(ROOT/"plan.json")
            and os.environ.get("CUDA_VISIBLE_DEVICES") == str(spec["gpu_index"]), "Owned ordinary-account worker required")
    output, runtime = Path(spec["output_path"]), Path(spec["runtime_path"])
    if output.exists() or runtime.exists(): raise FileExistsError("Keep every partial or complete model output")
    check(value["model_files_sha256"][arm])
    import torch, transformers, peft
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
    from peft import PeftModel
    from experiments.condition_consistency.executor import KoPLExecutor
    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    require(versions == value["versions"] and torch.cuda.device_count() == 1, "Registered single-GPU runtime required")
    set_seed(20261003)
    tokenizer = AutoTokenizer.from_pretrained(public.BASE, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    states = rows(value["states"]["path"]); require(len(states) == 42, "Complete fixed 42-state input required")
    executor = KoPLExecutor(value["kb"]["path"])
    inference.validate_initial_states(executor, tokenizer, states, value["initial_prompt_ids_sha256"])
    model = AutoModelForCausalLM.from_pretrained(public.BASE, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model = PeftModel.from_pretrained(model, value["models"][arm]["adapter"]).eval()
    with torch.inference_mode():
        probe = model(input_ids=torch.tensor([[tokenizer.eos_token_id]], device="cuda"), use_cache=False)
        finite = bool(torch.isfinite(probe.logits).all().item())
    require(finite, "Actual model forward produced nonfinite logits")
    del probe
    def generate(ids, allowance):
        inputs = tokenizer.pad({"input_ids": [ids]}, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=allowance, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True)
        return output[0].tolist()
    output.parent.mkdir(parents=True, exist_ok=True); completed = 0; started = time.monotonic()
    with output.open("x") as stream:
        for row in captured_resume_rows(executor, tokenizer, generate, states, arm, evidence_kind="real_model"):
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n"); stream.flush(); completed += 1
            print(json.dumps({"arm": arm, "states_completed": completed, "seconds": time.monotonic()-started}), flush=True)
    require(completed == 42, "Incomplete state generation")
    check(value["generation_inputs_sha256"]); check(value["model_files_sha256"][arm])
    public.write_new(runtime, {"schema": "radar_kopl_mechanism_runtime_v1", "status": "completed", "arm": arm,
        "states": 42, "plan_sha256": sha(ROOT/"plan.json"), "predictions": {"path": str(output), "sha256": sha(output), "rows": 42},
        "versions": versions, "model_files_sha256": value["model_files_sha256"][arm], "seed": 20261003,
        "decoding": "greedy", "batch_size": 1, "evidence_kind": "real_model", "training": False, "gold_opened": False,
        "model_smoke": {"finite_logits": True, "model_forward_executed": True, "task_questions_used": False},
        "seconds": time.monotonic()-started})


def run():
    def interrupted(signum, _): raise InterruptedError(str(signum))
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, interrupted)
    with (public.JOBS/"budget.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        value = plan(); public.require_runtime(value)
        protected = [ROOT/"started.json", ROOT/"status.json", ROOT/"generation.complete.json"]
        protected += [Path(spec[k]) for spec in value["arms"].values() for k in ("output_path", "runtime_path", "outer_job")]
        if any(p.exists() or p.is_symlink() for p in protected): raise FileExistsError("No retry or overwrite")
        resource = budget(value, {a: CAP for a in ARMS})
        for spec in value["arms"].values(): public.idle_gpu(spec["gpu_index"])
        public.write_new(ROOT/"status.json", {"status": "running", "controller_pid": os.getpid(), "started_at": time.time()})
        public.write_new(ROOT/"started.json", {"plan_sha256": sha(ROOT/"plan.json"), "budget": resource})
        active, jobs, logs, mono = {}, {}, {}, {}
        def save(arm): public.save_job(Path(value["arms"][arm]["outer_job"]), jobs[arm])
        def request_stop(names):
            for arm in names:
                try: os.killpg(active[arm].pid, signal.SIGTERM)
                except ProcessLookupError: pass
        def pending(arm): jobs[arm].update(status="cleanup_pending", heartbeat_at=time.time()); save(arm)
        def finish(arm, stop=None):
            process, job = active[arm], jobs[arm]
            if stop or shared.live_group(process.pid):
                job["stop_reason"] = stop or "live_descendants"; shared.terminate_group(process, lambda: pending(arm))
            code = process.wait(); job.update(returncode=code, finished_at=time.time())
            job["gpu_seconds"] = job["finished_at"]-job["started_at"]
            job["status"] = "completed" if code == 0 and not job.get("stop_reason") else "failed"
            save(arm); del active[arm]
        try:
            for arm, spec in value["arms"].items():
                job = {"name": Path(spec["outer_job"]).stem, "supervisor_pid": os.getpid(), "child_pid": None,
                    "user": "yxsong", "uid": os.geteuid(), "gpus": [spec["gpu_index"]], "command": command(value, arm),
                    "started_at": time.time(), "finished_at": None, "status": "starting", "cap_gpu_seconds": CAP,
                    "plan_sha256": sha(ROOT/"plan.json"), "evidence_kind": "real_model", "task_kind": "radar_kopl_mechanism"}
                jobs[arm] = job; mono[arm] = time.monotonic(); public.write_new(spec["outer_job"], job)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(spec["gpu_index"]), PYTHONHASHSEED="20261003", HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
                (ROOT/"arms").mkdir(exist_ok=True); logs[arm] = (ROOT/"arms"/(arm+".log")).open("x")
                process = subprocess.Popen(job["command"], env=env, stdin=subprocess.DEVNULL, stdout=logs[arm], stderr=subprocess.STDOUT, start_new_session=True)
                active[arm] = process; job.update(child_pid=process.pid, status="running"); save(arm)
            while active:
                expired = [a for a in active if active[a].poll() is None and time.monotonic()-mono[a] >= CAP-35]
                request_stop(expired)
                for arm in list(active):
                    if arm in expired: finish(arm, "per_arm_cap")
                    elif active[arm].poll() is not None: finish(arm)
                    else: jobs[arm]["heartbeat_at"] = time.time(); save(arm)
                if any(job["status"] == "failed" for job in jobs.values()):
                    raise RuntimeError("An arm failed; stop the remaining owned workers without scoring")
                if active: budget(value, {a: 35 for a in active}); time.sleep(2)
        except BaseException as exc:
            request_stop(list(active))
            for arm in list(active): finish(arm, f"supervisor:{type(exc).__name__}")
            for arm, job in jobs.items():
                if job.get("finished_at") is None:
                    job.update(status="failed", finished_at=time.time(), error=str(exc)); job["gpu_seconds"] = job["finished_at"]-job["started_at"]; save(arm)
            raise
        finally:
            for stream in logs.values(): stream.close()
        require(set(jobs) == set(ARMS) and all(j["status"] == "completed" for j in jobs.values()), "All four arms must finish before scoring")
        plan()
        outputs = []
        for arm, spec in value["arms"].items():
            meta, generated = read(spec["runtime_path"]), rows(spec["output_path"])
            require(meta["status"] == "completed" and meta["states"] == len(generated) == 42
                    and [(r["id"], r["condition"]) for r in generated] == [(i, c) for i in value["question_ids"] for c in ("clean", "divergent")]
                    and all(r["arm"] == arm and r["evidence_kind"] == "real_model" for r in generated)
                    and meta["predictions"]["sha256"] == sha(spec["output_path"]), "Complete arm identity differs")
            outputs.extend(spec[k] for k in ("output_path", "runtime_path", "outer_job"))
        public.write_new(ROOT/"generation.complete.json", {"status": "completed", "plan_sha256": sha(ROOT/"plan.json"),
            "outputs_sha256": hashes(outputs), "budget": budget(value), "gold_opened": False})
    check(value["evaluation_implementation_sha256"])
    subprocess.run([value["runtime"]["python_executable"], "-m", "experiments.radar_domain.mechanism_evaluation_20261209", "--plan", str(ROOT/"plan.json")],
                   check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("command", choices=("cpu-check", "freeze", "run", "worker"))
    parser.add_argument("--arm", choices=ARMS); args = parser.parse_args(); error = None
    if args.command == "worker" and args.arm is None: parser.error("worker requires --arm")
    try: worker(args.arm) if args.command == "worker" else {"cpu-check": cpu_check, "freeze": freeze, "run": run}[args.command]()
    except BaseException as exc: error = f"{type(exc).__name__}: {exc}"; raise
    finally:
        path = ROOT/"status.json"
        if args.command == "run" and path.exists() and read(path).get("controller_pid") == os.getpid():
            value = read(path); value.update(status="failed" if error else "completed", error=error, finished_at=time.time()); public.save_job(path, value)
