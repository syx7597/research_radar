"""Wait for complete local artifacts, then perform one CPU-only result review."""
import fcntl
import json
from pathlib import Path
import time

from scripts.radar_restart_20261206 import review_discovery_results as evaluator

ROOT = evaluator.ROOT
STATE = ROOT / "review_watcher_status.json"
OUTPUT = ROOT / "result_review.json"


def read(path):
    return json.loads(Path(path).read_text())


def state(status, **details):
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps({"status": status, "observed_at": time.time(), **details}, indent=2) + "\n")
    temporary.replace(STATE)


def next_step(report):
    real = report["by_population"]["real_development"]["adapted"]
    if real["correct"] == 0:
        return "Close this interface/initial-adaptation round and summarize coverage and failure mechanisms; no automatic new training."
    return "Review the correctly completed real-source cases, then assess feasibility of matched recovery data using discovery references; no automatic new training."


def main():
    with (ROOT/"review_watcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        begin = time.monotonic()
        while time.monotonic() - begin < 2*3600:
            status = ROOT/"status.json"
            backup = ROOT/"local_mirror_status.json"
            if status.exists() and read(status).get("status") == "failed":
                state("generation_or_scoring_failed", partial_results_scored=False)
                return
            if backup.exists() and read(backup).get("status") == "completed" and (ROOT/"complete.json").exists():
                try:
                    report = evaluator.review()
                    if OUTPUT.exists():
                        existing = read(OUTPUT)
                        if existing != report:
                            raise ValueError("An existing review differs; preserve it for manual inspection")
                    else:
                        with OUTPUT.open("x") as stream:
                            json.dump(report, stream, ensure_ascii=False, indent=2)
                            stream.write("\n")
                    state("completed", result_review_sha256=evaluator.sha(OUTPUT),
                          next_step=next_step(report), model_training_started=False)
                except Exception as error:
                    state("review_failed", error=f"{type(error).__name__}: {error}", automatic_retry=False)
                return
            state("waiting_for_complete_backed_up_results", partial_results_scored=False,
                  model_training_started=False)
            time.sleep(30)
        state("watch_time_limit", partial_results_scored=False, model_training_started=False)


if __name__ == "__main__": main()
