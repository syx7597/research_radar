"""Versioned non-object-predicate rejection for complete domain evaluation.

The executor requires predicate objects. Empty tables can carry an unevaluated
invalid Derive configuration; this guard turns that invalid answer shape into
the ValueError already handled by the original scorer. Valid scoring is reused.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path

from . import table_scoring as base
from . import table_evaluation as evaluation
from .table_runtime import sha, verify_files


@contextmanager
def reject_nonobject_predicates():
    original = base.canonical_predicate
    rejected = Counter()
    def canonical_predicate(spec):
        if not isinstance(spec, dict):
            rejected[type(spec).__name__] += 1
            raise ValueError("predicate_must_be_object")
        return original(spec)
    base.canonical_predicate = canonical_predicate
    try:
        yield rejected
    finally:
        base.canonical_predicate = original


def score(generation, tokenizer):
    with reject_nonobject_predicates() as rejected:
        report, scored = evaluation.score_manifest(generation, tokenizer=tokenizer)
    report["scoring_adapter"] = {"schema": "nonobject_predicate_rejection_v1",
        "path": "experiments/radar_domain/predicate_scoring_guard.py", "sha256": sha(__file__),
        "base_scoring_sha256": sha("experiments/radar_domain/table_scoring.py"),
        "base_evaluation_sha256": sha("experiments/radar_domain/table_evaluation.py"),
        "rule": "Predicate must be an object; otherwise raise ValueError. Invalid predictions remain in the denominator. Invalid reference answers still stop evaluation.",
        "nonobject_predicate_calls_rejected": dict(rejected), "inference_or_data_modified": False}
    return report, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--scored-rows", type=Path, required=True)
    parser.add_argument("--tokenizer", default="cache/qwen2.5-3b-tokenizer")
    args = parser.parse_args()
    if args.summary.exists() or args.scored_rows.exists(): raise FileExistsError("Keep earlier scoring artifacts")
    if not args.scored_rows.resolve().is_relative_to(Path("data").resolve()): raise ValueError("Scored rows stay in private data")
    token_files = json.loads(Path("results/radar_domain/frozen_20261107/token_preflight.json").read_text())["tokenizer_files_sha256"]
    verify_files({str(Path(args.tokenizer)/n): h for n, h in token_files.items()})
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report, scored = score(args.generation, tokenizer)
    args.scored_rows.parent.mkdir(parents=True, exist_ok=True)
    with args.scored_rows.open("x") as stream:
        for row in scored: stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    report["private_scored_rows"] = {"path": str(args.scored_rows), "sha256": sha(args.scored_rows)}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("x") as stream: json.dump(report, stream, ensure_ascii=False, indent=2); stream.write("\n")
    print(json.dumps({"status": report["status"], "overall": report["overall"], "by_population": report["by_population"],
                      "scoring_adapter": report["scoring_adapter"]}, ensure_ascii=False))


if __name__ == "__main__": main()
