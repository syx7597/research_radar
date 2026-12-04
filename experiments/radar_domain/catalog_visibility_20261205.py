"""Development-only source-directory visibility, with the frozen executor/scorer.

The whole partition receives the same alias/ID directory. No fact values,
question-selected rows, reference programs, or learned weights are supplied.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from . import table_inference as inference, table_recovery_data as recovery
from . import predicate_scoring_guard as guarded_scoring
from .table_program import prompt_messages as original_prompt, compact, digest
from .table_runtime import sha, verify_files

SELF = "experiments/radar_domain/catalog_visibility_20261205.py"
SCHEMA = "complete_source_alias_directory_v1"


def catalog_directory(catalog):
    """Read only source identity fields; never inspect questions or answer fields."""
    pairs = set()
    if not isinstance(catalog.get("records"), list) or not catalog["records"]:
        raise ValueError("A complete nonempty source catalog is required")
    for row in catalog["records"]:
        family, alias = row.get("family_id"), row.get("source", {}).get("source_id")
        if not isinstance(family, str) or not family or not isinstance(alias, str) or not alias:
            raise ValueError("Every source record needs explicit family_id and source_id")
        pairs.add((alias, family))
    return {"schema": SCHEMA, "entries": [
        {"source_id": alias, "family_id": family} for alias, family in sorted(pairs)]}


def directory_prompt(question, directory):
    messages = original_prompt(question)
    messages[0]["content"] += (
        "\nThe following is the complete source directory for this catalog. "
        "source_id is the source name; family_id is its exact Scan identifier. "
        "When filtering by family_id, use an identifier listed here.\n" + compact(directory))
    return messages


@contextmanager
def visible_catalog(catalog):
    directory = catalog_directory(catalog)
    old_inference, old_recovery = inference.prompt_messages, recovery.prompt_messages
    old_implementation = inference.implementation_files
    def prompt(question):
        return directory_prompt(question, directory)
    def implementation():
        return {**old_implementation(), SELF: sha(SELF)}
    inference.prompt_messages = recovery.prompt_messages = prompt
    inference.implementation_files = implementation
    try:
        yield directory
    finally:
        inference.prompt_messages, recovery.prompt_messages = old_inference, old_recovery
        inference.implementation_files = old_implementation


def score(generation_path, tokenizer):
    generation = inference.read(generation_path)
    if generation.get("split") != "dev" or generation.get("collector_role") != "I_domain":
        raise ValueError("This first directory experiment is I_domain development only")
    if generation.get("implementation_sha256", {}).get(SELF) != sha(SELF):
        raise ValueError("Generation must bind this exact visibility implementation")
    data = inference.load_partition(generation["split_manifest"], "dev")
    with visible_catalog(data["catalog"]) as directory:
        report, scored = guarded_scoring.score(generation_path, tokenizer)
    report["catalog_visibility"] = {
        "schema": SCHEMA, "implementation_sha256": sha(SELF),
        "directory_sha256": digest(directory), "entries": len(directory["entries"]),
        "families": len({e["family_id"] for e in directory["entries"]}),
        "same_directory_for_all_questions": True, "question_specific_selection": False,
        "exposed_fields": ["source.source_id", "family_id"],
        "model_updated": False, "task": "development_interface_diagnostic"}
    return report, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["score"])
    parser.add_argument("--generation", required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--scored-rows", type=Path, required=True)
    parser.add_argument("--tokenizer", default="cache/qwen2.5-3b-tokenizer")
    args = parser.parse_args()
    if args.summary.exists() or args.scored_rows.exists():
        raise FileExistsError("Preserve prior evaluation artifacts")
    if not args.scored_rows.resolve().is_relative_to(Path("data").resolve()):
        raise ValueError("Scored rows stay in private data")
    token_files = inference.read("results/radar_domain/frozen_20261107/token_preflight.json")["tokenizer_files_sha256"]
    verify_files({str(Path(args.tokenizer) / name): h for name, h in token_files.items()})
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report, scored = score(args.generation, tokenizer)
    args.scored_rows.parent.mkdir(parents=True, exist_ok=True)
    with args.scored_rows.open("x") as stream:
        for row in scored:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["private_scored_rows"] = {"path": str(args.scored_rows), "sha256": sha(args.scored_rows)}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "overall": report["overall"],
                      "by_population": report["by_population"]}))


if __name__ == "__main__":
    main()
