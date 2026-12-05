"""Family metadata after a valid empty Scan, using unchanged query semantics.

The initial source-ID prompt remains identical to the previous experiment.
Only an empty Scan observation gains names from its explicitly requested family.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path

from . import table_inference as inference, table_recovery_data as recovery
from . import predicate_scoring_guard as guarded_scoring
from .catalog_visibility_20261205 import visible_catalog, SELF as CATALOG_ADAPTER
from .table_program import TableEpisode as OriginalEpisode, digest
from .table_runtime import sha, verify_files

SELF = "experiments/radar_domain/schema_feedback_20261205.py"
SCHEMA = "empty_scan_source_names_v1"


def schema_directory(catalog):
    """Project names only, without values, conditions, records, questions or gold."""
    groups = defaultdict(lambda: {"subjects": set(), "components": set(), "attributes": set()})
    if not isinstance(catalog.get("records"), list) or not catalog["records"]:
        raise ValueError("A nonempty complete catalog is required")
    for row in catalog["records"]:
        family, subjects = row.get("family_id"), row.get("subjects")
        if (not isinstance(family, str) or not family or not isinstance(subjects, list)
                or not all(isinstance(s, str) and s for s in subjects)
                or any(not isinstance(row.get(k), str) or not row[k] for k in ("component", "attribute"))):
            raise ValueError("Source schema needs explicit string names")
        group = groups[family]
        group["subjects"].update(subjects)
        group["components"].add(row["component"])
        group["attributes"].add(row["attribute"])
    return {family: {k: sorted(v) for k, v in group.items()} for family, group in sorted(groups.items())}


class SchemaFeedbackEpisode(OriginalEpisode):
    def __init__(self, executor, max_calls=24):
        super().__init__(executor, max_calls)
        self.available_names = schema_directory({"records": executor.records})

    def step(self, function, inputs, dependencies):
        result = super().step(function, inputs, dependencies)
        if function != "Scan" or not result.get("ok") or result.get("row_count") != 0:
            return result
        config = json.loads(inputs[0])  # Accepted by the original executor above.
        requested = config.get("family_id")
        requested = requested if isinstance(requested, list) else [requested]
        if not requested or any(not isinstance(f, str) or f not in self.available_names for f in requested):
            return result
        result["available_source_schema"] = {
            "schema": SCHEMA, "scope": "complete_explicitly_requested_families",
            "guidance": "The query matched no records. These are available names in the requested sources; use exact names when revising filters.",
            "families": [{"family_id": f, **self.available_names[f]} for f in sorted(set(requested))]}
        # OriginalEpisode stores this same observation object in its event log.
        return result


@contextmanager
def visible_schema_feedback(catalog):
    names = schema_directory(catalog)
    with visible_catalog(catalog):
        old_i, old_r, old_code = inference.TableEpisode, recovery.TableEpisode, inference.implementation_files
        def implementation():
            return {**old_code(), SELF: sha(SELF)}
        inference.TableEpisode = recovery.TableEpisode = SchemaFeedbackEpisode
        inference.implementation_files = implementation
        try:
            yield names
        finally:
            inference.TableEpisode, recovery.TableEpisode = old_i, old_r
            inference.implementation_files = old_code


def score(generation_path, tokenizer):
    generation = inference.read(generation_path)
    if generation.get("split") != "dev" or generation.get("collector_role") != "I_domain":
        raise ValueError("This diagnostic is limited to the complete I-domain dev split")
    for path in (SELF, CATALOG_ADAPTER):
        if generation.get("implementation_sha256", {}).get(path) != sha(path):
            raise ValueError("Generation must bind each feedback implementation")
    data = inference.load_partition(generation["split_manifest"], "dev")
    with visible_schema_feedback(data["catalog"]) as names:
        report, scored = guarded_scoring.score(generation_path, tokenizer)
    report["schema_feedback"] = {
        "schema": SCHEMA, "implementation_sha256": sha(SELF), "directory_sha256": digest(names),
        "fields": ["subjects", "component", "attribute"], "trigger": "accepted empty Scan with explicit known families",
        "initial_prompt_identical_to_catalog_v1": True, "query_values_and_handles_unchanged": True,
        "question_specific_metadata_selection": False, "model_updated": False}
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
        raise FileExistsError("Preserve prior scoring artifacts")
    if not args.scored_rows.resolve().is_relative_to(Path("data").resolve()):
        raise ValueError("Scored rows stay in private data")
    tokens = inference.read("results/radar_domain/frozen_20261107/token_preflight.json")["tokenizer_files_sha256"]
    verify_files({str(Path(args.tokenizer)/name): h for name, h in tokens.items()})
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report, rows = score(args.generation, tokenizer)
    args.scored_rows.parent.mkdir(parents=True, exist_ok=True)
    with args.scored_rows.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["private_scored_rows"] = {"path": str(args.scored_rows), "sha256": sha(args.scored_rows)}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "overall": report["overall"], "by_population": report["by_population"]}))


if __name__ == "__main__":
    main()
