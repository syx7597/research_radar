#!/usr/bin/env python3
"""Check public evidence and build the six-chapter review manuscript.

Uses an already available Tectonic or XeLaTeX installation; never installs tools,
starts experiments, or reads private questions/source documents. Run from any cwd.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ENTRY = HERE / "main.tex"
EXPORTS = ("export_evidence.py", "data_export.py", "domain_export.py", "coverage_export.py", "offline_export.py", "composition_export.py", "local_analysis_export.py", "multistep_export.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scan_inputs(path, seen=None):
    seen = set() if seen is None else seen
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Duplicate/circular manuscript input: {path.relative_to(ROOT)}")
    if not path.is_relative_to(HERE):
        raise ValueError("Manuscript input must stay in thesis/current")
    seen.add(path)
    text = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text())
    def expand(match):
        child = ROOT / match.group(1)
        if not child.suffix:
            child = child.with_suffix(".tex")
        return scan_inputs(child, seen)[1]
    return seen, re.sub(r"\\input\{([^}]+)\}", expand, text)


def check_sources():
    import sys
    for exporter in EXPORTS:
        subprocess.run([sys.executable, str(HERE / exporter), "--check"], cwd=ROOT, check=True)
    files, text = scan_inputs(ENTRY)
    same_state_manifest = HERE / "same_state_evidence_manifest.json"
    same_state = json.loads(same_state_manifest.read_text())
    if same_state.get("status") != "verified_from_completed_results":
        raise ValueError("Completed same-state evidence review required")
    for name, expected in same_state["inputs_sha256"].items():
        path = ROOT / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError("Same-state manuscript evidence changed: " + name)
        files.add(path)
    files.add(same_state_manifest)
    domain_manifest = HERE / "domain_adaptation_evidence_manifest.json"
    domain = json.loads(domain_manifest.read_text())
    if domain.get("status") != "verified_from_completed_results":
        raise ValueError("Completed domain development evidence review required")
    for name, expected in domain["inputs_sha256"].items():
        path = ROOT / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError("Domain development manuscript evidence changed: " + name)
        files.add(path)
    files.add(domain_manifest)
    mechanism_manifest = HERE / "mechanism_evidence_manifest.json"
    mechanism = json.loads(mechanism_manifest.read_text())
    if mechanism.get("status") != "verified_from_completed_results":
        raise ValueError("Completed controlled mechanism evidence review required")
    for name, expected in mechanism["inputs_sha256"].items():
        path = ROOT / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError("Controlled mechanism manuscript evidence changed: " + name)
        files.add(path)
    files.add(mechanism_manifest)
    # Verify the six-checkpoint study independently of post-hoc strata and DAG evidence.
    ace_manifest = HERE / "ace_evidence_manifest.json"
    ace = json.loads(ace_manifest.read_text())
    if (ace["schema"] != "ace_model_and_construction_evidence_v2"
            or ace.get("E_model_effect_reported") is not True or ace.get("verified_rows") != 3360
            or ace.get("model_questions") != 280 or ace.get("primary") != "C-E.divergent"):
        raise ValueError("Unverified study or changed comparison")
    run_root = ROOT / "results/agent_feedback/ace_20261212_v1"
    verified = json.loads((run_root / "independent_final_review.json").read_text())
    final = json.loads((run_root / "final.json").read_text())
    if (verified.get("status") != "verified" or final.get("status") != "complete"
            or not final.get("all_six_replayed") or verified["contrasts"] != final["contrasts"]
            or verified["arm_totals"] != final["arms"] or verified["decision"] != final["decision"]
            or verified["selected_pairs"] != ace["model_questions"]
            or verified["retained_continuations"] != ace["verified_rows"]):
        raise ValueError("ACE source identity or E model claim changed")
    supplement = ROOT / "results/agent_feedback/efull_20261213_v1"
    extra = json.loads((supplement / "summary.json").read_text())
    if (not ace.get("complete_QA_supplement") or extra.get("status") != "verified"
            or extra["questions"] != 2000 or extra["producer_reported_replay_rows"] != 4000
            or extra["verified_run_sha256"]["complete.json"] != sha(supplement / "complete.json")
            or extra["contrasts"]["C-E"]["delta_pp"] != 4.15):
        raise ValueError("Full-QA supplemental review changed or missing")
    for name, expected in ace["inputs_sha256"].items():
        path = ROOT / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError("Supplementary evidence changed: " + name)
        files.add(path)
    files.add(ace_manifest)
    body, separator, appendices = text.partition(r"\appendix")
    chapters = re.findall(r"\\chapter\{([^}]+)\}", body)
    appendix_chapters = re.findall(r"\\chapter\{([^}]+)\}", appendices) if separator else []
    if len(chapters) != 6:
        raise ValueError(f"Expected exactly six numbered chapters, got {len(chapters)}")
    labels = re.findall(r"\\label\{([^}]+)\}", text)
    refs = re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", text)
    if len(labels) != len(set(labels)) or set(refs) - set(labels):
        raise ValueError("Duplicate label or missing cross-reference")
    bib = HERE / "references.bib"
    bibkeys = re.findall(r"@\w+\s*\{\s*([^,]+),", bib.read_text())
    citations = {key.strip() for group in re.findall(r"\\cite\{([^}]+)\}", text) for key in group.split(",")}
    if len(bibkeys) != len(set(bibkeys)) or citations - set(bibkeys):
        raise ValueError(f"Duplicate bibliography key or missing citation: {sorted(citations-set(bibkeys))}")
    files.add(bib)
    files.add(HERE / "literature_audit.json")
    for name in ("evidence_manifest.json", "data_evidence_manifest.json", "domain_evidence_manifest.json", "coverage_evidence_manifest.json", "offline_evidence_manifest.json", "composition_evidence_manifest.json", "local_analysis_evidence_manifest.json"):
        files.add(HERE / name)
    return {"chapters": chapters, "numbered_chapters": len(chapters),
            "appendix_chapters": appendix_chapters, "appendix_count": len(appendix_chapters), "labels": len(labels),
            "cited_works": len(citations), "bibliography_entries": len(bibkeys),
            "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--engine", choices=("tectonic", "xelatex"), default="tectonic")
    parser.add_argument("--engine-path", help="Existing compiler path; not downloaded automatically")
    parser.add_argument("--outdir", type=Path, default=HERE / "build")
    args = parser.parse_args()
    checked = check_sources()
    if args.check_only:
        print(json.dumps({"status": "sources_checked", **checked}, ensure_ascii=False))
        return
    binary = args.engine_path or shutil.which(args.engine)
    if not binary:
        raise SystemExit("Compiler unavailable. Use --engine-path with an existing Tectonic, or --engine xelatex.")
    binary = str(Path(binary).resolve())
    out = args.outdir.resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise ValueError("Use a separate output directory inside thesis/current")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    # A legitimate compiler cache setting, not a replacement for HOME.
    env.setdefault("TECTONIC_CACHE_DIR", str(ROOT / "cache" / "tectonic"))
    version = subprocess.run([binary, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    if args.engine == "tectonic":
        commands = [[binary, "--keep-logs", "--keep-intermediates",
                     "-Z", f"search-path={ROOT}", "--outdir", str(out), str(ENTRY)]]
    else:
        bibtex = shutil.which("bibtex")
        if not bibtex:
            raise SystemExit("XeLaTeX route requires bibtex in PATH")
        tex = [binary, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={out}", str(ENTRY)]
        commands = [tex, [bibtex, str(out / "main")], tex, tex]
    with (out / "build-console.log").open("w") as log:
        for command in commands:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    pdf, logfile = out / "main.pdf", out / "main.log"
    if not pdf.is_file() or pdf.stat().st_size == 0:
        raise ValueError("Compiler did not produce a PDF")
    log = logfile.read_text(errors="replace")
    blockers = [line for line in log.splitlines() if "undefined references" in line.lower()
                or re.search(r"(?:Citation|Reference) .+ undefined", line) or line.startswith("Missing character:")]
    if blockers:
        raise ValueError("PDF has unresolved references or missing glyphs: " + " | ".join(blockers[:8]))
    report = {"schema": "recovery_six_chapter_build_v3", "status": "compiled",
              **checked, "engine": version, "builder_sha256": sha(Path(__file__)),
              "pdf": {"path": str(pdf.relative_to(ROOT)), "sha256": sha(pdf), "bytes": pdf.stat().st_size},
              "final_log_sha256": sha(logfile),
              "overfull_box_warnings": sum("Overfull \\" in line for line in log.splitlines()),
              "unresolved_references_or_missing_glyphs": 0,
              "limits": ["Generic review layout, not a university-approved thesis template.",
                         "Compilation and source consistency do not establish factual validity or human gold.",
                         "Visual review is recorded separately; this compiler report alone is not visual approval."]}
    (HERE / "manuscript_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "chapters": 6, "appendices": checked["appendix_count"], "cited_works": checked["cited_works"], "pdf": report["pdf"],
                      "overfull_box_warnings": report["overfull_box_warnings"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
