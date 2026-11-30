"""Copy already verified equal files into their independent backup locations."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    roots = {"project": args.project.resolve(), "backup": args.backup.resolve()}
    cached = {}

    def digest(path):
        if path not in cached:
            value = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    value.update(block)
            cached[path] = value.hexdigest()
        return cached[path]

    copied = existing = 0
    for row in plan["copies"]:
        for name in [row["source_path"], row["destination_path"]]:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Invalid relative path")
        source = roots[row["source_group"]] / row["source_path"]
        destination = roots["backup"] / row["destination_path"]
        if digest(source) != row["sha256"]:
            raise ValueError("Source digest mismatch: " + str(source))
        if destination.exists():
            if digest(destination) != row["sha256"]:
                raise ValueError("Existing destination differs: " + str(destination))
            existing += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as inp, destination.open("xb") as out:
            shutil.copyfileobj(inp, out, 8 * 1024 * 1024)
        shutil.copystat(source, destination)
        copied += 1
    report = {"copied": copied, "already_present_matching": existing,
              "total": len(plan["copies"]), "hardlinks_created": 0,
              "next_check": "Verify all backup files against the original manifest"}
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
