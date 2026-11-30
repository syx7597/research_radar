"""Verify a transferred research snapshot without loading its model files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    root = args.root.resolve()

    def check(row):
        name = PurePosixPath(row["path"])
        if name.is_absolute() or ".." in name.parts:
            return {"path": str(name), "error": "invalid relative path"}
        path = root / name
        try:
            if not path.resolve().is_relative_to(root):
                return {"path": str(name), "error": "outside destination"}
            if path.stat().st_size != row["bytes"]:
                return {"path": str(name), "error": "size differs"}
            if digest(path) != row["sha256"]:
                return {"path": str(name), "error": "SHA256 differs"}
        except OSError as error:
            return {"path": str(name), "error": str(error)}
        return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        failures = [x for x in pool.map(check, manifest["files"]) if x]
    report = {"schema": "transferred_snapshot_verification_v1",
              "root": str(root), "manifest_sha256": digest(args.manifest),
              "files_checked": len(manifest["files"]),
              "bytes_checked": sum(x["bytes"] for x in manifest["files"]),
              "failures": failures, "passed": not failures,
              "models_loaded": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
