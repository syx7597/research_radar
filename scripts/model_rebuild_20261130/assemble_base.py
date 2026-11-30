"""Assemble transferred ranges and verify against the historical base-model hashes."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--range-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registered = json.loads(Path("results/agent_feedback/weights_verified.json").read_text())
    parts = json.loads(args.range_manifest.read_text())
    assert parts["revision"] == registered["revision"]
    specifications = {x["file"]: x for x in parts["files"]}
    target_root = Path("models/qwen2.5-3b-instruct")
    for expected in registered["files"]:
        name = expected["file"]
        spec = specifications[name]
        assert Path(name).name == name
        assert (spec["bytes"], spec["sha256"]) == (expected["bytes"], expected["sha256"])
        target = target_root / name
        if target.exists():
            assert target.stat().st_size == expected["bytes"] and sha(target) == expected["sha256"]
            continue
        temporary = target.with_suffix(".assembled")
        with temporary.open("xb") as output:
            next_byte = 0
            for start, end in spec["parts"]:
                assert start == next_byte and end >= start
                part = args.ranges / name / f"{start:012d}-{end:012d}.part"
                assert part.stat().st_size == end - start + 1
                with part.open("rb") as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        output.write(block)
                next_byte = end + 1
            assert next_byte == expected["bytes"]
        assert sha(temporary) == expected["sha256"], name
        temporary.replace(target)
    assets = json.loads(Path("results/radar_domain/runtime_readiness_20261108/asset_inventory.json").read_text())["backbone"]
    verified = []
    for item in assets["files"]:
        path = Path(item["path"])
        actual = sha(path)
        assert actual == item["expected_sha256"], str(path)
        verified.append({"path": str(path), "bytes": path.stat().st_size, "sha256": actual})
    report = {"repository": assets["repository"], "revision": registered["revision"],
              "files": verified, "all_original_hashes_match": True}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"all_original_hashes_match": True, "files": len(verified)}))


if __name__ == "__main__":
    main()
