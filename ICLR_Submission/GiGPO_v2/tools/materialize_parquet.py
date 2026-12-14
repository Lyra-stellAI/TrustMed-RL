"""Restore the GiGPO v2 trainer inputs from the released Parquet tables."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid pack path {name!r}")
    return Path(*path.parts)


def require_hash(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def records(path, columns, batch_size=64):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        yield from batch.to_pylist()


def json_line(stream, line):
    stream.write(line.encode("utf-8") + b"\n")


def restore_course_sources(source, output, manifest):
    """Older prepared caches lack the native specimen and clinical-response timestamps."""
    for split, name in (("train", "rl_train_cases.jsonl"), ("val", "validation/rl_val_cases.jsonl"),
                        ("val_extended", "validation/rl_val_extended_cases.jsonl")):
        dest = output / name
        if dest.is_file():
            continue
        parquet = source / f"{split}.parquet"
        require_hash(parquet, manifest["files"][parquet.name]["sha256"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            pending = Path(temp) / dest.name
            with pending.open("wb") as stream:
                for row in records(parquet, ["case_id", "profile"]):
                    case = {k: json.loads(v) for k, v in row["profile"]["Case_Profile"].items() if v}
                    native = {"case_id": row["case_id"], "profile": {"Case_Profile": case}}
                    json_line(stream, json.dumps(native, ensure_ascii=False, separators=(",", ":")))
            os.replace(pending, dest)


def build(source, manifest, stage, runtime):
    data = stage / "a4_training"
    sources = stage / "sources"
    data.mkdir()
    sources.mkdir()
    for name, info in manifest["files"].items():
        path = source / relative(name)
        if not path.is_file() or path.stat().st_size != info["bytes"]:
            raise ValueError(f"{path} is missing or incomplete. Run git lfs pull in the checkout.")
        require_hash(path, info["sha256"])

    profiles = {}
    for split in ("train", "val", "val_extended"):
        count = 0
        with (data / f"{split}.jsonl").open("wb") as pool:
            for row in records(source / f"{split}.parquet", ["sampler", "a4_profile_order", "a4_profile"]):
                json_line(pool, row["sampler"])
                index = row["a4_profile_order"]
                if index in profiles:
                    raise ValueError(f"Duplicate profile position {index}")
                profiles[index] = row["a4_profile"]
                count += 1
        if count != manifest["splits"][split]["patients"]:
            raise ValueError(f"Patient count mismatch in {split}")
    with (data / "profiles.jsonl").open("wb") as out:
        for index in range(len(profiles)):
            json_line(out, profiles.pop(index))
    bank = source / "key_evidence.parquet"
    columns = {"reference": "key_evidence.jsonl"}
    if "reward_v7" in manifest:
        columns["reference_v7"] = "key_evidence_v7.jsonl"
    for column, filename in columns.items():
        with (data / filename).open("wb") as out:
            for row in records(bank, [column]):
                json_line(out, row[column])
    shutil.copyfile(source / "panel_assets.parquet", sources / "panel_assets.parquet")

    media = stage / "media"
    media.mkdir()
    count = 0
    with (sources / "media_index.jsonl").open("wb") as index:
        for name in manifest["media_shards"]:
            for row in records(source / relative(name), ["index_entry", "content"], 16):
                entry = json.loads(row["index_entry"])
                image = media / relative(entry["path"])
                content = row["content"]
                if len(content) != entry["bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
                    raise ValueError(f"Invalid media object in {name}: {entry['path']}")
                image.parent.mkdir(parents=True, exist_ok=True)
                with image.open("xb") as stream:
                    stream.write(content)
                json_line(index, row["index_entry"])
                count += 1
    if count != manifest["media_objects"]:
        raise ValueError("Image count differs from the release manifest")

    for name, expected in manifest["training"]["sha256"].items():
        path = data / relative(name)
        if name == "catalog.json" or name.startswith("runtime/"):
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(runtime / relative(name), path)
        require_hash(path, expected)
    for name, info in manifest["source_files"].items():
        require_hash(stage / relative(name), info["sha256"])
    (data / "manifest.json").write_text(json.dumps(manifest["training"], indent=2), encoding="utf-8")
    if "reward_v7" in manifest:
        filename = columns["reference_v7"]
        sha = manifest["reward_v7"]["sha256"]
        require_hash(data / filename, sha)
        scoped = dict(manifest["training"], sha256={**manifest["training"]["sha256"], filename: sha})
        (data / "manifest_v7.json").write_text(json.dumps(scoped, indent=2), encoding="utf-8")
    (stage / "manifest.json").write_text(json.dumps({"files": manifest["source_files"]}), encoding="utf-8")


def materialize(source, cache, runtime=None):
    source = source.resolve()
    manifest_file = source / "manifest.json"
    payload = manifest_file.read_bytes()
    manifest = json.loads(payload)
    if manifest["format"] != "trustmed-gigpo-v2-parquet/1":
        raise ValueError(f"Unrecognized GiGPO v2 release in {source}")
    version = hashlib.sha256(payload).hexdigest()
    cache = cache.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / version
    marker = output / ".complete"

    def complete():
        return marker.is_file() and marker.read_text("ascii") == version

    if complete():
        restore_course_sources(source, output, manifest)
        return output
    runtime = runtime or Path(__file__).resolve().parents[1] / "a4"
    print("Preparing the GiGPO v2 Parquet data in " + str(cache), file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=cache) as temp:
        stage = Path(temp) / "pack"
        stage.mkdir()
        build(source, manifest, stage, runtime)
        restore_course_sources(source, stage, manifest)
        (stage / ".complete").write_text(version, encoding="ascii")
        try:
            stage.rename(output)
        except OSError:
            if not complete():
                raise
            restore_course_sources(source, output, manifest)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "trustmed/gigpo-v2"
    parser.add_argument("--cache-dir", type=Path, default=os.environ.get("GIGPO_V2_CACHE_DIR", default_cache))
    args = parser.parse_args()
    print(materialize(args.source, args.cache_dir).as_posix())
