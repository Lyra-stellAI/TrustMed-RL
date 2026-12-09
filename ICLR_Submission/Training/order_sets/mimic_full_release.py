"""Materialize all official release members from an authorized local archive and verify their bytes."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile


def prepare(archive_file, out):
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_file) as archive:
        checksum, = [n for n in archive.namelist() if n.endswith("/SHA256SUMS.txt")]
        prefix = checksum.rsplit("/", 1)[0] + "/"
        manifest = {}
        for line in archive.read(checksum).decode().splitlines():
            expected, entry = line.split(maxsplit=1)
            name = entry.lstrip("*").removeprefix("./")
            path = out / name
            if not path.resolve().is_relative_to(out.resolve()):
                raise ValueError("Invalid release member path")
            path.parent.mkdir(exist_ok=True, parents=True)
            if not path.exists():
                tmp = path.with_suffix(path.suffix + ".partial")
                with archive.open(prefix + name) as source, tmp.open("wb") as dest:
                    shutil.copyfileobj(source, dest, 4 << 20)
                tmp.replace(path)
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError("Checksum mismatch for " + name)
            manifest[name] = {"sha256": expected, "bytes": path.stat().st_size}
            print("Verified", name, flush=True)
        (out / "SHA256SUMS.txt").write_bytes(archive.read(checksum))
        (out.parent / "release_inventory.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    prepare(args.archive, args.out)
