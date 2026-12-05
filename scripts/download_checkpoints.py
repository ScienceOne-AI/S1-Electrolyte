#!/usr/bin/env python3
"""Download release checkpoint groups, then verify every extracted file."""

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(path, item):
    return path.is_file() and path.stat().st_size == item["bytes"] and digest(path) == item["sha256"]


def main():
    manifest = json.loads((ROOT / "docs/checkpoints.json").read_text())
    groups = {item["name"]: item for item in manifest["groups"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", choices=tuple(groups))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--asset-dir", type=Path, help="Use previously downloaded ZIP files")
    args = parser.parse_args()
    selected = list(groups) if args.all else args.group
    if not selected:
        parser.error("choose --group or --all")
    for name in dict.fromkeys(selected):
        group = groups[name]
        files = group["files"]
        if all(verify(ROOT / item["path"], item) for item in files):
            print(f"{name}: {len(files)} checkpoints verified")
            continue
        if args.verify_only:
            raise SystemExit(f"{name}: checkpoints are absent or fail checksum verification")
        with tempfile.TemporaryDirectory(prefix="s1-checkpoints-") as temporary:
            archive = Path(temporary) / group["asset"]
            if args.asset_dir:
                shutil.copyfile(args.asset_dir / group["asset"], archive)
            else:
                print(f"Downloading {group['url']}", flush=True)
                request = urllib.request.Request(group["url"], headers={"User-Agent": "S1-Electrolyte"})
                with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as output:
                    shutil.copyfileobj(response, output)
            if not verify(archive, group):
                raise SystemExit(f"archive checksum mismatch: {group['asset']}")
            expected = {item["path"]: item for item in files}
            with zipfile.ZipFile(archive) as bundle:
                if len(bundle.namelist()) != len(expected) or set(bundle.namelist()) != set(expected):
                    raise SystemExit("unexpected checkpoint archive members")
                staged = []
                for relative, item in expected.items():
                    if Path(relative).is_absolute() or ".." in Path(relative).parts:
                        raise SystemExit("unsafe checkpoint path")
                    extracted = Path(temporary) / "unpacked" / relative
                    extracted.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(relative) as source, extracted.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    if not verify(extracted, item):
                        raise SystemExit(f"checkpoint checksum mismatch: {relative}")
                    staged.append((extracted, ROOT / relative))
                for extracted, destination in staged:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    # Copy into the destination filesystem before the atomic replace.
                    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                        pending = Path(output.name)
                        with extracted.open("rb") as source:
                            shutil.copyfileobj(source, output)
                    pending.replace(destination)
        print(f"{name}: {len(files)} checkpoints installed and verified")


if __name__ == "__main__":
    main()
