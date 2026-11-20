"""Fetch a fixed author dependency for local use; no source is redistributed here.

Use --local-source CHECKOUT for offline copying from the exact upstream commit.
This script validates bytes only: it never imports or executes downloaded code.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "external/road_transformer/upstream_manifest.json"
DEFAULT_DEST = ROOT / "external/road_transformer/vendor/CAN-AE-Transformer-IDS"


def fetch(destination=DEFAULT_DEST, local_source=None, check_only=False):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    destination = Path(destination).resolve()
    if check_only:
        for name, digest in manifest["files"].items():
            path = destination / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Missing or changed upstream file: {path}")
        return {"status": "VERIFIED", "commit": manifest["commit"], "files": len(manifest["files"])}
    if destination.exists():
        raise FileExistsError(f"Preserve existing dependency directory; use --check-only or a new destination: {destination}")
    local = Path(local_source).resolve() if local_source is not None else None
    if local is not None:
        commit = subprocess.check_output(["git", "-C", str(local), "rev-parse", "HEAD"], text=True).strip()
        if commit != manifest["commit"]:
            raise ValueError(f"Local upstream commit differs: {commit}")
    content = {}
    for name, digest in manifest["files"].items():
        if local is not None:
            data = (local / name).read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/d41sys/CAN-AE-Transformer-IDS/{manifest['commit']}/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Upstream file hash differs: {name}; nothing has been installed")
        content[name] = data
    # Only write after all expected small source files and the commit have been verified.
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in content.items():
        (destination / name).write_bytes(data)
    receipt = {"status": "VERIFIED", "repository": manifest["repository"], "commit": manifest["commit"],
               "files": manifest["files"], "mode": "local_checkout" if local else "fixed_commit_download",
               "code_executed": False}
    (destination / "source_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--local-source", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    result = fetch(args.destination, args.local_source, args.check_only)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
