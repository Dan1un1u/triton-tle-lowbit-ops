"""Fetch the pinned Qwen3 2507 checkpoint files and verify their published hashes."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, file):
    if path.stat().st_size != file["bytes"] or sha256(path) != file["sha256"]:
        raise ValueError(f"size or SHA-256 mismatch: {path}")


def fetch_file(directory, model, file, curl, verify_only):
    name = file["name"]
    if not name or Path(name).name != name:
        raise ValueError(f"unsafe file name: {name}")
    destination = directory / name
    if destination.exists():
        verify(destination, file)
        print(f"CHECKPOINT_VERIFIED {directory.name}/{name} {file['bytes']}", flush=True)
        return
    if verify_only:
        raise FileNotFoundError(destination)
    partial = directory / (name + ".part")
    if partial.exists() and partial.stat().st_size == file["bytes"]:
        verify(partial, file)
    else:
        url = f"https://www.modelscope.cn/models/{model}/resolve/master/{quote(name)}"
        command = [
            *curl, "--fail", "--location", "--silent", "--show-error", "--retry", "3",
            "--retry-delay", "2", "--connect-timeout", "20", "--speed-limit", "32768",
            "--speed-time", "60", "--continue-at", "-", "--output", str(partial), url,
        ]
        for attempt in range(6):
            try:
                subprocess.run(command, check=True)
                break
            except subprocess.CalledProcessError:
                if attempt == 5:
                    raise
                offset = partial.stat().st_size if partial.exists() else 0
                print(f"CHECKPOINT_RETRY {directory.name}/{name} offset={offset}", flush=True)
                time.sleep(min(2 ** attempt, 15))
        verify(partial, file)
    partial.replace(destination)
    print(f"CHECKPOINT_FILE {directory.name}/{name} {file['bytes']}", flush=True)


def fetch_model(mode, spec, root, workers, curl, verify_only):
    directory = root / mode
    directory.mkdir(parents=True, exist_ok=True)
    files = sorted(spec["files"], key=lambda file: file["bytes"])
    manifest = directory / ".checkpoint.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != spec:
        raise ValueError(f"existing checkpoint manifest differs: {manifest}")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        downloads = [
            executor.submit(fetch_file, directory, spec["model"], file, curl, verify_only)
            for file in files
        ]
        for download in as_completed(downloads):
            download.result()
    temporary_manifest = directory / ".checkpoint.json.part"
    temporary_manifest.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(manifest)
    print(f"CHECKPOINT_READY {mode} {spec['model']} {len(files)} files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--mode", action="append", choices=("float", "int8"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    curl = []
    if not args.verify_only:
        curl_path = shutil.which("curl.exe" if os.name == "nt" else "curl")
        if not curl_path:
            parser.error("curl is required")
        curl.append(curl_path)
        if os.name == "nt":
            curl += ["--ssl-revoke-best-effort", "-4"]
    models = json.loads(args.manifest.read_text(encoding="utf-8"))
    for mode in args.mode or ("float", "int8"):
        fetch_model(mode, models[mode], args.destination.resolve(), args.workers, curl, args.verify_only)


if __name__ == "__main__":
    main()
