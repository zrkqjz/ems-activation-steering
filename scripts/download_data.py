#!/usr/bin/env python3
"""Download and unpack the fixed paper dataset from Zenodo."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


ZENODO_RECORD = "21715792"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--archive", type=Path, help="Use an existing Zenodo ZIP instead of downloading it.")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(destination: Path) -> tuple[Path, str | None]:
    with urllib.request.urlopen(ZENODO_API) as response:
        record = json.load(response)
    zip_files = [item for item in record["files"] if item["key"].lower().endswith(".zip")]
    if len(zip_files) != 1:
        raise RuntimeError(f"Expected one ZIP file in Zenodo record, found {len(zip_files)}")
    metadata = zip_files[0]
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / metadata["key"]
    urllib.request.urlretrieve(metadata["links"]["self"], archive)
    checksum = metadata.get("checksum")
    return archive, checksum


def verify_checksum(archive: Path, expected: str | None) -> None:
    if not expected:
        return
    algorithm, value = expected.split(":", 1)
    if algorithm.lower() != "md5":
        raise RuntimeError(f"Unsupported Zenodo checksum: {algorithm}")
    digest = hashlib.md5(archive.read_bytes()).hexdigest()  # noqa: S324 - integrity only
    if digest != value:
        raise RuntimeError(f"Checksum mismatch for {archive}")


def safe_extract(archive: Path, destination: Path) -> Path:
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        for member in members:
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError(f"Unsafe archive member: {member.filename}")
        top_levels = {PurePosixPath(member.filename).parts[0] for member in members if member.filename}
        if len(top_levels) != 1:
            raise RuntimeError(f"Expected one archive root, found: {sorted(top_levels)}")
        bundle.extractall(destination)
    return destination / next(iter(top_levels))


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    if data_dir.exists():
        raise FileExistsError(f"Data directory already exists: {data_dir}")

    cache_dir = data_dir.parent / ".data-download"
    if args.archive:
        archive = args.archive.resolve()
        expected_checksum = None
    else:
        archive, expected_checksum = download_archive(cache_dir)
    if not archive.is_file():
        raise FileNotFoundError(archive)
    verify_checksum(archive, expected_checksum)

    staging = data_dir.parent / f".{data_dir.name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    extracted_root = safe_extract(archive, staging)
    extracted_root.replace(data_dir)
    shutil.rmtree(staging)

    print(f"Data installed at {data_dir}")
    print(f"Archive SHA-256: {sha256(archive)}")


if __name__ == "__main__":
    main()
