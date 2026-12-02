"""Integrity manifest for the Dastan A5 artifacts: build it, verify it, fail closed.

The manifest pins the SHA-256 of every model file plus the two metadata files
(``a4r_meta.json``, ``config.json``) and declares the feature contract (403 / 407 /
409 columns, missing policy "nan"). Production scoring verifies it before touching a
single booster; any mismatch -- corrupt file, swapped artifact, extra or missing
model -- aborts the run rather than serving predictions of unknown provenance.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from .config import EXPECTED_COUNTS, load_a5_config

MODEL_ARCHITECTURE = "a5"
MISSING_POLICY = "nan"
MANIFEST_NAME = "manifest.json"
META_FILES = ("a4r_meta.json", "config.json")

_A4R_RE = re.compile(r"^A4R_(GKP|DEF|MID|FWD)_(42|7|2026)_"
                     r"(p60|non60|bucket|bucketreg[0-3]|direct)\.json$")
_LGB_RE = re.compile(r"^(PLAY1|PLAY60|TWR|STACKR|HURR)_(42|7|2026)\.txt$")
EXPECTED_MODEL_COUNT = 96 + 15  # 4 positions x 3 seeds x 8 heads + 5 members x 3 seeds


class ManifestError(RuntimeError):
    """The A5 artifacts do not match their manifest (or the manifest is unusable)."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_files(artifacts_dir: str | Path) -> List[str]:
    """The 111 model file names (96 A4R JSON + 15 LightGBM TXT), sorted."""
    names = sorted(p.name for p in Path(artifacts_dir).iterdir() if p.is_file())
    models = [n for n in names if _A4R_RE.match(n) or _LGB_RE.match(n)]
    unknown = [n for n in names
               if n not in models and n not in META_FILES and n != MANIFEST_NAME]
    if unknown:
        raise ManifestError(f"Unexpected files in artifacts directory: {unknown[:8]}")
    return models


def build_manifest(artifacts_dir: str | Path) -> Dict[str, Any]:
    """Compute the manifest dict for an artifacts directory (does not write it)."""
    art = Path(artifacts_dir)
    cfg = load_a5_config(art)
    models = model_files(art)
    if len(models) != EXPECTED_MODEL_COUNT:
        raise ManifestError(
            f"Expected {EXPECTED_MODEL_COUNT} model files, found {len(models)} in {art}")
    files: Dict[str, str] = {}
    for name in models + [m for m in META_FILES if (art / m).exists()]:
        files[name] = _sha256(art / name)
    for name in META_FILES:
        if name not in files:
            raise ManifestError(f"Required metadata file missing: {name}")
    return {
        "model_architecture": MODEL_ARCHITECTURE,
        "missing_policy": MISSING_POLICY,
        "a4r_feature_count": cfg["COUNTS"]["a4r"],
        "lgb_feature_count": cfg["COUNTS"]["lgb"],
        "stackr_feature_count": cfg["COUNTS"]["stackr"],
        "model_file_count": len(models),
        "files": files,
    }


def write_manifest(artifacts_dir: str | Path) -> Path:
    """Generate ``manifest.json`` for an artifacts directory and return its path."""
    art = Path(artifacts_dir)
    manifest = build_manifest(art)
    out = art / MANIFEST_NAME
    out.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return out


def verify_manifest(artifacts_dir: str | Path) -> Dict[str, Any]:
    """Verify the artifacts against their manifest. Returns the manifest on success.

    Fails closed (raises :class:`ManifestError`) when the manifest is missing or
    unreadable, any declared field is wrong, any listed file is missing or has a
    different SHA-256, or the on-disk file set does not match the manifest exactly.
    """
    art = Path(artifacts_dir)
    path = art / MANIFEST_NAME
    if not path.exists():
        raise ManifestError(f"Manifest not found: {path}")
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ManifestError(f"Manifest unreadable: {path}: {exc}") from exc

    checks = {
        "model_architecture": MODEL_ARCHITECTURE,
        "missing_policy": MISSING_POLICY,
        "a4r_feature_count": EXPECTED_COUNTS["a4r"],
        "lgb_feature_count": EXPECTED_COUNTS["lgb"],
        "stackr_feature_count": EXPECTED_COUNTS["stackr"],
        "model_file_count": EXPECTED_MODEL_COUNT,
    }
    for key, want in checks.items():
        got = manifest.get(key)
        if got != want:
            raise ManifestError(f"Manifest {key}={got!r}, expected {want!r}")

    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ManifestError("Manifest has no file checksums")

    for name, want in sorted(files.items()):
        fp = art / name
        if not fp.exists():
            raise ManifestError(f"Manifest lists missing file: {name}")
        got = _sha256(fp)
        if got != want:
            raise ManifestError(
                f"Checksum mismatch for {name}: manifest {want[:16]}… != file {got[:16]}…")

    on_disk = set(model_files(art)) | set(META_FILES)
    listed = set(files)
    missing = sorted(on_disk - listed)
    if missing:
        raise ManifestError(f"Files on disk not covered by manifest: {missing[:8]}")

    # The declared feature contract must match what config.json actually contains.
    cfg = load_a5_config(art)
    for key, field in (("a4r", "a4r_feature_count"), ("lgb", "lgb_feature_count"),
                       ("stackr", "stackr_feature_count")):
        if manifest.get(field) != cfg["COUNTS"][key]:
            raise ManifestError(
                f"Manifest {field}={manifest.get(field)} contradicts config.json "
                f"({cfg['COUNTS'][key]})")
    return manifest


if __name__ == "__main__":  # pragma: no cover - operational entry point
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts_dir")
    parser.add_argument("--write", action="store_true", help="write manifest.json")
    args = parser.parse_args()
    if args.write:
        print(f"wrote {write_manifest(args.artifacts_dir)}")
    verified = verify_manifest(args.artifacts_dir)
    print(f"OK: {verified['model_file_count']} model files verified")
