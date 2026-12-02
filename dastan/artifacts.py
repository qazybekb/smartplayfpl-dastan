"""Validate and fingerprint the public Dastan model contract.

    python -m dastan.artifacts

Release 1.3.0 ships A5: 111 model files, ``a4r_meta.json`` and ``config.json`` in
``models/a5``, with the SHA-256 of each in ``models/a5/manifest.json``. That directory
is a byte-for-byte copy of production's ``python/ml/model/artifacts/dastan_a5`` at the
commit ``models/release.json`` names. Four further files in ``models/`` are needed to
retrain, not to predict: the 392 base features in order (``feature_cols.json``), the
v12 baseline's features (``core_feature_cols.json``), the XGBoost hyperparameters of
the A4R member (``hyperparameters.json``) and the tuning decision behind them
(``tuned_params.json``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .serving import load_a5_config, verify_manifest

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
A5_DIR = MODELS / "a5"
RELEASE = MODELS / "release.json"
RETRAINING_FILES = (
    "feature_cols.json",
    "core_feature_cols.json",
    "hyperparameters.json",
    "tuned_params.json",
)
PRODUCTION_REPOSITORY = "qazybekb/smartplayfplv2"
PRODUCTION_ARTIFACT_DIRECTORY = "python/ml/model/artifacts/dastan_a5"
ARCHITECTURE = "a5"
PUBLIC_VERSION = __version__
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_production_commit(value: object) -> str:
    commit = str(value)
    if not COMMIT_RE.fullmatch(commit):
        raise RuntimeError("production commit must be a full lowercase 40-character SHA")
    return commit


def verify_directory(model_dir: Path = A5_DIR) -> dict:
    """Check one A5 artifacts directory: its manifest, its files and its column contract.

    Raises on a missing, extra or changed file (the manifest check copied from
    production), and when the base feature list is not the released 392, in order.
    """
    manifest = verify_manifest(model_dir)
    config = load_a5_config(model_dir)
    released_base = json.loads((MODELS / "feature_cols.json").read_text(encoding="utf-8"))
    if config["A4_FEATURES"] != released_base:
        raise RuntimeError("config.json's base features are not models/feature_cols.json, in order")
    return {
        "architecture": manifest["model_architecture"],
        "files": len(manifest["files"]),
        "model_files": manifest["model_file_count"],
        "features": manifest["a4r_feature_count"],
        "lgb_features": manifest["lgb_feature_count"],
        "missing_policy": manifest["missing_policy"],
        "seeds": list(config["SEEDS"]),
        "weights": dict(config["WEIGHTS"]),
    }


def _mapping_release() -> dict:
    mapping = json.loads(
        (ROOT / "data" / "mappings" / "current_manifest.json").read_text(encoding="utf-8")
    )
    return {"release_id": mapping["release_id"], "canonical_sha256": mapping["canonical_sha256"]}


def build_release(*, production_commit: str | None = None) -> dict:
    """models/release.json: what this release is and where its weights came from."""
    summary = verify_directory(A5_DIR)
    if production_commit is None:
        if RELEASE.exists():
            production_commit = str(
                json.loads(RELEASE.read_text(encoding="utf-8"))
                .get("production_source", {})
                .get("commit", "")
            )
        if not production_commit:
            raise RuntimeError("a production commit is required for the first release record")
    production_commit = validate_production_commit(production_commit)
    return {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": "dastan",
        "public_version": PUBLIC_VERSION,
        "architecture": ARCHITECTURE,
        "production_source": {
            "repository": PRODUCTION_REPOSITORY,
            "commit": production_commit,
            "artifact_directory": PRODUCTION_ARTIFACT_DIRECTORY,
            "equivalence": "every file in models/a5 is a byte-for-byte copy of the production "
                           "artifacts directory at this commit",
        },
        "a5_manifest_sha256": sha256(A5_DIR / "manifest.json"),
        "contract": summary,
        "retraining_files": {name: sha256(MODELS / name) for name in RETRAINING_FILES},
        "mapping_release": _mapping_release(),
    }


def verify_release(release_path: Path = RELEASE) -> dict:
    """The release record must describe exactly the files that are here."""
    summary = verify_directory(A5_DIR)
    release = json.loads(release_path.read_text(encoding="utf-8"))
    if release.get("schema_version") != 2:
        raise RuntimeError("unsupported release record schema")
    if (release.get("model_version") != "dastan" or release.get("public_version") != PUBLIC_VERSION
            or release.get("architecture") != ARCHITECTURE):
        raise RuntimeError("release record names a different model or version")
    source = release.get("production_source", {})
    if (source.get("repository") != PRODUCTION_REPOSITORY
            or source.get("artifact_directory") != PRODUCTION_ARTIFACT_DIRECTORY):
        raise RuntimeError("release record points at an unexpected production source")
    validate_production_commit(source.get("commit"))
    if release.get("a5_manifest_sha256") != sha256(A5_DIR / "manifest.json"):
        raise RuntimeError("models/a5/manifest.json changed since the release record was written")
    if release.get("contract") != summary:
        raise RuntimeError("release record summary differs from the model contract")
    expected = {name: sha256(MODELS / name) for name in RETRAINING_FILES}
    if release.get("retraining_files") != expected:
        raise RuntimeError("a retraining file changed since the release record was written")
    if release.get("mapping_release") != _mapping_release():
        raise RuntimeError("release record points at a stale operational mapping release")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-release", action="store_true")
    parser.add_argument("--production-commit")
    args = parser.parse_args()
    if args.write_release:
        RELEASE.write_text(
            json.dumps(build_release(production_commit=args.production_commit), indent=2,
                       allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {RELEASE}")
    summary = verify_release()
    print(
        f"verified Dastan {PUBLIC_VERSION} ({summary['architecture']}): {summary['model_files']} model "
        f"files, {summary['files']} checksums, {summary['features']} features"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
