"""Score the released A5 weights exactly as production does.

These three modules are copied from production (python/dastan_serving in SmartPlay's
repository) with only their imports and the artifacts path changed:

  config.py    the column lists and their order, read from models/a5/config.json
  manifest.py  SHA-256 of every model file; refuses a missing, extra or changed file
  scorer.py    loads one booster at a time and scores all four members, then derives
               p60, the chance of playing, expected minutes and the if-60 projection
"""
from .config import A5ConfigError, load_a5_config
from .manifest import ManifestError, build_manifest, verify_manifest, write_manifest
from .scorer import SCORED_COLUMNS, companion_outputs, score_a5_sequential

__all__ = [
    "A5ConfigError", "ManifestError", "SCORED_COLUMNS", "build_manifest",
    "companion_outputs", "load_a5_config", "score_a5_sequential", "verify_manifest",
    "write_manifest",
]
