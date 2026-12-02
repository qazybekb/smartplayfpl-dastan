"""Dastan — an open-source expected-points model for Fantasy Premier League.

Named after Dastan Satpayev, the first Kazakh footballer signed by an English
Premier League club.

    from dastan import a5, predictor
    frame = a5.load()                        # the public frame plus A5's inputs
    xpts = predictor.Dastan().predict_frame(frame)

Published by SmartPlayFPL (https://smartplayfpl.com). MIT licensed.
Built on the feature engineering of OpenFPL (https://github.com/daniegr/OpenFPL).
"""

__version__ = "1.3.0"
__all__ = [
    "a5",
    "artifacts",
    "data",
    "datasets",
    "mappings",
    "metrics",
    "model",
    "predictor",
    "seasons",
    "serving",
]
