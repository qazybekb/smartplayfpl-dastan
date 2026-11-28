"""The strict reproduction check tolerates exactly one thing: early-stopping best_score noise."""

import json
import unittest

from dastan.reproduce import model_file_match


def _model(best_score="0.0611694791998", best_iteration="558", leaf=0.25) -> bytes:
    return json.dumps({
        "learner": {
            "attributes": {"best_score": best_score, "best_iteration": best_iteration},
            "gradient_booster": {"model": {"trees": [{"split_conditions": [0.5, leaf]}]}},
        },
        "version": [3, 2, 0],
    }).encode()


class ModelFileMatchTests(unittest.TestCase):
    def test_same_bytes_are_identical(self) -> None:
        self.assertEqual(model_file_match(_model(), _model()), "identical")

    def test_best_score_noise_alone_is_equivalent(self) -> None:
        # Observed between the release machine and an M1 runner: ~3e-12.
        noisy = _model(best_score="0.0611694791965")
        self.assertEqual(model_file_match(_model(), noisy), "equivalent")

    def test_best_score_beyond_tolerance_is_different(self) -> None:
        self.assertEqual(model_file_match(_model(), _model(best_score="0.0611704")), "different")

    def test_any_tree_change_is_different(self) -> None:
        self.assertEqual(model_file_match(_model(), _model(leaf=0.25 + 1e-12)), "different")

    def test_best_iteration_change_is_different(self) -> None:
        self.assertEqual(model_file_match(_model(), _model(best_iteration="557")), "different")

    def test_malformed_file_is_different(self) -> None:
        self.assertEqual(model_file_match(_model(), b"not json"), "different")


if __name__ == "__main__":
    unittest.main()
