import itertools

import numpy as np
import pytest

from counterfactual.calibration_sensitivity import acceptance, acceptance_table


def test_resampling_probability_matches_every_ordered_sample_with_ties():
    scores = np.array([-1, 0.2, 0.2, 0.6, 0.8])
    z = np.array([-1.0, 0.0, 0.16, 0.2, 0.21, 0.61, 0.8, 2.4])
    samples = np.array(list(itertools.product(scores, repeat=len(scores))))
    for rank in range(1, len(scores) + 1):
        cutoff = np.maximum(0, np.sort(samples, axis=1)[:, rank - 1])
        expected = (z >= cutoff[:, None]).mean(0)
        np.testing.assert_allclose(acceptance(scores, z, rank), expected, atol=1e-13)
    with pytest.raises(ValueError):
        acceptance_table(5, 6)
