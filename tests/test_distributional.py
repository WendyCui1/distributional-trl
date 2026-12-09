import unittest

import jax
import jax.numpy as jnp
import numpy as np

from utils.distributional import (
    arrival_labels,
    categorical_cross_entropy,
    observed_arrival_loss,
    truncated_convolution,
)


class DistributionalTests(unittest.TestCase):
    def test_convolution_preserves_mass_and_overflow(self):
        left = jnp.array([0, 0.9, 0, 0, 0.1])
        right = jnp.array([0, 0, 0.8, 0, 0.2])
        np.testing.assert_allclose(
            truncated_convolution(left, right), [0, 0, 0, 0.72, 0.28], atol=1e-6
        )
        late = jnp.array([0, 0, 1, 0, 0])
        np.testing.assert_allclose(
            truncated_convolution(late, late), [0, 0, 0, 0, 1], atol=1e-6
        )

    def test_cross_entropy_and_right_censoring(self):
        probabilities = jnp.array([[0.1, 0.2, 0.3, 0.4]] * 3)
        logits = jnp.log(probabilities)
        loss = observed_arrival_loss(logits, jnp.array([1, -1, -1]), jnp.array([0, 1, 2]))
        np.testing.assert_allclose(loss, -np.log([0.2, 0.7, 0.4]), atol=1e-6)
        target = jnp.array([0.0, 0.0, 0.72, 0.28])
        np.testing.assert_allclose(
            categorical_cross_entropy(logits[0], target),
            -0.72 * np.log(0.3) - 0.28 * np.log(0.4),
            atol=1e-6,
        )
        ensemble_loss = observed_arrival_loss(
            jnp.stack((logits, logits)), jnp.array([1, -1, -1]), jnp.array([0, 1, 2])
        )
        np.testing.assert_allclose(ensemble_loss, np.stack((loss, loss)), atol=1e-6)
        self.assertTrue(np.isfinite(jax.grad(lambda z: observed_arrival_loss(
            z, jnp.array([1, -1, -1]), jnp.array([0, 1, 2])
        ).mean())(logits)).all())

    def test_labels_include_first_hit_and_respect_trajectory_boundary(self):
        xy = np.array([[0, 0], [1, 0], [2, 0], [9, 0], [7, 0]], dtype=np.float32)
        starts = np.array([0, 0, 1, 3])
        ends = np.array([2, 2, 2, 4])
        goals = np.array([[1.2, 0], [0.2, 0], [9, 0], [7, 0]])
        hit, censor = arrival_labels(xy, starts, ends, goals, 2, 2, 0.5)
        np.testing.assert_array_equal(hit, [1, 0, -1, 1])
        np.testing.assert_array_equal(censor, [1, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
