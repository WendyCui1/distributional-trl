"""Categorical first-arrival losses and capped route composition."""

import jax
import jax.numpy as jnp
import numpy as np


def truncated_convolution(left, right):
    """Add two nonnegative arrival times, with the last atom absorbing overflow."""
    finite_atoms = left.shape[-1] - 1
    fft_size = 1 << (2 * finite_atoms - 2).bit_length()
    left_fft = jnp.fft.rfft(left[..., :-1], n=fft_size)
    right_fft = jnp.fft.rfft(right[..., :-1], n=fft_size)
    finite = jnp.fft.irfft(left_fft * right_fft, n=fft_size)[..., :finite_atoms]
    finite = jnp.maximum(finite, 0)
    overflow = jnp.maximum(1 - finite.sum(axis=-1, keepdims=True), 0)
    distribution = jnp.concatenate((finite, overflow), axis=-1)
    return distribution / distribution.sum(axis=-1, keepdims=True)


def categorical_cross_entropy(logits, targets):
    return -jnp.sum(targets * jax.nn.log_softmax(logits), axis=-1)


def observed_arrival_loss(logits, hit_bins, censor_bins):
    """Use a point label for observed hits and a survival label after censoring."""
    log_prob = jax.nn.log_softmax(logits)
    hit_indices = jnp.broadcast_to(jnp.maximum(hit_bins, 0), logits.shape[:-1])
    hit_loss = -jnp.take_along_axis(log_prob, hit_indices[..., None], axis=-1)[..., 0]
    possible = jnp.arange(logits.shape[-1]) > censor_bins[..., None]
    survival_loss = -jax.scipy.special.logsumexp(
        log_prob, where=possible, axis=-1
    )
    return jnp.where(hit_bins >= 0, hit_loss, survival_loss)


def arrival_labels(xy, starts, ends, goals, lookahead, bin_width, goal_radius):
    """Label first XY hits from observed prefixes of compact OGBench trajectories."""
    steps = np.arange(lookahead + 1)
    indices = starts[:, None] + steps
    observed = indices <= ends[:, None]
    positions = xy[np.minimum(indices, ends[:, None])]
    distance_squared = np.sum((positions - goals[:, None]) ** 2, axis=-1)
    hit = observed & (distance_squared <= goal_radius**2)
    first = np.argmax(hit, axis=1)
    bins = np.where(hit.any(axis=1), (first + bin_width - 1) // bin_width, -1)
    censor = np.minimum(lookahead, ends - starts) // bin_width
    return bins.astype(np.int32), censor.astype(np.int32)
