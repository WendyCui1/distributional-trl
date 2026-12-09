"""AntMaze sampling for observed short arrivals and logged waypoint splits."""

import numpy as np
from scipy.spatial import cKDTree

from utils.datasets import GCDataset
from utils.distributional import arrival_labels


class DistributionalTRLDataset(GCDataset):
    def __post_init__(self):
        super().__post_init__()
        observations = self.dataset["observations"]
        if observations.ndim != 2 or observations.shape[-1] != 29:
            raise ValueError("The Distributional TRL sampler expects state-based AntMaze.")
        lookahead = self.config["arrival_lookahead"]
        if not 0 < lookahead <= self.config["arrival_horizon"]:
            raise ValueError("arrival_lookahead must be within the prediction horizon.")

        # A fixed goal bank gives local candidate goals without selecting on the
        # queried trajectory's future or requiring that it reaches the goal.
        self.goal_rng = np.random.default_rng(2026)
        self.goal_indices = self.goal_rng.choice(
            self.dataset.valid_idxs,
            size=min(65536, len(self.dataset.valid_idxs)),
            replace=False,
        )
        self.xy = np.ascontiguousarray(observations[:, :2])
        self.goal_tree = cKDTree(self.xy[self.goal_indices])

    def sample(self, batch_size, idxs=None, evaluation=False):
        if idxs is None:
            idxs = self.dataset.get_random_idxs(batch_size)
        batch = super().sample(batch_size, idxs, evaluation)
        neighbors = min(64, len(self.goal_indices))
        _, nearest = self.goal_tree.query(
            self.xy[idxs], k=np.arange(1, neighbors + 1)
        )
        # Half of the goal draws emphasize very local targets, and the other
        # half keeps wider local goals and failures in the supervision.
        ranks = self.goal_rng.integers(
            0, np.where(self.goal_rng.random(batch_size) < 0.5, min(8, neighbors), neighbors)
        )
        goal_indices = self.goal_indices[nearest[np.arange(batch_size), ranks]]
        end_indices = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        goal_xy = self.xy[goal_indices]
        hits, censoring = arrival_labels(
            self.xy, idxs, end_indices, goal_xy,
            self.config["arrival_lookahead"], self.config["arrival_bin_width"],
            self.config["arrival_radius"],
        )
        batch.update(
            arrival_goals=self.get_observations(goal_indices),
            arrival_hit_bins=hits,
            arrival_censor_bins=censoring,
        )
        return batch
