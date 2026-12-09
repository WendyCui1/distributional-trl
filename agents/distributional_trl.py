"""Distributional TRL with observed-prefix and waypoint-composition targets."""

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from agents.trl import TRLAgent, get_config as trl_config
from utils.distributional import (
    categorical_cross_entropy,
    observed_arrival_loss,
    truncated_convolution,
)
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import GCActor, GCValue


class ArrivalCritic(nn.Module):
    hidden_dims: tuple
    layer_norm: bool
    num_atoms: int
    discount: float
    bin_width: int

    @nn.compact
    def __call__(
        self, observations, goals, actions, waypoint=None, waypoint_action=None,
        return_logits=False,
    ):
        # The same categorical network scores both direct and waypoint routes.
        route = waypoint is not None
        waypoint = waypoint if route else jnp.zeros_like(observations)
        waypoint_action = waypoint_action if route else jnp.zeros_like(actions)
        mode = jnp.full_like(actions[..., :1], float(route))
        conditioned_goals = jnp.concatenate((goals, waypoint, waypoint_action, mode), axis=-1)
        logits = GCValue(
            hidden_dims=self.hidden_dims, output_dim=self.num_atoms,
            layer_norm=self.layer_norm, num_ensembles=2,
        )(observations, conditioned_goals, actions)
        if return_logits:
            return logits
        discounts = self.discount ** (self.bin_width * jnp.arange(self.num_atoms - 1))
        return jnp.sum(jax.nn.softmax(logits)[..., :-1] * discounts, axis=-1)


class DistributionalTRLAgent(TRLAgent):
    def critic_loss(self, batch, grad_params):
        critic = self.network.select("critic")
        teacher = self.network.select("target_critic")
        observations = batch["observations"]
        actions = batch["actions"]
        goals = batch["value_goals"]
        midpoint = batch["value_midpoint_observations"]
        midpoint_actions = batch["value_midpoint_actions"]
        radius_squared = self.config["arrival_radius"] ** 2

        short_logits = critic(
            observations, batch["arrival_goals"], actions,
            return_logits=True, params=grad_params,
        )
        short_loss = observed_arrival_loss(
            short_logits, batch["arrival_hit_bins"], batch["arrival_censor_bins"]
        ).mean()

        left_logits = teacher(observations, midpoint, actions, return_logits=True)
        right_logits = teacher(midpoint, goals, midpoint_actions, return_logits=True)
        at_midpoint = jnp.sum((observations[..., :2] - midpoint[..., :2]) ** 2, axis=-1)
        at_goal = jnp.sum((midpoint[..., :2] - goals[..., :2]) ** 2, axis=-1)
        delta_zero = jax.nn.one_hot(0, left_logits.shape[-1])
        left = jnp.where(
            at_midpoint[..., None] <= radius_squared,
            delta_zero, jax.nn.softmax(left_logits),
        )
        right = jnp.where(
            at_goal[..., None] <= radius_squared,
            delta_zero, jax.nn.softmax(right_logits),
        )
        target = jax.lax.stop_gradient(truncated_convolution(left, right))

        direct_logits = critic(observations, goals, actions, return_logits=True, params=grad_params)
        route_logits = critic(
            observations, goals, actions, waypoint=midpoint, waypoint_action=midpoint_actions,
            return_logits=True, params=grad_params,
        )
        valid = batch["value_offsets"] > 1
        count = jnp.maximum(valid.sum() * target.shape[0], 1)
        route_loss = jnp.sum(categorical_cross_entropy(route_logits, target) * valid) / count

        # Use the whole target law and apply TRL's in-sample expectile preference
        # to its scalar discounted score when fitting the direct policy critic.
        discounts = self.config["discount"] ** (
            self.config["arrival_bin_width"] * jnp.arange(target.shape[-1] - 1)
        )
        target_score = jnp.sum(target[..., :-1] * discounts, axis=-1)
        direct_score = jnp.sum(jax.nn.softmax(direct_logits)[..., :-1] * discounts, axis=-1)
        expectile = self.config["expectile"]
        weight = jnp.where(target_score >= direct_score, expectile, 1 - expectile)
        direct_loss = jnp.sum(
            categorical_cross_entropy(direct_logits, target) * weight * valid
        ) / count
        mix = self.config["split_weight"] * jnp.clip(
            (self.network.step - self.config["short_warmup"]) / self.config["split_ramp"],
            0.0, 1.0,
        )
        loss = short_loss + mix * (route_loss + direct_loss)
        return loss, {
            "total_loss": loss,
            "short_ce": short_loss,
            "route_ce": route_loss,
            "direct_ce": direct_loss,
            "split_weight": mix,
            "short_hit_rate": jnp.mean(batch["arrival_hit_bins"] >= 0),
            "target_overflow": jnp.sum(target[..., -1] * valid) / count,
            "q_mean": direct_score.mean(),
        }

    @classmethod
    def create(cls, seed, example_batch, config):
        if config["oracle_distill"] or config["pe_type"] != "rpg":
            raise ValueError("This AntMaze Distributional TRL agent requires full observations and the RPG actor.")
        width, horizon = config["arrival_bin_width"], config["arrival_horizon"]
        if width < 1 or horizon < width or horizon % width:
            raise ValueError("arrival_horizon must be a positive multiple of arrival_bin_width.")
        if config["split_ramp"] < 1:
            raise ValueError("split_ramp must be positive.")

        observations = example_batch["observations"]
        goals = example_batch["actor_goals"]
        actions = example_batch["actions"]
        config["action_dim"] = actions.shape[-1]
        critic = ArrivalCritic(
            tuple(config["value_hidden_dims"]), config["layer_norm"],
            horizon // width + 2, config["discount"], width,
        )
        actor = GCActor(
            hidden_dims=config["actor_hidden_dims"], action_dim=config["action_dim"],
            layer_norm=config["layer_norm"], state_dependent_std=False,
            const_std=config["rpg"]["const_std"],
        )
        actor_args = (observations, goals)

        rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
        module = ModuleDict(dict(critic=critic, target_critic=critic.clone(), actor=actor))
        critic_args = (observations, goals, actions)
        params = module.init(
            init_rng, critic=critic_args, target_critic=critic_args, actor=actor_args
        )["params"]
        params = dict(params, modules_target_critic=params["modules_critic"])
        network = TrainState.create(module, params, tx=optax.adam(config["lr"]))
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = trl_config()
    config.update(dict(
        agent_name="distributional_trl",
        pe_type="rpg",
        arrival_horizon=1000,
        arrival_lookahead=128,
        arrival_bin_width=4,
        arrival_radius=0.5,
        short_warmup=5000,
        split_ramp=5000,
        split_weight=1.0,
    ))
    config.dataset.dataset_class = "DistributionalTRLDataset"
    return config
