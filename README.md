# Distributional TRL vs. TRL on AntMaze Giant

This experiment uses the full-observation, multi-goal OGBench task
`antmaze-giant-navigate-v0` and the upstream TRL implementation at
[`adfec6f`](https://github.com/aoberai/trl/commit/adfec6f2493146bca268f08feaf571765534cc03).
Each method trains once per seed through 400,000 optimizer updates. Both save
checkpoints and evaluate all five goals at **100k, 200k and 400k**. The defaults
are seeds 0, 1 and 2 and 15 episodes per goal, with paired environment resets.
The baseline uses the original `agents/trl.py`. Both methods use the same
full state inputs, 512×3 hidden layers, batch size 1024 and TRL RPG actor.
The shared RPG settings come from the upstream AntMaze Large recipe, adapted
to the requested non-oracle Giant task.

## Run

Use Python 3.11. For a Linux CUDA 12 machine, install the experiment
dependencies and the JAX GPU plugin:

```bash
python -m pip install -r requirements-experiment.txt 'jax[cuda12]==0.6.0'
python -c 'import jax; print(jax.devices())'
```

For CPU smoke testing, install just `requirements-experiment.txt`. To run
with local data, place the official
`antmaze-giant-navigate-v0.npz` and `antmaze-giant-navigate-v0-val.npz` in the
same directory. The upstream [OGBench loader](https://github.com/seohongpark/ogbench)
downloads both files if `--dataset-dir` is omitted. With a restricted package
network, point pip at your package mirror or wheelhouse.

```bash
python run_antmaze.py --dataset-dir /path/to/ogbench-data --seeds 0 1 2
```

Run the same command with `--dry-run` to inspect the exact flags. Use
`--method trl` or `--method distributional_trl` to schedule methods separately.
Use the same `--output` for both and run the command with `--summary-only` to
combine their results. Completed runs are reused. An interrupted seed starts
a fresh attempt. Training and evaluation use local CSV logging without W&B.

```bash
python -m unittest discover -s tests -v
python run_antmaze.py --smoke --dataset-dir /path/to/ogbench-data
```

The smoke profile uses one seed, three updates and one rollout per goal at
each update. It verifies integration with the real environment and data.
The standard experiment writes checkpoints and detailed logs under
`exp/antmaze-giant-navigate-v0/mrl/`, plus three comparison files:

- `per_seed.csv` gives success percentages for every goal, method, seed and step.
- `summary.csv` gives mean success and standard error across seeds, including the equally weighted five-goal mean.
- `paired_delta.csv` gives Distributional TRL minus TRL in percentage points for matched seeds.

## What the distributional agent trains

- **Observed short prefixes.** Select local goals from a fixed bank using the
  start coordinates, independently of whether the queried trajectory reaches
  the goal. The label is the first observed arrival within the OGBench
  0.5-unit XY radius. A prefix with no observed hit contributes
  `-log P(T > observed_steps)`. The lookahead is 128 steps, so absence of
  a hit within the prefix gives a censored observation of the 1000-step
  prediction horizon. The model and actor receive full 29-dimensional states.
- **Transitive route targets.** Sample a future goal and an interior waypoint
  from the same logged trajectory. Evaluate the two child distributions using
  the target critic and the logged action at each segment start. Compose them
  by truncated convolution, with overflow as a separate atom. Fit the
  waypoint-conditioned output with categorical cross-entropy. The direct output
  learns from the same soft label with TRL-style expectile weights on discounted
  scores so the shared RPG actor can act on the final goal alone.
- **Time support.** Zero steps and 4-step buckets through 1000 steps, plus
  overflow. Positive observed times are rounded up to the next bucket. The
  categorical critic uses the bucket endpoints for the discounted mean.
  Recursive convolution propagates rounding as well as estimation error.

The first 5,000 updates train on observed prefixes, then the split loss
ramps in over 5,000 updates. Both critic losses use categorical supervision.
For continuous AntMaze, this implementation composes through the logged
waypoint observation as a proxy for the state at which the goal region is
first reached. The same-trajectory proposal and direct-head fit are
approximations to explicit route planning and execution. The experiment
measures their effect on goal-reaching success.

## Upstream TRL README

<div align="center">

<div id="user-content-toc" style="margin-bottom: 50px">
  <ul align="center" style="list-style: none;">
    <summary>
      <h1>Transitive RL</h1>
      <h2>:    Value Learning via Divide and Conquer</h3>
      <br>
      <h2><a href="https://arxiv.org/abs/2510.22512">Paper</a> &emsp;</h2>
    </summary>
  </ul>
</div>

</div>

![teaser](assets/teaser.png)





## Installation

TRL requires Python 3.9+ and is based on JAX. The main dependencies are
`jax >= 0.4.26`, `ogbench == 1.2.0`, and `gymnasium == 0.29.1`.
To install the full dependencies, simply run:
```bash
pip install -r requirements.txt
```




## Usage

The main implementation of TRL is in [agents/trl.py](agents/trl.py),
and our implementations of baselines (GCIQL, GCFBC, QRL, CRL)
can also be found in the same directory.

Tuned hyperparameters for each environment and agent are provided in the paper.
Complete list of TRL commands here: [hyperparameters.sh](hyperparameters.sh)

```bash

# TRL

python main.py \
    --env_name=scene-play-oraclerep-v0 \
    --agent=agents/trl.py \
    --agent.lam=1.0 \
    --agent.expectile=0.7 \
    --agent.oracle_distill=True \
    --agent.pe_type=rpg \
    --agent.rpg.alpha=1 \
    --agent.actor_hidden_dims="(512, 512, 512)" \
    --agent.value_hidden_dims="(512, 512, 512)" \
    --agent.dataset.actor_geom_sample=False \
    --agent.dataset.actor_p_trajgoal=1.0 \
    --agent.dataset.actor_p_randomgoal=0.0 \
    --agent.dataset.value_geom_sample=True


# GCIQL

python main.py \
    --env_name=scene-play-oraclerep-v0 \
    --agent=agents/gciql.py \
    --agent.alpha=1.0 \
    --agent.actor_hidden_dims="(512, 512, 512)" \
    --agent.value_hidden_dims="(512, 512, 512)" \
    --agent.dataset.actor_geom_sample=False \
    --agent.dataset.actor_p_trajgoal=1.0 \
    --agent.dataset.actor_p_randomgoal=0.0 \
    --agent.dataset.value_geom_sample=True

# CRL

python main.py \
    --env_name=scene-play-oraclerep-v0 \
    --agent=agents/crl.py \
    --agent.alpha=3.0 \
    --agent.actor_hidden_dims="(512, 512, 512)" \
    --agent.value_hidden_dims="(512, 512, 512)" \
    --agent.dataset.actor_geom_sample=False \
    --agent.dataset.actor_p_trajgoal=1.0 \
    --agent.dataset.actor_p_randomgoal=0.0 \
    --agent.dataset.value_geom_sample=True

# GCFBC

python main.py \
    --env_name=scene-play-oraclerep-v0 \
    --agent=agents/gcfbc.py \
    --agent.actor_hidden_dims="(512, 512, 512)"

```



![1b](assets/1b.png)

## Using large datasets (from [Horizon Reduction Makes RL Scalable](https://github.com/seohongpark/horizon-reduction/tree/master))

The paper uses 1B-sized datasets for the OGBench environments.
Since the original datasets are too large to be hosted, we provide 100M-sized datasets (1/10 of the original size),
which we found to be sufficient for most of the tasks.
These datasets can be downloaded with the following commands (see [this section of the OGBench repository](https://github.com/seohongpark/ogbench?tab=readme-ov-file#additional-features) for more diverse 100M-sized datasets available):
```bash
# cube-octuple-play-100m (100 datasets * 1000 length-1000 trajectories).
wget -r -np -nH --cut-dirs=2 -A "*.npz" https://rail.eecs.berkeley.edu/datasets/ogbench/cube-octuple-play-100m-v0/
# puzzle-4x5-play-100m (100 datasets * 1000 length-1000 trajectories).
wget -r -np -nH --cut-dirs=2 -A "*.npz" https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x5-play-100m-v0/
# puzzle-4x6-play-100m (100 datasets * 1000 length-1000 trajectories).
wget -r -np -nH --cut-dirs=2 -A "*.npz" https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x6-play-100m-v0/
# humanoidmaze-giant-navigate-100m (25 datasets * 1000 length-4000 trajectories).
wget -r -np -nH --cut-dirs=2 -A "*.npz" https://rail.eecs.berkeley.edu/datasets/ogbench/humanoidmaze-giant-navigate-100m-v0/
```

To use the full 1B-sized datasets, you need to generate them manually.
Generating a 1B-sized dataset requires 1000-1500 CPU hours and 279-551GB of disk space.
To generate datasets, run the commands below.

> [!NOTE]
> To generate datasets for `humanoidmaze-giant`, you first need to download the expert policy and add the `ogbench/impls` directory to `PYTHONPATH` (as stated below).
 
<details>
<summary><b>Click to expand the full list of commands</b></summary>

```bash
# You may parallelize the commands below. Each command takes 1-1.5 hours to finish.

git clone git@github.com:seohongpark/ogbench.git
cd ogbench

# cube-octuple-play-1b (1000 datasets * 1000 length-1000 trajectories).
for i in $(seq -w 0 999); do
    python data_gen_scripts/generate_manipspace.py --seed=$i --env_name=cube-octuple-v0 --save_path=<YOUR_DATA_DIRECTORY>/cube-octuple-play-1b-v0/cube-octuple-play-v0-$i.npz --num_episodes=1000 --max_episode_steps=1001 --dataset_type=play;
done

# puzzle-4x5-play-1b (1000 datasets * 1000 length-1000 trajectories).
for i in $(seq -w 0 999); do
    python data_gen_scripts/generate_manipspace.py --seed=$i --env_name=puzzle-4x5-v0 --save_path=<YOUR_DATA_DIRECTORY>/puzzle-4x5-play-1b-v0/puzzle-4x5-play-v0-$i.npz --num_episodes=1000 --max_episode_steps=1001 --dataset_type=play;
done

# puzzle-4x6-play-1b (1000 datasets * 1000 length-1000 trajectories).
for i in $(seq -w 0 999); do
    python data_gen_scripts/generate_manipspace.py --seed=$i --env_name=puzzle-4x6-v0 --save_path=<YOUR_DATA_DIRECTORY>/puzzle-4x6-play-1b-v0/puzzle-4x6-play-v0-$i.npz --num_episodes=1000 --max_episode_steps=1001 --dataset_type=play;
done

# humanoidmaze-giant-navigate-1b (250 datasets * 1000 length-4000 trajectories).
# (1) Download the expert policies from the OGBench repository.
wget https://rail.eecs.berkeley.edu/datasets/ogbench/experts.tar.gz
tar xf experts.tar.gz && rm experts.tar.gz
# (2) Add the `impls` directory to PYTHONPATH.
export PYTHONPATH="impls:${PYTHONPATH}"  
# (3) Generate datasets.
for i in $(seq -w 0 249); do
    python data_gen_scripts/generate_locomaze.py --seed=$i --env_name=humanoidmaze-giant-v0 --save_path=<YOUR_DATA_DIRECTORY>/humanoidmaze-giant-navigate-1b-v0/humanoidmaze-giant-navigate-v0-$i.npz --num_episodes=1000 --max_episode_steps=4001 --dataset_type=navigate --restore_path=<YOUR_EXPERT_DIRECTORY>/humanoid --restore_epoch=40000000;
done
```

</details>


![trl](assets/trl.gif)


## Acknowledgments

This codebase is built on top of reference implementations from [Horizon Reduction Makes RL Scalable](https://github.com/seohongpark/horizon-reduction/tree/master).
