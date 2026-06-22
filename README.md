# uppaal-gym

[Gymnasium](https://gymnasium.farama.org/) environments for classic UPPAAL hybrid-system benchmark models. Designed for research at the intersection of reinforcement learning and formal methods.

## Installation

```bash
pip install uppaal-gym
```

Or from source:

```bash
git clone https://github.com/andreashhpetersen/uppaal-gym
cd uppaal-gym
pip install -e .
```

## Environments

All environments follow the standard [Gymnasium API](https://gymnasium.farama.org/api/env/) and are registered automatically on `import uppaal_gym`.

| ID | Observation | Actions | Termination |
|----|------------|---------|-------------|
| `BouncingBall-v0` | position, velocity (2D continuous) | 0: do nothing, 1: hit ball | Ball stops (low position and velocity) |
| `CruiseControl-v0` | ego velocity, front velocity, distance (3D continuous) | 0: decelerate, 1: accelerate, 2: neutral | Collision (distance ≤ 0) |
| `DCDCBoostConverter-v0` | inductor current, capacitor voltage, resistance (3D continuous) | 0: switch off, 1: switch on | Safety constraint violated |
| `OilPump-v0` | cycle time, oil volume, pump status, latency (4D continuous) | 0: pump off, 1: pump on | Oil volume outside [4.9, 25.1] |
| `RandomWalk-v0` | position, time (2D continuous) | 0: slow, 1: fast | Goal reached (x ≥ 1) or timeout (t ≥ 1) |
| `Spiral-v0` | agent position, destination position (4D continuous) | 0: move outward, 1: move inward, 2: stay course | Rock collision or destination reached |

> `PasswordGuessing-v0` is also registered but requires `words` and `options` arguments — instantiate it directly via `PasswordEnv(words, options)`.

### Environment details

**BouncingBall-v0** — A ball bounces under gravity. The agent can hit the ball to add velocity. The episode ends when the ball loses enough energy to stop. The agent is penalised for hitting (`-1`) and heavily for termination (`-1000`).

**CruiseControl-v0** — An ego vehicle follows a front vehicle with stochastic acceleration. The agent controls ego acceleration to maintain a safe following distance. Reward is `-distance` each step; collision gives `-10000`.

**DCDCBoostConverter-v0** — A DC-DC boost converter must keep inductor current `x1` ∈ [0, 4] A and capacitor voltage `x2` ∈ [14.5, 15.5] V despite a randomly fluctuating load resistance. Reward is negative distance from target values `(x1_ref=0.35, x2_ref=15)`.

**OilPump-v0** — An oil pump refills a tank consumed at varying rates over a 20-second cycle. The pump has a 2-second switching latency. The agent must keep oil volume within [4.9, 25.1].

**RandomWalk-v0** — A 2D random walk where the agent must reach `x = 1` before `t = 1`. Fast moves cost more (`-3`) but advance position more; slow moves cost less (`-1`). Timeout incurs an extra penalty of `-20`.

**Spiral-v0** — An agent moves on a spiral trajectory in 2D space and must reach a randomly generated destination while avoiding five fixed obstacles (rocks). Actions adjust the radius of the spiral.

## Usage

```python
import gymnasium as gym
import uppaal_gym  # registers all environments

env = gym.make("BouncingBall-v0")
obs, info = env.reset(seed=42)

for _ in range(200):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

All environments expose two additional methods beyond the standard Gymnasium API:

```python
# Check which actions are safe in a given state
safe_actions = env.allowed_actions(obs)

# Compute a transition without updating internal state (useful for planning)
next_state, reward, terminated = env.step_from(obs, action)
```

## UPPAAL Models

The original UPPAAL model files (`.xml`) for each environment are included in the [`models/`](models/) directory. UPPAAL is available at [uppaal.org](https://uppaal.org/).

## Citation

If you use `uppaal-gym` in your research, please cite:

```bibtex
@software{hoeeg-petersen_uppaal_gym_2026,
  author    = {Høeg-Petersen, Andreas Holck},
  title     = {uppaal-gym: Gymnasium Environments for UPPAAL Hybrid-System Benchmarks},
  year      = {2026},
  url       = {https://github.com/andreashhpetersen/uppaal-gym},
  version   = {1.0.0},
}
```

A Zenodo DOI will be added here after the first tagged release. To register: go to [zenodo.org](https://zenodo.org), sign in with GitHub, enable the repository, then create a GitHub release tagged `v1.0.0`. Zenodo mints a DOI automatically and the BibTeX above will update with it.

## License

MIT — see [LICENSE](LICENSE).
