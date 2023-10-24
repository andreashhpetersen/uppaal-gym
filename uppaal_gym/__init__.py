from gymnasium.envs.registration import register
from .envs import *


register(
    id='BouncingBall-v0',
    entry_point='uppaal_gym.envs:BouncingBallEnv',
    max_episode_steps=None,
)

register(
    id='RandomWalk-v0',
    entry_point='uppaal_gym.envs:RandomWalkEnv',
    max_episode_steps=None,
)

register(
    id='CruiseControl-v0',
    entry_point='uppaal_gym.envs:CruiseControlEnv',
    max_episode_steps=None,
)

register(
    id='DCDCBoostConverter-v0',
    entry_point='uppaal_gym.envs:DCDCBoostConverterEnv',
    max_episode_steps=None,
)

register(
    id='OilPump-v0',
    entry_point='uppaal_gym.envs:OilPumpEnv',
    max_episode_steps=None,
)
