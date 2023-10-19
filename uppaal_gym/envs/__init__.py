from gymnasium.envs.registration import register

from .bouncing_ball import BouncingBallEnv
from .random_walk import RandomWalkEnv
from .cruise_control import CruiseControlEnv
from .dcdc_boost import DCDCBoostConverterEnv
from .oil_pump import OilPumpEnv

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
