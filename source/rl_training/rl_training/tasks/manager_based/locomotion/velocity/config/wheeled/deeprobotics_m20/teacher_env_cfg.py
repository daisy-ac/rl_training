from copy import deepcopy

from isaaclab.utils import configclass

from .rough_env_cfg import DeeproboticsM20RoughEnvCfg


@configclass
class DeeproboticsM20RoughTeacherEnvCfg(DeeproboticsM20RoughEnvCfg):
    """M20 rough terrain policy with privileged height observations for the actor."""

    def __post_init__(self):
        super().__post_init__()

        self.observations.policy.height_scan = deepcopy(self.observations.critic.height_scan)
        # The rough parent only prunes zero-weight terms for its own task.
        self.disable_zero_weight_rewards()
