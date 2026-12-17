from copy import deepcopy

from isaaclab.utils import configclass

from .teacher_env_cfg import DeeproboticsM20RoughTeacherEnvCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg

from rl_training.tasks.manager_based.locomotion.velocity import mdp

@configclass
class DeeproboticsM20StairTeacherEnvCfg(
    DeeproboticsM20RoughTeacherEnvCfg
):
    """M20 privileged teacher for stair-specific locomotion training."""

    def __post_init__(self):
        super().__post_init__()

        # ==================================================
        # 1. Stair terrain configuration
        # ==================================================

        terrain = self.scene.terrain

        terrain.terrain_generator = deepcopy(
            terrain.terrain_generator
        )

        generator = terrain.terrain_generator

        # 50% pyramid stairs + 50% inverted pyramid stairs.
        for name, cfg in generator.sub_terrains.items():
            if name in ("pyramid_stairs", "pyramid_stairs_inv"):
                cfg.proportion = 0.5
            else:
                cfg.proportion = 0.0

        # Configure both types of stairs.
        for name in ("pyramid_stairs", "pyramid_stairs_inv"):
            stairs = generator.sub_terrains[name]

            stairs.step_height_range = (0.05, 0.10)
            stairs.step_width = 0.30
            stairs.platform_width = 3.0
            stairs.border_width = 1.0

        # Preserve the original automatic terrain curriculum.
        generator.curriculum = True
        generator.difficulty_range = (0.0, 1.0)

        terrain.max_init_terrain_level = 2

        # ==================================================
        # 2. Forward velocity commands
        # ==================================================

        cmd = self.commands.base_velocity

        cmd.heading_command = False
        cmd.rel_heading_envs = 0.0
        cmd.rel_standing_envs = 0.0

        # Disable special-case command sampling.
        cmd.rel_zero_vel_envs = 0.0
        cmd.rel_only_lin_x_envs = 0.0
        cmd.rel_only_lin_y_envs = 0.0
        cmd.rel_only_ang_z_envs = 0.0

        # Maintain forward motion throughout the episode.
        cmd.resampling_time_range = (20.0, 20.0)

        cmd.ranges.lin_vel_x = (0.3, 0.5)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (0.0, 0.0)

        # ==================================================
        # 3. Robot reset configuration
        # ==================================================

        reset = self.events.randomize_reset_base.params

        reset["pose_range"] = {
            "x": (-0.10, 0.10),
            "y": (-0.10, 0.10),
            "z": (0.0, 0.0),
            "roll": (-0.03, 0.03),
            "pitch": (-0.03, 0.03),
            "yaw": (-0.05, 0.05),
        }

        reset["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }

        # ==================================================
        # 4. Disable external disturbances for initial training
        # ==================================================

        self.events.randomize_push_robot = None
        self.events.randomize_apply_external_force_torque = None

@configclass
class DeeproboticsM20StairClearanceTeacherEnvCfg(
    DeeproboticsM20StairTeacherEnvCfg
):
    """M20 stair teacher with terrain-adaptive wheel clearance reward."""

    def __post_init__(self):
        super().__post_init__()

        # Terrain-adaptive wheel clearance reward.
        self.rewards.terrain_adaptive_wheel_clearance = RewTerm(
            func=mdp.terrain_adaptive_wheel_clearance,
            weight=3.0,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=".*_wheel",
                ),
                "sensor_cfg": SceneEntityCfg(
                    "height_scanner"
                ),
                "wheel_radius": 0.09,
                "clearance_margin": 0.02,
                "min_step_height": 0.03,
                "max_lift_height": 0.15,
                "lookahead_min": 0.10,
                "lookahead_max": 0.30,
                "lateral_half_width": 0.10,
                "support_back": 0.15,
                "std": 0.08,
                "min_forward_cmd": 0.20,
            },
        )

@configclass
class DeeproboticsM20StairClearanceV2TeacherEnvCfg(
    DeeproboticsM20StairClearanceTeacherEnvCfg
):
    def __post_init__(self):
        super().__post_init__()

        # ==================================================
        # 1. Extend stair height range
        # ==================================================

        generator = self.scene.terrain.terrain_generator

        for name in (
            "pyramid_stairs",
            "pyramid_stairs_inv",
        ):
            stairs = generator.sub_terrains[name]

            stairs.step_height_range = (0.05, 0.23)

            stairs.step_width = 0.30

        self.scene.terrain.max_init_terrain_level = 2

        # ==================================================
        # 2. Extend forward velocity range
        # ==================================================

        cmd = self.commands.base_velocity

        cmd.ranges.lin_vel_x = (0.3, 1.2)

        cmd.ranges.lin_vel_y = (0.0, 0.0)

        cmd.ranges.ang_vel_z = (0.0, 0.0)

        # ==================================================
        # 3. Adapt clearance reward to higher stairs
        # ==================================================

        params = self.rewards.terrain_adaptive_wheel_clearance.params

        params["max_lift_height"] = 0.25

        params["lookahead_max"] = 0.30

        params["std"] = 0.08

@configclass
class DeeproboticsM20StairClearanceV3TeacherEnvCfg(
    DeeproboticsM20StairClearanceV2TeacherEnvCfg
):
    """V3: Predictive terrain-adaptive joint penalties."""

    def __post_init__(self):
        super().__post_init__()

        clearance_params = (
            self.rewards.terrain_adaptive_wheel_clearance.params
        )

        # Only modify hip-y and knee position penalties.
        for term in (
            self.rewards.hipy_joint_pos_penalty,
            self.rewards.knee_joint_pos_penalty,
        ):

            term.func = mdp.terrain_adaptive_joint_pos_penalty

            params = term.params

            # Remove the original absolute terrain-height gate.
            params.pop("terrain_height_threshold", None)
            params.pop("high_terrain_penalty_scale", None)

            # Use the large terrain scanner.
            params["sensor_cfg"] = deepcopy(
                clearance_params["sensor_cfg"]
            )

            params["wheel_cfg"] = deepcopy(
                clearance_params["asset_cfg"]
            )

            # Keep terrain detection consistent with clearance.
            for key in (
                "min_step_height",
                "lookahead_min",
                "lookahead_max",
                "lateral_half_width",
                "support_back",
                "min_forward_cmd",
            ):
                params[key] = clearance_params[key]

            # Retain 20% of the corresponding joint penalty
            # when an upcoming ascending or descending step is detected.
            params["stair_penalty_scale"] = 0.20
            # Predictive stair detection.
            params["detect_descending"] = True

            # Optional original M20 body-height gate.
            params["use_original_height_gate"] = False

            params["base_sensor_cfg"] = SceneEntityCfg(
                "height_scanner_base"
            )

            params["terrain_height_threshold"] = 0.06

            params["high_terrain_penalty_scale"] = 0.1