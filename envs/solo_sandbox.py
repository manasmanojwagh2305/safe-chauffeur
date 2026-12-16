import random
import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera


class SoloPhysicsSandbox(MetaDriveEnv):
    """
    Part 1 Solo Sandbox (MetaDrive 0.4.3 compatible):
    - Zero traffic (pure road geometry, curvature, and surface physics).
    - Domain randomization per episode: tire friction (dry/wet/icy),
      speed limits, and sensor observation noise.
    """

    SURFACE_CONDITIONS = {
        "dry_asphalt": {"friction": 1.0, "speed_limit": 20.0, "noise_std": 0.01},
        "wet_road":    {"friction": 0.65, "speed_limit": 15.0, "noise_std": 0.03},
        "icy_patch":   {"friction": 0.35, "speed_limit": 10.0, "noise_std": 0.05},
    }

    BASE_BULLET_FRICTION = 10.5  # Default Bullet physics tire friction slip

    def __init__(self, config=None):
        default_config = {
            "use_render": False,
            "image_observation": True,
            "traffic_density": 0.0,       # Solo driving: zero traffic
            "random_traffic": False,
            "map": "CrX",                 # Curve -> Roundabout -> Intersection
            "num_scenarios": 50,
            "start_seed": 42,
            "horizon": 1000,
            "sensors": {
                "rgb_camera": (RGBCamera, 84, 84),
            },
            "vehicle_config": {
                "image_source": "rgb_camera",
                "no_wheel_friction": False,
            },
        }
        if config:
            default_config.update(config)
        super().__init__(default_config)

        self.current_condition = "dry_asphalt"
        self.current_friction = 1.0
        self.current_speed_limit = 20.0
        self.noise_std = 0.01

    def reset(self, seed=None):
        # Pick randomized surface condition for this episode
        self.current_condition = random.choice(list(self.SURFACE_CONDITIONS.keys()))
        cond = self.SURFACE_CONDITIONS[self.current_condition]
        self.current_friction = cond["friction"]
        self.current_speed_limit = cond["speed_limit"]
        self.noise_std = cond["noise_std"]

        obs, info = super().reset(seed=seed)

        # Apply tire grip scaling directly to the spawned Bullet vehicle wheels
        self._apply_tire_friction()

        obs = self._inject_sensor_noise(obs)
        info.update(self._get_physics_context())
        return obs, info

    def step(self, actions):
        # Apply slight actuator perturbation to discourage brittle razor-thin maneuvers
        noisy_action = np.clip(
            actions + np.random.normal(0, self.noise_std * 0.5, size=np.shape(actions)),
            -1.0,
            1.0,
        )
        obs, reward, terminated, truncated, info = super().step(noisy_action)
        obs = self._inject_sensor_noise(obs)
        info.update(self._get_physics_context())
        return obs, reward, terminated, truncated, info

    def _apply_tire_friction(self):
        """Scales Bullet wheel friction slip on the ego vehicle."""
        target_slip = self.BASE_BULLET_FRICTION * self.current_friction
        ego = getattr(self, "agent", getattr(self, "vehicle", None))
        if ego is None:
            return
        if hasattr(ego, "wheels"):
            for wheel in ego.wheels:
                wheel.setFrictionSlip(target_slip)
        elif hasattr(ego, "system") and hasattr(ego.system, "getNumWheels"):
            for i in range(ego.system.getNumWheels()):
                ego.system.getWheel(i).setFrictionSlip(target_slip)

    def _inject_sensor_noise(self, obs):
        """Adds realistic visual noise (handles both float32 [0,1] and uint8 [0,255])."""
        if isinstance(obs, dict) and "image" in obs:
            img = obs["image"]
            if np.issubdtype(img.dtype, np.floating):
                noise = np.random.normal(0, self.noise_std, size=img.shape).astype(img.dtype)
                obs["image"] = np.clip(img + noise, 0.0, 1.0)
            else:
                noise = np.random.normal(0, self.noise_std * 255.0, size=img.shape)
                obs["image"] = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return obs

    def _get_physics_context(self):
        """Returns ground-truth physical and legal bounds for PINN loss & safety filter."""
        ego = getattr(self, "agent", getattr(self, "vehicle", None))
        return {
            "surface_condition": self.current_condition,
            "friction_coeff": self.current_friction,
            "speed_limit": self.current_speed_limit,
            "ego_speed": float(ego.speed) if ego else 0.0,
            "ego_heading": float(ego.heading_theta) if ego else 0.0,
        }