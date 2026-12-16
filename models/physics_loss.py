import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsInformedDrivingLoss(nn.Module):
    """
    Differentiable Physics & Legal Loss for Vision-to-Trajectory Planning.
    Input trajectories are in the ego-vehicle frame: shape (B, T, 2) where
    x is forward (longitudinal) and y is lateral.
    """

    def __init__(
        self,
        dt: float = 0.1,
        wheelbase: float = 2.7,
        max_steer_rad: float = 0.6,
        gravity: float = 9.81,
        w_imit: float = 1.0,
        w_speed: float = 2.0,
        w_friction: float = 2.5,
        w_kinematic: float = 1.5,
        w_jerk: float = 1e-3,
    ):
        super().__init__()
        self.dt = dt
        self.wheelbase = wheelbase
        self.max_curvature = torch.tan(torch.tensor(max_steer_rad)) / wheelbase
        self.gravity = gravity

        self.w_imit = w_imit
        self.w_speed = w_speed
        self.w_friction = w_friction
        self.w_kinematic = w_kinematic
        self.w_jerk = w_jerk

    def forward(
        self,
        pred_traj: torch.Tensor,
        target_traj: torch.Tensor,
        speed_limit: torch.Tensor,
        friction_coeff: torch.Tensor,
    ):
        """
        Args:
            pred_traj: (B, T, 2) predicted waypoints
            target_traj: (B, T, 2) ground-truth expert waypoints
            speed_limit: (B,) legal speed limit in m/s
            friction_coeff: (B,) road friction mu (e.g. 0.35 to 1.0)
        """
        B, T, _ = pred_traj.shape
        device = pred_traj.device

        # 1. Imitation Loss (human spatial intuition)
        loss_imit = F.smooth_l1_loss(pred_traj, target_traj)

        # Prepend ego origin (0, 0) to compute step displacements & velocities
        origin = torch.zeros((B, 1, 2), device=device, dtype=pred_traj.dtype)
        pts = torch.cat([origin, pred_traj], dim=1)          # (B, T+1, 2)

        vel = (pts[:, 1:] - pts[:, :-1]) / self.dt           # (B, T, 2)
        speed = torch.norm(vel, dim=-1)                      # (B, T)

        # 2. Hard Legal Speed Limit Violation Loss
        v_max = speed_limit.unsqueeze(1)                     # (B, 1)
        speed_excess = F.relu(speed - v_max)
        loss_speed = torch.mean(speed_excess ** 2)

        # 3. Tire Friction / Skid Envelope Loss (||a_total|| <= mu * g)
        acc = (vel[:, 1:] - vel[:, :-1]) / self.dt           # (B, T-1, 2)
        total_accel = torch.norm(acc, dim=-1)                # (B, T-1)
        max_grip_accel = (friction_coeff * self.gravity).unsqueeze(1)
        # Apply a 0.85 safety derating factor so the model leaves a margin
        grip_excess = F.relu(total_accel - 0.85 * max_grip_accel)
        loss_friction = torch.mean(grip_excess ** 2)

        # 4. Kinematic Bicycle Turning Curvature Loss
        # Curvature kappa = |vx * ay - vy * ax| / (v^3 + eps)
        vx, vy = vel[:, :-1, 0], vel[:, :-1, 1]
        ax, ay = acc[:, :, 0], acc[:, :, 1]
        v_cubed = (speed[:, :-1] ** 3) + 1e-4
        curvature = torch.abs(vx * ay - vy * ax) / v_cubed
        curv_excess = F.relu(curvature - self.max_curvature.to(device))
        loss_kinematic = torch.mean(curv_excess ** 2)

        # 5. Comfort / Jerk Smoothness Loss
        jerk = (acc[:, 1:] - acc[:, :-1]) / self.dt          # (B, T-2, 2)
        loss_jerk = torch.mean(torch.sum(jerk ** 2, dim=-1))

        total_loss = (
            self.w_imit * loss_imit
            + self.w_speed * loss_speed
            + self.w_friction * loss_friction
            + self.w_kinematic * loss_kinematic
            + self.w_jerk * loss_jerk
        )

        metrics = {
            "loss_total": total_loss.item(),
            "loss_imit": loss_imit.item(),
            "loss_speed": loss_speed.item(),
            "loss_friction": loss_friction.item(),
            "loss_kinematic": loss_kinematic.item(),
            "loss_jerk": loss_jerk.item(),
        }
        return total_loss, metrics