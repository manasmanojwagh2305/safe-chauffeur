import torch
import numpy as np
from envs.solo_sandbox import SoloPhysicsSandbox
from models.physics_loss import PhysicsInformedDrivingLoss


def verify_sandbox():
    print("--- 1. Verifying SoloPhysicsSandbox ---")
    env = SoloPhysicsSandbox({"num_scenarios": 10})

    seen_conditions = set()
    for ep in range(6):
        obs, info = env.reset(seed=42 + ep)
        seen_conditions.add(info["surface_condition"])

        assert "image" in obs, "Missing 'image' key in observation dict!"

        # Step 15 frames forward with gentle throttle
        for _ in range(15):
            action = np.array([0.0, 0.3], dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        print(
            f"Episode {ep+1} | Seed: {42+ep} | "
            f"Condition: {info['surface_condition']:<11} | "
            f"Friction: {info['friction_coeff']:.2f} | "
            f"Limit: {info['speed_limit']:.1f} m/s | "
            f"Img Shape: {obs['image'].shape} ({obs['image'].dtype})"
        )

    env.close()
    print(f"Sandbox passed! Observed conditions: {seen_conditions}\n")


def verify_physics_loss():
    print("--- 2. Verifying PhysicsInformedDrivingLoss ---")
    criterion = PhysicsInformedDrivingLoss(dt=0.1)

    B, T = 4, 20
    t = torch.linspace(0.1, 2.0, T).unsqueeze(0).repeat(B, 1)

    # Ground-truth smooth straight cruise at 8.0 m/s
    target_traj = torch.zeros((B, T, 2))
    target_traj[:, :, 0] = 8.0 * t

    # Scenario context: icy road (mu = 0.35, speed limit = 10.0 m/s)
    speed_limit = torch.full((B,), 10.0)
    friction_coeff = torch.full((B,), 0.35)

    # Case A: Legal, smooth trajectory (8.5 m/s) -> physics penalties should be ~0
    safe_pred = torch.zeros((B, T, 2), requires_grad=True)
    with torch.no_grad():
        safe_pred[:, :, 0] = 8.5 * t
    loss_safe, metrics_safe = criterion(safe_pred, target_traj, speed_limit, friction_coeff)
    print("Case A (Safe Trajectory on Ice):", {k: round(v, 4) for k, v in metrics_safe.items()})

    # Case B: Illegal speeding (22 m/s) + sharp swerve -> high speed/friction/kinematic penalties
    reckless_pred = torch.zeros((B, T, 2), requires_grad=True)
    with torch.no_grad():
        reckless_pred[:, :, 0] = 22.0 * t
        reckless_pred[:, :, 1] = 4.0 * torch.sin(3.0 * t)
    loss_reckless, metrics_reckless = criterion(reckless_pred, target_traj, speed_limit, friction_coeff)
    print("Case B (Reckless Trajectory on Ice):", {k: round(v, 4) for k, v in metrics_reckless.items()})

    # Verify backpropagation
    loss_reckless.backward()
    assert reckless_pred.grad is not None, "Gradients did not flow back to predicted trajectory!"
    assert not torch.isnan(reckless_pred.grad).any(), "NaN detected in physics loss gradients!"
    assert metrics_reckless["loss_speed"] > 0.0, "Speed limit penalty failed to trigger!"
    assert metrics_reckless["loss_friction"] > 0.0, "Tire friction/skid penalty failed to trigger!"

    print(f"Gradients verified! Grad norm: {reckless_pred.grad.norm().item():.4f}\n")


if __name__ == "__main__":
    verify_sandbox()
    verify_physics_loss()
    print("All Part 1 foundation checks passed!")