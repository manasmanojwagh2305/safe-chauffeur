import os
import numpy as np
import torch
from metadrive.policy.idm_policy import IDMPolicy
from envs.solo_sandbox import SoloPhysicsSandbox


def world_to_ego(origin_pos: np.ndarray, heading_theta: float, future_world_pts: np.ndarray) -> np.ndarray:
    """Projects world (x, y) waypoints into the ego vehicle's local frame (x_forward, y_left)."""
    delta = future_world_pts - origin_pos[None, :]
    cos_t = np.cos(heading_theta)
    sin_t = np.sin(heading_theta)
    x_ego = delta[:, 0] * cos_t + delta[:, 1] * sin_t
    y_ego = -delta[:, 0] * sin_t + delta[:, 1] * cos_t
    return np.stack([x_ego, y_ego], axis=-1).astype(np.float32)


def is_smooth_and_legal(traj: np.ndarray, speed_limit: float, dt: float = 0.1, max_jerk: float = 15.0) -> bool:
    """Veteran chauffeur filter: rejects trajectories that speed or exhibit harsh jerk."""
    pts = np.vstack([np.zeros((1, 2), dtype=np.float32), traj])
    vel = np.diff(pts, axis=0) / dt
    speeds = np.linalg.norm(vel, axis=1)
    if np.max(speeds) > speed_limit * 1.02:
        return False

    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    if np.max(np.linalg.norm(jerk, axis=1)) > max_jerk:
        return False
    return True


def collect_expert_rollouts(num_episodes: int = 40, horizon: int = 20, save_path: str = "data/part1_solo_expert.pt"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    env = SoloPhysicsSandbox({"num_scenarios": num_episodes, "start_seed": 100})

    all_images, all_states, all_trajs, all_limits, all_frictions = [], [], [], [], []
    rejected_count = 0

    for ep in range(num_episodes):
        obs, info = env.reset(seed=100 + ep)
        expert = IDMPolicy(env.agent, random_seed=100 + ep)

        ep_imgs, ep_pos, ep_headings, ep_speeds = [], [], [], []

        for step in range(400):
            action = np.array(expert.act(), dtype=np.float32)
            # Clip throttle softly when approaching icy/wet speed limits
            if env.agent.speed > info["speed_limit"] * 0.92:
                action[1] = min(action[1], 0.0)

            # Store compressed uint8 frames to keep memory footprint compact
            img_uint8 = np.clip(obs["image"] * 255.0, 0, 255).astype(np.uint8)
            ep_imgs.append(img_uint8)
            ep_pos.append(np.array(env.agent.position[:2], dtype=np.float32))
            ep_headings.append(float(env.agent.heading_theta))
            ep_speeds.append(float(env.agent.speed))

            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        # Extract valid (obs_t -> next `horizon` waypoints) pairs
        num_steps = len(ep_imgs)
        for t in range(num_steps - horizon):
            future_world = np.array(ep_pos[t + 1 : t + 1 + horizon], dtype=np.float32)
            ego_traj = world_to_ego(ep_pos[t], ep_headings[t], future_world)

            if not is_smooth_and_legal(ego_traj, info["speed_limit"]):
                rejected_count += 1
                continue

            all_images.append(ep_imgs[t])
            all_states.append([ep_speeds[t], info["speed_limit"]])
            all_trajs.append(ego_traj)
            all_limits.append(info["speed_limit"])
            all_frictions.append(info["friction_coeff"])

        if (ep + 1) % 10 == 0:
            print(f"Collected {ep + 1}/{num_episodes} episodes | Valid samples: {len(all_trajs)}")

    env.close()

    dataset = {
        "images": torch.tensor(np.array(all_images), dtype=torch.uint8),          # (N, 84, 84, 3, 3)
        "states": torch.tensor(np.array(all_states), dtype=torch.float32),       # (N, 2)
        "trajs": torch.tensor(np.array(all_trajs), dtype=torch.float32),         # (N, 20, 2)
        "speed_limits": torch.tensor(np.array(all_limits), dtype=torch.float32), # (N,)
        "frictions": torch.tensor(np.array(all_frictions), dtype=torch.float32), # (N,)
    }
    torch.save(dataset, save_path)
    print(f"\nSaved {len(all_trajs)} curated samples to {save_path} (filtered out {rejected_count} jerky/speeding frames).")


if __name__ == "__main__":
    collect_expert_rollouts(num_episodes=40)