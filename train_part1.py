import os
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split
from models.vision_encoder import TemporalChauffeurNet
from models.physics_loss import PhysicsInformedDrivingLoss


def train_part1(
    data_path: str = "data/part1_solo_expert.pt",
    save_path: str = "checkpoints/part1_solo_chauffeur.pt",
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 3e-4,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Part 1 Solo Chauffeur on device: {device}")

    raw = torch.load(data_path, weights_only=True)
    dataset = TensorDataset(
        raw["images"],
        raw["states"],
        raw["trajs"],
        raw["speed_limits"],
        raw["frictions"],
    )

    val_size = max(1, int(0.15 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TemporalChauffeurNet(horizon=20, hidden_dim=256).to(device)
    criterion = PhysicsInformedDrivingLoss(dt=0.1, w_jerk=1e-3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_totals = {"total": 0.0, "imit": 0.0, "speed": 0.0, "friction": 0.0}

        for imgs, states, target_trajs, speed_limits, frictions in train_loader:
            imgs = imgs.to(device).float() / 255.0
            states = states.to(device)
            target_trajs = target_trajs.to(device)
            speed_limits = speed_limits.to(device)
            frictions = frictions.to(device)

            optimizer.zero_grad()
            pred_trajs, pred_frictions = model(imgs, states)

            phys_loss, metrics = criterion(pred_trajs, target_trajs, speed_limits, frictions)
            aux_grip_loss = F.mse_loss(pred_frictions, frictions)
            loss = phys_loss + 0.5 * aux_grip_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            train_totals["total"] += loss.item()
            train_totals["imit"] += metrics["loss_imit"]
            train_totals["speed"] += metrics["loss_speed"]
            train_totals["friction"] += metrics["loss_friction"]

        # Validation pass
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, states, target_trajs, speed_limits, frictions in val_loader:
                imgs = imgs.to(device).float() / 255.0
                states = states.to(device)
                target_trajs = target_trajs.to(device)
                speed_limits, frictions = speed_limits.to(device), frictions.to(device)

                pred_trajs, pred_frictions = model(imgs, states)
                phys_loss, _ = criterion(pred_trajs, target_trajs, speed_limits, frictions)
                val_loss += (phys_loss + 0.5 * F.mse_loss(pred_frictions, frictions)).item()

        val_loss /= len(val_loader)
        n_batches = len(train_loader)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_totals['total']/n_batches:.4f} "
            f"(Imit: {train_totals['imit']/n_batches:.4f}, "
            f"SpeedPen: {train_totals['speed']/n_batches:.4f}, "
            f"GripPen: {train_totals['friction']/n_batches:.4f}) | "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)

    print(f"\nPart 1 training complete! Best model saved to {save_path} (Val Loss: {best_val_loss:.4f})")


if __name__ == "__main__":
    train_part1()