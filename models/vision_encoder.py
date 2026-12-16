import torch
import torch.nn as nn
import torchvision.models as models


class TemporalChauffeurNet(nn.Module):
    """
    Part 1 Vision-to-Trajectory Planner:
    - Spatial Backbone: ResNet-18 over each frame in the temporal stack
    - Temporal Fusion: GRU over frame sequence to capture ego velocity & curvature rate
    - Dual Heads:
        1. Trajectory Decoder -> (B, horizon, 2) future waypoints in ego frame
        2. Visual Grip Head   -> (B,) estimated road friction coefficient mu
    """

    def __init__(self, horizon: int = 20, hidden_dim: int = 256, pretrained_backbone: bool = False):
        super().__init__()
        self.horizon = horizon

        weights = models.ResNet18_Weights.DEFAULT if pretrained_backbone else None
        resnet = models.resnet18(weights=weights)
        # Remove final classification FC layer -> outputs 512-d visual embedding per frame
        self.spatial_encoder = nn.Sequential(*list(resnet.children())[:-1])

        # Temporal GRU processes sequence of 512-d visual features
        self.temporal_gru = nn.GRU(
            input_size=512,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        # Proprioceptive & legal context encoder: [ego_speed, speed_limit]
        self.state_encoder = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        fused_dim = hidden_dim + 64

        # Head 1: Future trajectory waypoints (x_forward, y_left)
        self.trajectory_head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, horizon * 2),
        )

        # Head 2: Visual surface grip / friction estimation (auxiliary task)
        self.friction_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),  # Outputs value in (0, 1] matching friction coeff mu
        )

    def forward(self, img_stack: torch.Tensor, ego_state: torch.Tensor):
        """
        Args:
            img_stack: (B, H, W, C, T_hist) from MetaDrive OR (B, T_hist, C, H, W)
            ego_state: (B, 2) tensor of [current_speed, speed_limit]
        Returns:
            pred_traj: (B, horizon, 2)
            pred_friction: (B,)
        """
        # Convert MetaDrive's (B, H, W, C, T) -> (B, T, C, H, W)
        if img_stack.ndim == 5 and img_stack.shape[-2] == 3:
            img_stack = img_stack.permute(0, 4, 3, 1, 2).contiguous()

        B, T_hist, C, H, W = img_stack.shape
        x = img_stack.view(B * T_hist, C, H, W)

        # Extract per-frame spatial features
        vis_feats = self.spatial_encoder(x).view(B, T_hist, 512)

        # Temporal fusion across stacked frames
        _, h_n = self.temporal_gru(vis_feats)
        temporal_feat = h_n.squeeze(0)  # (B, hidden_dim)

        # Fuse visual temporal features with speed & legal limit
        state_feat = self.state_encoder(ego_state)
        fused = torch.cat([temporal_feat, state_feat], dim=-1)

        pred_traj = self.trajectory_head(fused).view(B, self.horizon, 2)
        pred_friction = self.friction_head(temporal_feat).squeeze(-1)
        return pred_traj, pred_friction