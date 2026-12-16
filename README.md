# Safe-Chauffeur: Physics-Informed Vision Planning & Swarm Coordination

Hybrid vision-to-trajectory autonomous driving framework combining learned human driving intuition with differentiable physics constraints, game-theoretic multi-agent interaction, and drone-inspired V2V swarm coordination.

## Architecture Roadmap
- **Part 1 — Solo Physics & Real-Data Foundation:** ResNet-18 + Temporal GRU planner trained with differentiable kinematic bicycle, Kamm's circle tire friction, jerk, and legal speed-limit losses.
- **Part 2 — Game-Theoretic Traffic & Visual Intent Inference:** Heterogeneous SVO traffic agents (`Rash`, `Normal`, `Lenient`) with cross-attention visual intent inference and a hard mechanistic safety shield.
- **Part 3 — Drone-Inspired V2V Swarm Coordination:** Distributed graph-attention flocking, elastic platooning, and cooperative zipper-merge reconfiguration in mixed-autonomy traffic.