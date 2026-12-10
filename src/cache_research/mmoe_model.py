"""MMoE (multi-gate mixture-of-experts) consequence predictor.

Ma et al. 2018, "Modeling Task Relationships in Multi-task Learning with
Multi-gate Mixture-of-Experts". Motivation (decision_log.md Finding 28):
the baseline MLP forces net_hit_benefit and net_byte_hit_benefit through
one literal shared hidden layer, which Finding 28 identified as the
mechanism behind uneven byte-benefit transfer across clusters with
different size-distribution shapes. MMoE keeps a shared pool of experts
(preserving RQ1's "one shared representation" framing) but gives each
task its own gating network, so the two targets can combine the shared
experts differently instead of being forced through one fixed mixture.

Checkpoint format and `model(x_norm) -> (N, n_tasks)` call signature are
deliberately compatible with cache_research.learned's generic
LearnedAdmissionPolicy / predict_consequences / load_mlp_checkpoint-style
helpers -- MMoE is just a different nn.Module behind the same interface,
not a parallel admission-policy implementation.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

TARGETS = ["net_hit_benefit", "net_byte_hit_benefit"]


class MMoE(nn.Module):
    def __init__(self, input_dim: int, n_experts: int, expert_hidden: int, n_tasks: int = 2):
        super().__init__()
        self.n_experts = n_experts
        self.n_tasks = n_tasks
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(input_dim, expert_hidden), nn.ReLU())
            for _ in range(n_experts)
        )
        self.gates = nn.ModuleList(nn.Linear(input_dim, n_experts) for _ in range(n_tasks))
        self.towers = nn.ModuleList(nn.Linear(expert_hidden, 1) for _ in range(n_tasks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LearnedAdmissionPolicy's live per-request path (cache_research.learned)
        # calls this with an unbatched 1-D feature vector, same as the plain
        # nn.Sequential MLP it was originally written for -- a bare nn.Linear
        # tolerates that with no batch dim, but the explicit stack/einsum below
        # needs one, so add and remove it rather than assuming callers batch.
        squeeze_output = x.dim() == 1
        if squeeze_output:
            x = x.unsqueeze(0)
        expert_out = torch.stack([expert(x) for expert in self.experts], dim=1)  # (B, E, H)
        task_outputs = []
        for gate, tower in zip(self.gates, self.towers):
            weights = torch.softmax(gate(x), dim=-1)  # (B, E)
            mixed = torch.einsum("be,beh->bh", weights, expert_out)  # (B, H)
            task_outputs.append(tower(mixed))  # (B, 1)
        out = torch.cat(task_outputs, dim=-1)  # (B, n_tasks)
        return out.squeeze(0) if squeeze_output else out


def build_mmoe_model(input_dim: int, n_experts: int, expert_hidden: int) -> MMoE:
    return MMoE(input_dim, n_experts, expert_hidden, n_tasks=len(TARGETS))


def load_mmoe_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["target_names"] != TARGETS:
        raise ValueError("Expected MMoE checkpoint with hit and byte-hit outputs")
    model = build_mmoe_model(
        checkpoint["input_dim"], checkpoint["n_experts"], checkpoint["expert_hidden"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
