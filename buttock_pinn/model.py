from __future__ import annotations

import torch
from torch import nn


class HybridPINN(nn.Module):
    def __init__(self, feature_dim: int, hidden_size: int, correction_hidden: int, n_branches: int) -> None:
        super().__init__()
        self.n_branches = n_branches
        self.condition_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
        )
        self.residual_scale_head = nn.Linear(hidden_size, 1)
        self.correction_net = nn.Sequential(
            nn.Linear(hidden_size + 5, correction_hidden),
            nn.SiLU(),
            nn.Linear(correction_hidden, correction_hidden),
            nn.SiLU(),
            nn.Linear(correction_hidden, 1),
        )

    def forward(
        self,
        times: torch.Tensor,
        strain: torch.Tensor,
        strain_rate: torch.Tensor,
        baseline_prediction: torch.Tensor,
        features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        latent = self.condition_encoder(features)
        batch_size, seq_len = times.shape
        latent_seq = latent.unsqueeze(1).expand(batch_size, seq_len, latent.shape[-1])
        baseline_abs = torch.abs(baseline_prediction).unsqueeze(-1)
        sequence_input = torch.cat(
            [
                latent_seq,
                times.unsqueeze(-1),
                strain.unsqueeze(-1),
                strain_rate.unsqueeze(-1),
                baseline_prediction.unsqueeze(-1),
                baseline_abs,
            ],
            dim=-1,
        )
        residual_scale = 0.35 * torch.sigmoid(self.residual_scale_head(latent))
        correction = residual_scale * torch.tanh(self.correction_net(sequence_input).squeeze(-1))
        prediction = baseline_prediction + correction
        return {
            "prediction": prediction,
            "physics": baseline_prediction,
            "correction": correction,
        }
