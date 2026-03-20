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
        self.param_head = nn.Linear(hidden_size, 2 + (n_branches + 1) + n_branches + 1)
        self.correction_net = nn.Sequential(
            nn.Linear(hidden_size + 5, correction_hidden),
            nn.SiLU(),
            nn.Linear(correction_hidden, correction_hidden),
            nn.SiLU(),
            nn.Linear(correction_hidden, 1),
        )

    def _decode_params(self, condition_latent: torch.Tensor) -> dict[str, torch.Tensor]:
        params = self.param_head(condition_latent)
        mu_eff = torch.clamp(torch.nn.functional.softplus(params[:, 0:1]) + 1e-4, max=100.0)
        alpha = torch.clamp(torch.nn.functional.softplus(params[:, 1:2]) + 1.0, min=1.01, max=12.0)
        weight_logits = params[:, 2 : 3 + self.n_branches]
        tau_raw = params[:, 3 + self.n_branches : 3 + self.n_branches + self.n_branches]
        correction_scale = torch.sigmoid(params[:, -1:]) * 0.25

        weights = torch.softmax(weight_logits, dim=-1)
        g_inf = weights[:, :1]
        g = weights[:, 1:]
        tau = torch.nn.functional.softplus(tau_raw) + 1e-4
        param_vector = torch.cat([torch.log(mu_eff), alpha, weights, torch.log(tau)], dim=-1)
        return {
            "mu_eff": mu_eff,
            "alpha": alpha,
            "weights": weights,
            "g_inf": g_inf,
            "g": g,
            "tau": tau,
            "correction_scale": correction_scale,
            "param_vector": param_vector,
        }

    def _physics_rollout(
        self,
        times: torch.Tensor,
        strain: torch.Tensor,
        strain_rate: torch.Tensor,
        condition_latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        decoded = self._decode_params(condition_latent)
        mu_eff = decoded["mu_eff"]
        alpha = decoded["alpha"]
        g_inf = decoded["g_inf"]
        g = decoded["g"]
        tau = decoded["tau"]
        correction_scale = decoded["correction_scale"]

        stretch = torch.clamp(1.0 - strain, min=0.05, max=1.25)
        eq = (2.0 * mu_eff / alpha) * (torch.pow(stretch, alpha - 1.0) - torch.pow(stretch, -0.5 * alpha - 1.0))

        batch_size, seq_len = strain.shape
        states = torch.zeros(batch_size, self.n_branches, device=strain.device, dtype=strain.dtype)
        physics_seq = []
        corrections = []
        prev_time = times[:, :1]

        for step in range(seq_len):
            current_time = times[:, step : step + 1]
            dt = torch.clamp(current_time - prev_time, min=0.0)
            prev_time = current_time
            decay = torch.exp(-dt / tau)
            eq_step = eq[:, step : step + 1]
            states = decay * states + (1.0 - decay) * (g * eq_step)
            physics_step = g_inf * eq_step + states.sum(dim=-1, keepdim=True)
            correction_input = torch.cat(
                [
                    condition_latent,
                    current_time,
                    strain[:, step : step + 1],
                    strain_rate[:, step : step + 1],
                    eq_step,
                    physics_step,
                ],
                dim=-1,
            )
            correction_step = correction_scale * self.correction_net(correction_input)
            physics_seq.append(physics_step)
            corrections.append(correction_step)

        physics = torch.cat(physics_seq, dim=1)
        correction = torch.cat(corrections, dim=1)
        prediction = physics + correction
        return prediction, physics, decoded["param_vector"]

    def forward(
        self,
        times: torch.Tensor,
        strain: torch.Tensor,
        strain_rate: torch.Tensor,
        features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        latent = self.condition_encoder(features)
        prediction, physics, param_vector = self._physics_rollout(times, strain, strain_rate, latent)
        return {
            "prediction": prediction,
            "physics": physics,
            "correction": prediction - physics,
            "param_vector": param_vector,
        }
