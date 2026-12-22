import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        results = []
        h = x
        with torch.no_grad():
            for layer in model:
                h = layer(h)
                if isinstance(layer, nn.Linear):
                    results.append({
                        "mean": round(h.mean().item(), 4),
                        "std": round(h.std().item(), 4),
                        "dead_fraction": round((h <= 0).all(dim=0).float().mean().item(), 4),
                    })
        return results

    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        model.zero_grad()
        pred = model(x)
        loss = nn.MSELoss()(pred, y)
        loss.backward()

        results = []
        for layer in model:
            if isinstance(layer, nn.Linear):
                g = layer.weight.grad
                results.append({
                    "mean": round(g.mean().item(), 4),
                    "std": round(g.std().item(), 4),
                    "norm": round(g.norm().item(), 4),
                })
        return results

    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        if any(s["dead_fraction"] > 0.5 for s in activation_stats):
            return "dead_neurons"
        if any(g["norm"] > 1000 for g in gradient_stats):
            return "exploding_gradients"
        if gradient_stats and gradient_stats[-1]["norm"] < 1e-5:
            return "vanishing_gradients"
        if any(s["std"] < 0.1 for s in activation_stats):
            return "vanishing_gradients"
        if any(s["std"] > 10.0 for s in activation_stats):
            return "exploding_gradients"
        return "healthy"