import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        x = np.array(x, dtype=float)
        gamma = np.array(gamma, dtype=float)

        mean_sq = np.mean(x ** 2)
        x_hat = x / np.sqrt(mean_sq + eps)
        y = gamma * x_hat

        return np.round(y, 4).tolist()