import torch
import numpy as np


class InferenceSampler:

    def __init__(self, model_fn, total_steps=1000):
        self.model_fn = model_fn
        self.total_steps = total_steps

    def get_schedule(self, num_steps):
        step_size = self.total_steps // num_steps
        return list(range(0, self.total_steps, step_size))[:num_steps]

    def compute_alpha(self, t):
        betas = torch.linspace(0.00085, 0.012, self.total_steps, dtype=torch.float64)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        return alphas_cumprod[t].float()

    @torch.no_grad()
    def ddim_step(self, x, t, t_prev, model_kwargs):
        alpha_t = self.compute_alpha(t).to(x.device)
        alpha_prev = self.compute_alpha(t_prev).to(x.device) if t_prev >= 0 else torch.tensor(1.0).to(x.device)
        pred = self.model_fn(x, torch.tensor([t] * x.shape[0], device=x.device), **model_kwargs)
        eps = pred[:, :4]
        x0_pred = (x - torch.sqrt(1 - alpha_t) * eps) / torch.sqrt(alpha_t)
        direction = torch.sqrt(1 - alpha_prev) * eps
        x_prev = torch.sqrt(alpha_prev) * x0_pred + direction
        return x_prev
