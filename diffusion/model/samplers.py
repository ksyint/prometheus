import os
import math
import torch
import numpy as np


class DDIMSampler:

    def __init__(self, model_fn, num_timesteps):
        self.model_fn = model_fn
        self.num_timesteps = num_timesteps

    def make_schedule(self, num_steps):
        c = self.num_timesteps // num_steps
        timesteps = np.asarray(list(range(0, self.num_timesteps, c)))
        return timesteps

    @torch.no_grad()
    def sample(self, noise, model_kwargs, steps=50, eta=0.0):
        timesteps = self.make_schedule(steps)
        x = noise
        betas = np.linspace(0.00085, 0.012, self.num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas)

        for i in reversed(range(len(timesteps))):
            t = timesteps[i]
            t_tensor = torch.tensor([t] * x.shape[0], device=x.device, dtype=torch.long)
            pred = self.model_fn(x, t_tensor, **model_kwargs)
            eps = pred[:, :4]

            alpha = alphas_cumprod[t]
            alpha_prev = alphas_cumprod[timesteps[i - 1]] if i > 0 else 1.0
            sigma = eta * np.sqrt((1 - alpha_prev) / (1 - alpha)) * np.sqrt(1 - alpha / alpha_prev)

            pred_x0 = (x - np.sqrt(1 - alpha) * eps) / np.sqrt(alpha)
            pred_x0 = pred_x0.clamp(-1, 1)
            direction = np.sqrt(1 - alpha_prev - sigma ** 2) * eps
            noise_component = sigma * torch.randn_like(x) if sigma > 0 else 0
            x = np.sqrt(alpha_prev) * pred_x0 + direction + noise_component

        return x


class PLMSSampler:

    def __init__(self, model_fn, num_timesteps):
        self.model_fn = model_fn
        self.num_timesteps = num_timesteps

    def make_schedule(self, num_steps):
        c = self.num_timesteps // num_steps
        timesteps = np.asarray(list(range(0, self.num_timesteps, c)))
        return timesteps

    @torch.no_grad()
    def sample(self, noise, model_kwargs, steps=50):
        timesteps = self.make_schedule(steps)
        x = noise
        betas = np.linspace(0.00085, 0.012, self.num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas)
        old_eps = []

        for i in reversed(range(len(timesteps))):
            t = timesteps[i]
            t_tensor = torch.tensor([t] * x.shape[0], device=x.device, dtype=torch.long)
            pred = self.model_fn(x, t_tensor, **model_kwargs)
            eps = pred[:, :4]

            alpha = alphas_cumprod[t]
            alpha_prev = alphas_cumprod[timesteps[i - 1]] if i > 0 else 1.0

            old_eps.append(eps)
            if len(old_eps) >= 4:
                eps_prime = (55 * old_eps[-1] - 59 * old_eps[-2] + 37 * old_eps[-3] - 9 * old_eps[-4]) / 24
            elif len(old_eps) >= 3:
                eps_prime = (23 * old_eps[-1] - 16 * old_eps[-2] + 5 * old_eps[-3]) / 12
            elif len(old_eps) >= 2:
                eps_prime = (3 * old_eps[-1] - old_eps[-2]) / 2
            else:
                eps_prime = eps

            pred_x0 = (x - np.sqrt(1 - alpha) * eps_prime) / np.sqrt(alpha)
            pred_x0 = pred_x0.clamp(-1, 1)
            direction = np.sqrt(1 - alpha_prev) * eps_prime
            x = np.sqrt(alpha_prev) * pred_x0 + direction

        return x
