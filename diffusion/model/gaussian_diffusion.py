import numpy as np
import torch
from .losses import normal_kl, discretized_gaussian_log_likelihood, mean_flat


class GaussianDiffusion:
    def __init__(self, betas):
        self.betas = np.array(betas, dtype=np.float64)
        self.num_timesteps = len(betas)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_log_variance_clipped = np.log(np.append(self.posterior_variance[1], self.posterior_variance[1:]))
        self.posterior_mean_coef1 = self.betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * np.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            _extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        posterior_mean = (
            _extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            _extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance = _extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance

    def p_sample_loop(self, model_fn, shape, device, clip_denoised=True,
                      model_kwargs=None, noise=None, init_step=None):
        if noise is None:
            img = torch.randn(*shape, device=device)
        else:
            img = noise

        indices = list(range(self.num_timesteps))[::-1]
        if init_step is not None:
            indices = indices[init_step:]

        for i in indices:
            t = torch.tensor([i] * shape[0], device=device)
            out = model_fn(img, t, **(model_kwargs or {}))
            eps = out[:, :shape[1]]
            alpha = self.alphas_cumprod[i]
            alpha_prev = self.alphas_cumprod[i - 1] if i > 0 else 1.0
            pred_x0 = (img - np.sqrt(1 - alpha) * eps) / np.sqrt(alpha)
            if clip_denoised:
                pred_x0 = pred_x0.clamp(-1, 1)
            direction = np.sqrt(1 - alpha_prev) * eps
            img = np.sqrt(alpha_prev) * pred_x0 + direction
        return img


def _extract(arr, timesteps, broadcast_shape):
    res = torch.from_numpy(arr).float().to(timesteps.device)[timesteps]
    while len(res.shape) < len(broadcast_shape):
        res = res.unsqueeze(-1)
    return res.expand(broadcast_shape)
