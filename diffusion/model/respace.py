import numpy as np
import torch


def space_timesteps(num_timesteps, section_counts):
    if isinstance(section_counts, str):
        if section_counts.startswith("ddim"):
            desired_count = int(section_counts[len("ddim"):])
            for i in range(1, num_timesteps):
                if len(range(0, num_timesteps, i)) == desired_count:
                    return set(range(0, num_timesteps, i))
            raise ValueError(f"cannot create exactly {desired_count} steps with an pointwise schedule")
        section_counts = [int(x) for x in section_counts.split(",")]
    size_per = num_timesteps // len(section_counts)
    extra = num_timesteps % len(section_counts)
    start_idx = 0
    all_steps = []
    for i, section_count in enumerate(section_counts):
        size = size_per + (1 if i < extra else 0)
        if size < section_count:
            raise ValueError(f"cannot divide section of {size} steps into {section_count}")
        if section_count <= 1:
            frac_stride = 1
        else:
            frac_stride = (size - 1) / (section_count - 1)
        cur_idx = 0.0
        taken_steps = []
        for _ in range(section_count):
            taken_steps.append(start_idx + round(cur_idx))
            cur_idx += frac_stride
        all_steps += taken_steps
        start_idx += size
    return set(all_steps)


class SpacedDiffusion:
    def __init__(self, use_timesteps, original_num_steps, betas):
        self.use_timesteps = sorted(use_timesteps)
        self.original_num_steps = original_num_steps
        self.timestep_map = list(self.use_timesteps)
        self.num_timesteps = len(self.use_timesteps)
        self.betas = np.array([betas[t] for t in self.use_timesteps])
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas)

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
            t = torch.tensor([self.timestep_map[i]] * shape[0], device=device)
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
