import torch
import torch.nn as nn
import numpy as np
import math
import clip
from .gaussian_diffusion import GaussianDiffusion
from .resample import UniformSampler


class CustomizedTokenizer:
    def __init__(self):
        tokenizer = clip.simple_tokenizer.SimpleTokenizer()
        self.encoder = tokenizer.encoder.copy()
        self.decoder = tokenizer.decoder.copy()
        self.bpe = tokenizer.bpe
        self.cache = {}
        self.pat = tokenizer.pat

    def encode(self, text):
        import regex as re
        tokens = []
        for token in re.findall(self.pat, text.lower()):
            token_encoded = "".join(self.encoder.get(b, b) if isinstance(b, str) else chr(b) for b in token.encode("utf-8"))
            if token_encoded in self.cache:
                tokens.extend(self.encoder.get(t, 0) for t in self.cache[token_encoded].split(" "))
            else:
                bpe_result = self.bpe(token_encoded)
                self.cache[token_encoded] = bpe_result
                tokens.extend(self.encoder.get(t, 0) for t in bpe_result.split(" "))
        return tokens

    def padded_tokens_and_mask(self, texts, max_length):
        all_tokens = []
        all_masks = []
        for text in texts:
            tokens = [self.encoder.get("<|startoftext|>", 49406)] + self.encode(text) + [self.encoder.get("<|endoftext|>", 49407)]
            tokens = tokens[:max_length]
            mask = [1] * len(tokens)
            while len(tokens) < max_length:
                tokens.append(0)
                mask.append(0)
            all_tokens.append(tokens)
            all_masks.append(mask)
        return torch.tensor(all_tokens), torch.tensor(all_masks)


class PriorTransformer(nn.Module):
    def __init__(self, text_ctx=77, xf_width=2048, xf_layers=20, xf_heads=32,
                 xf_final_ln=True, xf_padding=False, text_drop=0.2, clip_dim=768, clip_xf_width=768):
        super().__init__()
        self.text_ctx = text_ctx
        self.xf_width = xf_width
        self.clip_dim = clip_dim
        self.text_drop = text_drop

        self.time_embed = nn.Sequential(
            nn.Linear(xf_width, xf_width),
            nn.SiLU(),
            nn.Linear(xf_width, xf_width),
        )

        self.text_enc_proj = nn.Linear(clip_xf_width, xf_width)
        self.text_emb_proj = nn.Linear(clip_dim, xf_width)
        self.clip_img_proj = nn.Linear(clip_dim, xf_width)
        self.out_proj = nn.Linear(xf_width, clip_dim)

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=xf_width, nhead=xf_heads, dim_feedforward=xf_width * 4, batch_first=True),
            num_layers=xf_layers,
        )

        if xf_final_ln:
            self.final_ln = nn.LayerNorm(xf_width)
        else:
            self.final_ln = None

    def forward(self, x, timesteps, text_emb, text_enc, mask):
        t_emb = self.time_embed(timestep_embedding_prior(timesteps, self.xf_width))
        text_enc_out = self.text_enc_proj(text_enc)
        text_emb_out = self.text_emb_proj(text_emb)
        clip_img_out = self.clip_img_proj(x)

        seq = torch.cat([t_emb.unsqueeze(1), text_emb_out.unsqueeze(1), text_enc_out, clip_img_out.unsqueeze(1)], dim=1)
        out = self.transformer(seq)

        if self.final_ln is not None:
            out = self.final_ln(out)

        return self.out_proj(out[:, -1])


def timestep_embedding_prior(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class PriorDiffusionModel(nn.Module):
    def __init__(self, config, tokenizer, clip_mean, clip_std):
        super().__init__()
        self.tokenizer = tokenizer
        self.clip_mean = clip_mean
        self.clip_std = clip_std
        model_config = config["model"]
        self.model = PriorTransformer(**model_config["hparams"])

        diff_config = config["diffusion"]
        betas = self._get_betas(diff_config)
        self.diffusion = GaussianDiffusion(betas=betas)
        self.sampler = UniformSampler(len(betas))

    def _get_betas(self, config):
        steps = config["steps"]
        schedule = config["noise_schedule"]
        if schedule == "cosine":
            max_beta = 0.999
            s = 0.008
            t = np.arange(steps + 1) / steps
            alphas_cumprod = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
            return np.clip(betas, 0, max_beta)
        elif schedule == "linear":
            return np.linspace(1e-4, 0.02, steps)
        raise ValueError(f"Unknown schedule: {schedule}")

    def forward(self, txt_feat, txt_feat_seq, mask, cf_scales, timestep_respacing="25"):
        batch_size = txt_feat.shape[0] // 2
        x = torch.randn(batch_size, self.model.clip_dim, device=txt_feat.device)

        steps = int(timestep_respacing)
        step_size = max(1, len(self.diffusion.betas) // steps)
        timesteps_list = list(range(0, len(self.diffusion.betas), step_size))[:steps]

        for i in reversed(range(len(timesteps_list))):
            t = timesteps_list[i]
            t_tensor = torch.tensor([t] * x.shape[0] * 2, device=x.device)
            x_double = torch.cat([x, x], dim=0)
            pred = self.model(x_double, t_tensor, txt_feat, txt_feat_seq, mask)
            cond_pred, uncond_pred = pred[:batch_size], pred[batch_size:]
            cf = cf_scales[:batch_size].unsqueeze(-1)
            pred_combined = uncond_pred + cf * (cond_pred - uncond_pred)

            alpha = self.diffusion.alphas_cumprod[t]
            alpha_prev = self.diffusion.alphas_cumprod[timesteps_list[i - 1]] if i > 0 else 1.0
            x = (x - np.sqrt(1 - alpha) * pred_combined) / np.sqrt(alpha)
            if i > 0:
                x = np.sqrt(alpha_prev) * x + np.sqrt(1 - alpha_prev) * torch.randn_like(x)

        return x * self.clip_std.to(x.device) + self.clip_mean.to(x.device)
