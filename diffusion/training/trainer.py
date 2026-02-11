import torch
import torch.nn.functional as F
import numpy as np

from utils.image_utils import process_images


def add_noise(original_samples, noise, timesteps):
    betas = torch.linspace(0.00085, 0.012, 1000, dtype=torch.float64)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).float()
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).float()
    sqrt_alpha = sqrt_alphas_cumprod[timesteps].to(original_samples.device).reshape(-1, 1, 1, 1)
    sqrt_one_minus = sqrt_one_minus_alphas_cumprod[timesteps].to(original_samples.device).reshape(-1, 1, 1, 1)
    return sqrt_alpha * original_samples + sqrt_one_minus * noise


class TextualInversionTrainer:

    def __init__(self, model, optimizer, scheduler, emb_manager, device,
                 t1_place_id, t2_place_id, prior_cf_scale=4.0, prior_steps="5"):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.emb_manager = emb_manager
        self.device = device
        self.t1_place_id = t1_place_id
        self.t2_place_id = t2_place_id
        self.prior_cf_scale = prior_cf_scale
        self.prior_steps = prior_steps

    def train_step(self, batch, orig_t1_params, orig_t2_params, weight_dtype):
        model_kwargs = {}
        latents = self.model.image_encoder.encode(batch["image"].to(device=self.device, dtype=weight_dtype)).detach()
        latents = latents * self.model.scale

        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(0, 1000, (bsz,), device=latents.device).long()
        noisy_latents = add_noise(latents, noise, timesteps).to(weight_dtype)

        image_emb = self.model.generate_clip_emb(
            batch["text"][0],
            batch_size=bsz,
            prior_cf_scale=self.prior_cf_scale,
            prior_steps=self.prior_steps,
            negative_prior_prompt="",
        )
        model_kwargs["image_emb"] = image_emb.to(weight_dtype)

        tokens = self.model.tokenizer1(
            batch["text"][0],
            padding="max_length",
            truncation=True,
            max_length=77,
            return_attention_mask=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        model_kwargs["full_emb"], model_kwargs["pooled_emb"] = self.model.text_encoder(
            tokens=tokens["input_ids"].long().to(device=self.device),
            mask=tokens["attention_mask"].to(device=self.device),
        )
        model_kwargs["full_emb"] = model_kwargs["full_emb"].to(weight_dtype)
        model_kwargs["pooled_emb"] = model_kwargs["pooled_emb"].to(weight_dtype)

        model_pred = self.model.model(noisy_latents, timesteps, **model_kwargs)[:, :4]
        loss = F.mse_loss(model_pred.float(), noise, reduction="mean")

        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        if self.scheduler is not None:
            self.scheduler.step()

        with torch.no_grad():
            index_no_updates_t1 = torch.arange(len(self.model.tokenizer1)) != self.t1_place_id
            self.model.text_encoder.model.transformer.get_input_embeddings().weight[index_no_updates_t1] = orig_t1_params[index_no_updates_t1]

            index_no_updates_t2 = torch.arange(self.model.clip_model.token_embedding.weight.shape[0]) != self.t2_place_id
            self.model.clip_model.token_embedding.weight[index_no_updates_t2] = orig_t2_params[index_no_updates_t2]

        return loss.cpu().detach().item()

    @torch.no_grad()
    def save_preview_images(self, save_path, placeholder_token):
        from PIL import Image
        prompt = f"a photo of a {placeholder_token}"
        images = self.model.generate_inpainting(prompt, None, None) if self.model.task_type == "inpainting" else []
        if images:
            images[0].save(save_path)
