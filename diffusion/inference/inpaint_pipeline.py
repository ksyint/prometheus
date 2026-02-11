import torch
import numpy as np


class InpaintWithTextualInversion:

    def __init__(self, model, device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def run(self, prompt, pil_img, img_mask, num_steps=100, batch_size=1,
            guidance_scale=7, h=512, w=512, sampler="ddim_sampler",
            prior_cf_scale=4, prior_steps="25", negative_prior_prompt="",
            negative_decoder_prompt=""):
        results = self.model.generate_inpainting(
            prompt=prompt,
            pil_img=pil_img,
            img_mask=img_mask,
            num_steps=num_steps,
            batch_size=batch_size,
            guidance_scale=guidance_scale,
            h=h,
            w=w,
            sampler=sampler,
            prior_cf_scale=prior_cf_scale,
            prior_steps=prior_steps,
            negative_prior_prompt=negative_prior_prompt,
            negative_decoder_prompt=negative_decoder_prompt,
        )
        return results
