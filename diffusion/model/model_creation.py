import numpy as np
from .text2im_model import Text2ImUNet, InpaintText2ImUNet, Text2ImUNet21, InpaintText2ImUNet21
from .gaussian_diffusion import GaussianDiffusion
from .respace import SpacedDiffusion, space_timesteps


def create_model(
    image_size, num_channels, num_res_blocks, channel_mult="", num_heads=1,
    num_head_channels=64, num_heads_upsample=-1, attention_resolutions="32,16,8",
    dropout=0, model_dim=768, use_scale_shift_norm=True, resblock_updown=True,
    use_fp16=False, cache_text_emb=True, text_encoder_in_dim1=1024,
    text_encoder_in_dim2=768, pooling_type="from_model", in_channels=4,
    out_channels=8, inpainting=False, up=False, version="2.1",
    image_encoder_in_dim=768, num_image_embs=10, use_flash_attention=False, **kwargs
):
    if channel_mult == "":
        if image_size == 64:
            channel_mult = (1, 2, 3, 4)
        elif image_size == 32:
            channel_mult = (1, 2, 3, 4)
        elif image_size == 16:
            channel_mult = (1, 2, 3)
    else:
        channel_mult = tuple(int(ch_mult) for ch_mult in channel_mult.split(","))

    attention_ds = []
    for res in attention_resolutions.split(","):
        attention_ds.append(image_size // int(res))

    if version == "2.1":
        model_cls = InpaintText2ImUNet21 if inpainting else Text2ImUNet21
        return model_cls(
            model_dim=model_dim,
            text_encoder_in_dim1=text_encoder_in_dim1,
            text_encoder_in_dim2=text_encoder_in_dim2,
            image_encoder_in_dim=image_encoder_in_dim,
            num_image_embs=num_image_embs,
            pooling_type=pooling_type,
            in_channels=in_channels,
            model_channels=num_channels,
            out_channels=out_channels,
            num_res_blocks=num_res_blocks,
            attention_resolutions=tuple(attention_ds),
            dropout=dropout,
            channel_mult=channel_mult,
            use_fp16=use_fp16,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            num_heads_upsample=num_heads_upsample,
            use_scale_shift_norm=use_scale_shift_norm,
            resblock_updown=resblock_updown,
            cache_text_emb=cache_text_emb,
        )
    else:
        model_cls = InpaintText2ImUNet if inpainting else Text2ImUNet
        return model_cls(
            model_dim=model_dim,
            text_encoder_in_dim1=text_encoder_in_dim1,
            text_encoder_in_dim2=text_encoder_in_dim2,
            pooling_type=pooling_type,
            in_channels=in_channels,
            model_channels=num_channels,
            out_channels=out_channels,
            num_res_blocks=num_res_blocks,
            attention_resolutions=tuple(attention_ds),
            dropout=dropout,
            channel_mult=channel_mult,
            use_fp16=use_fp16,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            num_heads_upsample=num_heads_upsample,
            use_scale_shift_norm=use_scale_shift_norm,
            resblock_updown=resblock_updown,
            cache_text_emb=cache_text_emb,
        )


def create_gaussian_diffusion(
    steps=1000, learn_sigma=True, sigma_small=False, noise_schedule="linear",
    use_kl=False, predict_xstart=False, rescale_timesteps=True,
    rescale_learned_sigmas=True, timestep_respacing="", linear_start=0.00085,
    linear_end=0.012, **kwargs
):
    if noise_schedule == "linear":
        betas = np.linspace(linear_start, linear_end, steps, dtype=np.float64)
    elif noise_schedule == "cosine":
        max_beta = 0.999
        s = 0.008
        t = np.arange(steps + 1) / steps
        alphas_cumprod = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        betas = np.clip(betas, 0, max_beta)
    else:
        raise ValueError(f"Unknown noise schedule: {noise_schedule}")

    if not timestep_respacing:
        return GaussianDiffusion(betas=betas)

    use_timesteps = space_timesteps(steps, timestep_respacing)
    return SpacedDiffusion(
        use_timesteps=use_timesteps,
        original_num_steps=steps,
        betas=betas,
    )
