import os
import argparse
import numpy as np
import torch
from PIL import Image

from core.model_loader import load_kandinsky2_1_model
from inference.embedding_loader import load_textual_inversion_embeddings
from inference.inpaint_pipeline import InpaintWithTextualInversion
from inference.mask_processor import load_and_process_mask
from inference.image_processor import load_source_image, save_result_image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--mask_path", type=str, required=True)
    parser.add_argument("--embed_path", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="inpaint_results")
    parser.add_argument("--cache_root", type=str, default="/tmp/kandinsky2")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--prior_cf_scale", type=float, default=4.0)
    parser.add_argument("--prior_steps", type=str, default="25")
    parser.add_argument("--sampler", type=str, default="ddim_sampler")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--negative_prior_prompt", type=str, default="")
    parser.add_argument("--negative_decoder_prompt", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = load_kandinsky2_1_model(
        device=args.device,
        task_type="inpainting",
        cache_dir=args.cache_root,
    )

    load_textual_inversion_embeddings(model, args.embed_path, args.device)

    pipeline = InpaintWithTextualInversion(
        model=model,
        device=args.device,
    )

    source_image = load_source_image(args.image_path, args.width, args.height)
    mask_array = load_and_process_mask(args.mask_path, args.width, args.height)

    results = pipeline.run(
        prompt=args.prompt,
        pil_img=source_image,
        img_mask=mask_array,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        guidance_scale=args.guidance_scale,
        h=args.height,
        w=args.width,
        sampler=args.sampler,
        prior_cf_scale=args.prior_cf_scale,
        prior_steps=args.prior_steps,
        negative_prior_prompt=args.negative_prior_prompt,
        negative_decoder_prompt=args.negative_decoder_prompt,
    )

    for idx, img in enumerate(results):
        out_name = f"inpaint_result_{idx:04d}.png"
        save_result_image(img, os.path.join(args.output_dir, out_name))

    print(f"Saved {len(results)} images to {args.output_dir}")


if __name__ == "__main__":
    main()
