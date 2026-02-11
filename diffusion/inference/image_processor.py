import numpy as np
from PIL import Image


def load_source_image(image_path, width, height):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((width, height), resample=Image.BICUBIC)
    return image


def save_result_image(pil_image, output_path):
    pil_image.save(output_path)


def create_comparison_grid(original, mask, result, cell_size=512):
    canvas_w = cell_size * 3
    canvas_h = cell_size
    canvas = Image.new("RGB", (canvas_w, canvas_h))

    original_resized = original.resize((cell_size, cell_size))
    canvas.paste(original_resized, (0, 0))

    if isinstance(mask, np.ndarray):
        mask_vis = Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB")
    else:
        mask_vis = mask.convert("RGB")
    mask_resized = mask_vis.resize((cell_size, cell_size))
    canvas.paste(mask_resized, (cell_size, 0))

    result_resized = result.resize((cell_size, cell_size))
    canvas.paste(result_resized, (cell_size * 2, 0))

    return canvas
