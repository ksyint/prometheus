import numpy as np
from PIL import Image
import cv2


def load_and_process_mask(mask_path, width, height):
    mask = np.array(Image.open(mask_path).convert("L"))
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    mask = mask.astype(np.float32) / 255.0
    mask[mask < 0.5] = 0.0
    mask[mask >= 0.5] = 1.0
    return mask


def create_rectangular_mask(height, width, top, left, bottom, right):
    mask = np.zeros((height, width), dtype=np.float32)
    mask[top:bottom, left:right] = 1.0
    return mask


def create_circular_mask(height, width, center_y, center_x, radius):
    y, x = np.ogrid[:height, :width]
    dist_from_center = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
    mask = np.zeros((height, width), dtype=np.float32)
    mask[dist_from_center <= radius] = 1.0
    return mask


def dilate_mask(mask, kernel_size=5, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(mask, kernel, iterations=iterations)
    return dilated


def invert_mask(mask):
    return 1.0 - mask
