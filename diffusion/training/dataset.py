import os
import random
import numpy as np
import PIL
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset
from .templates import get_templates


class TextualInversionDataset(Dataset):

    def __init__(self, data_root, placeholder_token, img_size=512,
                 learnable_property="object", flip_p=0.5, center_crop=False):
        self.data_root = data_root
        self.img_size = img_size
        self.placeholder_token = placeholder_token
        self.center_crop = center_crop
        self.flip_p = flip_p
        self.image_paths = [os.path.join(self.data_root, fp) for fp in os.listdir(self.data_root)]
        self.templates = get_templates(learnable_property)
        self.flip_transform = transforms.RandomHorizontalFlip(p=self.flip_p)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, i):
        example = {}
        image = Image.open(self.image_paths[i])
        if not image.mode == "RGB":
            image = image.convert("RGB")

        text = random.choice(self.templates).format(self.placeholder_token)
        example["text"] = text

        img = np.array(image).astype(np.uint8)
        if self.center_crop:
            h, w = img.shape[:2]
            min_side = min(h, w)
            img = img[(h - min_side) // 2: (h + min_side) // 2, (w - min_side) // 2: (w + min_side) // 2]

        image = Image.fromarray(img)
        image = image.resize((self.img_size, self.img_size), resample=PIL.Image.Resampling.BICUBIC)
        image = self.flip_transform(image)
        image = np.array(image).astype(np.uint8)
        image = (image / 127.5 - 1.0).astype(np.float32)
        example["image"] = torch.from_numpy(image).permute(2, 0, 1)
        return example
