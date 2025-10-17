import glob
import os
import random

import numpy as np
import paddle
from PIL import Image

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])


def denormalize(tensors):
    """Denormalizes image tensors using mean and std"""
    for c in range(3):
        tensors[:, (c)].mul_(std[c]).add_(mean[c])
    return paddle.clamp(tensors, 0, 255)


class ImageDataset(paddle.io.Dataset):
    def __init__(self, root, hr_shape):
        hr_height, hr_width = hr_shape
        self.lr_transform = paddle.vision.transforms.Compose(
            [
                paddle.vision.transforms.Resize(
                    size=(hr_height // 4, hr_height // 4), interpolation=Image.BICUBIC
                ),
                paddle.vision.transforms.ToTensor(),
                paddle.vision.transforms.Normalize(mean=mean, std=std),
            ]
        )
        self.hr_transform = paddle.vision.transforms.Compose(
            [
                paddle.vision.transforms.Resize(
                    size=(hr_height, hr_height), interpolation=Image.BICUBIC
                ),
                paddle.vision.transforms.ToTensor(),
                paddle.vision.transforms.Normalize(mean=mean, std=std),
            ]
        )
        self.files = sorted(glob.glob(root + "/*.*"))

    def __getitem__(self, index):
        img = Image.open(self.files[index % len(self.files)])
        img_lr = self.lr_transform(img)
        img_hr = self.hr_transform(img)
        return {"lr": img_lr, "hr": img_hr}

    def __len__(self):
        return len(self.files)
