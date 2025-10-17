import glob
import os
import random

import numpy as np
import paddle
from PIL import Image


class ImageDataset(paddle.io.Dataset):
    def __init__(self, root, transforms_x=None, transforms_lr=None, mode="train"):
        self.transform_x = paddle.vision.transforms.Compose(transforms_x)
        self.transform_lr = paddle.vision.transforms.Compose(transforms_lr)
        self.files = sorted(glob.glob("%s/*.*" % root))

    def __getitem__(self, index):
        img = Image.open(self.files[index % len(self.files)])
        x = self.transform_x(img)
        x_lr = self.transform_lr(img)
        return {"x": x, "x_lr": x_lr}

    def __len__(self):
        return len(self.files)
