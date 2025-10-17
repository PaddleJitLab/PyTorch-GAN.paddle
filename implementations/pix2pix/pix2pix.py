import argparse
import datetime
import itertools
import math
import os
import sys
import time

import numpy as np
import paddle
from datasets import *
from models import *

parser = argparse.ArgumentParser()
parser.add_argument("--epoch", type=int, default=0, help="epoch to start training from")
parser.add_argument(
    "--n_epochs", type=int, default=200, help="number of epochs of training"
)
parser.add_argument(
    "--dataset_name", type=str, default="facades", help="name of the dataset"
)
parser.add_argument("--batch_size", type=int, default=1, help="size of the batches")
parser.add_argument("--lr", type=float, default=0.0002, help="adam: learning rate")
parser.add_argument(
    "--b1",
    type=float,
    default=0.5,
    help="adam: decay of first order momentum of gradient",
)
parser.add_argument(
    "--b2",
    type=float,
    default=0.999,
    help="adam: decay of first order momentum of gradient",
)
parser.add_argument(
    "--decay_epoch", type=int, default=100, help="epoch from which to start lr decay"
)
parser.add_argument(
    "--n_cpu",
    type=int,
    default=8,
    help="number of cpu threads to use during batch generation",
)
parser.add_argument("--img_height", type=int, default=256, help="size of image height")
parser.add_argument("--img_width", type=int, default=256, help="size of image width")
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument(
    "--sample_interval",
    type=int,
    default=500,
    help="interval between sampling of images from generators",
)
parser.add_argument(
    "--checkpoint_interval",
    type=int,
    default=-1,
    help="interval between model checkpoints",
)
opt = parser.parse_args()
print(opt)
os.makedirs("images/%s" % opt.dataset_name, exist_ok=True)
os.makedirs("saved_models/%s" % opt.dataset_name, exist_ok=True)
cuda = True if paddle.device.cuda.device_count() >= 1 else False
criterion_GAN = paddle.nn.MSELoss()
criterion_pixelwise = paddle.nn.L1Loss()
lambda_pixel = 100
patch = 1, opt.img_height // 2**4, opt.img_width // 2**4
generator = GeneratorUNet()
discriminator = Discriminator()
if cuda:
    generator = generator.cuda()
    discriminator = discriminator.cuda()
    criterion_GAN.cuda()
    criterion_pixelwise.cuda()
if opt.epoch != 0:
    generator.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/generator_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    discriminator.set_state_dict(
        state_dict=paddle.load(
            path=str(
                "saved_models/%s/discriminator_%d.pth" % (opt.dataset_name, opt.epoch)
            )
        )
    )
else:
    generator.apply(weights_init_normal)
    discriminator.apply(weights_init_normal)
optimizer_G = paddle.optimizer.Adam(
    parameters=generator.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
optimizer_D = paddle.optimizer.Adam(
    parameters=discriminator.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
transforms_ = [
    paddle.vision.transforms.Resize(
        size=(opt.img_height, opt.img_width), interpolation=Image.BICUBIC
    ),
    paddle.vision.transforms.ToTensor(),
    paddle.vision.transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
]
dataloader = paddle.io.DataLoader(
    dataset=ImageDataset("../../data/%s" % opt.dataset_name, transforms_=transforms_),
    batch_size=opt.batch_size,
    shuffle=True,
    num_workers=opt.n_cpu,
)
val_dataloader = paddle.io.DataLoader(
    dataset=ImageDataset(
        "../../data/%s" % opt.dataset_name, transforms_=transforms_, mode="val"
    ),
    batch_size=10,
    shuffle=True,
    num_workers=1,
)
Tensor = paddle.float32 if cuda else paddle.FloatTensor


def sample_images(batches_done):
    """Saves a generated sample from the validation set"""
    imgs = next(iter(val_dataloader))
    real_A = imgs["B"].astype(Tensor)
    real_B = imgs["A"].astype(Tensor)
    fake_B = generator(real_A)
    img_sample = paddle.cat((real_A.data, fake_B.data, real_B.data), -2)
>>>>>>    torchvision.utils.save_image(
        img_sample,
        "images/%s/%s.png" % (opt.dataset_name, batches_done),
        nrow=5,
        normalize=True,
    )


prev_time = time.time()
for epoch in range(opt.epoch, opt.n_epochs):
    for i, batch in enumerate(dataloader):
        real_A = batch["B"].astype(Tensor)
        real_B = batch["A"].astype(Tensor)
        Tensor(np.ones((real_A.size(0), *patch))).stop_gradient = not False
        valid = Tensor(np.ones((real_A.size(0), *patch)))
        Tensor(np.zeros((real_A.size(0), *patch))).stop_gradient = not False
        fake = Tensor(np.zeros((real_A.size(0), *patch)))
        optimizer_G.clear_gradients(set_to_zero=False)
        fake_B = generator(real_A)
        pred_fake = discriminator(fake_B, real_A)
        loss_GAN = criterion_GAN(pred_fake, valid)
        loss_pixel = criterion_pixelwise(fake_B, real_B)
        loss_G = loss_GAN + lambda_pixel * loss_pixel
        loss_G.backward()
        optimizer_G.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        pred_real = discriminator(real_B, real_A)
        loss_real = criterion_GAN(pred_real, valid)
        pred_fake = discriminator(fake_B.detach(), real_A)
        loss_fake = criterion_GAN(pred_fake, fake)
        loss_D = 0.5 * (loss_real + loss_fake)
        loss_D.backward()
        optimizer_D.step()
        batches_done = epoch * len(dataloader) + i
        batches_left = opt.n_epochs * len(dataloader) - batches_done
        time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
        prev_time = time.time()
        sys.stdout.write(
            "\r[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f, pixel: %f, adv: %f] ETA: %s"
            % (
                epoch,
                opt.n_epochs,
                i,
                len(dataloader),
                loss_D.item(),
                loss_G.item(),
                loss_pixel.item(),
                loss_GAN.item(),
                time_left,
            )
        )
        if batches_done % opt.sample_interval == 0:
            sample_images(batches_done)
    if opt.checkpoint_interval != -1 and epoch % opt.checkpoint_interval == 0:
        paddle.save(
            obj=generator.state_dict(),
            path="saved_models/%s/generator_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=discriminator.state_dict(),
            path="saved_models/%s/discriminator_%d.pth" % (opt.dataset_name, epoch),
        )
