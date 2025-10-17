import os

import paddle

"""
Super-resolution of CelebA using Generative Adversarial Networks.
The dataset can be downloaded from: https://www.dropbox.com/sh/8oqt9vytwxb3s4r/AADIKlz8PR9zr6Y20qbkunrba/Img/img_align_celeba.zip?dl=0
(if not available there see if options are listed at http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
Instrustion on running the script:
1. Download the dataset from the provided link
2. Save the folder 'img_align_celeba' to '../../data/'
4. Run the sript using command 'python3 esrgan.py'
"""
import argparse
import itertools
import math
import sys

import numpy as np
from datasets import *
from models import *

os.makedirs("images/training", exist_ok=True)
os.makedirs("saved_models", exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument("--epoch", type=int, default=0, help="epoch to start training from")
parser.add_argument(
    "--n_epochs", type=int, default=200, help="number of epochs of training"
)
parser.add_argument(
    "--dataset_name", type=str, default="img_align_celeba", help="name of the dataset"
)
parser.add_argument("--batch_size", type=int, default=4, help="size of the batches")
parser.add_argument("--lr", type=float, default=0.0002, help="adam: learning rate")
parser.add_argument(
    "--b1",
    type=float,
    default=0.9,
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
parser.add_argument("--hr_height", type=int, default=256, help="high res. image height")
parser.add_argument("--hr_width", type=int, default=256, help="high res. image width")
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument(
    "--sample_interval",
    type=int,
    default=100,
    help="interval between saving image samples",
)
parser.add_argument(
    "--checkpoint_interval",
    type=int,
    default=5000,
    help="batch interval between model checkpoints",
)
parser.add_argument(
    "--residual_blocks",
    type=int,
    default=23,
    help="number of residual blocks in the generator",
)
parser.add_argument(
    "--warmup_batches",
    type=int,
    default=500,
    help="number of batches with pixel-wise loss only",
)
parser.add_argument(
    "--lambda_adv", type=float, default=0.005, help="adversarial loss weight"
)
parser.add_argument(
    "--lambda_pixel", type=float, default=0.01, help="pixel-wise loss weight"
)
opt = parser.parse_args()
print(opt)
device = device2str("cuda" if paddle.device.cuda.device_count() >= 1 else "cpu")
hr_shape = opt.hr_height, opt.hr_width
generator = GeneratorRRDB(
    opt.channels, filters=64, num_res_blocks=opt.residual_blocks
).to(device)
discriminator = Discriminator(input_shape=(opt.channels, *hr_shape)).to(device)
feature_extractor = FeatureExtractor().to(device)
feature_extractor.eval()
criterion_GAN = paddle.nn.BCEWithLogitsLoss().to(device)
criterion_content = paddle.nn.L1Loss().to(device)
criterion_pixel = paddle.nn.L1Loss().to(device)
if opt.epoch != 0:
    generator.set_state_dict(
        state_dict=paddle.load(path=str("saved_models/generator_%d.pth" % opt.epoch))
    )
    discriminator.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/discriminator_%d.pth" % opt.epoch)
        )
    )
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
Tensor = paddle.float32 if paddle.device.cuda.device_count() >= 1 else paddle.Tensor
dataloader = paddle.io.DataLoader(
    dataset=ImageDataset("../../data/%s" % opt.dataset_name, hr_shape=hr_shape),
    batch_size=opt.batch_size,
    shuffle=True,
    num_workers=opt.n_cpu,
)
for epoch in range(opt.epoch, opt.n_epochs):
    for i, imgs in enumerate(dataloader):
        batches_done = epoch * len(dataloader) + i
        imgs_lr = imgs["lr"].astype(Tensor)
        imgs_hr = imgs["hr"].astype(Tensor)
        Tensor(
            np.ones((imgs_lr.size(0), *discriminator.output_shape))
        ).stop_gradient = not False
        valid = Tensor(np.ones((imgs_lr.size(0), *discriminator.output_shape)))
        Tensor(
            np.zeros((imgs_lr.size(0), *discriminator.output_shape))
        ).stop_gradient = not False
        fake = Tensor(np.zeros((imgs_lr.size(0), *discriminator.output_shape)))
        optimizer_G.clear_gradients(set_to_zero=False)
        gen_hr = generator(imgs_lr)
        loss_pixel = criterion_pixel(gen_hr, imgs_hr)
        if batches_done < opt.warmup_batches:
            loss_pixel.backward()
            optimizer_G.step()
            print(
                "[Epoch %d/%d] [Batch %d/%d] [G pixel: %f]"
                % (epoch, opt.n_epochs, i, len(dataloader), loss_pixel.item())
            )
            continue
        pred_real = discriminator(imgs_hr).detach()
        pred_fake = discriminator(gen_hr)
        loss_GAN = criterion_GAN(pred_fake - pred_real.mean(0, keepdim=True), valid)
        gen_features = feature_extractor(gen_hr)
        real_features = feature_extractor(imgs_hr).detach()
        loss_content = criterion_content(gen_features, real_features)
        loss_G = (
            loss_content + opt.lambda_adv * loss_GAN + opt.lambda_pixel * loss_pixel
        )
        loss_G.backward()
        optimizer_G.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        pred_real = discriminator(imgs_hr)
        pred_fake = discriminator(gen_hr.detach())
        loss_real = criterion_GAN(pred_real - pred_fake.mean(0, keepdim=True), valid)
        loss_fake = criterion_GAN(pred_fake - pred_real.mean(0, keepdim=True), fake)
        loss_D = (loss_real + loss_fake) / 2
        loss_D.backward()
        optimizer_D.step()
        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f, content: %f, adv: %f, pixel: %f]"
            % (
                epoch,
                opt.n_epochs,
                i,
                len(dataloader),
                loss_D.item(),
                loss_G.item(),
                loss_content.item(),
                loss_GAN.item(),
                loss_pixel.item(),
            )
        )
        if batches_done % opt.sample_interval == 0:
            imgs_lr = paddle.nn.functional.interpolate(x=imgs_lr, scale_factor=4)
            img_grid = denormalize(paddle.cat((imgs_lr, gen_hr), -1))
>>>>>>            torchvision.utils.save_image(
                img_grid,
                "images/training/%d.png" % batches_done,
                nrow=1,
                normalize=False,
            )
        if batches_done % opt.checkpoint_interval == 0:
            paddle.save(
                obj=generator.state_dict(), path="saved_models/generator_%d.pth" % epoch
            )
            paddle.save(
                obj=discriminator.state_dict(),
                path="saved_models/discriminator_%d.pth" % epoch,
            )
