import os

import paddle

"""
Super-resolution of CelebA using Generative Adversarial Networks.
The dataset can be downloaded from: https://www.dropbox.com/sh/8oqt9vytwxb3s4r/AADIKlz8PR9zr6Y20qbkunrba/Img/img_align_celeba.zip?dl=0
(if not available there see if options are listed at http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
Instrustion on running the script:
1. Download the dataset from the provided link
2. Save the folder 'img_align_celeba' to '../../data/'
4. Run the sript using command 'python3 srgan.py'
"""
import argparse
import itertools
import math
import sys

import numpy as np
from datasets import *
from models import *

os.makedirs("images", exist_ok=True)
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
    default=-1,
    help="interval between model checkpoints",
)
opt = parser.parse_args()
print(opt)
cuda = paddle.device.cuda.device_count() >= 1
hr_shape = opt.hr_height, opt.hr_width
generator = GeneratorResNet()
discriminator = Discriminator(input_shape=(opt.channels, *hr_shape))
feature_extractor = FeatureExtractor()
feature_extractor.eval()
criterion_GAN = paddle.nn.MSELoss()
criterion_content = paddle.nn.L1Loss()
if cuda:
    generator = generator.cuda()
    discriminator = discriminator.cuda()
    feature_extractor = feature_extractor.cuda()
    criterion_GAN = criterion_GAN.cuda()
    criterion_content = criterion_content.cuda()
if opt.epoch != 0:
    generator.set_state_dict(
        state_dict=paddle.load(path=str("saved_models/generator_%d.pth"))
    )
    discriminator.set_state_dict(
        state_dict=paddle.load(path=str("saved_models/discriminator_%d.pth"))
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
Tensor = paddle.float32 if cuda else paddle.Tensor
dataloader = paddle.io.DataLoader(
    dataset=ImageDataset("../../data/%s" % opt.dataset_name, hr_shape=hr_shape),
    batch_size=opt.batch_size,
    shuffle=True,
    num_workers=opt.n_cpu,
)
for epoch in range(opt.epoch, opt.n_epochs):
    for i, imgs in enumerate(dataloader):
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
        loss_GAN = criterion_GAN(discriminator(gen_hr), valid)
        gen_features = feature_extractor(gen_hr)
        real_features = feature_extractor(imgs_hr)
        loss_content = criterion_content(gen_features, real_features.detach())
        loss_G = loss_content + 0.001 * loss_GAN
        loss_G.backward()
        optimizer_G.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        loss_real = criterion_GAN(discriminator(imgs_hr), valid)
        loss_fake = criterion_GAN(discriminator(gen_hr.detach()), fake)
        loss_D = (loss_real + loss_fake) / 2
        loss_D.backward()
        optimizer_D.step()
        sys.stdout.write(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
            % (epoch, opt.n_epochs, i, len(dataloader), loss_D.item(), loss_G.item())
        )
        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
            imgs_lr = paddle.nn.functional.interpolate(x=imgs_lr, scale_factor=4)
>>>>>>            gen_hr = torchvision.utils.make_grid(gen_hr, nrow=1, normalize=True)
>>>>>>            imgs_lr = torchvision.utils.make_grid(imgs_lr, nrow=1, normalize=True)
            img_grid = paddle.cat((imgs_lr, gen_hr), -1)
>>>>>>            torchvision.utils.save_image(
                img_grid, "images/%d.png" % batches_done, normalize=False
            )
    if opt.checkpoint_interval != -1 and epoch % opt.checkpoint_interval == 0:
        paddle.save(
            obj=generator.state_dict(), path="saved_models/generator_%d.pth" % epoch
        )
        paddle.save(
            obj=discriminator.state_dict(),
            path="saved_models/discriminator_%d.pth" % epoch,
        )
