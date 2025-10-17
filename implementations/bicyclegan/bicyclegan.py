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
    "--dataset_name", type=str, default="edges2shoes", help="name of the dataset"
)
parser.add_argument("--batch_size", type=int, default=8, help="size of the batches")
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
    "--n_cpu",
    type=int,
    default=8,
    help="number of cpu threads to use during batch generation",
)
parser.add_argument("--img_height", type=int, default=128, help="size of image height")
parser.add_argument("--img_width", type=int, default=128, help="size of image width")
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument("--latent_dim", type=int, default=8, help="number of latent codes")
parser.add_argument(
    "--sample_interval",
    type=int,
    default=400,
    help="interval between saving generator samples",
)
parser.add_argument(
    "--checkpoint_interval",
    type=int,
    default=-1,
    help="interval between model checkpoints",
)
parser.add_argument(
    "--lambda_pixel", type=float, default=10, help="pixelwise loss weight"
)
parser.add_argument(
    "--lambda_latent", type=float, default=0.5, help="latent loss weight"
)
parser.add_argument(
    "--lambda_kl", type=float, default=0.01, help="kullback-leibler loss weight"
)
opt = parser.parse_args()
print(opt)
os.makedirs("images/%s" % opt.dataset_name, exist_ok=True)
os.makedirs("saved_models/%s" % opt.dataset_name, exist_ok=True)
cuda = True if paddle.device.cuda.device_count() >= 1 else False
input_shape = opt.channels, opt.img_height, opt.img_width
mae_loss = paddle.nn.L1Loss()
generator = Generator(opt.latent_dim, input_shape)
encoder = Encoder(opt.latent_dim, input_shape)
D_VAE = MultiDiscriminator(input_shape)
D_LR = MultiDiscriminator(input_shape)
if cuda:
    generator = generator.cuda()
    encoder.cuda()
    D_VAE = D_VAE.cuda()
    D_LR = D_LR.cuda()
    mae_loss.cuda()
if opt.epoch != 0:
    generator.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/generator_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    encoder.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/encoder_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    D_VAE.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/D_VAE_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    D_LR.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/D_LR_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
else:
    generator.apply(weights_init_normal)
    D_VAE.apply(weights_init_normal)
    D_LR.apply(weights_init_normal)
optimizer_E = paddle.optimizer.Adam(
    parameters=encoder.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
optimizer_G = paddle.optimizer.Adam(
    parameters=generator.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
optimizer_D_VAE = paddle.optimizer.Adam(
    parameters=D_VAE.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
optimizer_D_LR = paddle.optimizer.Adam(
    parameters=D_LR.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
Tensor = paddle.float32 if cuda else paddle.Tensor
dataloader = paddle.io.DataLoader(
    dataset=ImageDataset("../../data/%s" % opt.dataset_name, input_shape),
    batch_size=opt.batch_size,
    shuffle=True,
    num_workers=opt.n_cpu,
)
val_dataloader = paddle.io.DataLoader(
    dataset=ImageDataset("../../data/%s" % opt.dataset_name, input_shape, mode="val"),
    batch_size=8,
    shuffle=True,
    num_workers=1,
)


def sample_images(batches_done):
    """Saves a generated sample from the validation set"""
    generator.eval()
    imgs = next(iter(val_dataloader))
    img_samples = None
    for img_A, img_B in zip(imgs["A"], imgs["B"]):
        real_A = img_A.view(1, *img_A.shape).repeat(opt.latent_dim, 1, 1, 1)
        real_A = real_A.astype(Tensor)
        sampled_z = Tensor(np.random.normal(0, 1, (opt.latent_dim, opt.latent_dim)))
        fake_B = generator(real_A, sampled_z)
        fake_B = paddle.cat([x for x in fake_B.data.cpu()], -1)
        img_sample = paddle.cat((img_A, fake_B), -1)
        img_sample = img_sample.view(1, *img_sample.shape)
        img_samples = (
            img_sample
            if img_samples is None
            else paddle.cat((img_samples, img_sample), -2)
        )
>>>>>>    torchvision.utils.save_image(
        img_samples,
        "images/%s/%s.png" % (opt.dataset_name, batches_done),
        nrow=8,
        normalize=True,
    )
    generator.train()


def reparameterization(mu, logvar):
    std = paddle.exp(x=logvar / 2)
    sampled_z = Tensor(np.random.normal(0, 1, (mu.size(0), opt.latent_dim)))
    z = sampled_z * std + mu
    return z


valid = 1
fake = 0
prev_time = time.time()
for epoch in range(opt.epoch, opt.n_epochs):
    for i, batch in enumerate(dataloader):
        real_A = batch["A"].astype(Tensor)
        real_B = batch["B"].astype(Tensor)
        optimizer_E.clear_gradients(set_to_zero=False)
        optimizer_G.clear_gradients(set_to_zero=False)
        mu, logvar = encoder(real_B)
        encoded_z = reparameterization(mu, logvar)
        fake_B = generator(real_A, encoded_z)
        loss_pixel = mae_loss(fake_B, real_B)
        loss_kl = 0.5 * paddle.sum(paddle.exp(x=logvar) + mu**2 - logvar - 1)
        loss_VAE_GAN = D_VAE.compute_loss(fake_B, valid)
        sampled_z = Tensor(np.random.normal(0, 1, (real_A.size(0), opt.latent_dim)))
        _fake_B = generator(real_A, sampled_z)
        loss_LR_GAN = D_LR.compute_loss(_fake_B, valid)
        loss_GE = (
            loss_VAE_GAN
            + loss_LR_GAN
            + opt.lambda_pixel * loss_pixel
            + opt.lambda_kl * loss_kl
        )
        loss_GE.backward(retain_graph=True)
        optimizer_E.step()
        _mu, _ = encoder(_fake_B)
        loss_latent = opt.lambda_latent * mae_loss(_mu, sampled_z)
        loss_latent.backward()
        optimizer_G.step()
        optimizer_D_VAE.clear_gradients(set_to_zero=False)
        loss_D_VAE = D_VAE.compute_loss(real_B, valid) + D_VAE.compute_loss(
            fake_B.detach(), fake
        )
        loss_D_VAE.backward()
        optimizer_D_VAE.step()
        optimizer_D_LR.clear_gradients(set_to_zero=False)
        loss_D_LR = D_LR.compute_loss(real_B, valid) + D_LR.compute_loss(
            _fake_B.detach(), fake
        )
        loss_D_LR.backward()
        optimizer_D_LR.step()
        batches_done = epoch * len(dataloader) + i
        batches_left = opt.n_epochs * len(dataloader) - batches_done
        time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
        prev_time = time.time()
        sys.stdout.write(
            "\r[Epoch %d/%d] [Batch %d/%d] [D VAE_loss: %f, LR_loss: %f] [G loss: %f, pixel: %f, kl: %f, latent: %f] ETA: %s"
            % (
                epoch,
                opt.n_epochs,
                i,
                len(dataloader),
                loss_D_VAE.item(),
                loss_D_LR.item(),
                loss_GE.item(),
                loss_pixel.item(),
                loss_kl.item(),
                loss_latent.item(),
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
            obj=encoder.state_dict(),
            path="saved_models/%s/encoder_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=D_VAE.state_dict(),
            path="saved_models/%s/D_VAE_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=D_LR.state_dict(),
            path="saved_models/%s/D_LR_%d.pth" % (opt.dataset_name, epoch),
        )
