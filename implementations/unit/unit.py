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
    "--dataset_name", type=str, default="apple2orange", help="name of the dataset"
)
parser.add_argument("--batch_size", type=int, default=1, help="size of the batches")
parser.add_argument("--lr", type=float, default=0.0001, help="adam: learning rate")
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
    default=100,
    help="interval between saving generator samples",
)
parser.add_argument(
    "--checkpoint_interval",
    type=int,
    default=-1,
    help="interval between saving model checkpoints",
)
parser.add_argument(
    "--n_downsample", type=int, default=2, help="number downsampling layers in encoder"
)
parser.add_argument(
    "--dim", type=int, default=64, help="number of filters in first encoder layer"
)
opt = parser.parse_args()
print(opt)
cuda = True if paddle.device.cuda.device_count() >= 1 else False
os.makedirs("images/%s" % opt.dataset_name, exist_ok=True)
os.makedirs("saved_models/%s" % opt.dataset_name, exist_ok=True)
criterion_GAN = paddle.nn.MSELoss()
criterion_pixel = paddle.nn.L1Loss()
input_shape = opt.channels, opt.img_height, opt.img_width
shared_dim = opt.dim * 2**opt.n_downsample
shared_E = ResidualBlock(features=shared_dim)
E1 = Encoder(dim=opt.dim, n_downsample=opt.n_downsample, shared_block=shared_E)
E2 = Encoder(dim=opt.dim, n_downsample=opt.n_downsample, shared_block=shared_E)
shared_G = ResidualBlock(features=shared_dim)
G1 = Generator(dim=opt.dim, n_upsample=opt.n_downsample, shared_block=shared_G)
G2 = Generator(dim=opt.dim, n_upsample=opt.n_downsample, shared_block=shared_G)
D1 = Discriminator(input_shape)
D2 = Discriminator(input_shape)
if cuda:
    E1 = E1.cuda()
    E2 = E2.cuda()
    G1 = G1.cuda()
    G2 = G2.cuda()
    D1 = D1.cuda()
    D2 = D2.cuda()
    criterion_GAN.cuda()
    criterion_pixel.cuda()
if opt.epoch != 0:
    E1.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/E1_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    E2.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/E2_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    G1.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/G1_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    G2.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/G2_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    D1.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/D1_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    D2.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/D2_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
else:
    E1.apply(weights_init_normal)
    E2.apply(weights_init_normal)
    G1.apply(weights_init_normal)
    G2.apply(weights_init_normal)
    D1.apply(weights_init_normal)
    D2.apply(weights_init_normal)
lambda_0 = 10
lambda_1 = 0.1
lambda_2 = 100
lambda_3 = 0.1
lambda_4 = 100
optimizer_G = paddle.optimizer.Adam(
    parameters=itertools.chain(
        E1.parameters(), E2.parameters(), G1.parameters(), G2.parameters()
    ),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
optimizer_D1 = paddle.optimizer.Adam(
    parameters=D1.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
optimizer_D2 = paddle.optimizer.Adam(
    parameters=D2.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
tmp_lr = paddle.optimizer.lr.LambdaDecay(
    lr_lambda=LambdaLR(opt.n_epochs, opt.epoch, opt.decay_epoch).step,
    learning_rate=optimizer_G.get_lr(),
)
optimizer_G.set_lr_scheduler(tmp_lr)
lr_scheduler_G = tmp_lr
tmp_lr = paddle.optimizer.lr.LambdaDecay(
    lr_lambda=LambdaLR(opt.n_epochs, opt.epoch, opt.decay_epoch).step,
    learning_rate=optimizer_D1.get_lr(),
)
optimizer_D1.set_lr_scheduler(tmp_lr)
lr_scheduler_D1 = tmp_lr
tmp_lr = paddle.optimizer.lr.LambdaDecay(
    lr_lambda=LambdaLR(opt.n_epochs, opt.epoch, opt.decay_epoch).step,
    learning_rate=optimizer_D2.get_lr(),
)
optimizer_D2.set_lr_scheduler(tmp_lr)
lr_scheduler_D2 = tmp_lr
Tensor = paddle.float32 if cuda else paddle.Tensor
transforms_ = [
    paddle.vision.transforms.Resize(
        size=int(opt.img_height * 1.12), interpolation=Image.BICUBIC
    ),
    paddle.vision.transforms.RandomCrop(size=(opt.img_height, opt.img_width)),
    paddle.vision.transforms.RandomHorizontalFlip(),
    paddle.vision.transforms.ToTensor(),
    paddle.vision.transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
]
dataloader = paddle.io.DataLoader(
    dataset=ImageDataset(
        "../../data/%s" % opt.dataset_name, transforms_=transforms_, unaligned=True
    ),
    batch_size=opt.batch_size,
    shuffle=True,
    num_workers=opt.n_cpu,
)
val_dataloader = paddle.io.DataLoader(
    dataset=ImageDataset(
        "../../data/%s" % opt.dataset_name,
        transforms_=transforms_,
        unaligned=True,
        mode="test",
    ),
    batch_size=5,
    shuffle=True,
    num_workers=1,
)


def sample_images(batches_done):
    """Saves a generated sample from the test set"""
    imgs = next(iter(val_dataloader))
    X1 = imgs["A"].astype(Tensor)
    X2 = imgs["B"].astype(Tensor)
    _, Z1 = E1(X1)
    _, Z2 = E2(X2)
    fake_X1 = G1(Z2)
    fake_X2 = G2(Z1)
    img_sample = paddle.cat((X1.data, fake_X2.data, X2.data, fake_X1.data), 0)
>>>>>>    torchvision.utils.save_image(
        img_sample,
        "images/%s/%s.png" % (opt.dataset_name, batches_done),
        nrow=5,
        normalize=True,
    )


def compute_kl(mu):
    mu_2 = paddle.pow(mu, 2)
    loss = paddle.mean(mu_2)
    return loss


prev_time = time.time()
for epoch in range(opt.epoch, opt.n_epochs):
    for i, batch in enumerate(dataloader):
        X1 = batch["A"].astype(Tensor)
        X2 = batch["B"].astype(Tensor)
        Tensor(np.ones((X1.size(0), *D1.output_shape))).stop_gradient = not False
        valid = Tensor(np.ones((X1.size(0), *D1.output_shape)))
        Tensor(np.zeros((X1.size(0), *D1.output_shape))).stop_gradient = not False
        fake = Tensor(np.zeros((X1.size(0), *D1.output_shape)))
        optimizer_G.clear_gradients(set_to_zero=False)
        mu1, Z1 = E1(X1)
        mu2, Z2 = E2(X2)
        recon_X1 = G1(Z1)
        recon_X2 = G2(Z2)
        fake_X1 = G1(Z2)
        fake_X2 = G2(Z1)
        mu1_, Z1_ = E1(fake_X1)
        mu2_, Z2_ = E2(fake_X2)
        cycle_X1 = G1(Z2_)
        cycle_X2 = G2(Z1_)
        loss_GAN_1 = lambda_0 * criterion_GAN(D1(fake_X1), valid)
        loss_GAN_2 = lambda_0 * criterion_GAN(D2(fake_X2), valid)
        loss_KL_1 = lambda_1 * compute_kl(mu1)
        loss_KL_2 = lambda_1 * compute_kl(mu2)
        loss_ID_1 = lambda_2 * criterion_pixel(recon_X1, X1)
        loss_ID_2 = lambda_2 * criterion_pixel(recon_X2, X2)
        loss_KL_1_ = lambda_3 * compute_kl(mu1_)
        loss_KL_2_ = lambda_3 * compute_kl(mu2_)
        loss_cyc_1 = lambda_4 * criterion_pixel(cycle_X1, X1)
        loss_cyc_2 = lambda_4 * criterion_pixel(cycle_X2, X2)
        loss_G = (
            loss_KL_1
            + loss_KL_2
            + loss_ID_1
            + loss_ID_2
            + loss_GAN_1
            + loss_GAN_2
            + loss_KL_1_
            + loss_KL_2_
            + loss_cyc_1
            + loss_cyc_2
        )
        loss_G.backward()
        optimizer_G.step()
        optimizer_D1.clear_gradients(set_to_zero=False)
        loss_D1 = criterion_GAN(D1(X1), valid) + criterion_GAN(
            D1(fake_X1.detach()), fake
        )
        loss_D1.backward()
        optimizer_D1.step()
        optimizer_D2.clear_gradients(set_to_zero=False)
        loss_D2 = criterion_GAN(D2(X2), valid) + criterion_GAN(
            D2(fake_X2.detach()), fake
        )
        loss_D2.backward()
        optimizer_D2.step()
        batches_done = epoch * len(dataloader) + i
        batches_left = opt.n_epochs * len(dataloader) - batches_done
        time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
        prev_time = time.time()
        sys.stdout.write(
            "\r[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f] ETA: %s"
            % (
                epoch,
                opt.n_epochs,
                i,
                len(dataloader),
                (loss_D1 + loss_D2).item(),
                loss_G.item(),
                time_left,
            )
        )
        if batches_done % opt.sample_interval == 0:
            sample_images(batches_done)
    lr_scheduler_G.step()
    lr_scheduler_D1.step()
    lr_scheduler_D2.step()
    if opt.checkpoint_interval != -1 and epoch % opt.checkpoint_interval == 0:
        paddle.save(
            obj=E1.state_dict(),
            path="saved_models/%s/E1_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=E2.state_dict(),
            path="saved_models/%s/E2_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=G1.state_dict(),
            path="saved_models/%s/G1_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=G2.state_dict(),
            path="saved_models/%s/G2_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=D1.state_dict(),
            path="saved_models/%s/D1_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=D2.state_dict(),
            path="saved_models/%s/D2_%d.pth" % (opt.dataset_name, epoch),
        )
