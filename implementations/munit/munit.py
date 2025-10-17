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
parser.add_argument("--img_height", type=int, default=128, help="size of image height")
parser.add_argument("--img_width", type=int, default=128, help="size of image width")
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument(
    "--sample_interval", type=int, default=400, help="interval saving generator samples"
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
    "--n_residual",
    type=int,
    default=3,
    help="number of residual blocks in encoder / decoder",
)
parser.add_argument(
    "--dim", type=int, default=64, help="number of filters in first encoder layer"
)
parser.add_argument(
    "--style_dim", type=int, default=8, help="dimensionality of the style code"
)
opt = parser.parse_args()
print(opt)
cuda = paddle.device.cuda.device_count() >= 1
os.makedirs("images/%s" % opt.dataset_name, exist_ok=True)
os.makedirs("saved_models/%s" % opt.dataset_name, exist_ok=True)
criterion_recon = paddle.nn.L1Loss()
Enc1 = Encoder(
    dim=opt.dim,
    n_downsample=opt.n_downsample,
    n_residual=opt.n_residual,
    style_dim=opt.style_dim,
)
Dec1 = Decoder(
    dim=opt.dim,
    n_upsample=opt.n_downsample,
    n_residual=opt.n_residual,
    style_dim=opt.style_dim,
)
Enc2 = Encoder(
    dim=opt.dim,
    n_downsample=opt.n_downsample,
    n_residual=opt.n_residual,
    style_dim=opt.style_dim,
)
Dec2 = Decoder(
    dim=opt.dim,
    n_upsample=opt.n_downsample,
    n_residual=opt.n_residual,
    style_dim=opt.style_dim,
)
D1 = MultiDiscriminator()
D2 = MultiDiscriminator()
if cuda:
    Enc1 = Enc1.cuda()
    Dec1 = Dec1.cuda()
    Enc2 = Enc2.cuda()
    Dec2 = Dec2.cuda()
    D1 = D1.cuda()
    D2 = D2.cuda()
    criterion_recon.cuda()
if opt.epoch != 0:
    Enc1.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/Enc1_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    Dec1.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/Dec1_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    Enc2.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/Enc2_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    Dec2.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/Dec2_%d.pth" % (opt.dataset_name, opt.epoch))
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
    Enc1.apply(weights_init_normal)
    Dec1.apply(weights_init_normal)
    Enc2.apply(weights_init_normal)
    Dec2.apply(weights_init_normal)
    D1.apply(weights_init_normal)
    D2.apply(weights_init_normal)
lambda_gan = 1
lambda_id = 10
lambda_style = 1
lambda_cont = 1
lambda_cyc = 0
optimizer_G = paddle.optimizer.Adam(
    parameters=itertools.chain(
        Enc1.parameters(), Dec1.parameters(), Enc2.parameters(), Dec2.parameters()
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
    batch_size=5,
    shuffle=True,
    num_workers=1,
)


def sample_images(batches_done):
    """Saves a generated sample from the validation set"""
    imgs = next(iter(val_dataloader))
    img_samples = None
    for img1, img2 in zip(imgs["A"], imgs["B"]):
        X1 = img1.unsqueeze(0).repeat(opt.style_dim, 1, 1, 1)
        X1 = X1.astype(Tensor)
        s_code = np.random.uniform(-1, 1, (opt.style_dim, opt.style_dim))
        s_code = Tensor(s_code)
        c_code_1, _ = Enc1(X1)
        X12 = Dec2(c_code_1, s_code)
        X12 = paddle.cat([x for x in X12.data.cpu()], -1)
        img_sample = paddle.cat((img1, X12), -1).unsqueeze(0)
        img_samples = (
            img_sample
            if img_samples is None
            else paddle.cat((img_samples, img_sample), -2)
        )
>>>>>>    torchvision.utils.save_image(
        img_samples,
        "images/%s/%s.png" % (opt.dataset_name, batches_done),
        nrow=5,
        normalize=True,
    )


valid = 1
fake = 0
prev_time = time.time()
for epoch in range(opt.epoch, opt.n_epochs):
    for i, batch in enumerate(dataloader):
        X1 = batch["A"].astype(Tensor)
        X2 = batch["B"].astype(Tensor)
        style_1 = paddle.randn(X1.size(0), opt.style_dim, 1, 1).astype(Tensor)
        style_2 = paddle.randn(X1.size(0), opt.style_dim, 1, 1).astype(Tensor)
        optimizer_G.clear_gradients(set_to_zero=False)
        c_code_1, s_code_1 = Enc1(X1)
        c_code_2, s_code_2 = Enc2(X2)
        X11 = Dec1(c_code_1, s_code_1)
        X22 = Dec2(c_code_2, s_code_2)
        X21 = Dec1(c_code_2, style_1)
        X12 = Dec2(c_code_1, style_2)
        c_code_21, s_code_21 = Enc1(X21)
        c_code_12, s_code_12 = Enc2(X12)
        X121 = Dec1(c_code_12, s_code_1) if lambda_cyc > 0 else 0
        X212 = Dec2(c_code_21, s_code_2) if lambda_cyc > 0 else 0
        loss_GAN_1 = lambda_gan * D1.compute_loss(X21, valid)
        loss_GAN_2 = lambda_gan * D2.compute_loss(X12, valid)
        loss_ID_1 = lambda_id * criterion_recon(X11, X1)
        loss_ID_2 = lambda_id * criterion_recon(X22, X2)
        loss_s_1 = lambda_style * criterion_recon(s_code_21, style_1)
        loss_s_2 = lambda_style * criterion_recon(s_code_12, style_2)
        loss_c_1 = lambda_cont * criterion_recon(c_code_12, c_code_1.detach())
        loss_c_2 = lambda_cont * criterion_recon(c_code_21, c_code_2.detach())
        loss_cyc_1 = lambda_cyc * criterion_recon(X121, X1) if lambda_cyc > 0 else 0
        loss_cyc_2 = lambda_cyc * criterion_recon(X212, X2) if lambda_cyc > 0 else 0
        loss_G = (
            loss_GAN_1
            + loss_GAN_2
            + loss_ID_1
            + loss_ID_2
            + loss_s_1
            + loss_s_2
            + loss_c_1
            + loss_c_2
            + loss_cyc_1
            + loss_cyc_2
        )
        loss_G.backward()
        optimizer_G.step()
        optimizer_D1.clear_gradients(set_to_zero=False)
        loss_D1 = D1.compute_loss(X1, valid) + D1.compute_loss(X21.detach(), fake)
        loss_D1.backward()
        optimizer_D1.step()
        optimizer_D2.clear_gradients(set_to_zero=False)
        loss_D2 = D2.compute_loss(X2, valid) + D2.compute_loss(X12.detach(), fake)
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
            obj=Enc1.state_dict(),
            path="saved_models/%s/Enc1_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=Dec1.state_dict(),
            path="saved_models/%s/Dec1_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=Enc2.state_dict(),
            path="saved_models/%s/Enc2_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=Dec2.state_dict(),
            path="saved_models/%s/Dec2_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=D1.state_dict(),
            path="saved_models/%s/D1_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=D2.state_dict(),
            path="saved_models/%s/D2_%d.pth" % (opt.dataset_name, epoch),
        )
