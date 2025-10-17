import argparse
import datetime
import itertools
import math
import os
import sys
import time

import numpy as np
import paddle
import scipy
from datasets import *
from models import *

os.makedirs("images", exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument("--epoch", type=int, default=0, help="epoch to start training from")
parser.add_argument(
    "--n_epochs", type=int, default=200, help="number of epochs of training"
)
parser.add_argument("--batch_size", type=int, default=8, help="size of the batches")
parser.add_argument(
    "--dataset_name", type=str, default="edges2shoes", help="name of the dataset"
)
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
parser.add_argument(
    "--img_size", type=int, default=128, help="size of each image dimension"
)
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument(
    "--n_critic",
    type=int,
    default=5,
    help="number of training steps for discriminator per iter",
)
parser.add_argument(
    "--sample_interval", type=int, default=200, help="interval betwen image samples"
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
img_shape = opt.channels, opt.img_size, opt.img_size
cuda = True if paddle.device.cuda.device_count() >= 1 else False
cycle_loss = paddle.nn.L1Loss()
lambda_adv = 1
lambda_cycle = 10
lambda_gp = 10
G_AB = Generator()
G_BA = Generator()
D_A = Discriminator()
D_B = Discriminator()
if cuda:
    G_AB.cuda()
    G_BA.cuda()
    D_A.cuda()
    D_B.cuda()
    cycle_loss.cuda()
if opt.epoch != 0:
    G_AB.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/G_AB_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    G_BA.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/G_BA_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    D_A.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/D_A_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
    D_B.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/%s/D_B_%d.pth" % (opt.dataset_name, opt.epoch))
        )
    )
else:
    G_AB.apply(weights_init_normal)
    G_BA.apply(weights_init_normal)
    D_A.apply(weights_init_normal)
    D_B.apply(weights_init_normal)
transforms_ = [
    paddle.vision.transforms.Resize(
        size=(opt.img_size, opt.img_size), interpolation=Image.BICUBIC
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
        "../../data/%s" % opt.dataset_name, mode="val", transforms_=transforms_
    ),
    batch_size=16,
    shuffle=True,
    num_workers=1,
)
optimizer_G = paddle.optimizer.Adam(
    parameters=itertools.chain(G_AB.parameters(), G_BA.parameters()),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
optimizer_D_A = paddle.optimizer.Adam(
    parameters=D_A.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
optimizer_D_B = paddle.optimizer.Adam(
    parameters=D_B.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
FloatTensor = paddle.float32 if cuda else paddle.FloatTensor
LongTensor = paddle.int64 if cuda else paddle.LongTensor


def compute_gradient_penalty(D, real_samples, fake_samples):
    """Calculates the gradient penalty loss for WGAN GP"""
    alpha = FloatTensor(np.random.random((real_samples.size(0), 1, 1, 1)))
    out_2 = alpha * real_samples + (1 - alpha) * fake_samples
    out_2.stop_gradient = not True
    interpolates = out_2
    validity = D(interpolates)
    FloatTensor(np.ones(validity.shape)).stop_gradient = not False
    fake = FloatTensor(np.ones(validity.shape))
>>>>>>    gradients = torch.autograd.grad(
        outputs=validity,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty


def sample_images(batches_done):
    """Saves a generated sample from the test set"""
    imgs = next(iter(val_dataloader))
    real_A = imgs["A"].astype(FloatTensor)
    fake_B = G_AB(real_A)
    AB = paddle.cat((real_A.data, fake_B.data), -2)
    real_B = imgs["B"].astype(FloatTensor)
    fake_A = G_BA(real_B)
    BA = paddle.cat((real_B.data, fake_A.data), -2)
    img_sample = paddle.cat((AB, BA), 0)
>>>>>>    torchvision.utils.save_image(
        img_sample,
        "images/%s/%s.png" % (opt.dataset_name, batches_done),
        nrow=8,
        normalize=True,
    )


batches_done = 0
prev_time = time.time()
for epoch in range(opt.n_epochs):
    for i, batch in enumerate(dataloader):
        imgs_A = batch["A"].astype(FloatTensor)
        imgs_B = batch["B"].astype(FloatTensor)
        optimizer_D_A.clear_gradients(set_to_zero=False)
        optimizer_D_B.clear_gradients(set_to_zero=False)
        fake_A = G_BA(imgs_B).detach()
        fake_B = G_AB(imgs_A).detach()
        gp_A = compute_gradient_penalty(D_A, imgs_A.data, fake_A.data)
        D_A_loss = (
            -paddle.mean(D_A(imgs_A)) + paddle.mean(D_A(fake_A)) + lambda_gp * gp_A
        )
        gp_B = compute_gradient_penalty(D_B, imgs_B.data, fake_B.data)
        D_B_loss = (
            -paddle.mean(D_B(imgs_B)) + paddle.mean(D_B(fake_B)) + lambda_gp * gp_B
        )
        D_loss = D_A_loss + D_B_loss
        D_loss.backward()
        optimizer_D_A.step()
        optimizer_D_B.step()
        if i % opt.n_critic == 0:
            optimizer_G.clear_gradients(set_to_zero=False)
            fake_A = G_BA(imgs_B)
            fake_B = G_AB(imgs_A)
            recov_A = G_BA(fake_B)
            recov_B = G_AB(fake_A)
            G_adv = -paddle.mean(D_A(fake_A)) - paddle.mean(D_B(fake_B))
            G_cycle = cycle_loss(recov_A, imgs_A) + cycle_loss(recov_B, imgs_B)
            G_loss = lambda_adv * G_adv + lambda_cycle * G_cycle
            G_loss.backward()
            optimizer_G.step()
            batches_left = opt.n_epochs * len(dataloader) - batches_done
            time_left = datetime.timedelta(
                seconds=batches_left * (time.time() - prev_time) / opt.n_critic
            )
            prev_time = time.time()
            sys.stdout.write(
                "\r[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f, cycle: %f] ETA: %s"
                % (
                    epoch,
                    opt.n_epochs,
                    i,
                    len(dataloader),
                    D_loss.item(),
                    G_adv.data.item(),
                    G_cycle.item(),
                    time_left,
                )
            )
        if batches_done % opt.sample_interval == 0:
            sample_images(batches_done)
        batches_done += 1
    if opt.checkpoint_interval != -1 and epoch % opt.checkpoint_interval == 0:
        paddle.save(
            obj=G_AB.state_dict(),
            path="saved_models/%s/G_AB_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=G_BA.state_dict(),
            path="saved_models/%s/G_BA_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=D_A.state_dict(),
            path="saved_models/%s/D_A_%d.pth" % (opt.dataset_name, epoch),
        )
        paddle.save(
            obj=D_B.state_dict(),
            path="saved_models/%s/D_B_%d.pth" % (opt.dataset_name, epoch),
        )
