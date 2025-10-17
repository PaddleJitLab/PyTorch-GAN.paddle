import argparse
import datetime
import itertools
import math
import os
import time

import numpy as np
import paddle
from datasets import *
from models import *
from utils import *

parser = argparse.ArgumentParser()
parser.add_argument("--epoch", type=int, default=0, help="epoch to start training from")
parser.add_argument(
    "--n_epochs", type=int, default=200, help="number of epochs of training"
)
parser.add_argument(
    "--dataset_name", type=str, default="monet2photo", help="name of the dataset"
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
    default=100,
    help="interval between saving generator outputs",
)
parser.add_argument(
    "--checkpoint_interval",
    type=int,
    default=-1,
    help="interval between saving model checkpoints",
)
parser.add_argument(
    "--n_residual_blocks",
    type=int,
    default=9,
    help="number of residual blocks in generator",
)
parser.add_argument("--lambda_cyc", type=float, default=10.0, help="cycle loss weight")
parser.add_argument("--lambda_id", type=float, default=5.0, help="identity loss weight")
opt = parser.parse_args()
print(opt)
os.makedirs("images/%s" % opt.dataset_name, exist_ok=True)
os.makedirs("saved_models/%s" % opt.dataset_name, exist_ok=True)
criterion_GAN = paddle.nn.MSELoss()
criterion_cycle = paddle.nn.L1Loss()
criterion_identity = paddle.nn.L1Loss()
cuda = paddle.device.cuda.device_count() >= 1
input_shape = opt.channels, opt.img_height, opt.img_width
G_AB = GeneratorResNet(input_shape, opt.n_residual_blocks)
G_BA = GeneratorResNet(input_shape, opt.n_residual_blocks)
D_A = Discriminator(input_shape)
D_B = Discriminator(input_shape)
if cuda:
    G_AB = G_AB.cuda()
    G_BA = G_BA.cuda()
    D_A = D_A.cuda()
    D_B = D_B.cuda()
    criterion_GAN.cuda()
    criterion_cycle.cuda()
    criterion_identity.cuda()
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
tmp_lr = paddle.optimizer.lr.LambdaDecay(
    lr_lambda=LambdaLR(opt.n_epochs, opt.epoch, opt.decay_epoch).step,
    learning_rate=optimizer_G.get_lr(),
)
optimizer_G.set_lr_scheduler(tmp_lr)
lr_scheduler_G = tmp_lr
tmp_lr = paddle.optimizer.lr.LambdaDecay(
    lr_lambda=LambdaLR(opt.n_epochs, opt.epoch, opt.decay_epoch).step,
    learning_rate=optimizer_D_A.get_lr(),
)
optimizer_D_A.set_lr_scheduler(tmp_lr)
lr_scheduler_D_A = tmp_lr
tmp_lr = paddle.optimizer.lr.LambdaDecay(
    lr_lambda=LambdaLR(opt.n_epochs, opt.epoch, opt.decay_epoch).step,
    learning_rate=optimizer_D_B.get_lr(),
)
optimizer_D_B.set_lr_scheduler(tmp_lr)
lr_scheduler_D_B = tmp_lr
Tensor = paddle.float32 if cuda else paddle.Tensor
fake_A_buffer = ReplayBuffer()
fake_B_buffer = ReplayBuffer()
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
    G_AB.eval()
    G_BA.eval()
    real_A = imgs["A"].astype(Tensor)
    fake_B = G_AB(real_A)
    real_B = imgs["B"].astype(Tensor)
    fake_A = G_BA(real_B)
>>>>>>    real_A = torchvision.utils.make_grid(real_A, nrow=5, normalize=True)
>>>>>>    real_B = torchvision.utils.make_grid(real_B, nrow=5, normalize=True)
>>>>>>    fake_A = torchvision.utils.make_grid(fake_A, nrow=5, normalize=True)
>>>>>>    fake_B = torchvision.utils.make_grid(fake_B, nrow=5, normalize=True)
    image_grid = paddle.cat((real_A, fake_B, real_B, fake_A), 1)
>>>>>>    torchvision.utils.save_image(
        image_grid,
        "images/%s/%s.png" % (opt.dataset_name, batches_done),
        normalize=False,
    )


prev_time = time.time()
for epoch in range(opt.epoch, opt.n_epochs):
    for i, batch in enumerate(dataloader):
        real_A = batch["A"].astype(Tensor)
        real_B = batch["B"].astype(Tensor)
        Tensor(np.ones((real_A.size(0), *D_A.output_shape))).stop_gradient = not False
        valid = Tensor(np.ones((real_A.size(0), *D_A.output_shape)))
        Tensor(np.zeros((real_A.size(0), *D_A.output_shape))).stop_gradient = not False
        fake = Tensor(np.zeros((real_A.size(0), *D_A.output_shape)))
        G_AB.train()
        G_BA.train()
        optimizer_G.clear_gradients(set_to_zero=False)
        loss_id_A = criterion_identity(G_BA(real_A), real_A)
        loss_id_B = criterion_identity(G_AB(real_B), real_B)
        loss_identity = (loss_id_A + loss_id_B) / 2
        fake_B = G_AB(real_A)
        loss_GAN_AB = criterion_GAN(D_B(fake_B), valid)
        fake_A = G_BA(real_B)
        loss_GAN_BA = criterion_GAN(D_A(fake_A), valid)
        loss_GAN = (loss_GAN_AB + loss_GAN_BA) / 2
        recov_A = G_BA(fake_B)
        loss_cycle_A = criterion_cycle(recov_A, real_A)
        recov_B = G_AB(fake_A)
        loss_cycle_B = criterion_cycle(recov_B, real_B)
        loss_cycle = (loss_cycle_A + loss_cycle_B) / 2
        loss_G = loss_GAN + opt.lambda_cyc * loss_cycle + opt.lambda_id * loss_identity
        loss_G.backward()
        optimizer_G.step()
        optimizer_D_A.clear_gradients(set_to_zero=False)
        loss_real = criterion_GAN(D_A(real_A), valid)
        fake_A_ = fake_A_buffer.push_and_pop(fake_A)
        loss_fake = criterion_GAN(D_A(fake_A_.detach()), fake)
        loss_D_A = (loss_real + loss_fake) / 2
        loss_D_A.backward()
        optimizer_D_A.step()
        optimizer_D_B.clear_gradients(set_to_zero=False)
        loss_real = criterion_GAN(D_B(real_B), valid)
        fake_B_ = fake_B_buffer.push_and_pop(fake_B)
        loss_fake = criterion_GAN(D_B(fake_B_.detach()), fake)
        loss_D_B = (loss_real + loss_fake) / 2
        loss_D_B.backward()
        optimizer_D_B.step()
        loss_D = (loss_D_A + loss_D_B) / 2
        batches_done = epoch * len(dataloader) + i
        batches_left = opt.n_epochs * len(dataloader) - batches_done
        time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
        prev_time = time.time()
        sys.stdout.write(
            "\r[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f, adv: %f, cycle: %f, identity: %f] ETA: %s"
            % (
                epoch,
                opt.n_epochs,
                i,
                len(dataloader),
                loss_D.item(),
                loss_G.item(),
                loss_GAN.item(),
                loss_cycle.item(),
                loss_identity.item(),
                time_left,
            )
        )
        if batches_done % opt.sample_interval == 0:
            sample_images(batches_done)
    lr_scheduler_G.step()
    lr_scheduler_D_A.step()
    lr_scheduler_D_B.step()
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
