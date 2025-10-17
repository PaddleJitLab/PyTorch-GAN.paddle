import os

import paddle

"""
StarGAN (CelebA)
The dataset can be downloaded from: https://www.dropbox.com/sh/8oqt9vytwxb3s4r/AADIKlz8PR9zr6Y20qbkunrba/Img/img_align_celeba.zip?dl=0
And the annotations: https://www.dropbox.com/sh/8oqt9vytwxb3s4r/AAA8YmAHNNU6BEfWMPMfM6r9a/Anno?dl=0&preview=list_attr_celeba.txt
Instructions on running the script:
1. Download the dataset and annotations from the provided link
2. Copy 'list_attr_celeba.txt' to folder 'img_align_celeba'
2. Save the folder 'img_align_celeba' to '../../data/'
4. Run the script by 'python3 stargan.py'
"""
import argparse
import datetime
import itertools
import math
import sys
import time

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
parser.add_argument("--batch_size", type=int, default=16, help="size of the batches")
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
parser.add_argument("--img_height", type=int, default=128, help="size of image height")
parser.add_argument("--img_width", type=int, default=128, help="size of image width")
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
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
    "--residual_blocks",
    type=int,
    default=6,
    help="number of residual blocks in generator",
)
parser.add_argument(
    "--selected_attrs",
    "--list",
    nargs="+",
    help="selected attributes for the CelebA dataset",
    default=["Black_Hair", "Blond_Hair", "Brown_Hair", "Male", "Young"],
)
parser.add_argument(
    "--n_critic",
    type=int,
    default=5,
    help="number of training iterations for WGAN discriminator",
)
opt = parser.parse_args()
print(opt)
c_dim = len(opt.selected_attrs)
img_shape = opt.channels, opt.img_height, opt.img_width
cuda = paddle.device.cuda.device_count() >= 1
criterion_cycle = paddle.nn.L1Loss()


def criterion_cls(logit, target):
    return paddle.nn.functional.binary_cross_entropy_with_logits(
        logit=logit, label=target, reduction="sum"
    ) / logit.size(0)


lambda_cls = 1
lambda_rec = 10
lambda_gp = 10
generator = GeneratorResNet(
    img_shape=img_shape, res_blocks=opt.residual_blocks, c_dim=c_dim
)
discriminator = Discriminator(img_shape=img_shape, c_dim=c_dim)
if cuda:
    generator = generator.cuda()
    discriminator = discriminator.cuda()
    criterion_cycle.cuda()
if opt.epoch != 0:
    generator.set_state_dict(
        state_dict=paddle.load(path=str("saved_models/generator_%d.pth" % opt.epoch))
    )
    discriminator.set_state_dict(
        state_dict=paddle.load(
            path=str("saved_models/discriminator_%d.pth" % opt.epoch)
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
train_transforms = [
    paddle.vision.transforms.Resize(
        size=int(1.12 * opt.img_height), interpolation=Image.BICUBIC
    ),
    paddle.vision.transforms.RandomCrop(size=opt.img_height),
    paddle.vision.transforms.RandomHorizontalFlip(),
    paddle.vision.transforms.ToTensor(),
    paddle.vision.transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
]
dataloader = paddle.io.DataLoader(
    dataset=CelebADataset(
        "../../data/%s" % opt.dataset_name,
        transforms_=train_transforms,
        mode="train",
        attributes=opt.selected_attrs,
    ),
    batch_size=opt.batch_size,
    shuffle=True,
    num_workers=opt.n_cpu,
)
val_transforms = [
    paddle.vision.transforms.Resize(
        size=(opt.img_height, opt.img_width), interpolation=Image.BICUBIC
    ),
    paddle.vision.transforms.ToTensor(),
    paddle.vision.transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
]
val_dataloader = paddle.io.DataLoader(
    dataset=CelebADataset(
        "../../data/%s" % opt.dataset_name,
        transforms_=val_transforms,
        mode="val",
        attributes=opt.selected_attrs,
    ),
    batch_size=10,
    shuffle=True,
    num_workers=1,
)
Tensor = paddle.float32 if cuda else paddle.FloatTensor


def compute_gradient_penalty(D, real_samples, fake_samples):
    """Calculates the gradient penalty loss for WGAN GP"""
    alpha = Tensor(np.random.random((real_samples.size(0), 1, 1, 1)))
    out_1 = alpha * real_samples + (1 - alpha) * fake_samples
    out_1.stop_gradient = not True
    interpolates = out_1
    d_interpolates, _ = D(interpolates)
    Tensor(np.ones(d_interpolates.shape)).stop_gradient = not False
    fake = Tensor(np.ones(d_interpolates.shape))
>>>>>>    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty


label_changes = [
    ((0, 1), (1, 0), (2, 0)),
    ((0, 0), (1, 1), (2, 0)),
    ((0, 0), (1, 0), (2, 1)),
    ((3, -1),),
    ((4, -1),),
]


def sample_images(batches_done):
    """Saves a generated sample of domain translations"""
    val_imgs, val_labels = next(iter(val_dataloader))
    val_imgs = val_imgs.astype(Tensor)
    val_labels = val_labels.astype(Tensor)
    img_samples = None
    for i in range(10):
        img, label = val_imgs[i], val_labels[i]
        imgs = img.repeat(c_dim, 1, 1, 1)
        labels = label.repeat(c_dim, 1)
        for sample_i, changes in enumerate(label_changes):
            for col, val in changes:
                labels[sample_i, col] = 1 - labels[sample_i, col] if val == -1 else val
        gen_imgs = generator(imgs, labels)
        gen_imgs = paddle.cat([x for x in gen_imgs.data], -1)
        img_sample = paddle.cat((img.data, gen_imgs), -1)
        img_samples = (
            img_sample
            if img_samples is None
            else paddle.cat((img_samples, img_sample), -2)
        )
>>>>>>    torchvision.utils.save_image(
        img_samples.view(1, *img_samples.shape),
        "images/%s.png" % batches_done,
        normalize=True,
    )


saved_samples = []
start_time = time.time()
for epoch in range(opt.epoch, opt.n_epochs):
    for i, (imgs, labels) in enumerate(dataloader):
        imgs = imgs.astype(Tensor)
        labels = labels.astype(Tensor)
        sampled_c = Tensor(np.random.randint(0, 2, (imgs.size(0), c_dim)))
        fake_imgs = generator(imgs, sampled_c)
        optimizer_D.clear_gradients(set_to_zero=False)
        real_validity, pred_cls = discriminator(imgs)
        fake_validity, _ = discriminator(fake_imgs.detach())
        gradient_penalty = compute_gradient_penalty(
            discriminator, imgs.data, fake_imgs.data
        )
        loss_D_adv = (
            -paddle.mean(real_validity)
            + paddle.mean(fake_validity)
            + lambda_gp * gradient_penalty
        )
        loss_D_cls = criterion_cls(pred_cls, labels)
        loss_D = loss_D_adv + lambda_cls * loss_D_cls
        loss_D.backward()
        optimizer_D.step()
        optimizer_G.clear_gradients(set_to_zero=False)
        if i % opt.n_critic == 0:
            gen_imgs = generator(imgs, sampled_c)
            recov_imgs = generator(gen_imgs, labels)
            fake_validity, pred_cls = discriminator(gen_imgs)
            loss_G_adv = -paddle.mean(fake_validity)
            loss_G_cls = criterion_cls(pred_cls, sampled_c)
            loss_G_rec = criterion_cycle(recov_imgs, imgs)
            loss_G = loss_G_adv + lambda_cls * loss_G_cls + lambda_rec * loss_G_rec
            loss_G.backward()
            optimizer_G.step()
            batches_done = epoch * len(dataloader) + i
            batches_left = opt.n_epochs * len(dataloader) - batches_done
            time_left = datetime.timedelta(
                seconds=batches_left * (time.time() - start_time) / (batches_done + 1)
            )
            sys.stdout.write(
                "\r[Epoch %d/%d] [Batch %d/%d] [D adv: %f, aux: %f] [G loss: %f, adv: %f, aux: %f, cycle: %f] ETA: %s"
                % (
                    epoch,
                    opt.n_epochs,
                    i,
                    len(dataloader),
                    loss_D_adv.item(),
                    loss_D_cls.item(),
                    loss_G.item(),
                    loss_G_adv.item(),
                    loss_G_cls.item(),
                    loss_G_rec.item(),
                    time_left,
                )
            )
            if batches_done % opt.sample_interval == 0:
                sample_images(batches_done)
    if opt.checkpoint_interval != -1 and epoch % opt.checkpoint_interval == 0:
        paddle.save(
            obj=generator.state_dict(), path="saved_models/generator_%d.pth" % epoch
        )
        paddle.save(
            obj=discriminator.state_dict(),
            path="saved_models/discriminator_%d.pth" % epoch,
        )
