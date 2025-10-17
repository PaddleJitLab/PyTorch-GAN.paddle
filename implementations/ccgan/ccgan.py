import argparse
import math
import os

import numpy as np
import paddle
from datasets import *
from models import *
from PIL import Image

os.makedirs("images", exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--n_epochs", type=int, default=200, help="number of epochs of training"
)
parser.add_argument("--batch_size", type=int, default=8, help="size of the batches")
parser.add_argument(
    "--dataset_name", type=str, default="img_align_celeba", help="name of the dataset"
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
    "--latent_dim", type=int, default=100, help="dimensionality of the latent space"
)
parser.add_argument(
    "--img_size", type=int, default=128, help="size of each image dimension"
)
parser.add_argument("--mask_size", type=int, default=32, help="size of random mask")
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument(
    "--sample_interval", type=int, default=500, help="interval between image sampling"
)
opt = parser.parse_args()
print(opt)
cuda = True if paddle.device.cuda.device_count() >= 1 else False
input_shape = opt.channels, opt.img_size, opt.img_size
adversarial_loss = paddle.nn.MSELoss()
generator = Generator(input_shape)
discriminator = Discriminator(input_shape)
if cuda:
    generator.cuda()
    discriminator.cuda()
    adversarial_loss.cuda()
generator.apply(weights_init_normal)
discriminator.apply(weights_init_normal)
transforms_ = [
    paddle.vision.transforms.Resize(
        size=(opt.img_size, opt.img_size), interpolation=Image.BICUBIC
    ),
    paddle.vision.transforms.ToTensor(),
    paddle.vision.transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
]
transforms_lr = [
    paddle.vision.transforms.Resize(
        size=(opt.img_size // 4, opt.img_size // 4), interpolation=Image.BICUBIC
    ),
    paddle.vision.transforms.ToTensor(),
    paddle.vision.transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
]
dataloader = paddle.io.DataLoader(
    dataset=ImageDataset(
        "../../data/%s" % opt.dataset_name,
        transforms_x=transforms_,
        transforms_lr=transforms_lr,
    ),
    batch_size=opt.batch_size,
    shuffle=True,
    num_workers=opt.n_cpu,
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
Tensor = paddle.float32 if cuda else paddle.FloatTensor


def apply_random_mask(imgs):
    idx = np.random.randint(0, opt.img_size - opt.mask_size, (imgs.shape[0], 2))
    masked_imgs = imgs.clone()
    for i, (y1, x1) in enumerate(idx):
        y2, x2 = y1 + opt.mask_size, x1 + opt.mask_size
        masked_imgs[(i), :, y1:y2, x1:x2] = -1
    return masked_imgs


def save_sample(saved_samples):
    gen_imgs = generator(saved_samples["masked"], saved_samples["lowres"])
    sample = paddle.cat(
        (saved_samples["masked"].data, gen_imgs.data, saved_samples["imgs"].data), -2
    )
>>>>>>    torchvision.utils.save_image(
        sample, "images/%d.png" % batches_done, nrow=5, normalize=True
    )


saved_samples = {}
for epoch in range(opt.n_epochs):
    for i, batch in enumerate(dataloader):
        imgs = batch["x"]
        imgs_lr = batch["x_lr"]
        masked_imgs = apply_random_mask(imgs)
        Tensor(imgs.shape[0], *discriminator.output_shape).fill_(
            1.0
        ).stop_gradient = not False
        valid = Tensor(imgs.shape[0], *discriminator.output_shape).fill_(1.0)
        Tensor(imgs.shape[0], *discriminator.output_shape).fill_(
            0.0
        ).stop_gradient = not False
        fake = Tensor(imgs.shape[0], *discriminator.output_shape).fill_(0.0)
        if cuda:
            imgs = imgs.astype(Tensor)
            imgs_lr = imgs_lr.astype(Tensor)
            masked_imgs = masked_imgs.astype(Tensor)
        real_imgs = imgs
        imgs_lr = imgs_lr
        masked_imgs = masked_imgs
        optimizer_G.clear_gradients(set_to_zero=False)
        gen_imgs = generator(masked_imgs, imgs_lr)
        g_loss = adversarial_loss(discriminator(gen_imgs), valid)
        g_loss.backward()
        optimizer_G.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        real_loss = adversarial_loss(discriminator(real_imgs), valid)
        fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
        d_loss = 0.5 * (real_loss + fake_loss)
        d_loss.backward()
        optimizer_D.step()
        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
            % (epoch, opt.n_epochs, i, len(dataloader), d_loss.item(), g_loss.item())
        )
        if not saved_samples:
            saved_samples["imgs"] = real_imgs[:1].clone()
            saved_samples["masked"] = masked_imgs[:1].clone()
            saved_samples["lowres"] = imgs_lr[:1].clone()
        elif saved_samples["imgs"].size(0) < 10:
            saved_samples["imgs"] = paddle.cat(
                (saved_samples["imgs"], real_imgs[:1]), 0
            )
            saved_samples["masked"] = paddle.cat(
                (saved_samples["masked"], masked_imgs[:1]), 0
            )
            saved_samples["lowres"] = paddle.cat(
                (saved_samples["lowres"], imgs_lr[:1]), 0
            )
        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
            save_sample(saved_samples)
