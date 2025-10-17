import argparse
import math
import os

import numpy as np
import paddle

os.makedirs("images", exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--n_epochs", type=int, default=200, help="number of epochs of training"
)
parser.add_argument("--batch_size", type=int, default=64, help="size of the batches")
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
    "--img_size", type=int, default=32, help="size of each image dimension"
)
parser.add_argument("--channels", type=int, default=1, help="number of image channels")
parser.add_argument(
    "--sample_interval", type=int, default=400, help="interval between image sampling"
)
parser.add_argument(
    "--rel_avg_gan",
    action="store_true",
    help="relativistic average GAN instead of standard",
)
opt = parser.parse_args()
print(opt)
device = device2str("cuda" if paddle.device.cuda.device_count() >= 1 else "cpu")


class Generator(paddle.nn.Layer):
    def __init__(self):
        super(Generator, self).__init__()
        self.init_size = opt.img_size // 4
        self.l1 = paddle.nn.Sequential(
            paddle.nn.Linear(
                in_features=opt.latent_dim, out_features=128 * self.init_size**2
            )
        )
        self.conv_blocks = paddle.nn.Sequential(
            paddle.nn.BatchNorm2D(num_features=128),
            paddle.nn.Upsample(scale_factor=2),
            paddle.nn.Conv2d(128, 128, 3, stride=1, padding=1),
            paddle.nn.BatchNorm2D(num_features=128, epsilon=0.8),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Upsample(scale_factor=2),
            paddle.nn.Conv2d(128, 64, 3, stride=1, padding=1),
            paddle.nn.BatchNorm2D(num_features=64, epsilon=0.8),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Conv2d(64, opt.channels, 3, stride=1, padding=1),
            paddle.nn.Tanh(),
        )

    def forward(self, z):
        out = self.l1(z)
        out = out.view(out.shape[0], 128, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img


class Discriminator(paddle.nn.Layer):
    def __init__(self):
        super(Discriminator, self).__init__()

        def discriminator_block(in_filters, out_filters, bn=True):
            block = [
                paddle.nn.Conv2d(in_filters, out_filters, 3, 2, 1),
                paddle.nn.LeakyReLU(negative_slope=0.2),
                paddle.nn.Dropout2D(p=0.25),
            ]
            if bn:
                block.append(
                    paddle.nn.BatchNorm2D(num_features=out_filters, epsilon=0.8)
                )
            return block

        self.model = paddle.nn.Sequential(
            *discriminator_block(opt.channels, 16, bn=False),
            *discriminator_block(16, 32),
            *discriminator_block(32, 64),
            *discriminator_block(64, 128)
        )
        ds_size = opt.img_size // 2**4
        self.adv_layer = paddle.nn.Sequential(
            paddle.nn.Linear(in_features=128 * ds_size**2, out_features=1)
        )

    def forward(self, img):
        out = self.model(img)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        return validity


adversarial_loss = paddle.nn.BCEWithLogitsLoss().to(device)
generator = Generator().to(device)
discriminator = Discriminator().to(device)
os.makedirs("../../data/mnist", exist_ok=True)
dataloader = paddle.io.DataLoader(
    dataset=paddle.vision.datasets.MNIST(
        download=True,
        transform=paddle.vision.transforms.Compose(
            [
                paddle.vision.transforms.Resize(size=opt.img_size),
                paddle.vision.transforms.ToTensor(),
                paddle.vision.transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
        ),
        mode="train",
        image_path=os.path.join(
            "../../data/mnist", "MNIST/raw/train-images-idx3-ubyte.gz"
        ),
        label_path=os.path.join(
            "../../data/mnist", "MNIST/raw/train-labels-idx1-ubyte.gz"
        ),
    ),
    batch_size=opt.batch_size,
    shuffle=True,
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
Tensor = (
    paddle.float32 if paddle.device.cuda.device_count() >= 1 else paddle.FloatTensor
)
for epoch in range(opt.n_epochs):
    for i, (imgs, _) in enumerate(dataloader):
        Tensor(imgs.shape[0], 1).fill_(1.0).stop_gradient = not False
        valid = Tensor(imgs.shape[0], 1).fill_(1.0)
        Tensor(imgs.shape[0], 1).fill_(0.0).stop_gradient = not False
        fake = Tensor(imgs.shape[0], 1).fill_(0.0)
        real_imgs = imgs.astype(Tensor)
        optimizer_G.clear_gradients(set_to_zero=False)
        z = Tensor(np.random.normal(0, 1, (imgs.shape[0], opt.latent_dim)))
        gen_imgs = generator(z)
        real_pred = discriminator(real_imgs).detach()
        fake_pred = discriminator(gen_imgs)
        if opt.rel_avg_gan:
            g_loss = adversarial_loss(
                fake_pred - real_pred.mean(0, keepdim=True), valid
            )
        else:
            g_loss = adversarial_loss(fake_pred - real_pred, valid)
        g_loss = adversarial_loss(discriminator(gen_imgs), valid)
        g_loss.backward()
        optimizer_G.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        real_pred = discriminator(real_imgs)
        fake_pred = discriminator(gen_imgs.detach())
        if opt.rel_avg_gan:
            real_loss = adversarial_loss(
                real_pred - fake_pred.mean(0, keepdim=True), valid
            )
            fake_loss = adversarial_loss(
                fake_pred - real_pred.mean(0, keepdim=True), fake
            )
        else:
            real_loss = adversarial_loss(real_pred - fake_pred, valid)
            fake_loss = adversarial_loss(fake_pred - real_pred, fake)
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()
        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
            % (epoch, opt.n_epochs, i, len(dataloader), d_loss.item(), g_loss.item())
        )
        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
>>>>>>            torchvision.utils.save_image(
                gen_imgs.data[:25],
                "images/%d.png" % batches_done,
                nrow=5,
                normalize=True,
            )
