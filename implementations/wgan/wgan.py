import argparse
import math
import os
import sys

import numpy as np
import paddle

os.makedirs("images", exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--n_epochs", type=int, default=200, help="number of epochs of training"
)
parser.add_argument("--batch_size", type=int, default=64, help="size of the batches")
parser.add_argument("--lr", type=float, default=5e-05, help="learning rate")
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
    "--img_size", type=int, default=28, help="size of each image dimension"
)
parser.add_argument("--channels", type=int, default=1, help="number of image channels")
parser.add_argument(
    "--n_critic",
    type=int,
    default=5,
    help="number of training steps for discriminator per iter",
)
parser.add_argument(
    "--clip_value",
    type=float,
    default=0.01,
    help="lower and upper clip value for disc. weights",
)
parser.add_argument(
    "--sample_interval", type=int, default=400, help="interval betwen image samples"
)
opt = parser.parse_args()
print(opt)
img_shape = opt.channels, opt.img_size, opt.img_size
cuda = True if paddle.device.cuda.device_count() >= 1 else False


class Generator(paddle.nn.Layer):
    def __init__(self):
        super(Generator, self).__init__()

        def block(in_feat, out_feat, normalize=True):
            layers = [paddle.nn.Linear(in_features=in_feat, out_features=out_feat)]
            if normalize:
                layers.append(paddle.nn.BatchNorm1D(num_features=out_feat, epsilon=0.8))
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            return layers

        self.model = paddle.nn.Sequential(
            *block(opt.latent_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            paddle.nn.Linear(in_features=1024, out_features=int(np.prod(img_shape))),
            paddle.nn.Tanh()
        )

    def forward(self, z):
        img = self.model(z)
        img = img.view(img.shape[0], *img_shape)
        return img


class Discriminator(paddle.nn.Layer):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = paddle.nn.Sequential(
            paddle.nn.Linear(in_features=int(np.prod(img_shape)), out_features=512),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=512, out_features=256),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=256, out_features=1),
        )

    def forward(self, img):
        img_flat = img.view(img.shape[0], -1)
        validity = self.model(img_flat)
        return validity


generator = Generator()
discriminator = Discriminator()
if cuda:
    generator.cuda()
    discriminator.cuda()
os.makedirs("../../data/mnist", exist_ok=True)
dataloader = paddle.io.DataLoader(
    dataset=paddle.vision.datasets.MNIST(
        download=True,
        transform=paddle.vision.transforms.Compose(
            [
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
optimizer_G = paddle.optimizer.RMSProp(
    parameters=generator.parameters(),
    learning_rate=opt.lr,
    weight_decay=0.0,
    epsilon=1e-08,
    rho=0.99,
)
optimizer_D = paddle.optimizer.RMSProp(
    parameters=discriminator.parameters(),
    learning_rate=opt.lr,
    weight_decay=0.0,
    epsilon=1e-08,
    rho=0.99,
)
Tensor = paddle.float32 if cuda else paddle.FloatTensor
batches_done = 0
for epoch in range(opt.n_epochs):
    for i, (imgs, _) in enumerate(dataloader):
        real_imgs = imgs.astype(Tensor)
        optimizer_D.clear_gradients(set_to_zero=False)
        z = Tensor(np.random.normal(0, 1, (imgs.shape[0], opt.latent_dim)))
        fake_imgs = generator(z).detach()
        loss_D = -paddle.mean(discriminator(real_imgs)) + paddle.mean(
            discriminator(fake_imgs)
        )
        loss_D.backward()
        optimizer_D.step()
        for p in discriminator.parameters():
            p.data.clamp_(-opt.clip_value, opt.clip_value)
        if i % opt.n_critic == 0:
            optimizer_G.clear_gradients(set_to_zero=False)
            gen_imgs = generator(z)
            loss_G = -paddle.mean(discriminator(gen_imgs))
            loss_G.backward()
            optimizer_G.step()
            print(
                "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
                % (
                    epoch,
                    opt.n_epochs,
                    batches_done % len(dataloader),
                    len(dataloader),
                    loss_D.item(),
                    loss_G.item(),
                )
            )
        if batches_done % opt.sample_interval == 0:
>>>>>>            torchvision.utils.save_image(
                gen_imgs.data[:25],
                "images/%d.png" % batches_done,
                nrow=5,
                normalize=True,
            )
        batches_done += 1
