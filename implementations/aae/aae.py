
import argparse
import itertools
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
    "--latent_dim", type=int, default=10, help="dimensionality of the latent code"
)
parser.add_argument(
    "--img_size", type=int, default=32, help="size of each image dimension"
)
parser.add_argument("--channels", type=int, default=1, help="number of image channels")
parser.add_argument(
    "--sample_interval", type=int, default=400, help="interval between image sampling"
)
opt = parser.parse_args()
print(opt)
img_shape = opt.channels, opt.img_size, opt.img_size
cuda = True if paddle.device.cuda.device_count() >= 1 else False


def reparameterization(mu, logvar):
    std = paddle.exp(x=logvar / 2)
    sampled_z = Tensor(np.random.normal(0, 1, (mu.size(0), opt.latent_dim)))
    z = sampled_z * std + mu
    return z


class Encoder(paddle.nn.Layer):
    def __init__(self):
        super(Encoder, self).__init__()
        self.model = paddle.nn.Sequential(
            paddle.nn.Linear(in_features=int(np.prod(img_shape)), out_features=512),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=512, out_features=512),
            paddle.nn.BatchNorm1D(num_features=512),
            paddle.nn.LeakyReLU(negative_slope=0.2),
        )
        self.mu = paddle.nn.Linear(in_features=512, out_features=opt.latent_dim)
        self.logvar = paddle.nn.Linear(in_features=512, out_features=opt.latent_dim)

    def forward(self, img):
        img_flat = img.view(img.shape[0], -1)
        x = self.model(img_flat)
        mu = self.mu(x)
        logvar = self.logvar(x)
        z = reparameterization(mu, logvar)
        return z


class Decoder(paddle.nn.Layer):
    def __init__(self):
        super(Decoder, self).__init__()
        self.model = paddle.nn.Sequential(
            paddle.nn.Linear(in_features=opt.latent_dim, out_features=512),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=512, out_features=512),
            paddle.nn.BatchNorm1D(num_features=512),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=512, out_features=int(np.prod(img_shape))),
            paddle.nn.Tanh(),
        )

    def forward(self, z):
        img_flat = self.model(z)
        img = img_flat.view(img_flat.shape[0], *img_shape)
        return img


class Discriminator(paddle.nn.Layer):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = paddle.nn.Sequential(
            paddle.nn.Linear(in_features=opt.latent_dim, out_features=512),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=512, out_features=256),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=256, out_features=1),
            paddle.nn.Sigmoid(),
        )

    def forward(self, z):
        validity = self.model(z)
        return validity


adversarial_loss = paddle.nn.BCELoss()
pixelwise_loss = paddle.nn.L1Loss()
encoder = Encoder()
decoder = Decoder()
discriminator = Discriminator()
if cuda:
    encoder.cuda()
    decoder.cuda()
    discriminator.cuda()
    adversarial_loss.cuda()
    pixelwise_loss.cuda()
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
    parameters=itertools.chain(encoder.parameters(), decoder.parameters()),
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


def sample_image(n_row, batches_done):
    """Saves a grid of generated digits"""
    z = Tensor(np.random.normal(0, 1, (n_row**2, opt.latent_dim)))
    gen_imgs = decoder(z)
>>>>>>    torchvision.utils.save_image(
        gen_imgs.data, "images/%d.png" % batches_done, nrow=n_row, normalize=True
    )


for epoch in range(opt.n_epochs):
    for i, (imgs, _) in enumerate(dataloader):
        Tensor(imgs.shape[0], 1).fill_(1.0).stop_gradient = not False
        valid = Tensor(imgs.shape[0], 1).fill_(1.0)
        Tensor(imgs.shape[0], 1).fill_(0.0).stop_gradient = not False
        fake = Tensor(imgs.shape[0], 1).fill_(0.0)
        real_imgs = imgs.astype(Tensor)
        optimizer_G.clear_gradients(set_to_zero=False)
        encoded_imgs = encoder(real_imgs)
        decoded_imgs = decoder(encoded_imgs)
        g_loss = 0.001 * adversarial_loss(
            discriminator(encoded_imgs), valid
        ) + 0.999 * pixelwise_loss(decoded_imgs, real_imgs)
        g_loss.backward()
        optimizer_G.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        z = Tensor(np.random.normal(0, 1, (imgs.shape[0], opt.latent_dim)))
        real_loss = adversarial_loss(discriminator(z), valid)
        fake_loss = adversarial_loss(discriminator(encoded_imgs.detach()), fake)
        d_loss = 0.5 * (real_loss + fake_loss)
        d_loss.backward()
        optimizer_D.step()
        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
            % (epoch, opt.n_epochs, i, len(dataloader), d_loss.item(), g_loss.item())
        )
        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
            sample_image(n_row=10, batches_done=batches_done)
