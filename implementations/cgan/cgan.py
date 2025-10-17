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
    "--n_classes", type=int, default=10, help="number of classes for dataset"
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


class Generator(paddle.nn.Layer):
    def __init__(self):
        super(Generator, self).__init__()
        self.label_emb = paddle.nn.Embedding(opt.n_classes, opt.n_classes)

        def block(in_feat, out_feat, normalize=True):
            layers = [paddle.nn.Linear(in_features=in_feat, out_features=out_feat)]
            if normalize:
                layers.append(paddle.nn.BatchNorm1D(num_features=out_feat, epsilon=0.8))
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            return layers

        self.model = paddle.nn.Sequential(
            *block(opt.latent_dim + opt.n_classes, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            paddle.nn.Linear(in_features=1024, out_features=int(np.prod(img_shape))),
            paddle.nn.Tanh()
        )

    def forward(self, noise, labels):
        gen_input = paddle.cat((self.label_emb(labels), noise), -1)
        img = self.model(gen_input)
        img = img.reshape(img.shape[0], *img_shape)
        return img


class Discriminator(paddle.nn.Layer):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.label_embedding = paddle.nn.Embedding(opt.n_classes, opt.n_classes)
        self.model = paddle.nn.Sequential(
            paddle.nn.Linear(
                in_features=opt.n_classes + int(np.prod(img_shape)), out_features=512
            ),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=512, out_features=512),
            paddle.nn.Dropout(p=0.4),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=512, out_features=512),
            paddle.nn.Dropout(p=0.4),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=512, out_features=1),
        )

    def forward(self, img, labels):
        d_in = paddle.cat((img.view(img.size(0), -1), self.label_embedding(labels)), -1)
        validity = self.model(d_in)
        return validity

