import argparse
import itertools
import math
import os

import mnistm
import numpy as np
import paddle
import scipy

os.makedirs("images", exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--n_epochs", type=int, default=200, help="number of epochs of training"
)
parser.add_argument("--batch_size", type=int, default=32, help="size of the batches")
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
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument(
    "--sample_interval", type=int, default=400, help="interval betwen image samples"
)
opt = parser.parse_args()
print(opt)
img_shape = opt.channels, opt.img_size, opt.img_size
cuda = True if paddle.device.cuda.device_count() >= 1 else False


def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        paddle.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        paddle.nn.init.normal_(m.weight.data, 1.0, 0.02)
        paddle.nn.init.constant_(m.bias.data, 0.0)


class CoupledGenerators(paddle.nn.Layer):
    def __init__(self):
        super(CoupledGenerators, self).__init__()
        self.init_size = opt.img_size // 4
        self.fc = paddle.nn.Sequential(
            paddle.nn.Linear(
                in_features=opt.latent_dim, out_features=128 * self.init_size**2
            )
        )
        self.shared_conv = paddle.nn.Sequential(
            paddle.nn.BatchNorm2D(num_features=128),
            paddle.nn.Upsample(scale_factor=2),
            paddle.nn.Conv2d(128, 128, 3, stride=1, padding=1),
            paddle.nn.BatchNorm2D(num_features=128, epsilon=0.8),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Upsample(scale_factor=2),
        )
        self.G1 = paddle.nn.Sequential(
            paddle.nn.Conv2d(128, 64, 3, stride=1, padding=1),
            paddle.nn.BatchNorm2D(num_features=64, epsilon=0.8),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Conv2d(64, opt.channels, 3, stride=1, padding=1),
            paddle.nn.Tanh(),
        )
        self.G2 = paddle.nn.Sequential(
            paddle.nn.Conv2d(128, 64, 3, stride=1, padding=1),
            paddle.nn.BatchNorm2D(num_features=64, epsilon=0.8),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Conv2d(64, opt.channels, 3, stride=1, padding=1),
            paddle.nn.Tanh(),
        )

    def forward(self, noise):
        out = self.fc(noise)
        out = out.view(out.shape[0], 128, self.init_size, self.init_size)
        img_emb = self.shared_conv(out)
        img1 = self.G1(img_emb)
        img2 = self.G2(img_emb)
        return img1, img2


class CoupledDiscriminators(paddle.nn.Layer):
    def __init__(self):
        super(CoupledDiscriminators, self).__init__()

        def discriminator_block(in_filters, out_filters, bn=True):
            block = [paddle.nn.Conv2d(in_filters, out_filters, 3, 2, 1)]
            if bn:
                block.append(
                    paddle.nn.BatchNorm2D(num_features=out_filters, epsilon=0.8)
                )
            block.extend(
                [paddle.nn.LeakyReLU(negative_slope=0.2), paddle.nn.Dropout2D(p=0.25)]
            )
            return block

        self.shared_conv = paddle.nn.Sequential(
            *discriminator_block(opt.channels, 16, bn=False),
            *discriminator_block(16, 32),
            *discriminator_block(32, 64),
            *discriminator_block(64, 128)
        )
        ds_size = opt.img_size // 2**4
        self.D1 = paddle.nn.Linear(in_features=128 * ds_size**2, out_features=1)
        self.D2 = paddle.nn.Linear(in_features=128 * ds_size**2, out_features=1)

    def forward(self, img1, img2):
        out = self.shared_conv(img1)
        out = out.view(out.shape[0], -1)
        validity1 = self.D1(out)
        out = self.shared_conv(img2)
        out = out.view(out.shape[0], -1)
        validity2 = self.D2(out)
        return validity1, validity2


adversarial_loss = paddle.nn.MSELoss()
coupled_generators = CoupledGenerators()
coupled_discriminators = CoupledDiscriminators()
if cuda:
    coupled_generators.cuda()
    coupled_discriminators.cuda()
coupled_generators.apply(weights_init_normal)
coupled_discriminators.apply(weights_init_normal)
os.makedirs("../../data/mnist", exist_ok=True)
dataloader1 = paddle.io.DataLoader(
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
os.makedirs("../../data/mnistm", exist_ok=True)
dataloader2 = paddle.io.DataLoader(
    dataset=mnistm.MNISTM(
        "../../data/mnistm",
        train=True,
        download=True,
        transform=paddle.vision.transforms.Compose(
            [
                paddle.vision.transforms.Resize(size=opt.img_size),
                paddle.vision.transforms.ToTensor(),
                paddle.vision.transforms.Normalize(
                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
                ),
            ]
        ),
    ),
    batch_size=opt.batch_size,
    shuffle=True,
)
optimizer_G = paddle.optimizer.Adam(
    parameters=coupled_generators.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
optimizer_D = paddle.optimizer.Adam(
    parameters=coupled_discriminators.parameters(),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
Tensor = paddle.float32 if cuda else paddle.FloatTensor
for epoch in range(opt.n_epochs):
    for i, ((imgs1, _), (imgs2, _)) in enumerate(zip(dataloader1, dataloader2)):
        batch_size = imgs1.shape[0]
        Tensor(batch_size, 1).fill_(1.0).stop_gradient = not False
        valid = Tensor(batch_size, 1).fill_(1.0)
        Tensor(batch_size, 1).fill_(0.0).stop_gradient = not False
        fake = Tensor(batch_size, 1).fill_(0.0)
        imgs1 = imgs1.astype(Tensor).expand(
            imgs1.size(0), 3, opt.img_size, opt.img_size
        )
        imgs2 = imgs2.astype(Tensor)
        optimizer_G.clear_gradients(set_to_zero=False)
        z = Tensor(np.random.normal(0, 1, (batch_size, opt.latent_dim)))
        gen_imgs1, gen_imgs2 = coupled_generators(z)
        validity1, validity2 = coupled_discriminators(gen_imgs1, gen_imgs2)
        g_loss = (
            adversarial_loss(validity1, valid) + adversarial_loss(validity2, valid)
        ) / 2
        g_loss.backward()
        optimizer_G.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        validity1_real, validity2_real = coupled_discriminators(imgs1, imgs2)
        validity1_fake, validity2_fake = coupled_discriminators(
            gen_imgs1.detach(), gen_imgs2.detach()
        )
        d_loss = (
            adversarial_loss(validity1_real, valid)
            + adversarial_loss(validity1_fake, fake)
            + adversarial_loss(validity2_real, valid)
            + adversarial_loss(validity2_fake, fake)
        ) / 4
        d_loss.backward()
        optimizer_D.step()
        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
            % (epoch, opt.n_epochs, i, len(dataloader1), d_loss.item(), g_loss.item())
        )
        batches_done = epoch * len(dataloader1) + i
        if batches_done % opt.sample_interval == 0:
            gen_imgs = paddle.cat((gen_imgs1.data, gen_imgs2.data), 0)
>>>>>>            torchvision.utils.save_image(
                gen_imgs, "images/%d.png" % batches_done, nrow=8, normalize=True
            )
