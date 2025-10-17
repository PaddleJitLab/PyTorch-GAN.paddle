import argparse
import itertools
import math
import os

import numpy as np
import paddle

os.makedirs("images/static/", exist_ok=True)
os.makedirs("images/varying_c1/", exist_ok=True)
os.makedirs("images/varying_c2/", exist_ok=True)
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
    "--latent_dim", type=int, default=62, help="dimensionality of the latent space"
)
parser.add_argument("--code_dim", type=int, default=2, help="latent code")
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
cuda = True if paddle.device.cuda.device_count() >= 1 else False


def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        paddle.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        paddle.nn.init.normal_(m.weight.data, 1.0, 0.02)
        paddle.nn.init.constant_(m.bias.data, 0.0)


def to_categorical(y, num_columns):
    """Returns one-hot encoded Variable"""
    y_cat = np.zeros((y.shape[0], num_columns))
    y_cat[range(y.shape[0]), y] = 1.0
    return FloatTensor(y_cat)


class Generator(paddle.nn.Layer):
    def __init__(self):
        super(Generator, self).__init__()
        input_dim = opt.latent_dim + opt.n_classes + opt.code_dim
        self.init_size = opt.img_size // 4
        self.l1 = paddle.nn.Sequential(
            paddle.nn.Linear(
                in_features=input_dim, out_features=128 * self.init_size**2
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

    def forward(self, noise, labels, code):
        gen_input = paddle.cat((noise, labels, code), -1)
        out = self.l1(gen_input)
        out = out.view(out.shape[0], 128, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img


class Discriminator(paddle.nn.Layer):
    def __init__(self):
        super(Discriminator, self).__init__()

        def discriminator_block(in_filters, out_filters, bn=True):
            """Returns layers of each discriminator block"""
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

        self.conv_blocks = paddle.nn.Sequential(
            *discriminator_block(opt.channels, 16, bn=False),
            *discriminator_block(16, 32),
            *discriminator_block(32, 64),
            *discriminator_block(64, 128)
        )
        ds_size = opt.img_size // 2**4
        self.adv_layer = paddle.nn.Sequential(
            paddle.nn.Linear(in_features=128 * ds_size**2, out_features=1)
        )
        self.aux_layer = paddle.nn.Sequential(
            paddle.nn.Linear(
                in_features=128 * ds_size**2, out_features=opt.n_classes
            ),
            paddle.nn.Softmax(axis=None),
        )
        self.latent_layer = paddle.nn.Sequential(
            paddle.nn.Linear(in_features=128 * ds_size**2, out_features=opt.code_dim)
        )

    def forward(self, img):
        out = self.conv_blocks(img)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        label = self.aux_layer(out)
        latent_code = self.latent_layer(out)
        return validity, label, latent_code


adversarial_loss = paddle.nn.MSELoss()
categorical_loss = paddle.nn.CrossEntropyLoss()
continuous_loss = paddle.nn.MSELoss()
lambda_cat = 1
lambda_con = 0.1
generator = Generator()
discriminator = Discriminator()
if cuda:
    generator.cuda()
    discriminator.cuda()
    adversarial_loss.cuda()
    categorical_loss.cuda()
    continuous_loss.cuda()
generator.apply(weights_init_normal)
discriminator.apply(weights_init_normal)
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
optimizer_info = paddle.optimizer.Adam(
    parameters=itertools.chain(generator.parameters(), discriminator.parameters()),
    learning_rate=opt.lr,
    beta1=(opt.b1, opt.b2)[0],
    beta2=(opt.b1, opt.b2)[1],
    weight_decay=0.0,
)
FloatTensor = paddle.float32 if cuda else paddle.FloatTensor
LongTensor = paddle.int64 if cuda else paddle.LongTensor
static_z = FloatTensor(np.zeros((opt.n_classes**2, opt.latent_dim)))
static_label = to_categorical(
    np.array([num for _ in range(opt.n_classes) for num in range(opt.n_classes)]),
    num_columns=opt.n_classes,
)
static_code = FloatTensor(np.zeros((opt.n_classes**2, opt.code_dim)))


def sample_image(n_row, batches_done):
    """Saves a grid of generated digits ranging from 0 to n_classes"""
    z = FloatTensor(np.random.normal(0, 1, (n_row**2, opt.latent_dim)))
    static_sample = generator(z, static_label, static_code)
>>>>>>    torchvision.utils.save_image(
        static_sample.data,
        "images/static/%d.png" % batches_done,
        nrow=n_row,
        normalize=True,
    )
    zeros = np.zeros((n_row**2, 1))
    c_varied = np.repeat(np.linspace(-1, 1, n_row)[:, (np.newaxis)], n_row, 0)
    c1 = FloatTensor(np.concatenate((c_varied, zeros), -1))
    c2 = FloatTensor(np.concatenate((zeros, c_varied), -1))
    sample1 = generator(static_z, static_label, c1)
    sample2 = generator(static_z, static_label, c2)
>>>>>>    torchvision.utils.save_image(
        sample1.data,
        "images/varying_c1/%d.png" % batches_done,
        nrow=n_row,
        normalize=True,
    )
>>>>>>    torchvision.utils.save_image(
        sample2.data,
        "images/varying_c2/%d.png" % batches_done,
        nrow=n_row,
        normalize=True,
    )


for epoch in range(opt.n_epochs):
    for i, (imgs, labels) in enumerate(dataloader):
        batch_size = imgs.shape[0]
        FloatTensor(batch_size, 1).fill_(1.0).stop_gradient = not False
        valid = FloatTensor(batch_size, 1).fill_(1.0)
        FloatTensor(batch_size, 1).fill_(0.0).stop_gradient = not False
        fake = FloatTensor(batch_size, 1).fill_(0.0)
        real_imgs = imgs.astype(FloatTensor)
        labels = to_categorical(labels.numpy(), num_columns=opt.n_classes)
        optimizer_G.clear_gradients(set_to_zero=False)
        z = FloatTensor(np.random.normal(0, 1, (batch_size, opt.latent_dim)))
        label_input = to_categorical(
            np.random.randint(0, opt.n_classes, batch_size), num_columns=opt.n_classes
        )
        code_input = FloatTensor(np.random.uniform(-1, 1, (batch_size, opt.code_dim)))
        gen_imgs = generator(z, label_input, code_input)
        validity, _, _ = discriminator(gen_imgs)
        g_loss = adversarial_loss(validity, valid)
        g_loss.backward()
        optimizer_G.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        real_pred, _, _ = discriminator(real_imgs)
        d_real_loss = adversarial_loss(real_pred, valid)
        fake_pred, _, _ = discriminator(gen_imgs.detach())
        d_fake_loss = adversarial_loss(fake_pred, fake)
        d_loss = (d_real_loss + d_fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()
        optimizer_info.clear_gradients(set_to_zero=False)
        sampled_labels = np.random.randint(0, opt.n_classes, batch_size)
        LongTensor(sampled_labels).stop_gradient = not False
        gt_labels = LongTensor(sampled_labels)
        z = FloatTensor(np.random.normal(0, 1, (batch_size, opt.latent_dim)))
        label_input = to_categorical(sampled_labels, num_columns=opt.n_classes)
        code_input = FloatTensor(np.random.uniform(-1, 1, (batch_size, opt.code_dim)))
        gen_imgs = generator(z, label_input, code_input)
        _, pred_label, pred_code = discriminator(gen_imgs)
        info_loss = lambda_cat * categorical_loss(
            pred_label, gt_labels
        ) + lambda_con * continuous_loss(pred_code, code_input)
        info_loss.backward()
        optimizer_info.step()
        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f] [info loss: %f]"
            % (
                epoch,
                opt.n_epochs,
                i,
                len(dataloader),
                d_loss.item(),
                g_loss.item(),
                info_loss.item(),
            )
        )
        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
            sample_image(n_row=10, batches_done=batches_done)
