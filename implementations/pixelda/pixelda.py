import argparse
import itertools
import math
import os

import numpy as np
import paddle
from mnistm import MNISTM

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
    "--n_residual_blocks",
    type=int,
    default=6,
    help="number of residual blocks in generator",
)
parser.add_argument(
    "--latent_dim", type=int, default=10, help="dimensionality of the noise input"
)
parser.add_argument(
    "--img_size", type=int, default=32, help="size of each image dimension"
)
parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument(
    "--n_classes", type=int, default=10, help="number of classes in the dataset"
)
parser.add_argument(
    "--sample_interval", type=int, default=300, help="interval betwen image samples"
)
opt = parser.parse_args()
print(opt)
patch = int(opt.img_size / 2**4)
patch = 1, patch, patch
cuda = True if paddle.device.cuda.device_count() >= 1 else False


def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        paddle.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        paddle.nn.init.normal_(m.weight.data, 1.0, 0.02)
        paddle.nn.init.constant_(m.bias.data, 0.0)


class ResidualBlock(paddle.nn.Layer):
    def __init__(self, in_features=64, out_features=64):
        super(ResidualBlock, self).__init__()
        self.block = paddle.nn.Sequential(
            paddle.nn.Conv2d(in_features, in_features, 3, 1, 1),
            paddle.nn.BatchNorm2D(num_features=in_features),
            paddle.nn.ReLU(),
            paddle.nn.Conv2d(in_features, in_features, 3, 1, 1),
            paddle.nn.BatchNorm2D(num_features=in_features),
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(paddle.nn.Layer):
    def __init__(self):
        super(Generator, self).__init__()
        self.fc = paddle.nn.Linear(
            in_features=opt.latent_dim, out_features=opt.channels * opt.img_size**2
        )
        self.l1 = paddle.nn.Sequential(
            paddle.nn.Conv2d(opt.channels * 2, 64, 3, 1, 1), paddle.nn.ReLU()
        )
        resblocks = []
        for _ in range(opt.n_residual_blocks):
            resblocks.append(ResidualBlock())
        self.resblocks = paddle.nn.Sequential(*resblocks)
        self.l2 = paddle.nn.Sequential(
            paddle.nn.Conv2d(64, opt.channels, 3, 1, 1), paddle.nn.Tanh()
        )

    def forward(self, img, z):
        gen_input = paddle.cat((img, self.fc(z).view(*img.shape)), 1)
        out = self.l1(gen_input)
        out = self.resblocks(out)
        img_ = self.l2(out)
        return img_


class Discriminator(paddle.nn.Layer):
    def __init__(self):
        super(Discriminator, self).__init__()

        def block(in_features, out_features, normalization=True):
            """Discriminator block"""
            layers = [
                paddle.nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                paddle.nn.LeakyReLU(negative_slope=0.2),
            ]
            if normalization:
                layers.append(paddle.nn.InstanceNorm2D(num_features=out_features))
            return layers

        self.model = paddle.nn.Sequential(
            *block(opt.channels, 64, normalization=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512),
            paddle.nn.Conv2d(512, 1, 3, 1, 1)
        )

    def forward(self, img):
        validity = self.model(img)
        return validity


class Classifier(paddle.nn.Layer):
    def __init__(self):
        super(Classifier, self).__init__()

        def block(in_features, out_features, normalization=True):
            """Classifier block"""
            layers = [
                paddle.nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                paddle.nn.LeakyReLU(negative_slope=0.2),
            ]
            if normalization:
                layers.append(paddle.nn.InstanceNorm2D(num_features=out_features))
            return layers

        self.model = paddle.nn.Sequential(
            *block(opt.channels, 64, normalization=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512)
        )
        input_size = opt.img_size // 2**4
        self.output_layer = paddle.nn.Sequential(
            paddle.nn.Linear(
                in_features=512 * input_size**2, out_features=opt.n_classes
            ),
            paddle.nn.Softmax(axis=None),
        )

    def forward(self, img):
        feature_repr = self.model(img)
        feature_repr = feature_repr.view(feature_repr.size(0), -1)
        label = self.output_layer(feature_repr)
        return label


adversarial_loss = paddle.nn.MSELoss()
task_loss = paddle.nn.CrossEntropyLoss()
lambda_adv = 1
lambda_task = 0.1
generator = Generator()
discriminator = Discriminator()
classifier = Classifier()
if cuda:
    generator.cuda()
    discriminator.cuda()
    classifier.cuda()
    adversarial_loss.cuda()
    task_loss.cuda()
generator.apply(weights_init_normal)
discriminator.apply(weights_init_normal)
classifier.apply(weights_init_normal)
os.makedirs("../../data/mnist", exist_ok=True)
dataloader_A = paddle.io.DataLoader(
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
dataloader_B = paddle.io.DataLoader(
    dataset=MNISTM(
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
    parameters=itertools.chain(generator.parameters(), classifier.parameters()),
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
FloatTensor = paddle.float32 if cuda else paddle.FloatTensor
LongTensor = paddle.int64 if cuda else paddle.LongTensor
task_performance = []
target_performance = []
for epoch in range(opt.n_epochs):
    for i, ((imgs_A, labels_A), (imgs_B, labels_B)) in enumerate(
        zip(dataloader_A, dataloader_B)
    ):
        batch_size = imgs_A.size(0)
        FloatTensor(batch_size, *patch).fill_(1.0).stop_gradient = not False
        valid = FloatTensor(batch_size, *patch).fill_(1.0)
        FloatTensor(batch_size, *patch).fill_(0.0).stop_gradient = not False
        fake = FloatTensor(batch_size, *patch).fill_(0.0)
        imgs_A = imgs_A.astype(FloatTensor).expand(
            batch_size, 3, opt.img_size, opt.img_size
        )
        labels_A = labels_A.astype(LongTensor)
        imgs_B = imgs_B.astype(FloatTensor)
        optimizer_G.clear_gradients(set_to_zero=False)
        z = FloatTensor(np.random.uniform(-1, 1, (batch_size, opt.latent_dim)))
        fake_B = generator(imgs_A, z)
        label_pred = classifier(fake_B)
        task_loss_ = (
            task_loss(label_pred, labels_A) + task_loss(classifier(imgs_A), labels_A)
        ) / 2
        g_loss = (
            lambda_adv * adversarial_loss(discriminator(fake_B), valid)
            + lambda_task * task_loss_
        )
        g_loss.backward()
        optimizer_G.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        real_loss = adversarial_loss(discriminator(imgs_B), valid)
        fake_loss = adversarial_loss(discriminator(fake_B.detach()), fake)
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()
        acc = np.mean(
            np.argmax(label_pred.data.cpu().numpy(), axis=1)
            == labels_A.data.cpu().numpy()
        )
        task_performance.append(acc)
        if len(task_performance) > 100:
            task_performance.pop(0)
        pred_B = classifier(imgs_B)
        target_acc = np.mean(
            np.argmax(pred_B.data.cpu().numpy(), axis=1) == labels_B.numpy()
        )
        target_performance.append(target_acc)
        if len(target_performance) > 100:
            target_performance.pop(0)
        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f] [CLF acc: %3d%% (%3d%%), target_acc: %3d%% (%3d%%)]"
            % (
                epoch,
                opt.n_epochs,
                i,
                len(dataloader_A),
                d_loss.item(),
                g_loss.item(),
                100 * acc,
                100 * np.mean(task_performance),
                100 * target_acc,
                100 * np.mean(target_performance),
            )
        )
        batches_done = len(dataloader_A) * epoch + i
        if batches_done % opt.sample_interval == 0:
            sample = paddle.cat((imgs_A.data[:5], fake_B.data[:5], imgs_B.data[:5]), -2)
>>>>>>            torchvision.utils.save_image(
                sample,
                "images/%d.png" % batches_done,
                nrow=int(math.sqrt(batch_size)),
                normalize=True,
            )
