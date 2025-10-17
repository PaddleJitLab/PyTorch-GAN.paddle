import numpy as np
import paddle


def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        paddle.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        paddle.nn.init.normal_(m.weight.data, 1.0, 0.02)
        paddle.nn.init.constant_(m.bias.data, 0.0)


class LambdaLR:
    def __init__(self, n_epochs, offset, decay_start_epoch):
        assert (
            n_epochs - decay_start_epoch > 0
        ), "Decay must start before the training session ends!"
        self.n_epochs = n_epochs
        self.offset = offset
        self.decay_start_epoch = decay_start_epoch

    def step(self, epoch):
        return 1.0 - max(0, epoch + self.offset - self.decay_start_epoch) / (
            self.n_epochs - self.decay_start_epoch
        )


class ResidualBlock(paddle.nn.Layer):
    def __init__(self, features):
        super(ResidualBlock, self).__init__()
        conv_block = [
            paddle.nn.Pad2D(padding=1, mode="reflect"),
            paddle.nn.Conv2d(features, features, 3),
            paddle.nn.InstanceNorm2D(num_features=features),
            paddle.nn.ReLU(),
            paddle.nn.Pad2D(padding=1, mode="reflect"),
            paddle.nn.Conv2d(features, features, 3),
            paddle.nn.InstanceNorm2D(num_features=features),
        ]
        self.conv_block = paddle.nn.Sequential(*conv_block)

    def forward(self, x):
        return x + self.conv_block(x)


class Encoder(paddle.nn.Layer):
    def __init__(self, in_channels=3, dim=64, n_downsample=2, shared_block=None):
        super(Encoder, self).__init__()
        layers = [
            paddle.nn.Pad2D(padding=3, mode="reflect"),
            paddle.nn.Conv2d(in_channels, dim, 7),
            paddle.nn.InstanceNorm2D(num_features=64),
            paddle.nn.LeakyReLU(negative_slope=0.2),
        ]
        for _ in range(n_downsample):
            layers += [
                paddle.nn.Conv2d(dim, dim * 2, 4, stride=2, padding=1),
                paddle.nn.InstanceNorm2D(num_features=dim * 2),
                paddle.nn.ReLU(),
            ]
            dim *= 2
        for _ in range(3):
            layers += [ResidualBlock(dim)]
        self.model_blocks = paddle.nn.Sequential(*layers)
        self.shared_block = shared_block

    def reparameterization(self, mu):
        Tensor = paddle.float32 if mu.is_cuda else paddle.FloatTensor
        z = Tensor(np.random.normal(0, 1, mu.shape))
        return z + mu

    def forward(self, x):
        x = self.model_blocks(x)
        mu = self.shared_block(x)
        z = self.reparameterization(mu)
        return mu, z


class Generator(paddle.nn.Layer):
    def __init__(self, out_channels=3, dim=64, n_upsample=2, shared_block=None):
        super(Generator, self).__init__()
        self.shared_block = shared_block
        layers = []
        dim = dim * 2**n_upsample
        for _ in range(3):
            layers += [ResidualBlock(dim)]
        for _ in range(n_upsample):
            layers += [
                paddle.nn.Conv2DTranspose(
                    in_channels=dim,
                    out_channels=dim // 2,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                ),
                paddle.nn.InstanceNorm2D(num_features=dim // 2),
                paddle.nn.LeakyReLU(negative_slope=0.2),
            ]
            dim = dim // 2
        layers += [
            paddle.nn.Pad2D(padding=3, mode="reflect"),
            paddle.nn.Conv2d(dim, out_channels, 7),
            paddle.nn.Tanh(),
        ]
        self.model_blocks = paddle.nn.Sequential(*layers)

    def forward(self, x):
        x = self.shared_block(x)
        x = self.model_blocks(x)
        return x


class Discriminator(paddle.nn.Layer):
    def __init__(self, input_shape):
        super(Discriminator, self).__init__()
        channels, height, width = input_shape
        self.output_shape = 1, height // 2**4, width // 2**4

        def discriminator_block(in_filters, out_filters, normalize=True):
            """Returns downsampling layers of each discriminator block"""
            layers = [paddle.nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalize:
                layers.append(paddle.nn.InstanceNorm2D(num_features=out_filters))
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            return layers

        self.model = paddle.nn.Sequential(
            *discriminator_block(channels, 64, normalize=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            paddle.nn.Conv2d(512, 1, 3, padding=1)
        )

    def forward(self, img):
        return self.model(img)
