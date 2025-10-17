import math

import paddle


class FeatureExtractor(paddle.nn.Layer):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        vgg19_model = paddle.vision.models.vgg19(pretrained=True, batch_norm=False)
        self.feature_extractor = paddle.nn.Sequential(
            *list(vgg19_model.features.children())[:18]
        )

    def forward(self, img):
        return self.feature_extractor(img)


class ResidualBlock(paddle.nn.Layer):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        self.conv_block = paddle.nn.Sequential(
            paddle.nn.Conv2d(
                in_features, in_features, kernel_size=3, stride=1, padding=1
            ),
            paddle.nn.BatchNorm2D(num_features=in_features, epsilon=0.8),
            paddle.nn.PReLU(),
            paddle.nn.Conv2d(
                in_features, in_features, kernel_size=3, stride=1, padding=1
            ),
            paddle.nn.BatchNorm2D(num_features=in_features, epsilon=0.8),
        )

    def forward(self, x):
        return x + self.conv_block(x)


class GeneratorResNet(paddle.nn.Layer):
    def __init__(self, in_channels=3, out_channels=3, n_residual_blocks=16):
        super(GeneratorResNet, self).__init__()
        self.conv1 = paddle.nn.Sequential(
            paddle.nn.Conv2d(in_channels, 64, kernel_size=9, stride=1, padding=4),
            paddle.nn.PReLU(),
        )
        res_blocks = []
        for _ in range(n_residual_blocks):
            res_blocks.append(ResidualBlock(64))
        self.res_blocks = paddle.nn.Sequential(*res_blocks)
        self.conv2 = paddle.nn.Sequential(
            paddle.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            paddle.nn.BatchNorm2D(num_features=64, epsilon=0.8),
        )
        upsampling = []
        for out_features in range(2):
            upsampling += [
                paddle.nn.Conv2d(64, 256, 3, 1, 1),
                paddle.nn.BatchNorm2D(num_features=256),
                paddle.nn.PixelShuffle(upscale_factor=2),
                paddle.nn.PReLU(),
            ]
        self.upsampling = paddle.nn.Sequential(*upsampling)
        self.conv3 = paddle.nn.Sequential(
            paddle.nn.Conv2d(64, out_channels, kernel_size=9, stride=1, padding=4),
            paddle.nn.Tanh(),
        )

    def forward(self, x):
        out1 = self.conv1(x)
        out = self.res_blocks(out1)
        out2 = self.conv2(out)
        out = paddle.add(out1, out2)
        out = self.upsampling(out)
        out = self.conv3(out)
        return out


class Discriminator(paddle.nn.Layer):
    def __init__(self, input_shape):
        super(Discriminator, self).__init__()
        self.input_shape = input_shape
        in_channels, in_height, in_width = self.input_shape
        patch_h, patch_w = int(in_height / 2**4), int(in_width / 2**4)
        self.output_shape = 1, patch_h, patch_w

        def discriminator_block(in_filters, out_filters, first_block=False):
            layers = []
            layers.append(
                paddle.nn.Conv2d(
                    in_filters, out_filters, kernel_size=3, stride=1, padding=1
                )
            )
            if not first_block:
                layers.append(paddle.nn.BatchNorm2D(num_features=out_filters))
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            layers.append(
                paddle.nn.Conv2d(
                    out_filters, out_filters, kernel_size=3, stride=2, padding=1
                )
            )
            layers.append(paddle.nn.BatchNorm2D(num_features=out_filters))
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            return layers

        layers = []
        in_filters = in_channels
        for i, out_filters in enumerate([64, 128, 256, 512]):
            layers.extend(
                discriminator_block(in_filters, out_filters, first_block=i == 0)
            )
            in_filters = out_filters
        layers.append(
            paddle.nn.Conv2d(out_filters, 1, kernel_size=3, stride=1, padding=1)
        )
        self.model = paddle.nn.Sequential(*layers)

    def forward(self, img):
        return self.model(img)
