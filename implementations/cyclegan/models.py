import paddle


def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        paddle.nn.init.normal_(m.weight.data, 0.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            paddle.nn.init.constant_(m.bias.data, 0.0)
    elif classname.find("BatchNorm2d") != -1:
        paddle.nn.init.normal_(m.weight.data, 1.0, 0.02)
        paddle.nn.init.constant_(m.bias.data, 0.0)


class ResidualBlock(paddle.nn.Layer):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        self.block = paddle.nn.Sequential(
            paddle.nn.Pad2D(padding=1, mode="reflect"),
            paddle.nn.Conv2d(in_features, in_features, 3),
            paddle.nn.InstanceNorm2D(num_features=in_features),
            paddle.nn.ReLU(),
            paddle.nn.Pad2D(padding=1, mode="reflect"),
            paddle.nn.Conv2d(in_features, in_features, 3),
            paddle.nn.InstanceNorm2D(num_features=in_features),
        )

    def forward(self, x):
        return x + self.block(x)


class GeneratorResNet(paddle.nn.Layer):
    def __init__(self, input_shape, num_residual_blocks):
        super(GeneratorResNet, self).__init__()
        channels = input_shape[0]
        out_features = 64
        model = [
            paddle.nn.Pad2D(padding=channels, mode="reflect"),
            paddle.nn.Conv2d(channels, out_features, 7),
            paddle.nn.InstanceNorm2D(num_features=out_features),
            paddle.nn.ReLU(),
        ]
        in_features = out_features
        for _ in range(2):
            out_features *= 2
            model += [
                paddle.nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                paddle.nn.InstanceNorm2D(num_features=out_features),
                paddle.nn.ReLU(),
            ]
            in_features = out_features
        for _ in range(num_residual_blocks):
            model += [ResidualBlock(out_features)]
        for _ in range(2):
            out_features //= 2
            model += [
                paddle.nn.Upsample(scale_factor=2),
                paddle.nn.Conv2d(in_features, out_features, 3, stride=1, padding=1),
                paddle.nn.InstanceNorm2D(num_features=out_features),
                paddle.nn.ReLU(),
            ]
            in_features = out_features
        model += [
            paddle.nn.Pad2D(padding=channels, mode="reflect"),
            paddle.nn.Conv2d(out_features, channels, 7),
            paddle.nn.Tanh(),
        ]
        self.model = paddle.nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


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
            paddle.nn.ZeroPad2D(padding=(1, 0, 1, 0)),
            paddle.nn.Conv2d(512, 1, 4, padding=1)
        )

    def forward(self, img):
        return self.model(img)
