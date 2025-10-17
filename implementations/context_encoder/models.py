import paddle


class Generator(paddle.nn.Layer):
    def __init__(self, channels=3):
        super(Generator, self).__init__()

        def downsample(in_feat, out_feat, normalize=True):
            layers = [paddle.nn.Conv2d(in_feat, out_feat, 4, stride=2, padding=1)]
            if normalize:
                layers.append(paddle.nn.BatchNorm2D(num_features=out_feat, epsilon=0.8))
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            return layers

        def upsample(in_feat, out_feat, normalize=True):
            layers = [
                paddle.nn.Conv2DTranspose(
                    in_channels=in_feat,
                    out_channels=out_feat,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                )
            ]
            if normalize:
                layers.append(paddle.nn.BatchNorm2D(num_features=out_feat, epsilon=0.8))
            layers.append(paddle.nn.ReLU())
            return layers

        self.model = paddle.nn.Sequential(
            *downsample(channels, 64, normalize=False),
            *downsample(64, 64),
            *downsample(64, 128),
            *downsample(128, 256),
            *downsample(256, 512),
            paddle.nn.Conv2d(512, 4000, 1),
            *upsample(4000, 512),
            *upsample(512, 256),
            *upsample(256, 128),
            *upsample(128, 64),
            paddle.nn.Conv2d(64, channels, 3, 1, 1),
            paddle.nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)


class Discriminator(paddle.nn.Layer):
    def __init__(self, channels=3):
        super(Discriminator, self).__init__()

        def discriminator_block(in_filters, out_filters, stride, normalize):
            """Returns layers of each discriminator block"""
            layers = [paddle.nn.Conv2d(in_filters, out_filters, 3, stride, 1)]
            if normalize:
                layers.append(paddle.nn.InstanceNorm2D(num_features=out_filters))
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            return layers

        layers = []
        in_filters = channels
        for out_filters, stride, normalize in [
            (64, 2, False),
            (128, 2, True),
            (256, 2, True),
            (512, 1, True),
        ]:
            layers.extend(
                discriminator_block(in_filters, out_filters, stride, normalize)
            )
            in_filters = out_filters
        layers.append(paddle.nn.Conv2d(out_filters, 1, 3, 1, 1))
        self.model = paddle.nn.Sequential(*layers)

    def forward(self, img):
        return self.model(img)
