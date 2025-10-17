import paddle


def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        paddle.nn.init.normal_(m.weight.data, 0.0, 0.02)


class ResidualBlock(paddle.nn.Layer):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        conv_block = [
            paddle.nn.Conv2d(
                in_features, in_features, 3, stride=1, padding=1, bias=False
            ),
            paddle.nn.InstanceNorm2D(
                num_features=in_features, weight_attr=True, bias_attr=True
            ),
            paddle.nn.ReLU(),
            paddle.nn.Conv2d(
                in_features, in_features, 3, stride=1, padding=1, bias=False
            ),
            paddle.nn.InstanceNorm2D(
                num_features=in_features, weight_attr=True, bias_attr=True
            ),
        ]
        self.conv_block = paddle.nn.Sequential(*conv_block)

    def forward(self, x):
        return x + self.conv_block(x)


class GeneratorResNet(paddle.nn.Layer):
    def __init__(self, img_shape=(3, 128, 128), res_blocks=9, c_dim=5):
        super(GeneratorResNet, self).__init__()
        channels, img_size, _ = img_shape
        model = [
            paddle.nn.Conv2d(channels + c_dim, 64, 7, stride=1, padding=3, bias=False),
            paddle.nn.InstanceNorm2D(num_features=64, weight_attr=True, bias_attr=True),
            paddle.nn.ReLU(),
        ]
        curr_dim = 64
        for _ in range(2):
            model += [
                paddle.nn.Conv2d(
                    curr_dim, curr_dim * 2, 4, stride=2, padding=1, bias=False
                ),
                paddle.nn.InstanceNorm2D(
                    num_features=curr_dim * 2, weight_attr=True, bias_attr=True
                ),
                paddle.nn.ReLU(),
            ]
            curr_dim *= 2
        for _ in range(res_blocks):
            model += [ResidualBlock(curr_dim)]
        for _ in range(2):
            model += [
                paddle.nn.Conv2DTranspose(
                    in_channels=curr_dim,
                    out_channels=curr_dim // 2,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias_attr=False,
                ),
                paddle.nn.InstanceNorm2D(
                    num_features=curr_dim // 2, weight_attr=True, bias_attr=True
                ),
                paddle.nn.ReLU(),
            ]
            curr_dim = curr_dim // 2
        model += [
            paddle.nn.Conv2d(curr_dim, channels, 7, stride=1, padding=3),
            paddle.nn.Tanh(),
        ]
        self.model = paddle.nn.Sequential(*model)

    def forward(self, x, c):
        c = c.view(c.size(0), c.size(1), 1, 1)
        c = c.repeat(1, 1, x.size(2), x.size(3))
        x = paddle.cat((x, c), 1)
        return self.model(x)


class Discriminator(paddle.nn.Layer):
    def __init__(self, img_shape=(3, 128, 128), c_dim=5, n_strided=6):
        super(Discriminator, self).__init__()
        channels, img_size, _ = img_shape

        def discriminator_block(in_filters, out_filters):
            """Returns downsampling layers of each discriminator block"""
            layers = [
                paddle.nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1),
                paddle.nn.LeakyReLU(negative_slope=0.01),
            ]
            return layers

        layers = discriminator_block(channels, 64)
        curr_dim = 64
        for _ in range(n_strided - 1):
            layers.extend(discriminator_block(curr_dim, curr_dim * 2))
            curr_dim *= 2
        self.model = paddle.nn.Sequential(*layers)
        self.out1 = paddle.nn.Conv2d(curr_dim, 1, 3, padding=1, bias=False)
        kernel_size = img_size // 2**n_strided
        self.out2 = paddle.nn.Conv2d(curr_dim, c_dim, kernel_size, bias=False)

    def forward(self, img):
        feature_repr = self.model(img)
        out_adv = self.out1(feature_repr)
        out_cls = self.out2(feature_repr)
        return out_adv, out_cls.view(out_cls.size(0), -1)
