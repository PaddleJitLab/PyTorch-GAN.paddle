import paddle


def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        paddle.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        paddle.nn.init.normal_(m.weight.data, 1.0, 0.02)
        paddle.nn.init.constant_(m.bias.data, 0.0)


class UNetDown(paddle.nn.Layer):
    def __init__(self, in_size, out_size, normalize=True, dropout=0.0):
        super(UNetDown, self).__init__()
        layers = [paddle.nn.Conv2d(in_size, out_size, 4, 2, 1)]
        if normalize:
            layers.append(paddle.nn.InstanceNorm2D(num_features=out_size))
        layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
        if dropout:
            layers.append(paddle.nn.Dropout(p=dropout))
        self.model = paddle.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUp(paddle.nn.Layer):
    def __init__(self, in_size, out_size, dropout=0.0):
        super(UNetUp, self).__init__()
        layers = [
            paddle.nn.Conv2DTranspose(
                in_channels=in_size,
                out_channels=out_size,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            paddle.nn.InstanceNorm2D(num_features=out_size),
            paddle.nn.ReLU(),
        ]
        if dropout:
            layers.append(paddle.nn.Dropout(p=dropout))
        self.model = paddle.nn.Sequential(*layers)

    def forward(self, x, skip_input):
        x = self.model(x)
        x = paddle.cat((x, skip_input), 1)
        return x


class GeneratorUNet(paddle.nn.Layer):
    def __init__(self, input_shape):
        super(GeneratorUNet, self).__init__()
        channels, _, _ = input_shape
        self.down1 = UNetDown(channels, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256, dropout=0.5)
        self.down4 = UNetDown(256, 512, dropout=0.5)
        self.down5 = UNetDown(512, 512, dropout=0.5)
        self.down6 = UNetDown(512, 512, dropout=0.5, normalize=False)
        self.up1 = UNetUp(512, 512, dropout=0.5)
        self.up2 = UNetUp(1024, 512, dropout=0.5)
        self.up3 = UNetUp(1024, 256, dropout=0.5)
        self.up4 = UNetUp(512, 128)
        self.up5 = UNetUp(256, 64)
        self.final = paddle.nn.Sequential(
            paddle.nn.Upsample(scale_factor=2),
            paddle.nn.ZeroPad2D(padding=(1, 0, 1, 0)),
            paddle.nn.Conv2d(128, channels, 4, padding=1),
            paddle.nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        u1 = self.up1(d6, d5)
        u2 = self.up2(u1, d4)
        u3 = self.up3(u2, d3)
        u4 = self.up4(u3, d2)
        u5 = self.up5(u4, d1)
        return self.final(u5)


class Discriminator(paddle.nn.Layer):
    def __init__(self, input_shape):
        super(Discriminator, self).__init__()
        channels, height, width = input_shape
        self.output_shape = 1, height // 2**3, width // 2**3

        def discriminator_block(in_filters, out_filters, normalization=True):
            """Returns downsampling layers of each discriminator block"""
            layers = [paddle.nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalization:
                layers.append(paddle.nn.InstanceNorm2D(num_features=out_filters))
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            return layers

        self.model = paddle.nn.Sequential(
            *discriminator_block(channels, 64, normalization=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            paddle.nn.ZeroPad2D(padding=(1, 0, 1, 0)),
            paddle.nn.Conv2d(256, 1, 4, padding=1)
        )

    def forward(self, img):
        return self.model(img)
