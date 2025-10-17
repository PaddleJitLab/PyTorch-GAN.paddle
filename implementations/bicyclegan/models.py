import numpy as np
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
        layers = [
            paddle.nn.Conv2d(in_size, out_size, 3, stride=2, padding=1, bias=False)
        ]
        if normalize:
            layers.append(paddle.nn.BatchNorm2D(num_features=out_size, epsilon=0.8))
        layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
        self.model = paddle.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUp(paddle.nn.Layer):
    def __init__(self, in_size, out_size):
        super(UNetUp, self).__init__()
        self.model = paddle.nn.Sequential(
            paddle.nn.Upsample(scale_factor=2),
            paddle.nn.Conv2d(in_size, out_size, 3, stride=1, padding=1, bias=False),
            paddle.nn.BatchNorm2D(num_features=out_size, epsilon=0.8),
            paddle.nn.ReLU(),
        )

    def forward(self, x, skip_input):
        x = self.model(x)
        x = paddle.cat((x, skip_input), 1)
        return x


class Generator(paddle.nn.Layer):
    def __init__(self, latent_dim, img_shape):
        super(Generator, self).__init__()
        channels, self.h, self.w = img_shape
        self.fc = paddle.nn.Linear(in_features=latent_dim, out_features=self.h * self.w)
        self.down1 = UNetDown(channels + 1, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512)
        self.down5 = UNetDown(512, 512)
        self.down6 = UNetDown(512, 512)
        self.down7 = UNetDown(512, 512, normalize=False)
        self.up1 = UNetUp(512, 512)
        self.up2 = UNetUp(1024, 512)
        self.up3 = UNetUp(1024, 512)
        self.up4 = UNetUp(1024, 256)
        self.up5 = UNetUp(512, 128)
        self.up6 = UNetUp(256, 64)
        self.final = paddle.nn.Sequential(
            paddle.nn.Upsample(scale_factor=2),
            paddle.nn.Conv2d(128, channels, 3, stride=1, padding=1),
            paddle.nn.Tanh(),
        )

    def forward(self, x, z):
        z = self.fc(z).view(z.size(0), 1, self.h, self.w)
        d1 = self.down1(paddle.cat((x, z), 1))
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        u1 = self.up1(d7, d6)
        u2 = self.up2(u1, d5)
        u3 = self.up3(u2, d4)
        u4 = self.up4(u3, d3)
        u5 = self.up5(u4, d2)
        u6 = self.up6(u5, d1)
        return self.final(u6)


class Encoder(paddle.nn.Layer):
    def __init__(self, latent_dim, input_shape):
        super(Encoder, self).__init__()
        resnet18_model = paddle.vision.models.resnet18(pretrained=False)
        self.feature_extractor = paddle.nn.Sequential(
            *list(resnet18_model.children())[:-3]
        )
        self.pooling = paddle.nn.AvgPool2D(
            kernel_size=8, stride=8, padding=0, exclusive=False
        )
        self.fc_mu = paddle.nn.Linear(in_features=256, out_features=latent_dim)
        self.fc_logvar = paddle.nn.Linear(in_features=256, out_features=latent_dim)

    def forward(self, img):
        out = self.feature_extractor(img)
        out = self.pooling(out)
        out = out.view(out.size(0), -1)
        mu = self.fc_mu(out)
        logvar = self.fc_logvar(out)
        return mu, logvar


class MultiDiscriminator(paddle.nn.Layer):
    def __init__(self, input_shape):
        super(MultiDiscriminator, self).__init__()

        def discriminator_block(in_filters, out_filters, normalize=True):
            """Returns downsampling layers of each discriminator block"""
            layers = [paddle.nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalize:
                layers.append(
                    paddle.nn.BatchNorm2D(num_features=out_filters, epsilon=0.8)
                )
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            return layers

        channels, _, _ = input_shape
        self.models = paddle.nn.LayerList()
        for i in range(3):
            self.models.add_sublayer(
                name="disc_%d" % i,
                sublayer=paddle.nn.Sequential(
                    *discriminator_block(channels, 64, normalize=False),
                    *discriminator_block(64, 128),
                    *discriminator_block(128, 256),
                    *discriminator_block(256, 512),
                    paddle.nn.Conv2d(512, 1, 3, padding=1)
                ),
            )
        self.downsample = paddle.nn.AvgPool2D(
            kernel_size=in_channels, stride=2, padding=[1, 1], exclusive=not False
        )

    def compute_loss(self, x, gt):
        """Computes the MSE between model output and scalar gt"""
        loss = sum([paddle.mean((out - gt) ** 2) for out in self.forward(x)])
        return loss

    def forward(self, x):
        outputs = []
        for m in self.models:
            outputs.append(m(x))
            x = self.downsample(x)
        return outputs
