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


class Encoder(paddle.nn.Layer):
    def __init__(
        self, in_channels=3, dim=64, n_residual=3, n_downsample=2, style_dim=8
    ):
        super(Encoder, self).__init__()
        self.content_encoder = ContentEncoder(
            in_channels, dim, n_residual, n_downsample
        )
        self.style_encoder = StyleEncoder(in_channels, dim, n_downsample, style_dim)

    def forward(self, x):
        content_code = self.content_encoder(x)
        style_code = self.style_encoder(x)
        return content_code, style_code


class Decoder(paddle.nn.Layer):
    def __init__(self, out_channels=3, dim=64, n_residual=3, n_upsample=2, style_dim=8):
        super(Decoder, self).__init__()
        layers = []
        dim = dim * 2**n_upsample
        for _ in range(n_residual):
            layers += [ResidualBlock(dim, norm="adain")]
        for _ in range(n_upsample):
            layers += [
                paddle.nn.Upsample(scale_factor=2),
                paddle.nn.Conv2d(dim, dim // 2, 5, stride=1, padding=2),
                LayerNorm(dim // 2),
                paddle.nn.ReLU(),
            ]
            dim = dim // 2
        layers += [
            paddle.nn.Pad2D(padding=3, mode="reflect"),
            paddle.nn.Conv2d(dim, out_channels, 7),
            paddle.nn.Tanh(),
        ]
        self.model = paddle.nn.Sequential(*layers)
        num_adain_params = self.get_num_adain_params()
        self.mlp = MLP(style_dim, num_adain_params)

    def get_num_adain_params(self):
        """Return the number of AdaIN parameters needed by the model"""
        num_adain_params = 0
        for m in self.sublayers():
            if m.__class__.__name__ == "AdaptiveInstanceNorm2d":
                num_adain_params += 2 * m.num_features
        return num_adain_params

    def assign_adain_params(self, adain_params):
        """Assign the adain_params to the AdaIN layers in model"""
        for m in self.sublayers():
            if m.__class__.__name__ == "AdaptiveInstanceNorm2d":
                mean = adain_params[:, : m.num_features]
                std = adain_params[:, m.num_features : 2 * m.num_features]
                m.bias = mean.contiguous().view(-1)
                m.weight = std.contiguous().view(-1)
                if adain_params.size(1) > 2 * m.num_features:
                    adain_params = adain_params[:, 2 * m.num_features :]

    def forward(self, content_code, style_code):
        self.assign_adain_params(self.mlp(style_code))
        img = self.model(content_code)
        return img


class ContentEncoder(paddle.nn.Layer):
    def __init__(self, in_channels=3, dim=64, n_residual=3, n_downsample=2):
        super(ContentEncoder, self).__init__()
        layers = [
            paddle.nn.Pad2D(padding=3, mode="reflect"),
            paddle.nn.Conv2d(in_channels, dim, 7),
            paddle.nn.InstanceNorm2D(num_features=dim),
            paddle.nn.ReLU(),
        ]
        for _ in range(n_downsample):
            layers += [
                paddle.nn.Conv2d(dim, dim * 2, 4, stride=2, padding=1),
                paddle.nn.InstanceNorm2D(num_features=dim * 2),
                paddle.nn.ReLU(),
            ]
            dim *= 2
        for _ in range(n_residual):
            layers += [ResidualBlock(dim, norm="in")]
        self.model = paddle.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class StyleEncoder(paddle.nn.Layer):
    def __init__(self, in_channels=3, dim=64, n_downsample=2, style_dim=8):
        super(StyleEncoder, self).__init__()
        layers = [
            paddle.nn.Pad2D(padding=3, mode="reflect"),
            paddle.nn.Conv2d(in_channels, dim, 7),
            paddle.nn.ReLU(),
        ]
        for _ in range(2):
            layers += [
                paddle.nn.Conv2d(dim, dim * 2, 4, stride=2, padding=1),
                paddle.nn.ReLU(),
            ]
            dim *= 2
        for _ in range(n_downsample - 2):
            layers += [
                paddle.nn.Conv2d(dim, dim, 4, stride=2, padding=1),
                paddle.nn.ReLU(),
            ]
        layers += [
            paddle.nn.AdaptiveAvgPool2D(output_size=1),
            paddle.nn.Conv2d(dim, style_dim, 1, 1, 0),
        ]
        self.model = paddle.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class MLP(paddle.nn.Layer):
    def __init__(self, input_dim, output_dim, dim=256, n_blk=3, activ="relu"):
        super(MLP, self).__init__()
        layers = [
            paddle.nn.Linear(in_features=input_dim, out_features=dim),
            paddle.nn.ReLU(),
        ]
        for _ in range(n_blk - 2):
            layers += [
                paddle.nn.Linear(in_features=dim, out_features=dim),
                paddle.nn.ReLU(),
            ]
        layers += [paddle.nn.Linear(in_features=dim, out_features=output_dim)]
        self.model = paddle.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x.view(x.size(0), -1))


class MultiDiscriminator(paddle.nn.Layer):
    def __init__(self, in_channels=3):
        super(MultiDiscriminator, self).__init__()

        def discriminator_block(in_filters, out_filters, normalize=True):
            """Returns downsampling layers of each discriminator block"""
            layers = [paddle.nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalize:
                layers.append(paddle.nn.InstanceNorm2D(num_features=out_filters))
            layers.append(paddle.nn.LeakyReLU(negative_slope=0.2))
            return layers

        self.models = paddle.nn.LayerList()
        for i in range(3):
            self.models.add_sublayer(
                name="disc_%d" % i,
                sublayer=paddle.nn.Sequential(
                    *discriminator_block(in_channels, 64, normalize=False),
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


class ResidualBlock(paddle.nn.Layer):
    def __init__(self, features, norm="in"):
        super(ResidualBlock, self).__init__()
        norm_layer = (
            AdaptiveInstanceNorm2d if norm == "adain" else paddle.nn.InstanceNorm2D
        )
        self.block = paddle.nn.Sequential(
            paddle.nn.Pad2D(padding=1, mode="reflect"),
            paddle.nn.Conv2d(features, features, 3),
            norm_layer(features),
            paddle.nn.ReLU(),
            paddle.nn.Pad2D(padding=1, mode="reflect"),
            paddle.nn.Conv2d(features, features, 3),
            norm_layer(features),
        )

    def forward(self, x):
        return x + self.block(x)


class AdaptiveInstanceNorm2d(paddle.nn.Layer):
    """Reference: https://github.com/NVlabs/MUNIT/blob/master/networks.py"""

    def __init__(self, num_features, eps=1e-05, momentum=0.1):
        super(AdaptiveInstanceNorm2d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = None
        self.bias = None
        self.register_buffer(name="running_mean", tensor=paddle.zeros(num_features))
        self.register_buffer(name="running_var", tensor=paddle.ones(num_features))

    def forward(self, x):
        assert (
            self.weight is not None and self.bias is not None
        ), "Please assign weight and bias before calling AdaIN!"
        b, c, h, w = x.size()
        running_mean = self.running_mean.repeat(b)
        running_var = self.running_var.repeat(b)
        x_reshaped = x.contiguous().view(1, b * c, h, w)
        out = paddle.nn.functional.batch_norm(
            x=x_reshaped,
            running_mean=running_mean,
            running_var=running_var,
            weight=self.weight,
            bias=self.bias,
            training=True,
            epsilon=self.eps,
            momentum=1 - self.momentum,
        )
        return out.view(b, c, h, w)

    def __repr__(self):
        return self.__class__.__name__ + "(" + str(self.num_features) + ")"


class LayerNorm(paddle.nn.Layer):
    def __init__(self, num_features, eps=1e-05, affine=True):
        super(LayerNorm, self).__init__()
        self.num_features = num_features
        self.affine = affine
        self.eps = eps
        if self.affine:
            self.gamma = paddle.nn.parameter.Parameter(
                paddle.Tensor(num_features).uniform_()
            )
            self.beta = paddle.nn.parameter.Parameter(paddle.zeros(num_features))

    def forward(self, x):
        shape = [-1] + [1] * (x.dim() - 1)
        mean = x.view(x.size(0), -1).mean(1).view(*shape)
        std = x.view(x.size(0), -1).std(axis=1).view(*shape)
        x = (x - mean) / (std + self.eps)
        if self.affine:
            shape = [1, -1] + [1] * (x.dim() - 2)
            x = x * self.gamma.view(*shape) + self.beta.view(*shape)
        return x
