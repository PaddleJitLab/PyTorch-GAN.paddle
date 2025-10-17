from __future__ import print_function

import os

import paddle

try:
    import argparse

    pass
    from itertools import chain as ichain

    import numpy as np
except ImportError as e:
    print(e)
    raise ImportError
os.makedirs("images", exist_ok=True)
parser = argparse.ArgumentParser(description="ClusterGAN Training Script")
parser.add_argument(
    "-n", "--n_epochs", dest="n_epochs", default=200, type=int, help="Number of epochs"
)
parser.add_argument(
    "-b", "--batch_size", dest="batch_size", default=64, type=int, help="Batch size"
)
parser.add_argument(
    "-i",
    "--img_size",
    dest="img_size",
    type=int,
    default=28,
    help="Size of image dimension",
)
parser.add_argument(
    "-d",
    "--latent_dim",
    dest="latent_dim",
    default=30,
    type=int,
    help="Dimension of latent space",
)
parser.add_argument(
    "-l", "--lr", dest="learning_rate", type=float, default=0.0001, help="Learning rate"
)
parser.add_argument(
    "-c",
    "--n_critic",
    dest="n_critic",
    type=int,
    default=5,
    help="Number of training steps for discriminator per iter",
)
parser.add_argument(
    "-w",
    "--wass_flag",
    dest="wass_flag",
    action="store_true",
    help="Flag for Wasserstein metric",
)
args = parser.parse_args()


def sample_z(shape=64, latent_dim=10, n_c=10, fix_class=-1, req_grad=False):
    assert fix_class == -1 or fix_class >= 0 and fix_class < n_c, (
        "Requested class %i outside bounds." % fix_class
    )
    Tensor = paddle.float32
    Tensor(
        0.75 * np.random.normal(0, 1, (shape, latent_dim))
    ).stop_gradient = not req_grad
    zn = Tensor(0.75 * np.random.normal(0, 1, (shape, latent_dim)))
    zc_FT = Tensor(shape, n_c).fill_(0)
    zc_idx = paddle.empty(shape, dtype=paddle.long)
    if fix_class == -1:
        zc_idx = zc_idx.random_(n_c).cuda()
        zc_FT = zc_FT.scatter_(1, zc_idx.unsqueeze(1), 1.0)
    else:
        zc_idx[:] = fix_class
        zc_FT[:, (fix_class)] = 1
        zc_idx = zc_idx.cuda()
        zc_FT = zc_FT.cuda()
    zc_FT.stop_gradient = not req_grad
    zc = zc_FT
    return zn, zc, zc_idx


def calc_gradient_penalty(netD, real_data, generated_data):
    LAMBDA = 10
    b_size = real_data.size()[0]
    alpha = paddle.rand(shape=[b_size, 1, 1, 1])
    alpha = alpha.expand_as(real_data)
    alpha = alpha.cuda()
    interpolated = alpha * real_data.data + (1 - alpha) * generated_data.data
    interpolated.stop_gradient = not True
    interpolated = interpolated
    interpolated = interpolated.cuda()
    prob_interpolated = netD(interpolated)
    gradients = paddle.grad(
        outputs=prob_interpolated,
        inputs=interpolated,
        grad_outputs=paddle.ones(prob_interpolated.size()).cuda(),
        create_graph=True,
        retain_graph=True,
    )[0]
    gradients = gradients.view(b_size, -1)
    gradients_norm = paddle.sqrt(paddle.sum(gradients**2, dim=1) + 1e-12)
    return LAMBDA * ((gradients_norm - 1) ** 2).mean()


def initialize_weights(net):
    for m in net.sublayers():
        if isinstance(m, paddle.nn.Conv2d):
            m.weight.data.normal_(0, 0.02)
            m.bias.data.zero_()
        elif isinstance(m, paddle.nn.Conv2DTranspose):
            m.weight.data.normal_(0, 0.02)
            m.bias.data.zero_()
        elif isinstance(m, paddle.nn.Linear):
            m.weight.data.normal_(0, 0.02)
            m.bias.data.zero_()


def softmax(x):
    return paddle.compat.softmax(x, dim=1)


class Reshape(paddle.nn.Layer):
    """
    Class for performing a reshape as a layer in a sequential model.
    """

    def __init__(self, shape=[]):
        super(Reshape, self).__init__()
        self.shape = shape

    def forward(self, x):
        return x.view(x.size(0), *self.shape)

    def extra_repr(self):
        return "shape={}".format(self.shape)


class Generator_CNN(paddle.nn.Layer):
    """
    CNN to model the generator of a ClusterGAN
    Input is a vector from representation space of dimension z_dim
    output is a vector from image space of dimension X_dim
    """

    def __init__(self, latent_dim, n_c, x_shape, verbose=False):
        super(Generator_CNN, self).__init__()
        self.name = "generator"
        self.latent_dim = latent_dim
        self.n_c = n_c
        self.x_shape = x_shape
        self.ishape = 128, 7, 7
        self.iels = int(np.prod(self.ishape))
        self.verbose = verbose
        self.model = paddle.nn.Sequential(
            paddle.nn.Linear(in_features=self.latent_dim + self.n_c, out_features=1024),
            paddle.nn.BatchNorm1D(num_features=1024),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=1024, out_features=self.iels),
            paddle.nn.BatchNorm1D(num_features=self.iels),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            Reshape(self.ishape),
            paddle.nn.Conv2DTranspose(
                in_channels=128,
                out_channels=64,
                kernel_size=4,
                stride=2,
                padding=1,
                bias_attr=True,
            ),
            paddle.nn.BatchNorm2D(num_features=64),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Conv2DTranspose(
                in_channels=64,
                out_channels=1,
                kernel_size=4,
                stride=2,
                padding=1,
                bias_attr=True,
            ),
            paddle.nn.Sigmoid(),
        )
        initialize_weights(self)
        if self.verbose:
            print("Setting up {}...\n".format(self.name))
            print(self.model)

    def forward(self, zn, zc):
        z = paddle.cat((zn, zc), 1)
        x_gen = self.model(z)
        x_gen = x_gen.view(x_gen.size(0), *self.x_shape)
        return x_gen


class Encoder_CNN(paddle.nn.Layer):
    """
    CNN to model the encoder of a ClusterGAN
    Input is vector X from image space if dimension X_dim
    Output is vector z from representation space of dimension z_dim
    """

    def __init__(self, latent_dim, n_c, verbose=False):
        super(Encoder_CNN, self).__init__()
        self.name = "encoder"
        self.channels = 1
        self.latent_dim = latent_dim
        self.n_c = n_c
        self.cshape = 128, 5, 5
        self.iels = int(np.prod(self.cshape))
        self.lshape = (self.iels,)
        self.verbose = verbose
        self.model = paddle.nn.Sequential(
            paddle.nn.Conv2d(self.channels, 64, 4, stride=2, bias=True),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Conv2d(64, 128, 4, stride=2, bias=True),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            Reshape(self.lshape),
            paddle.nn.Linear(in_features=self.iels, out_features=1024),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=1024, out_features=latent_dim + n_c),
        )
        initialize_weights(self)
        if self.verbose:
            print("Setting up {}...\n".format(self.name))
            print(self.model)

    def forward(self, in_feat):
        z_img = self.model(in_feat)
        z = z_img.view(z_img.shape[0], -1)
        zn = z[:, 0 : self.latent_dim]
        zc_logits = z[:, self.latent_dim :]
        zc = softmax(zc_logits)
        return zn, zc, zc_logits


class Discriminator_CNN(paddle.nn.Layer):
    """
    CNN to model the discriminator of a ClusterGAN
    Input is tuple (X,z) of an image vector and its corresponding
    representation z vector. For example, if X comes from the dataset, corresponding
    z is Encoder(X), and if z is sampled from representation space, X is Generator(z)
    Output is a 1-dimensional value
    """

    def __init__(self, wass_metric=False, verbose=False):
        super(Discriminator_CNN, self).__init__()
        self.name = "discriminator"
        self.channels = 1
        self.cshape = 128, 5, 5
        self.iels = int(np.prod(self.cshape))
        self.lshape = (self.iels,)
        self.wass = wass_metric
        self.verbose = verbose
        self.model = paddle.nn.Sequential(
            paddle.nn.Conv2d(self.channels, 64, 4, stride=2, bias=True),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Conv2d(64, 128, 4, stride=2, bias=True),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            Reshape(self.lshape),
            paddle.nn.Linear(in_features=self.iels, out_features=1024),
            paddle.nn.LeakyReLU(negative_slope=0.2),
            paddle.nn.Linear(in_features=1024, out_features=1),
        )
        if not self.wass:
            self.model = paddle.nn.Sequential(self.model, paddle.nn.Sigmoid())
        initialize_weights(self)
        if self.verbose:
            print("Setting up {}...\n".format(self.name))
            print(self.model)

    def forward(self, img):
        validity = self.model(img)
        return validity


n_epochs = args.n_epochs
batch_size = args.batch_size
test_batch_size = 5000
lr = args.learning_rate
b1 = 0.5
b2 = 0.9
decay = 2.5 * 1e-05
n_skip_iter = args.n_critic
img_size = args.img_size
channels = 1
latent_dim = args.latent_dim
n_c = 10
betan = 10
betac = 10
wass_metric = args.wass_flag
x_shape = channels, img_size, img_size
cuda = True if paddle.device.cuda.device_count() >= 1 else False
device = device2str("cuda:0" if paddle.device.cuda.device_count() >= 1 else "cpu")
bce_loss = paddle.nn.BCELoss()
xe_loss = paddle.nn.CrossEntropyLoss()
mse_loss = paddle.nn.MSELoss()
generator = Generator_CNN(latent_dim, n_c, x_shape)
encoder = Encoder_CNN(latent_dim, n_c)
discriminator = Discriminator_CNN(wass_metric=wass_metric)
if cuda:
    generator.cuda()
    encoder.cuda()
    discriminator.cuda()
    bce_loss.cuda()
    xe_loss.cuda()
    mse_loss.cuda()
Tensor = paddle.float32 if cuda else paddle.FloatTensor
os.makedirs("../../data/mnist", exist_ok=True)
dataloader = paddle.io.DataLoader(
    dataset=paddle.vision.datasets.MNIST(
        download=True,
        transform=paddle.vision.transforms.Compose(
            [paddle.vision.transforms.ToTensor()]
        ),
        mode="train",
        image_path=os.path.join(
            "../../data/mnist", "MNIST/raw/train-images-idx3-ubyte.gz"
        ),
        label_path=os.path.join(
            "../../data/mnist", "MNIST/raw/train-labels-idx1-ubyte.gz"
        ),
    ),
    batch_size=batch_size,
    shuffle=True,
)
testdata = paddle.io.DataLoader(
    dataset=paddle.vision.datasets.MNIST(
        download=True,
        transform=paddle.vision.transforms.Compose(
            [paddle.vision.transforms.ToTensor()]
        ),
        mode="test",
        image_path=os.path.join(
            "../../data/mnist", "MNIST/raw/t10k-images-idx3-ubyte.gz"
        ),
        label_path=os.path.join(
            "../../data/mnist", "MNIST/raw/t10k-labels-idx1-ubyte.gz"
        ),
    ),
    batch_size=batch_size,
    shuffle=True,
)
test_imgs, test_labels = next(iter(testdata))
test_imgs = test_imgs.astype(Tensor)
ge_chain = ichain(generator.parameters(), encoder.parameters())
optimizer_GE = paddle.optimizer.Adam(
    parameters=ge_chain,
    learning_rate=lr,
    weight_decay=decay,
    beta1=(b1, b2)[0],
    beta2=(b1, b2)[1],
)
optimizer_D = paddle.optimizer.Adam(
    parameters=discriminator.parameters(),
    learning_rate=lr,
    beta1=(b1, b2)[0],
    beta2=(b1, b2)[1],
    weight_decay=0.0,
)
ge_l = []
d_l = []
c_zn = []
c_zc = []
c_i = []
print(
    """
Begin training session with %i epochs...
"""
    % n_epochs
)
for epoch in range(n_epochs):
    for i, (imgs, itruth_label) in enumerate(dataloader):
        generator.train()
        encoder.train()
        generator.clear_gradients(set_to_zero=False)
        encoder.clear_gradients(set_to_zero=False)
        discriminator.clear_gradients(set_to_zero=False)
        real_imgs = imgs.astype(Tensor)
        optimizer_GE.clear_gradients(set_to_zero=False)
        zn, zc, zc_idx = sample_z(shape=imgs.shape[0], latent_dim=latent_dim, n_c=n_c)
        gen_imgs = generator(zn, zc)
        D_gen = discriminator(gen_imgs)
        D_real = discriminator(real_imgs)
        if i % n_skip_iter == 0:
            enc_gen_zn, enc_gen_zc, enc_gen_zc_logits = encoder(gen_imgs)
            zn_loss = mse_loss(enc_gen_zn, zn)
            zc_loss = xe_loss(enc_gen_zc_logits, zc_idx)
            if wass_metric:
                ge_loss = paddle.mean(D_gen) + betan * zn_loss + betac * zc_loss
            else:
                Tensor(gen_imgs.size(0), 1).fill_(1.0).stop_gradient = not False
                valid = Tensor(gen_imgs.size(0), 1).fill_(1.0)
                v_loss = bce_loss(D_gen, valid)
                ge_loss = v_loss + betan * zn_loss + betac * zc_loss
            ge_loss.backward(retain_graph=True)
            optimizer_GE.step()
        optimizer_D.clear_gradients(set_to_zero=False)
        if wass_metric:
            grad_penalty = calc_gradient_penalty(discriminator, real_imgs, gen_imgs)
            d_loss = paddle.mean(D_real) - paddle.mean(D_gen) + grad_penalty
        else:
            Tensor(gen_imgs.size(0), 1).fill_(0.0).stop_gradient = not False
            fake = Tensor(gen_imgs.size(0), 1).fill_(0.0)
            real_loss = bce_loss(D_real, valid)
            fake_loss = bce_loss(D_gen, fake)
            d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()
    d_l.append(d_loss.item())
    ge_l.append(ge_loss.item())
    generator.eval()
    encoder.eval()
    n_sqrt_samp = 5
    n_samp = n_sqrt_samp * n_sqrt_samp
    t_imgs, t_label = test_imgs.data, test_labels
    e_tzn, e_tzc, e_tzc_logits = encoder(t_imgs)
    teg_imgs = generator(e_tzn, e_tzc)
    img_mse_loss = mse_loss(t_imgs, teg_imgs)
    c_i.append(img_mse_loss.item())
    zn_samp, zc_samp, zc_samp_idx = sample_z(
        shape=n_samp, latent_dim=latent_dim, n_c=n_c
    )
    gen_imgs_samp = generator(zn_samp, zc_samp)
    zn_e, zc_e, zc_e_logits = encoder(gen_imgs_samp)
    lat_mse_loss = mse_loss(zn_e, zn_samp)
    lat_xe_loss = xe_loss(zc_e_logits, zc_samp_idx)
    c_zn.append(lat_mse_loss.item())
    c_zc.append(lat_xe_loss.item())
    r_imgs, i_label = real_imgs.data[:n_samp], itruth_label[:n_samp]
    e_zn, e_zc, e_zc_logits = encoder(r_imgs)
    reg_imgs = generator(e_zn, e_zc)
>>>>>>    torchvision.utils.save_image(
        reg_imgs.data[:n_samp],
        "images/cycle_reg_%06i.png" % epoch,
        nrow=n_sqrt_samp,
        normalize=True,
    )
>>>>>>    torchvision.utils.save_image(
        gen_imgs_samp.data[:n_samp],
        "images/gen_%06i.png" % epoch,
        nrow=n_sqrt_samp,
        normalize=True,
    )
    stack_imgs = []
    for idx in range(n_c):
        zn_samp, zc_samp, zc_samp_idx = sample_z(
            shape=n_c, latent_dim=latent_dim, n_c=n_c, fix_class=idx
        )
        gen_imgs_samp = generator(zn_samp, zc_samp)
        if len(stack_imgs) == 0:
            stack_imgs = gen_imgs_samp
        else:
            stack_imgs = paddle.cat((stack_imgs, gen_imgs_samp), 0)
>>>>>>    torchvision.utils.save_image(
        stack_imgs, "images/gen_classes_%06i.png" % epoch, nrow=n_c, normalize=True
    )
    print(
        "[Epoch %d/%d] \n\tModel Losses: [D: %f] [GE: %f]"
        % (epoch, n_epochs, d_loss.item(), ge_loss.item())
    )
    print(
        "\tCycle Losses: [x: %f] [z_n: %f] [z_c: %f]"
        % (img_mse_loss.item(), lat_mse_loss.item(), lat_xe_loss.item())
    )
