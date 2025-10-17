import os

import paddle

"""Dataset setting and data loader for MNIST-M.

Modified from
https://github.com/pytorch/vision/blob/master/torchvision/datasets/mnist.py

CREDIT: https://github.com/corenel
"""
from __future__ import print_function

import errno

from PIL import Image


class MNISTM(paddle.io.Dataset):
    """`MNIST-M Dataset."""

    url = "https://github.com/VanushVaswani/keras_mnistm/releases/download/1.0/keras_mnistm.pkl.gz"
    raw_folder = "raw"
    processed_folder = "processed"
    training_file = "mnist_m_train.pt"
    test_file = "mnist_m_test.pt"

    def __init__(
        self,
        root,
        mnist_root="data",
        train=True,
        transform=None,
        target_transform=None,
        download=False,
    ):
        """Init MNIST-M dataset."""
        super(MNISTM, self).__init__()
        self.root = os.path.expanduser(root)
        self.mnist_root = os.path.expanduser(mnist_root)
        self.transform = transform
        self.target_transform = target_transform
        self.train = train
        if download:
            self.download()
        if not self._check_exists():
            raise RuntimeError(
                "Dataset not found." + " You can use download=True to download it"
            )
        if self.train:
            self.train_data, self.train_labels = paddle.load(
                path=str(
                    os.path.join(self.root, self.processed_folder, self.training_file)
                )
            )
        else:
            self.test_data, self.test_labels = paddle.load(
                path=str(os.path.join(self.root, self.processed_folder, self.test_file))
            )

    def __getitem__(self, index):
        """Get images and target for data loader.

        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        if self.train:
            img, target = self.train_data[index], self.train_labels[index]
        else:
            img, target = self.test_data[index], self.test_labels[index]
        img = Image.fromarray(img.squeeze().numpy(), mode="RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target

    def __len__(self):
        """Return size of dataset."""
        if self.train:
            return len(self.train_data)
        else:
            return len(self.test_data)

    def _check_exists(self):
        return os.path.exists(
            os.path.join(self.root, self.processed_folder, self.training_file)
        ) and os.path.exists(
            os.path.join(self.root, self.processed_folder, self.test_file)
        )

    def download(self):
        """Download the MNIST data."""
        import gzip
        import pickle

        from six.moves import urllib

        if self._check_exists():
            return
        try:
            os.makedirs(os.path.join(self.root, self.raw_folder))
            os.makedirs(os.path.join(self.root, self.processed_folder))
        except OSError as e:
            if e.errno == errno.EEXIST:
                pass
            else:
                raise
        print("Downloading " + self.url)
        filename = self.url.rpartition("/")[2]
        file_path = os.path.join(self.root, self.raw_folder, filename)
        if not os.path.exists(file_path.replace(".gz", "")):
            data = urllib.request.urlopen(self.url)
            with open(file_path, "wb") as f:
>>>>>>                f.write(torch.utils.data.read())
            with open(file_path.replace(".gz", ""), "wb") as out_f, gzip.GzipFile(
                file_path
            ) as zip_f:
                out_f.write(zip_f.read())
            os.unlink(file_path)
        print("Processing...")
        with open(file_path.replace(".gz", ""), "rb") as f:
            mnist_m_data = pickle.load(f, encoding="bytes")
        mnist_m_train_data = paddle.ByteTensor(mnist_m_data[b"train"])
        mnist_m_test_data = paddle.ByteTensor(mnist_m_data[b"test"])
        mnist_train_labels = paddle.vision.datasets.MNIST(
            download=True,
            mode="train" if True else "test",
            image_path=os.path.join(
                self.mnist_root, "MNIST/raw/train-images-idx3-ubyte.gz"
            )
            if True
            else os.path.join(self.mnist_root, "MNIST/raw/t10k-images-idx3-ubyte.gz"),
            label_path=os.path.join(
                self.mnist_root, "MNIST/raw/train-labels-idx1-ubyte.gz"
            )
            if True
            else os.path.join(self.mnist_root, "MNIST/raw/t10k-labels-idx1-ubyte.gz"),
        ).train_labels
        mnist_test_labels = paddle.vision.datasets.MNIST(
            download=True,
            mode="train" if False else "test",
            image_path=os.path.join(
                self.mnist_root, "MNIST/raw/train-images-idx3-ubyte.gz"
            )
            if False
            else os.path.join(self.mnist_root, "MNIST/raw/t10k-images-idx3-ubyte.gz"),
            label_path=os.path.join(
                self.mnist_root, "MNIST/raw/train-labels-idx1-ubyte.gz"
            )
            if False
            else os.path.join(self.mnist_root, "MNIST/raw/t10k-labels-idx1-ubyte.gz"),
        ).test_labels
        training_set = mnist_m_train_data, mnist_train_labels
        test_set = mnist_m_test_data, mnist_test_labels
        with open(
            os.path.join(self.root, self.processed_folder, self.training_file), "wb"
        ) as f:
            paddle.save(obj=training_set, path=f)
        with open(
            os.path.join(self.root, self.processed_folder, self.test_file), "wb"
        ) as f:
            paddle.save(obj=test_set, path=f)
        print("Done!")
