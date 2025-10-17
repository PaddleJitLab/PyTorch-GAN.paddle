import argparse
import os

import paddle
from datasets import denormalize, mean, std
from models import GeneratorRRDB
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--image_path", type=str, required=True, help="Path to image")
parser.add_argument(
    "--checkpoint_model", type=str, required=True, help="Path to checkpoint model"
)
parser.add_argument("--channels", type=int, default=3, help="Number of image channels")
parser.add_argument(
    "--residual_blocks", type=int, default=23, help="Number of residual blocks in G"
)
opt = parser.parse_args()
print(opt)
os.makedirs("images/outputs", exist_ok=True)
device = device2str("cuda" if paddle.device.cuda.device_count() >= 1 else "cpu")
generator = GeneratorRRDB(
    opt.channels, filters=64, num_res_blocks=opt.residual_blocks
).to(device)
generator.set_state_dict(state_dict=paddle.load(path=str(opt.checkpoint_model)))
generator.eval()
transform = paddle.vision.transforms.Compose(
    [
        paddle.vision.transforms.ToTensor(),
        paddle.vision.transforms.Normalize(mean=mean, std=std),
    ]
)
image_tensor = transform(Image.open(opt.image_path)).to(device).unsqueeze(0)
with paddle.no_grad():
    sr_image = denormalize(generator(image_tensor)).cpu()
fn = opt.image_path.split("/")[-1]
>>>>>>torchvision.utils.save_image(sr_image, f"images/outputs/sr-{fn}")
