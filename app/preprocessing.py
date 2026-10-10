"""Shared image preprocessing for training, evaluation, and API inference."""

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGE_SIZE = (64, 64)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2430, 0.2610)
PREPROCESSING = {
    "color_mode": "RGB",
    "image_size": list(IMAGE_SIZE),
    "resize_interpolation": "bilinear",
    "antialias": True,
    "tensor_scale": "uint8 / 255.0",
    "normalization_mean": list(CIFAR10_MEAN),
    "normalization_std": list(CIFAR10_STD),
}


class ConvertRGB:
    """A picklable transform, including for Windows DataLoader workers."""

    def __call__(self, image: Image.Image) -> Image.Image:
        return image.convert("RGB")


def inference_transform() -> transforms.Compose:
    return transforms.Compose([
        ConvertRGB(),
        transforms.Resize(IMAGE_SIZE, interpolation=InterpolationMode.BILINEAR,
                          antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
