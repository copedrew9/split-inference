# common.py
# This file contains common utility functions and constants used in the split inference system, including functions for building model blocks, quantization and dequantization of tensors, running model blocks, preprocessing images,
# and loading the test stream of images for inference. These utilities are shared between the laptop server and Raspberry Pi client to facilitate communication and processing of requests.    
import torch
from torchvision.models import resnet18, ResNet18_Weights
import torch.nn as nn
from pathlib import Path


_transform = ResNet18_Weights.DEFAULT.transforms() # Preprocessing transform for ResNet18 model, including resizing, normalization, and other necessary transformations to prepare input images for inference.

# Constants for use in the split inference system, including the root directory of the project, the path to the dataset, the path to the test stream file, and a list of ImageNet class IDs corresponding to the classes used in the experiments.
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "imagenette2-320"
STREAM = ROOT / "experiments" / "test_stream.txt"
IMAGENET_IDS = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]


# Utility function to build the blocks of the ResNet18 model for split inference. 
def build_blocks(pretrained=True):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    m = resnet18(weights=weights).eval()
    return [
        ("stage1", nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)),
        ("stage2", m.layer2),
        ("stage3", m.layer3),
        ("stage4", m.layer4),
        ("head", nn.Sequential(m.avgpool, nn.Flatten(), m.fc)),
    ]

# Utility function to quantize a tensor to 8-bit unsigned integers, returning the quantized tensor, scale factor, and minimum value for dequantization.
def quantize(x):
    lo, hi = x.min(), x.max()
    scale = (hi - lo).clamp(min=1e-8) / 255.0
    q = ((x - lo) / scale).round().clamp(0, 255).to(torch.uint8)
    return q, scale.item(), lo.item()

# Utility function to dequantize a quantized tensor back to its original floating-point representation using the provided scale factor and minimum value.
def dequantize(q, scale, lo):
    return q.float() * scale + lo

# Utility function to run a sequence of model blocks on an input tensor, starting from the specified start index and ending at the specified end index. 
def run_blocks(blocks, x, start, end):
    for _, block in blocks[start:end]:
        x = block(x)
    return x
# Utility function to preprocess an input image for inference, converting it to RGB format and applying the necessary transformations defined by the ResNet18 model's preprocessing pipeline.
def preprocess(image):
    return _transform(image.convert("RGB")).unsqueeze(0)


# Utility function to load the test stream of images for inference.
def load_stream():
    folders = sorted(p.name for p in (DATA / "val").iterdir())
    to_label = dict(zip(folders, IMAGENET_IDS))
    images = []
    for line in STREAM.read_text().split():
        images.append((line, (DATA / line).read_bytes(), to_label[line.split("/")[1]]))
    return images