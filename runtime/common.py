import torch
from torchvision.models import resnet18, ResNet18_Weights
import torch.nn as nn
from pathlib import Path


_transform = ResNet18_Weights.DEFAULT.transforms()

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "imagenette2-320"
STREAM = ROOT / "experiments" / "test_stream.txt"
IMAGENET_IDS = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]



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


def quantize(x):
    lo, hi = x.min(), x.max()
    scale = (hi - lo).clamp(min=1e-8) / 255.0
    q = ((x - lo) / scale).round().clamp(0, 255).to(torch.uint8)
    return q, scale.item(), lo.item()

def dequantize(q, scale, lo):
    return q.float() * scale + lo

def run_blocks(blocks, x, start, end):
    for _, block in blocks[start:end]:
        x = block(x)
    return x

def preprocess(image):
    return _transform(image.convert("RGB")).unsqueeze(0)



def load_stream():
    folders = sorted(p.name for p in (DATA / "val").iterdir())
    to_label = dict(zip(folders, IMAGENET_IDS))
    images = []
    for line in STREAM.read_text().split():
        images.append((line, (DATA / line).read_bytes(), to_label[line.split("/")[1]]))
    return images