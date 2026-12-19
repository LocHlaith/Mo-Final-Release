"""手写数字的网络结构、多视角预测及 CPU 部署入口。"""
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, resnet34


from kernel_digits import KernelDigit
from main import to_image


class PartialDeskew(nn.Module):
    """用灰度质心和二阶中心矩校正一部分书写倾斜。"""
    def forward(self, normalized):
        pixels = (normalized.float() * 0.3081 + 0.1307).clamp(0, 1)
        coords = (torch.arange(28, device=pixels.device, dtype=pixels.dtype) + 0.5) / 14.0 - 1
        x, y = coords.view(1, 1, 1, 28), coords.view(1, 1, 28, 1)
        mass = pixels.sum((1, 2, 3)).clamp_min(1e-5)
        cy = ((pixels * y).sum((1, 2, 3)) / mass).view(-1, 1, 1, 1)
        dy = y - cy
        slope = (pixels * x * dy).sum((1, 2, 3)) / (pixels * dy.square()).sum((1, 2, 3)).clamp_min(1e-5)
        shear = 0.70 * slope.clamp(-0.8, 0.8)
        ones, zeros = torch.ones_like(shear), torch.zeros_like(shear)
        theta = torch.stack([ones, shear, -shear * cy.flatten(), zeros, ones, zeros], 1).view(-1, 2, 3)
        grid = F.affine_grid(theta, pixels.size(), align_corners=False)
        return (F.grid_sample(pixels, grid, align_corners=False) - 0.1307) / 0.3081


def digit_model(arch):
    if arch in ('kernel_m5', 'kernel_m7'):
        return KernelDigit(5 if arch == 'kernel_m5' else 7)
    if arch in ('digit_vgg', 'digit_vgg_slant'):
        layers = []
        if arch == 'digit_vgg_slant':
            layers.append(PartialDeskew())
        channels = 1
        for width in [64, 128, 256]:
            for _ in range(2):
                layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                               nn.BatchNorm2d(width), nn.ReLU(inplace=True)])
                channels = width
            layers.append(nn.MaxPool2d(2))
        return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.15), nn.Linear(256 * 3 * 3, 10))
    constructors = {'mnist_resnet18': resnet18, 'digit_resnet34': resnet34}
    net = constructors[arch](num_classes=10)
    net.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False)
    net.maxpool = nn.Identity()
    return net


# 原图、1 像素平移、轻微旋转和缩放。均保持数字方向。
VIEWS = [(0, 0, 0, 1), (1, 0, 0, 1), (-1, 0, 0, 1), (0, 1, 0, 1), (0, -1, 0, 1),
         (0, 0, 8, 1), (0, 0, -8, 1), (0, 0, 0, 0.92), (0, 0, 0, 1.08)]


def digit_view(images, index):
    if index == 0:
        return images
    dx, dy, degrees, scale = VIEWS[index]
    angle = math.radians(degrees)
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    theta = images.new_tensor([[c, -s, dx / 14.0], [s, c, dy / 14.0]])
    grid = F.affine_grid(theta.unsqueeze(0).expand(len(images), -1, -1),
                         images.size(), align_corners=False)
    return F.grid_sample(images, grid, align_corners=False)


def model_logits(net, pixels, views):
    scores = []
    for index in range(views):
        transformed = digit_view(pixels, index)
        scores.append(net((transformed - 0.1307) / 0.3081).float())
    return torch.stack(scores).mean(0)


class DigitClassifier:
    def __init__(self, manifest):
        path = Path(manifest)
        self.spec = json.loads(path.read_text(encoding='utf-8'))
        torch.set_num_threads(int(os.environ.get('MO_INFERENCE_THREADS', '4')))
        self.models = []
        for item in self.spec['members']:
            state = torch.load(str(path.parent / item['file']), map_location='cpu')
            if state['arch'] != item['arch'] or state['classes'] != 10:
                raise ValueError('数字权重与部署配置不一致')
            net = digit_model(item['arch'])
            net.load_state_dict(state['model'])
            self.models.append(net.eval())

    @torch.no_grad()
    def probabilities(self, image):
        gray = to_image(image, 'mnist').resize((28, 28), Image.BILINEAR)
        pixels = torch.from_numpy(np.asarray(gray, dtype=np.float32) / 255.0)[None, None]
        members = self.spec['members']
        logits = [model_logits(net, pixels, item.get('views', self.spec['views']))
                  for net,item in zip(self.models, members)]
        scores = torch.stack(logits)
        weights = scores.new_tensor([item.get('weight', 1.0) for item in members]).view(-1, 1, 1)
        if self.spec['aggregation'] == 'probabilities':
            return ((scores.softmax(2) * weights).sum(0) / weights.sum()).numpy()[0]
        return ((scores * weights).sum(0) / weights.sum()).softmax(1).numpy()[0]

    def predict(self, image):
        return int(self.probabilities(image).argmax())
