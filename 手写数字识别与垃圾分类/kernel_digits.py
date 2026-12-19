"""手写数字集成中的 5×5 和 7×7 卷积网络。"""
from torch import nn


class KernelDigit(nn.Module):
    def __init__(self,kernel):
        super().__init__()
        widths = [32,64,96,128,160] if kernel == 5 else [48,96,144,192]
        layers = []
        channels = 1
        for width in widths:
            layers.extend([nn.Conv2d(channels,width,kernel,bias=False), nn.BatchNorm2d(width),
                           nn.ReLU(inplace=True)])
            channels = width
        self.features = nn.Sequential(*layers)
        size = 28 - len(widths)*(kernel-1)
        self.readout = nn.Sequential(nn.Flatten(),nn.Linear(channels*size*size,10,bias=False),nn.BatchNorm1d(10))

    def forward(self, normalized):
        x = 2.0*(normalized*0.3081+0.1307)-1.0
        return self.readout(self.features(x))
