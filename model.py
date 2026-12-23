import torch
from torch import nn

functional_bug1:bool = False
performance_bug1:bool = True

def conv_block(c_in, c_out, dropout=0.0):
    layers = [
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self, num_classes, base_width=16, depth=3, dropout=0.1):
        super().__init__()
        widths = [base_width * 2**i for i in range(depth + 1)]
        self.stem = conv_block(3, widths[0])
        self.down = nn.ModuleList(
            nn.Sequential(nn.MaxPool2d(2), conv_block(widths[i], widths[i + 1], dropout if i == depth - 1 else 0.0))
            for i in range(depth)
        )
        self.up = nn.ModuleList(# Functional BUG 1 -->vvv<--
            nn.ConvTranspose2d(widths[i + 1], widths[i], kernel_size=2, stride=2) for i in reversed(range(depth))
        )
        self.dec = nn.ModuleList(conv_block(2 * widths[i], widths[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(widths[0], num_classes, kernel_size=1)

    def forward(self, x):
        skips = []
        x = self.stem(x)
        for down in self.down:
            skips.append(x)
            x = down(x)
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        if performance_bug1:
            self.head(x).softmax(dim=1)
        return self.head(x) # Performance BUG 1 -> formerly assembled as .softmax(dim=1)


def build_model(cfg):
    return UNet(cfg.num_classes, cfg.base_width, cfg.depth, cfg.dropout)