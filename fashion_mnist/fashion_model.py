import torch
import torch.nn as nn  # neural network modules
import torch.nn.functional as F  # useful stateless functions


class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, separable=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)


        if separable:
            self.conv2 = nn.Sequential(
                nn.Conv2d(
                    out_channels, out_channels,
                    kernel_size=3, padding=1,
                    groups=out_channels, bias=False,
                ),
                nn.Conv2d(
                    out_channels, out_channels,
                    kernel_size=1, bias=False,
                ),
            )
        else:
            self.conv2 = nn.Conv2d(
                out_channels, out_channels, kernel_size=3, padding=1, bias=False
            )


        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )


    def forward(self, x):
        main = F.relu(self.bn1(self.conv1(x)))
        main = self.bn2(self.conv2(main))
        shortcut = self.shortcut(x)
        return F.relu(main + shortcut)


class Net(nn.Module):
    """Compact residual classifier with 53,522 parameters for ten classes."""
    def __init__(self, num_classes=10):
        super(Net, self).__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
        )
        self.block1 = ResNetBlock(24, 32, separable=True)
        self.block2 = ResNetBlock(32, 48)
        self.classifier = nn.Linear(48 * 4 * 4, num_classes)


    def forward(self, x):
        x = self.stem(x)
        x = F.max_pool2d(self.block1(x), 2)
        x = F.max_pool2d(self.block2(x), 2)


        x = F.adaptive_avg_pool2d(x, (4, 4))
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)
