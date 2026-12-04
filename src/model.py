"""Architecture adapted from PtychoNN train_noplotting.py, commit cd8c445.

Original copyright (c) 2022 UChicago Argonne, LLC; see THIRD_PARTY_LICENSE.txt.
Importing this module does not read data or start training.
"""
import math
from torch import nn


class PtychoNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.decoder1 = self._decoder(nn.Sigmoid())
        self.decoder2 = self._decoder(nn.Tanh())

    @staticmethod
    def _decoder(activation):
        return nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 1, 3, padding=1), activation,
        )

    def forward(self, x):
        encoded = self.encoder(x)
        return self.decoder1(encoded), self.decoder2(encoded) * math.pi

    def verify_structure(self):
        count = sum(p.numel() for p in self.parameters())
        assert count == 1247074, count
        layer = self.decoder2[15]
        assert tuple(layer.weight.shape) == (1, 64, 3, 3)
        assert layer.bias.numel() == 1
        return {'total_parameters': count, 'phase_last_weight': list(layer.weight.shape),
                'phase_last_parameters': layer.weight.numel() + layer.bias.numel()}
