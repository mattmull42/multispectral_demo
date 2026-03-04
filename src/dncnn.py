import torch
import torch.nn as nn


class DnCNN(nn.Module):
    def __init__(
        self,
        nb_channels: int,
        nb_layers: int,
        in_channels: int = 3,
        out_channels: int = 3,
    ) -> None:
        super().__init__()

        conv_params = {"kernel_size": 3, "padding": 1, "bias": True}
        layers = [
            nn.Conv2d(in_channels=in_channels, out_channels=nb_channels, **conv_params),
            nn.LeakyReLU(inplace=True),
        ]

        for _ in range(nb_layers - 2):
            layers += [
                nn.Conv2d(in_channels=nb_channels, out_channels=nb_channels, **conv_params),
                nn.BatchNorm2d(nb_channels),
                nn.LeakyReLU(inplace=True),
            ]

        layers.append(nn.Conv2d(in_channels=nb_channels, out_channels=out_channels, **conv_params))
        layers.append(nn.LeakyReLU(inplace=True))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dncnn(x)
