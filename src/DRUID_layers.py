import torch
import torch.nn as nn

from src.cfa_operator import adjoint, direct
from src.dncnn import DnCNN


class DRUID(nn.Module):
    def __init__(self, N: int, nb_channels: int) -> None:
        super().__init__()

        third_layer = MultiplierBlock()
        layers = [PrimalBlock()]

        for _ in range(N - 1):
            layers.append(AuxiliaryBlock(nb_channels))
            layers.append(third_layer)
            layers.append(PrimalBlock())

        self.layers = nn.ModuleList(layers)
        self.data = {}

    def setup_operator(self, y: torch.Tensor, mask: torch.Tensor) -> None:
        self.data["mask"] = mask
        self.data["mask_mag"] = torch.fft.fft2(mask, norm="forward").abs() ** 2
        self.data["mask_mag"][..., 0, : self.data["mask_mag"].shape[-1] // 4] = 0
        self.data["mask_mag"][..., 0, -(self.data["mask_mag"].shape[-1] // 4) :] = 0
        self.data["mask_mag"][..., : self.data["mask_mag"].shape[-2] // 4, 0] = 0
        self.data["mask_mag"][..., -(self.data["mask_mag"].shape[-2] // 4) :, 0] = 0

        self.data["AAT"] = direct(adjoint(torch.ones_like(y), mask), mask)
        self.data["ATy"] = y
        self.data["x"] = y.clone()
        self.data["z"] = y.clone()
        self.data["u"] = torch.zeros_like(y)

    def forward(self, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        self.setup_operator(y, mask)
        res = []

        for i in range(len(self.layers)):
            self.data = self.layers[i](self.data)

            if i % 3 == 0:
                res.append(self.data["x"].clone())

        return torch.stack(res)


class PrimalBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.rho = nn.Parameter(torch.tensor(0.1))
        self.lam = nn.Parameter(torch.tensor(1.0))

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        res = data["ATy"] + self.rho * (data["z"] - data["u"])

        tmp = direct(res, data["mask"])
        tmp /= self.rho + data["AAT"]
        tmp = adjoint(tmp, data["mask"])

        res -= tmp
        res /= self.rho
        res -= (
            adjoint(direct(res, data["mask"]), data["mask"])
            - data["ATy"]
            + self.lam
            * torch.fft.ifft2(data["mask_mag"] * torch.fft.fft2(res, norm="forward")).real
        )

        data["x"] = res

        return data


class MultiplierBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.eta = nn.Parameter(torch.tensor(0.1))

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        data["u"] = data["u"] + self.eta * (data["x"] - data["z"])

        return data


class AuxiliaryBlock(nn.Module):
    def __init__(self, nb_channels: int) -> None:
        super().__init__()

        self.dncnn = DnCNN(nb_channels, 8, in_channels=6, out_channels=6)

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        data["z"] += self.dncnn(data["x"] + data["u"])

        return data
