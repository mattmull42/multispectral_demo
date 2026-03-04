import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from lightning.fabric import Fabric
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)
from tqdm import tqdm


def psnr(x: torch.Tensor, y: torch.Tensor, border: int = 2, **kwargs: dict) -> torch.Tensor:
    x = x[..., border : x.shape[-2] - border, border : x.shape[-1] - border]
    y = y[..., border : y.shape[-2] - border, border : y.shape[-1] - border]

    return peak_signal_noise_ratio(x, y, data_range=1, **kwargs)


def ssim(x: torch.Tensor, y: torch.Tensor, border: int = 2, **kwargs: dict) -> torch.Tensor:
    x = x[..., border : x.shape[-2] - border, border : x.shape[-1] - border]
    y = y[..., border : y.shape[-2] - border, border : y.shape[-1] - border]

    return structural_similarity_index_measure(x, y, data_range=1, **kwargs)


def show_losses(log_path: Path) -> None:
    with log_path.open() as file:
        reader = csv.reader(file)
        header = next(reader)

        nb_losses = len(header) - 1
        losses = [[] for _ in range(nb_losses)]

        for row in reader:
            for i in range(nb_losses):
                if row[i]:
                    losses[i].append(float(row[i]))

        axis = list(range(len(losses[0])))

    for i in range(nb_losses):
        plt.plot(axis, losses[i], "-o", label=header[i])

    plt.title("Training and validation losses")
    plt.xlabel("Epoch number")
    plt.ylabel("Loss value (log scale)")
    plt.yscale("log")
    plt.legend()


def plot_psnr_stages(
    x_list: torch.Tensor, x_hat_list: torch.Tensor, cfa: list[str], cfa_idx: list[int]
) -> None:
    if len(cfa) != len(cfa_idx):
        for i in range(len(x_list)):
            plt.plot(
                [psnr(x_list[i], x_hat).cpu() for x_hat in x_hat_list[:, i]],
                label=f"{cfa[cfa_idx[i]]} v{i - cfa_idx.index(cfa_idx[i])}",
            )

    else:
        for i in range(len(x_list)):
            plt.plot([psnr(x_list[i], x_hat).cpu() for x_hat in x_hat_list[:, i]], label=cfa[i])

    plt.title("PSNR in function of the stages")
    plt.xlabel("Stages")
    plt.ylabel("PSNR (dB)")
    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fancybox=True,
        shadow=True,
        ncol=4,
    )
    plt.show()


def plot_results(
    x_list: torch.Tensor,
    x_hat_list: torch.Tensor,
    cfa: list[str],
    cfa_idx: list[int],
    stage: int,
) -> None:
    nb_images = len(x_list)
    nb_cols = int(nb_images**0.5)
    nb_rows = nb_images // nb_cols + (nb_images % nb_cols != 0)

    fig = plt.figure(1, figsize=(20, 20))

    for i in range(nb_images):
        ax = fig.add_subplot(nb_rows, nb_cols, i + 1)
        ax.imshow(x_hat_list[stage, i].permute(1, 2, 0).cpu())
        ax.axis("off")

        if len(cfa) != len(cfa_idx):
            ax.set_title(
                f"CFA: {cfa[cfa_idx[i]]} v{i - cfa_idx.index(cfa_idx[i])}, "
                f"PSNR: {psnr(x_list[i], x_hat_list[stage, i]):.2f}dB"
            )

        else:
            ax.set_title(f"CFA: {cfa[i]}, PSNR: {psnr(x_list[i], x_hat_list[stage, i]):.2f}dB")

    plt.show()


def train_model(
    fabric: Fabric,
    model: nn.Module,
    optimizer: Optimizer,
    dataloader: DataLoader,
    epoch: int,
) -> float:
    model.train()
    cum_loss = 0

    for batch in tqdm(dataloader, f"Epoch {epoch}", leave=False):
        x, y, mask = batch

        optimizer.zero_grad()

        x_hat = model(y, mask)
        loss = sum(nn.functional.mse_loss(x, res) for res in x_hat)

        cum_loss += loss.detach()

        fabric.backward(loss)
        optimizer.step()

    return cum_loss / len(dataloader)


def validate_model(model: nn.Module, dataloader: DataLoader) -> float:
    model.eval()
    cum_loss = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, "Validation", leave=False):
            x, y, mask = batch
            x_hat = model(y, mask)[-1].clip(0, 1)
            cum_loss += nn.functional.mse_loss(x, x_hat).detach()

    return cum_loss / len(dataloader)


def test_model(
    model: nn.Module, dataloader: DataLoader
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    psnr_tensor = torch.empty(0, device=next(model.parameters()).device)
    ssim_tensor = torch.empty(0, device=next(model.parameters()).device)

    with torch.no_grad():
        for batch in tqdm(dataloader, "Testing", leave=False):
            x, y, mask = batch
            x_hat = model(y, mask)[-1].clip(0, 1)
            psnr_tensor = torch.cat((psnr_tensor, psnr(x, x_hat, reduction=None, dim=(1, 2, 3))))
            ssim_tensor = torch.cat((ssim_tensor, ssim(x, x_hat, reduction=None)))

    return psnr_tensor.mean(), psnr_tensor.std(), ssim_tensor.mean(), ssim_tensor.std()


def predict_model(
    model: nn.Module, dataloader: DataLoader
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    model.eval()
    x_list = []
    x_hat_list = []

    with torch.no_grad():
        for batch in dataloader:
            x, y, mask = batch
            x_hat = model(y, mask).clip(0, 1)

            x_list += list(x)
            x_hat_list += list(x_hat)

    return x, x_hat
