from pathlib import Path

import torch
from torch.utils.data import Dataset

from src import cfa_operator as cfa_op


def data_loader(input_dir: Path, patch_size: int = 0, stride: int = 0) -> torch.Tensor:
    if input_dir.is_file():
        res = torch.load(input_dir)

    else:
        res = torch.stack([torch.load(image_path) for image_path in input_dir.iterdir()])

    if patch_size == 0:
        return res

    return (
        res.unfold(2, patch_size, stride)
        .unfold(3, patch_size, stride)
        .permute(2, 3, 0, 1, 4, 5)
        .reshape(-1, res.shape[1], patch_size, patch_size)
    )


class PICOBBDataset(Dataset):
    def __init__(
        self,
        images_dir: Path,
        cfa_train: str,
        cfa_variants: int = 0,
        patch_size: int = 0,
        stride: int = 0,
    ) -> None:
        self.xs = data_loader(images_dir, patch_size, stride)
        patterns = cfa_op.get_variants(cfa_train, cfa_variants)
        self.masks = [cfa_op.get_mask(pattern, self.xs[0].shape) for pattern in patterns]
        if cfa_variants:
            self.masks = self.masks[:-1]
        self.l_i = len(self.xs)
        self.l_m = len(self.masks)
        self.l = self.l_i * self.l_m

    def __len__(self) -> int:
        return self.l

    def __getitem__(self, index: int) -> torch.Tensor:
        x = self.xs[index // self.l_m]
        mask = self.masks[index % self.l_m]

        return x, cfa_op.adjoint(cfa_op.direct(x, mask), mask), mask
