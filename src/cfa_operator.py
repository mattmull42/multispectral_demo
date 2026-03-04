import torch
from torchvision.transforms.v2.functional import horizontal_flip, rotate, vertical_flip

FILTER_1 = torch.Tensor([1, 0, 0, 0, 0, 0])
FILTER_2 = torch.Tensor([0, 1, 0, 0, 0, 0])
FILTER_3 = torch.Tensor([0, 0, 1, 0, 0, 0])
FILTER_4 = torch.Tensor([0, 0, 0, 1, 0, 0])
FILTER_5 = torch.Tensor([0, 0, 0, 0, 1, 0])
FILTER_6 = torch.Tensor([0, 0, 0, 0, 0, 1])
FILTERS = torch.stack([FILTER_1, FILTER_2, FILTER_3, FILTER_4, FILTER_5, FILTER_6])


def direct(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum(dim=-3, keepdim=True)


def adjoint(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x * mask


def get_variants(cfa: str | torch.Tensor, depth: int) -> list[torch.Tensor]:
    res = [globals()[f"get_{cfa}_pattern"]() if isinstance(cfa, str) else cfa]

    for _ in range(depth):
        for idx in range(len(res)):
            res += [
                get_mask(res[idx], (1, res[idx].shape[1] + i, res[idx].shape[2] + j))[:, i:, j:]
                for i in range(res[idx].shape[1])
                for j in range(res[idx].shape[2])
            ]
            res += [
                horizontal_flip(res[idx]),
                vertical_flip(res[idx]),
                rotate(res[idx], 90, expand=True),
                rotate(res[idx], 180, expand=True),
                rotate(res[idx], 270, expand=True),
            ]

        res = list(torch.unique(torch.stack(res), dim=0))

    return res


def get_mask(cfa: str | torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    pattern = globals()[f"get_{cfa}_pattern"]() if isinstance(cfa, str) else cfa

    n = -(shape[1] // -pattern.shape[1])
    m = -(shape[2] // -pattern.shape[2])

    return pattern.repeat(1, n, m)[:, : shape[1], : shape[2]]


def get_binary_tree_pattern() -> torch.Tensor:
    pattern = torch.kron(torch.ones(4, 4, 1), FILTER_5)

    pattern[0, 0] = FILTER_1
    pattern[0, 2] = FILTER_2

    pattern[1, 0] = FILTER_6
    pattern[1, 1] = FILTER_3
    pattern[1, 2] = FILTER_6
    pattern[1, 3] = FILTER_4

    pattern[2, 0] = FILTER_2
    pattern[2, 2] = FILTER_1

    pattern[3, 0] = FILTER_6
    pattern[3, 1] = FILTER_4
    pattern[3, 2] = FILTER_6
    pattern[3, 3] = FILTER_3

    return pattern.permute(2, 0, 1)


def get_random_pattern() -> torch.Tensor:
    pattern = torch.empty(4, 4, 6)

    pattern[0] = FILTERS[torch.randint(len(FILTERS), (4,))]
    pattern[1] = FILTERS[torch.randint(len(FILTERS), (4,))]
    pattern[2] = FILTERS[torch.randint(len(FILTERS), (4,))]
    pattern[3] = FILTERS[torch.randint(len(FILTERS), (4,))]

    return pattern.permute(2, 0, 1)
