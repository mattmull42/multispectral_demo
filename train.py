import os
from pathlib import Path

import torch
from lightning.fabric import Fabric
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from src.data_loader import PICOBBDataset
from src.DRUID_layers import DRUID
from src.utils import train_model, validate_model

torch.set_float32_matmul_precision("high")
Fabric.seed_everything(427, True)

SETTINGS = {
    # Network parameters
    "nb_stages": 4,
    "nb_channels": 64,
    # Other parameters
    "cfa_train": "binary_tree",
    "cfa_test": "binary_tree",
    "train_dir": "input/train",
    "val_dir": "input/val",
    "patch_size": 64,
    "batch_size": 128,
    "learning_rate": 1e-4,
    "max_epoch": 200,
}


def main() -> None:
    # Logger and distributed computations
    logger = CSVLogger(
        save_dir=Path("weights"),
        name="multi_druid",
        flush_logs_every_n_steps=1,
    )

    fabric = Fabric(loggers=logger)
    fabric.launch()

    # Model and optimizer
    model = DRUID(SETTINGS["nb_stages"], SETTINGS["nb_channels"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=SETTINGS["learning_rate"], weight_decay=1e-6
    )
    model, optimizer = fabric.setup(model, optimizer)

    # Device information
    nb_parameters = sum(p.numel() for p in model.parameters())
    device = fabric.device
    if device.type == "cuda":
        fabric.print(
            f"Training DnCNN ({nb_parameters:,} parameters)"
            f" on: {torch.cuda.get_device_name(device)}"
            f" ({torch.cuda.get_device_properties(device).total_memory / 1024**3:.1f} GB)"
        )
    else:
        fabric.print("Training on CPU")

    # Datasets
    train_dataset = PICOBBDataset(
        Path(SETTINGS["train_dir"]),
        SETTINGS["cfa_train"],
        cfa_variants=1,
        patch_size=SETTINGS["patch_size"],
        stride=SETTINGS["patch_size"] // 2,
    )
    train_dataloader = fabric.setup_dataloaders(
        DataLoader(
            train_dataset, SETTINGS["batch_size"], shuffle=True, num_workers=os.process_cpu_count()
        )
    )

    val_dataset = PICOBBDataset(
        Path(SETTINGS["val_dir"]),
        SETTINGS["cfa_test"],
        cfa_variants=0,
        patch_size=SETTINGS["patch_size"],
        stride=SETTINGS["patch_size"],
    )
    val_dataloader = fabric.setup_dataloaders(
        DataLoader(val_dataset, SETTINGS["batch_size"], num_workers=os.process_cpu_count())
    )

    log_path = Path(fabric.logger.log_dir)
    logger.log_hyperparams(SETTINGS)
    best_val_loss = float("inf")

    # Training loop
    for i in range(SETTINGS["max_epoch"]):
        train_loss = train_model(
            fabric,
            model,
            optimizer,
            train_dataloader,
            i,
        )
        val_loss = validate_model(model, val_dataloader)

        # Log the losses
        fabric.log_dict({"Train": train_loss, "Val": val_loss}, step=i)

        # Save model
        state = {"model": model, "optimizer": optimizer, "settings": SETTINGS}
        fabric.save(log_path / "last.ckpt", state)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            fabric.save(log_path / "best.ckpt", state)


if __name__ == "__main__":
    main()
