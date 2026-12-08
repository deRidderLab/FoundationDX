"""ARCHS4 masked autoencoder baseline and its optional training entry point."""
import argparse
from pathlib import Path
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl
import polars as plr
from torch.utils.data import TensorDataset, random_split, DataLoader
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

# =============================================================================
# 1. Define and Save Configuration
# =============================================================================

config = {
    "seed": 42,
    "batch_size": 32,
    "train_ratio": 0.8,
    "val_ratio": 0.15,
    "test_ratio": 0.05,
    "hidden_dim": 2056,
    "latent_dim": 1028,
    "dropout": 0.1,
    "mask_ratio": 0.4,
    "lr": 1e-4,
    "max_epochs": 300,
    "patience": 12,
}

# Helper function: external masking
def mask_input(x, mask_ratio=0.4):
    B, N = x.shape
    x_masked = x.clone()
    mask_indices = []
    num_mask = int(N * mask_ratio)
    for i in range(B):
        perm = torch.randperm(N, device=x.device)
        m_idx = perm[:num_mask]
        x_masked[i, m_idx] = -1.0
        mask_indices.append(m_idx)
    return x_masked, mask_indices

# Helper function: masked MSE loss
def masked_mse_loss(x, x_reconstructed, mask_indices, criterion):
    B = x.size(0)
    loss = 0.0
    for i in range(B):
        m_idx = mask_indices[i]
        loss += criterion(x_reconstructed[i, m_idx], x[i, m_idx])
    loss /= B
    return loss

# Basic Autoencoder model
class GeneAutoencoder(nn.Module):
    def __init__(self, num_genes, hidden_dim=512, latent_dim=128, dropout=0.1):
        super().__init__()
        self.num_genes = num_genes
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(num_genes, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_genes)
        )
    
    def forward(self, x):
        latent = self.encoder(x)
        x_reconstructed = self.decoder(latent)
        return x_reconstructed

# LightningModule that wraps the autoencoder and applies external masking
class LightningGeneAutoencoder(pl.LightningModule):
    def __init__(
        self,
        num_genes: int,
        hidden_dim: int = 512,
        latent_dim: int = 128,
        dropout: float = 0.1,
        mask_ratio: float = 0.4,
        lr: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()  # Save all constructor args in the checkpoint
        self.model = GeneAutoencoder(
            num_genes=num_genes,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            dropout=dropout,
        )
        self.mask_ratio = mask_ratio
        self.lr = lr
        self.criterion = nn.MSELoss()

    def forward(self, x):
        # Inference: assumes x is unmasked.
        return self.model(x)

    def training_step(self, batch, batch_idx):
        (x_batch,) = batch  # x_batch: (B, num_genes)
        x_masked, mask_indices = mask_input(x_batch, mask_ratio=self.mask_ratio)
        x_reconstructed = self.model(x_masked)
        loss = masked_mse_loss(x_batch, x_reconstructed, mask_indices, self.criterion)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        (x_batch,) = batch
        x_masked, mask_indices = mask_input(x_batch, mask_ratio=self.mask_ratio)
        x_reconstructed = self.model(x_masked)
        loss = masked_mse_loss(x_batch, x_reconstructed, mask_indices, self.criterion)
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        return loss

    def test_step(self, batch, batch_idx):
        (x_batch,) = batch
        x_masked, mask_indices = mask_input(x_batch, mask_ratio=self.mask_ratio)
        x_reconstructed = self.model(x_masked)
        loss = masked_mse_loss(x_batch, x_reconstructed, mask_indices, self.criterion)
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

# =============================================================================
# 5. Custom ModelCheckpoint Callback
# =============================================================================
#
# We subclass ModelCheckpoint to:
# 1. Use a constant filename (so each new best overwrites the previous file).
# 2. Only save when the improvement in "val_loss" is at least 0.02.
#
class CustomModelCheckpoint(ModelCheckpoint):
    def __init__(self, min_delta=0.02, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_delta = min_delta

    def is_better(self, current, best):
        # If no best score exists yet, save the model.
        if best is None:
            return True
        # For mode "min" (i.e. lower val_loss is better), only accept a new score
        # if it is at least min_delta lower than the best so far.
        if self.mode == "min":
            return current < best - self.min_delta
        else:
            return current > best + self.min_delta



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expression", type=Path, required=True, help="Training TPM matrix")
    parser.add_argument("--output", type=Path, required=True, help="Directory for training outputs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "configAE.json").write_text(json.dumps({**config, "csv_path": str(args.expression)}, indent=2))
    # Set the seed for reproducibility (Lightning provides a convenient method)
    pl.seed_everything(config["seed"])

    # =============================================================================
    # 2. Device Setup & Data Loading
    # =============================================================================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load data using Polars
    df = plr.read_csv(args.expression)
    df_numpy = df.to_numpy()  # shape: (N, num_genes)

    data_tensor = torch.tensor(df_numpy, dtype=torch.float32)
    data_tensor = torch.log1p(data_tensor)  # log-transform

    N, num_genes = data_tensor.shape
    print("Total samples (N):", N)
    print("Number of genes (features):", num_genes)

    # =============================================================================
    # 3. Create Dataset Splits and DataLoaders
    # =============================================================================

    dataset = TensorDataset(data_tensor)
    train_size = int(config["train_ratio"] * N)
    val_size   = int(config["val_ratio"] * N)
    test_size  = N - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=config["batch_size"], shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=config["batch_size"], shuffle=False)

    print("Train dataset size:", len(train_dataset))
    print("Validation dataset size:", len(val_dataset))
    print("Test dataset size:", len(test_dataset))

    # Create our custom checkpoint callback.
    # Here we set a constant filename (e.g., "best_model_AE") and specify the directory.
    checkpoint_callback = CustomModelCheckpoint(
        monitor="val_loss",
        dirpath=args.output / "model_weights",
        filename="best_model_AE",  # constant filename so it overwrites
        save_top_k=1,
        mode="min",
        min_delta=0.02,  # only save if improvement is at least 0.02
    )

    early_stopping_callback = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=config["patience"],
        verbose=True,
    )

    # =============================================================================
    # 6. Instantiate the Model and Trainer
    # =============================================================================

    model = LightningGeneAutoencoder(
        num_genes=num_genes,
        hidden_dim=config["hidden_dim"],
        latent_dim=config["latent_dim"],
        dropout=config["dropout"],
        mask_ratio=config["mask_ratio"],
        lr=config["lr"],
    )


    trainer = pl.Trainer(
        default_root_dir=str(args.output),
        max_epochs=config["max_epochs"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[checkpoint_callback, early_stopping_callback],
    )

    # =============================================================================
    # 7. Train and Test the Model
    # =============================================================================

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    trainer.test(model, dataloaders=test_loader)


if __name__ == "__main__":
    main()
