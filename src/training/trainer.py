from pathlib import Path
from typing import Any, Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader

import logging

logger = logging.getLogger(__name__)


class Trainer:
    """Training loop with validation, early stopping, and checkpointing.

    Args:
        model: Model to train.
        device: Target device (e.g., "cuda", "cpu").
        learning_rate: AdamW learning rate.
        weight_decay: AdamW weight decay.
        patience: Early stopping patience (epochs without validation improvement).
    """

    def __init__(
        self,
        model: nn.Module,
        device: str,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        patience: int = 5,
    ):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if patience < 0:
            raise ValueError("patience must be non-negative")

        self.model = model.to(device)
        self.device = torch.device(device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=1
        )
        self.patience = patience

    def _epoch(
        self,
        loader: DataLoader,
        training: bool,
    ) -> Dict[str, float]:
        """Run one epoch of training or validation.

        Args:
            loader: DataLoader yielding batches with "image" and "label" keys.
            training: Whether to run in training mode.

        Returns:
            Dictionary with "loss" and "accuracy" keys.
        """
        self.model.train(training)
        total_loss = 0.0
        correct = 0
        total = 0

        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch in loader:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                if training:
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item() * labels.size(0)
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.size(0)

        if total == 0:
            raise ValueError("Cannot train or validate on an empty loader")

        return {"loss": total_loss / total, "accuracy": correct / total}

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        checkpoint_path: str | Path,
    ) -> List[Dict[str, Any]]:
        """Train the model with validation and early stopping.

        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            epochs: Maximum number of epochs.
            checkpoint_path: Path to save best model checkpoint.

        Returns:
            List of epoch history dictionaries.
        """
        if epochs < 1:
            raise ValueError("epochs must be positive")

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        best = float("inf")
        stale = 0
        history: List[Dict[str, Any]] = []

        for epoch in range(1, epochs + 1):
            train_metrics = self._epoch(train_loader, True)
            val_metrics = self._epoch(val_loader, False)

            self.scheduler.step(val_metrics["loss"])

            current_lr = self.optimizer.param_groups[0]["lr"]
            epoch_record = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "learning_rate": current_lr,
            }
            history.append(epoch_record)

            logger.info(
                f"Epoch {epoch}/{epochs} | "
                f"Train: loss={train_metrics['loss']:.4f}, acc={train_metrics['accuracy']:.4f} | "
                f"Val: loss={val_metrics['loss']:.4f}, acc={val_metrics['accuracy']:.4f} | "
                f"LR={current_lr:.2e}"
            )

            if val_metrics["loss"] < best:
                best = val_metrics["loss"]
                stale = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_loss": best,
                    },
                    checkpoint_path,
                )
                logger.info(
                    f"  -> New best validation loss: {best:.4f}, saved to {checkpoint_path}"
                )
            else:
                stale += 1
                logger.info(f"  -> No improvement for {stale}/{self.patience} epochs")
                if stale >= self.patience:
                    logger.info(f"Early stopping triggered after {epoch} epochs")
                    break

        return history
