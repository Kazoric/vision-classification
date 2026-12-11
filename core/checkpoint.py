# Import necessary libraries
import torch
import os

class CheckpointManager:

    def __init__(
        self,
        run_id: str,
        model_name: str = "model",
        checkpoint_dir: str = "./experiments",
    ):
        self.run_id = run_id
        self.model_name = model_name

        self.checkpoint_dir = os.path.join(
            checkpoint_dir,
            run_id,
            "checkpoints"
        )

        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer = None,
        scheduler=None,
        epoch: int = 0,
        value: float = 0.0,
        monitor: str = "val_loss",
    ) -> None:

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "monitor": monitor,
            "value": value,
        }

        filename = (
            f"{self.model_name}_epoch-{epoch}_"
            f"{monitor}-{value:.4f}.pt"
        )

        path = os.path.join(self.checkpoint_dir, filename)

        torch.save(checkpoint, path)

    def save_best(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer = None,
        scheduler=None,
        epoch: int = 0,
        value: float = 0.0,
        monitor: str = "val_loss",
    ):
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "epoch": epoch,
            "monitor": monitor,
            "value": value,
        }

        path = os.path.join(
            self.checkpoint_dir,
            "best_model.pt",
        )

        torch.save(checkpoint, path)

    def save_last(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer = None,
        scheduler=None,
        epoch: int = 0,
        value: float = 0.0,
        monitor: str = "val_loss",
    ):
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "epoch": epoch,
            "monitor": monitor,
            "value": value,
        }

        path = os.path.join(
            self.checkpoint_dir,
            "last_model.pt",
        )

        torch.save(checkpoint, path)

    def save_backbone(self, model: torch.nn.Module, checkpoint_type: str):
    
            path = os.path.join(
                self.checkpoint_dir,
                f"backbone_{checkpoint_type}.pt",
            )
    
            torch.save(model.backbone.state_dict(), path)

    def load(
        self,
        path: str,
        model: torch.nn.Module,
        optimizer=None,
        scheduler=None,
        map_location="cpu",
        load_optimizer=True,
    ) -> dict:

        checkpoint = torch.load(path, map_location=map_location, weights_only=True)

        model.load_state_dict(checkpoint["model_state_dict"])

        if load_optimizer and optimizer is not None:
            if checkpoint["optimizer_state_dict"] is not None:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if scheduler is not None:
            if checkpoint.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        return checkpoint