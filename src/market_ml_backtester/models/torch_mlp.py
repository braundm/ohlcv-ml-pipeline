"""PyTorch tabular classifier for next-day return prediction.

The v1 model is intentionally still a compact MLP, but it uses the training
pieces expected in a serious PyTorch workflow: logits, class-imbalance handling,
AdamW, learning-rate scheduling, gradient clipping, early stopping, deterministic
seeding, and exportable model artefacts.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

FEATURE_COLS = [
    "return_1d",
    "return_3d",
    "return_5d",
    "return_10d",
    "return_20d",
    "volatility_5d",
    "volatility_10d",
    "volatility_20d",
    "high_low_range_pct",
    "close_open_pct",
    "volume_change_1d",
    "volume_zscore_20d",
    "ma_ratio_5_20",
    "momentum_10d",
]


@dataclass(frozen=True)
class TorchMLPConfig:
    """Configuration captured in the saved PyTorch artefact."""

    hidden_dims: tuple[int, ...] = (128, 64, 32)
    dropout: float = 0.25
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 300
    batch_size: int = 64
    patience: int = 30
    min_delta: float = 1e-4
    grad_clip_norm: float = 1.0
    seed: int = 42
    use_amp: bool = True
    num_workers: int = 0


class _ResidualBlock(nn.Module):
    """LayerNorm residual block that works with small tabular batches."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.dropout(self.block(x)))


class _TabularMLP(nn.Module):
    """Residual MLP returning raw logits for BCEWithLogitsLoss."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    _ResidualBlock(hidden_dim, dropout),
                ]
            )
            prev_dim = hidden_dim

        head_dim = max(prev_dim // 2, 8)
        self.net = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(prev_dim, head_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x)).squeeze(-1)


class TorchMLPModel:
    """MLP classifier with a production-style PyTorch training loop."""

    def __init__(
        self,
        hidden_dim: int = 128,
        dropout: float = 0.25,
        lr: float = 3e-4,
        epochs: int = 300,
        batch_size: int = 64,
        patience: int = 30,
        device: str | None = None,
        *,
        hidden_dims: Sequence[int] | None = None,
        weight_decay: float = 1e-4,
        seed: int = 42,
        grad_clip_norm: float = 1.0,
        min_delta: float = 1e-4,
        use_amp: bool = True,
        num_workers: int = 0,
        feature_cols: Sequence[str] | None = None,
    ) -> None:
        dims = self._normalise_hidden_dims(hidden_dim, hidden_dims)
        self.config = TorchMLPConfig(
            hidden_dims=dims,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            min_delta=min_delta,
            grad_clip_norm=grad_clip_norm,
            seed=seed,
            use_amp=use_amp,
            num_workers=num_workers,
        )
        self.device = self._resolve_device(device)
        self.feature_cols = tuple(feature_cols or FEATURE_COLS)
        self.scaler = StandardScaler()
        self.model: _TabularMLP | None = None
        self.training_history: list[dict[str, float | int]] = []
        self.training_summary: dict[str, Any] = {}

    @staticmethod
    def _normalise_hidden_dims(
        hidden_dim: int,
        hidden_dims: Sequence[int] | None,
    ) -> tuple[int, ...]:
        if hidden_dims is None:
            hidden_dims = (hidden_dim, max(hidden_dim // 2, 8), max(hidden_dim // 4, 8))

        dims = tuple(int(d) for d in hidden_dims)
        if not dims:
            raise ValueError("hidden_dims must contain at least one layer size.")
        if any(d <= 0 for d in dims):
            raise ValueError(f"hidden_dims must be positive integers, got {dims!r}.")
        return dims

    @staticmethod
    def _resolve_device(device: str | None) -> torch.device:
        resolved = torch.device(
            device if device else "cuda" if torch.cuda.is_available() else "cpu"
        )
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "CUDA device was requested, but PyTorch cannot access a CUDA GPU. "
                "Check that the NVIDIA driver is installed/running and that the GPU is visible "
                "to this process, or run with --device cpu."
            )
        return resolved

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def _extract(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

        values = df.loc[:, self.feature_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Feature matrix contains NaN or infinite values.")
        return values

    def _to_tensor(self, X: np.ndarray, y: np.ndarray | None = None):
        xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        if y is not None:
            yt = torch.as_tensor(y, dtype=torch.float32, device=self.device)
            return xt, yt
        return xt

    def _build_loader(self, X: np.ndarray, y: np.ndarray) -> DataLoader:
        xt = torch.as_tensor(X, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.float32)
        dataset = TensorDataset(xt, yt)
        generator = torch.Generator()
        generator.manual_seed(self.config.seed)
        return DataLoader(
            dataset,
            batch_size=min(self.config.batch_size, len(dataset)),
            shuffle=True,
            generator=generator,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
        )

    def _positive_weight(self, y: np.ndarray) -> torch.Tensor:
        positives = int((y == 1).sum())
        negatives = int((y == 0).sum())
        if positives == 0 or negatives == 0:
            value = 1.0
        else:
            value = negatives / positives
        return torch.tensor(value, dtype=torch.float32, device=self.device)

    def fit(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
    ) -> TorchMLPModel:
        """Fit with early stopping on validation loss."""
        if train.empty:
            raise ValueError("Training split is empty.")
        if val.empty:
            raise ValueError("Validation split is empty.")

        self._seed_everything(self.config.seed)
        self.training_history = []
        self.training_summary = {}

        X_train = self.scaler.fit_transform(self._extract(train)).astype(np.float32)
        y_train = train["label"].to_numpy(dtype=np.float32)
        X_val = self.scaler.transform(self._extract(val)).astype(np.float32)
        y_val = val["label"].to_numpy(dtype=np.float32)

        input_dim = X_train.shape[1]
        self.model = _TabularMLP(input_dim, self.config.hidden_dims, self.config.dropout).to(
            self.device
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(2, self.config.patience // 3),
            min_lr=self.config.lr * 0.01,
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=self._positive_weight(y_train))

        loader = self._build_loader(X_train, y_train)
        xv, yv = self._to_tensor(X_val, y_val)

        amp_enabled = bool(self.config.use_amp and self.device.type == "cuda")
        scaler = self._make_grad_scaler(amp_enabled)
        best_val_loss = float("inf")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        patience_counter = 0

        for epoch in range(1, self.config.epochs + 1):
            train_loss = self._train_one_epoch(loader, optimizer, criterion, scaler, amp_enabled)
            val_loss, val_accuracy, val_pred_positive_rate = self._evaluate(
                xv,
                yv,
                criterion,
            )
            scheduler.step(val_loss)
            current_lr = float(optimizer.param_groups[0]["lr"])

            self.training_history.append(
                {
                    "epoch": epoch,
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                    "val_accuracy": float(val_accuracy),
                    "val_pred_positive_rate": float(val_pred_positive_rate),
                    "learning_rate": current_lr,
                }
            )

            if best_val_loss - val_loss > self.config.min_delta:
                best_val_loss = float(val_loss)
                best_epoch = epoch
                patience_counter = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
            else:
                patience_counter += 1
                if patience_counter >= self.config.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.training_summary = self._build_training_summary(best_epoch, best_val_loss)
        return self

    def _train_one_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        scaler: torch.amp.GradScaler,
        amp_enabled: bool,
    ) -> float:
        assert self.model is not None
        self.model.train()
        running_loss = 0.0
        rows_seen = 0

        for xb, yb in loader:
            xb = xb.to(self.device, non_blocking=True)
            yb = yb.to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if amp_enabled:
                with self._autocast():
                    logits = self.model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                self._clip_gradients()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                self._clip_gradients()
                optimizer.step()

            batch_size = int(yb.numel())
            running_loss += float(loss.detach().item()) * batch_size
            rows_seen += batch_size

        return running_loss / max(rows_seen, 1)

    @staticmethod
    def _make_grad_scaler(amp_enabled: bool) -> torch.amp.GradScaler:
        return torch.amp.GradScaler("cuda", enabled=amp_enabled)

    @staticmethod
    @contextmanager
    def _autocast() -> Iterator[None]:
        with torch.amp.autocast("cuda"):
            yield

    def _clip_gradients(self) -> None:
        if self.config.grad_clip_norm > 0:
            assert self.model is not None
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)

    def _evaluate(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        criterion: nn.Module,
    ) -> tuple[float, float, float]:
        assert self.model is not None
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X)
            loss = criterion(logits, y)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            accuracy = (preds == y).float().mean()
            pred_positive_rate = preds.mean()
        return float(loss.item()), float(accuracy.item()), float(pred_positive_rate.item())

    def _build_training_summary(self, best_epoch: int, best_val_loss: float) -> dict[str, Any]:
        final = self.training_history[-1] if self.training_history else {}
        return {
            "model_family": "residual_torch_mlp",
            "device": str(self.device),
            "epochs_run": len(self.training_history),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "final_train_loss": final.get("train_loss"),
            "final_val_loss": final.get("val_loss"),
            "final_learning_rate": final.get("learning_rate"),
            "hidden_dims": list(self.config.hidden_dims),
            "dropout": self.config.dropout,
            "batch_size": self.config.batch_size,
            "learning_rate": self.config.lr,
            "weight_decay": self.config.weight_decay,
            "patience": self.config.patience,
            "grad_clip_norm": self.config.grad_clip_norm,
            "seed": self.config.seed,
        }

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        """Return raw model logits for diagnostics or calibration work."""
        assert self.model is not None, "Call fit() before predict_logits()."
        X = self.scaler.transform(self._extract(df)).astype(np.float32)
        xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(xt).detach().cpu().numpy()
        return logits

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return probability of label=1 for each row in df."""
        logits = self.predict_logits(df)
        return 1.0 / (1.0 + np.exp(-logits))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) > 0.5).astype(int)

    def get_training_summary(self) -> dict[str, Any]:
        """Return a copy of the latest training summary."""
        return dict(self.training_summary)

    def save_artifact(self, path: str | Path) -> None:
        """Save model weights, scaler statistics, config, and history via torch.save."""
        assert self.model is not None, "Call fit() before save_artifact()."
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        scaler_state = {
            "mean": self.scaler.mean_.tolist(),
            "scale": self.scaler.scale_.tolist(),
            "var": self.scaler.var_.tolist(),
            "n_features_in": int(self.scaler.n_features_in_),
        }
        config = asdict(self.config)
        config["hidden_dims"] = list(self.config.hidden_dims)

        torch.save(
            {
                "artifact_version": "1.0",
                "model_class": self.__class__.__name__,
                "feature_cols": list(self.feature_cols),
                "config": config,
                "state_dict": self.model.state_dict(),
                "scaler": scaler_state,
                "training_summary": self.training_summary,
                "training_history": self.training_history,
            },
            path,
        )

    @classmethod
    def load_artifact(
        cls,
        path: str | Path,
        device: str | None = None,
    ) -> TorchMLPModel:
        """Load a model saved with `save_artifact`."""
        path = Path(path)
        artifact = torch.load(path, map_location=device or "cpu", weights_only=False)
        config = artifact["config"]
        model = cls(
            hidden_dims=tuple(config["hidden_dims"]),
            dropout=config["dropout"],
            lr=config["lr"],
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            patience=config["patience"],
            device=device,
            weight_decay=config["weight_decay"],
            seed=config["seed"],
            grad_clip_norm=config["grad_clip_norm"],
            min_delta=config["min_delta"],
            use_amp=config["use_amp"],
            num_workers=config["num_workers"],
            feature_cols=artifact["feature_cols"],
        )

        input_dim = len(model.feature_cols)
        model.model = _TabularMLP(input_dim, model.config.hidden_dims, model.config.dropout).to(
            model.device
        )
        model.model.load_state_dict(artifact["state_dict"])

        scaler_state = artifact["scaler"]
        model.scaler.mean_ = np.asarray(scaler_state["mean"], dtype=np.float64)
        model.scaler.scale_ = np.asarray(scaler_state["scale"], dtype=np.float64)
        model.scaler.var_ = np.asarray(scaler_state["var"], dtype=np.float64)
        model.scaler.n_features_in_ = int(scaler_state["n_features_in"])
        model.training_summary = artifact.get("training_summary", {})
        model.training_history = artifact.get("training_history", [])
        return model
