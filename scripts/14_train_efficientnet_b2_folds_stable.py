from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm


# ============================================================
# KONFIGURASI PROYEK
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")
MANIFEST_FILE = PROJECT_DIR / "splits" / "train_folds_clean.csv"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports" / "efficientnet_b2_cv"

MODEL_NAME = "efficientnet_b2"
NUM_CLASSES = 3
CLASS_NAMES = ["Recyclable", "Electronic", "Organic"]

IMAGE_SIZE = 260
BATCH_SIZE = 4
GRAD_ACCUMULATION_STEPS = 4
NUM_WORKERS = 2
PIN_MEMORY = False
PERSISTENT_WORKERS = False
PREFETCH_FACTOR = 1
EPOCHS = 12

LEARNING_RATE = 2e-4
MIN_LEARNING_RATE = 1e-6
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.03
MAX_GRAD_NORM = 1.0

DROP_RATE = 0.25
DROP_PATH_RATE = 0.10

BASE_SEED = 42

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================
# REPRODUKSIBILITAS
# ============================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # benchmark=True lebih cepat untuk ukuran input tetap.
    # Hasil tetap sangat dekat, tetapi tidak bit-for-bit deterministik.
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


# ============================================================
# DATASET DAN TRANSFORM
# ============================================================


class PadToSquare:
    def __init__(self, fill: tuple[int, int, int] = (114, 114, 114)) -> None:
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        side = max(width, height)

        horizontal = side - width
        vertical = side - height

        left = horizontal // 2
        right = horizontal - left
        top = vertical // 2
        bottom = vertical - top

        return ImageOps.expand(
            image,
            border=(left, top, right, bottom),
            fill=self.fill,
        )


class WasteDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform: Any) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int):
        row = self.dataframe.iloc[index]
        image_path = Path(str(row["absolute_path"]))
        label = int(row["label_id"])

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, label, index


def get_train_transform():
    return transforms.Compose(
        [
            PadToSquare(),
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.20,
                        contrast=0.20,
                        saturation=0.15,
                        hue=0.04,
                    )
                ],
                p=0.75,
            ),
            transforms.RandomRotation(
                degrees=10,
                interpolation=InterpolationMode.BILINEAR,
                fill=(114, 114, 114),
            ),
            transforms.RandomApply(
                [
                    transforms.RandomAffine(
                        degrees=0,
                        translate=(0.05, 0.05),
                        scale=(0.92, 1.08),
                        interpolation=InterpolationMode.BILINEAR,
                        fill=(114, 114, 114),
                    )
                ],
                p=0.45,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(
                p=0.15,
                scale=(0.02, 0.10),
                ratio=(0.5, 2.0),
                value="random",
            ),
        ]
    )


def get_validation_transform():
    return transforms.Compose(
        [
            PadToSquare(),
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_loader(
    dataframe: pd.DataFrame,
    transform: Any,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    dataset = WasteDataset(dataframe, transform)

    use_pin_memory = PIN_MEMORY and device.type == "cuda"
    use_persistent_workers = PERSISTENT_WORKERS and NUM_WORKERS > 0

    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": NUM_WORKERS,
        "pin_memory": use_pin_memory,
        "drop_last": False,
        "persistent_workers": use_persistent_workers,
    }

    if NUM_WORKERS > 0:
        loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR

    return DataLoader(**loader_kwargs)


# ============================================================
# VALIDASI MANIFEST
# ============================================================


def load_and_validate_manifest() -> pd.DataFrame:
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Manifest bersih tidak ditemukan:\n{MANIFEST_FILE}"
        )

    dataframe = pd.read_csv(MANIFEST_FILE)

    required_columns = {
        "relative_path",
        "absolute_path",
        "filename",
        "class",
        "label_id",
        "sha256",
        "fold",
    }

    missing = required_columns - set(dataframe.columns)
    if missing:
        raise ValueError(
            "Kolom manifest belum lengkap:\n"
            + "\n".join(f"- {column}" for column in sorted(missing))
        )

    if dataframe["relative_path"].duplicated().any():
        raise ValueError("Manifest memiliki relative_path duplikat.")

    if not set(dataframe["label_id"].unique()).issubset({0, 1, 2}):
        raise ValueError("label_id harus hanya berisi 0, 1, dan 2.")

    if not set(dataframe["fold"].unique()).issubset({0, 1, 2, 3, 4}):
        raise ValueError("fold harus hanya berisi 0 sampai 4.")

    conflict_count = (
        dataframe.groupby("sha256")["label_id"].nunique().gt(1).sum()
    )
    if conflict_count > 0:
        raise ValueError(
            f"Masih ada {conflict_count} grup hash dengan label berbeda."
        )

    missing_paths = [
        path
        for path in dataframe["absolute_path"].astype(str)
        if not Path(path).exists()
    ]
    if missing_paths:
        raise FileNotFoundError(
            f"Ada {len(missing_paths)} gambar yang tidak ditemukan.\n"
            f"Contoh: {missing_paths[0]}"
        )

    dataframe["label_id"] = dataframe["label_id"].astype(int)
    dataframe["fold"] = dataframe["fold"].astype(int)

    return dataframe


# ============================================================
# MODEL, LOSS, DAN METRIK
# ============================================================


def create_model(pretrained: bool) -> torch.nn.Module:
    return timm.create_model(
        MODEL_NAME,
        pretrained=pretrained,
        num_classes=NUM_CLASSES,
        drop_rate=DROP_RATE,
        drop_path_rate=DROP_PATH_RATE,
    )


def calculate_class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    counts = np.bincount(
        train_df["label_id"].to_numpy(),
        minlength=NUM_CLASSES,
    ).astype(np.float64)

    # Square-root inverse frequency agar kelas Electronic dibantu
    # tanpa membuat loss terlalu agresif.
    weights = np.sqrt(counts.max() / counts)
    weights = weights / weights.mean()

    print("Distribusi train:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"- {class_id} {class_name:<11}: "
            f"{int(counts[class_id]):>6,} | weight {weights[class_id]:.4f}"
        )

    return torch.tensor(weights, dtype=torch.float32)


def calculate_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    per_class = f1_score(
        labels,
        predictions,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_recyclable": float(per_class[0]),
        "f1_electronic": float(per_class[1]),
        "f1_organic": float(per_class[2]),
    }


# ============================================================
# TRAINING DAN VALIDATION
# ============================================================


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_samples = 0
    labels_all: list[np.ndarray] = []
    predictions_all: list[np.ndarray] = []

    progress = tqdm(loader, desc=f"Train epoch {epoch + 1:02d}", unit="batch")

    for step, (images, labels, _) in enumerate(progress):
        images = images.to(
            device,
            non_blocking=PIN_MEMORY and device.type == "cuda",
            memory_format=torch.channels_last,
        )
        labels = labels.to(
            device,
            non_blocking=PIN_MEMORY and device.type == "cuda",
        )

        with torch.amp.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            logits = model(images)
            raw_loss = criterion(logits, labels)
            loss = raw_loss / GRAD_ACCUMULATION_STEPS

        scaler.scale(loss).backward()

        should_step = (
            (step + 1) % GRAD_ACCUMULATION_STEPS == 0
            or (step + 1) == len(loader)
        )

        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch_size = labels.size(0)
        total_loss += float(raw_loss.detach().item()) * batch_size
        total_samples += batch_size

        predictions = logits.detach().argmax(dim=1)
        labels_all.append(labels.detach().cpu().numpy())
        predictions_all.append(predictions.cpu().numpy())

        progress.set_postfix(loss=f"{total_loss / total_samples:.4f}")

    labels_np = np.concatenate(labels_all)
    predictions_np = np.concatenate(predictions_all)
    metrics = calculate_metrics(labels_np, predictions_np)
    metrics["loss"] = total_loss / total_samples

    return metrics


@torch.inference_mode()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    description: str,
    return_probabilities: bool = False,
) -> tuple[dict[str, float], np.ndarray | None, np.ndarray, np.ndarray]:
    model.eval()

    total_loss = 0.0
    total_samples = 0

    labels_array = np.zeros(len(loader.dataset), dtype=np.int64)
    predictions_array = np.zeros(len(loader.dataset), dtype=np.int64)
    probabilities_array = (
        np.zeros((len(loader.dataset), NUM_CLASSES), dtype=np.float32)
        if return_probabilities
        else None
    )

    progress = tqdm(loader, desc=description, unit="batch")

    for images, labels, indices in progress:
        images = images.to(
            device,
            non_blocking=PIN_MEMORY and device.type == "cuda",
            memory_format=torch.channels_last,
        )
        labels_device = labels.to(
            device,
            non_blocking=PIN_MEMORY and device.type == "cuda",
        )

        with torch.amp.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            logits = model(images)
            loss = criterion(logits, labels_device)

        probabilities = torch.softmax(logits.float(), dim=1)
        predictions = probabilities.argmax(dim=1)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        indices_np = indices.numpy()
        labels_array[indices_np] = labels.numpy()
        predictions_array[indices_np] = predictions.cpu().numpy()

        if probabilities_array is not None:
            probabilities_array[indices_np] = probabilities.cpu().numpy()

        progress.set_postfix(loss=f"{total_loss / total_samples:.4f}")

    metrics = calculate_metrics(labels_array, predictions_array)
    metrics["loss"] = total_loss / total_samples

    return metrics, probabilities_array, labels_array, predictions_array


# ============================================================
# CHECKPOINT DAN REPORT
# ============================================================


def checkpoint_paths(fold: int) -> tuple[Path, Path]:
    best_path = MODEL_DIR / f"best_efficientnet_b2_fold{fold}.pth"
    last_path = MODEL_DIR / f"last_efficientnet_b2_fold{fold}.pth"
    return best_path, last_path


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    fold: int,
    epoch: int,
    best_val_macro_f1: float,
    metrics: dict[str, float],
) -> None:
    torch.save(
        {
            "model_name": MODEL_NAME,
            "fold": fold,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_macro_f1": best_val_macro_f1,
            "val_macro_f1": metrics["macro_f1"],
            "val_accuracy": metrics["accuracy"],
            "config": {
                "image_size": IMAGE_SIZE,
                "batch_size": BATCH_SIZE,
                "grad_accumulation_steps": GRAD_ACCUMULATION_STEPS,
                "epochs": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "label_smoothing": LABEL_SMOOTHING,
                "drop_rate": DROP_RATE,
                "drop_path_rate": DROP_PATH_RATE,
            },
        },
        path,
    )


def remove_old_outputs(fold: int, fold_report_dir: Path) -> None:
    best_path, last_path = checkpoint_paths(fold)

    for path in [best_path, last_path]:
        if path.exists():
            path.unlink()

    if fold_report_dir.exists():
        for path in fold_report_dir.glob("*"):
            if path.is_file():
                path.unlink()


def write_history(history: list[dict[str, Any]], path: Path) -> None:
    pd.DataFrame(history).to_csv(path, index=False, encoding="utf-8-sig")


def finalize_fold_report(
    *,
    fold: int,
    validation_df: pd.DataFrame,
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    best_path: Path,
    fold_report_dir: Path,
) -> dict[str, Any]:
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    metrics, probabilities, labels, predictions = validate_one_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        description=f"Final validation fold {fold}",
        return_probabilities=True,
    )

    assert probabilities is not None

    prediction_df = validation_df.reset_index(drop=True)[
        ["relative_path", "absolute_path", "filename", "label_id", "fold"]
    ].copy()
    prediction_df["prediction"] = predictions
    prediction_df["correct"] = predictions == labels
    prediction_df["prob_recyclable"] = probabilities[:, 0]
    prediction_df["prob_electronic"] = probabilities[:, 1]
    prediction_df["prob_organic"] = probabilities[:, 2]

    prediction_df.to_csv(
        fold_report_dir / "validation_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    np.save(fold_report_dir / "validation_probabilities.npy", probabilities)
    np.save(fold_report_dir / "validation_labels.npy", labels)

    matrix = confusion_matrix(labels, predictions, labels=[0, 1, 2])
    matrix_df = pd.DataFrame(
        matrix,
        index=[f"True_{name}" for name in CLASS_NAMES],
        columns=[f"Pred_{name}" for name in CLASS_NAMES],
    )
    matrix_df.to_csv(
        fold_report_dir / "confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    report = {
        "fold": fold,
        "best_epoch": int(checkpoint["epoch"]) + 1,
        "validation_size": int(len(validation_df)),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "f1_recyclable": metrics["f1_recyclable"],
        "f1_electronic": metrics["f1_electronic"],
        "f1_organic": metrics["f1_organic"],
        "errors": int((predictions != labels).sum()),
        "checkpoint": str(best_path),
    }

    with open(fold_report_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    return report


def update_cv_summary() -> None:
    reports: list[dict[str, Any]] = []

    for fold in range(1, 5):
        metrics_path = REPORT_DIR / f"fold_{fold}" / "metrics.json"
        if not metrics_path.exists():
            continue

        with open(metrics_path, "r", encoding="utf-8") as file:
            reports.append(json.load(file))

    if not reports:
        return

    summary_df = pd.DataFrame(reports).sort_values("fold")
    summary_df.to_csv(
        REPORT_DIR / "fold_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    aggregate = {
        "completed_folds": summary_df["fold"].astype(int).tolist(),
        "mean_macro_f1": float(summary_df["macro_f1"].mean()),
        "std_macro_f1": float(summary_df["macro_f1"].std(ddof=0)),
        "mean_accuracy": float(summary_df["accuracy"].mean()),
    }

    with open(REPORT_DIR / "cv_summary.json", "w", encoding="utf-8") as file:
        json.dump(aggregate, file, indent=2)


# ============================================================
# TRAIN SATU FOLD
# ============================================================


def train_fold(
    dataframe: pd.DataFrame,
    fold: int,
    device: torch.device,
    resume: bool,
    force: bool,
) -> dict[str, Any]:
    print("\n" + "=" * 88)
    print(f"TRAINING EFFICIENTNET-B2 — FOLD {fold}")
    print("=" * 88)

    fold_report_dir = REPORT_DIR / f"fold_{fold}"
    fold_report_dir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if force:
        remove_old_outputs(fold, fold_report_dir)

    train_df = dataframe[dataframe["fold"] != fold].copy().reset_index(drop=True)
    validation_df = dataframe[dataframe["fold"] == fold].copy().reset_index(drop=True)

    print(f"Train      : {len(train_df):,}")
    print(f"Validation : {len(validation_df):,}")

    class_weights = calculate_class_weights(train_df).to(device)

    train_loader = build_loader(
        train_df,
        get_train_transform(),
        BATCH_SIZE,
        shuffle=True,
        device=device,
    )
    validation_loader = build_loader(
        validation_df,
        get_validation_transform(),
        BATCH_SIZE,
        shuffle=False,
        device=device,
    )

    model = create_model(pretrained=True)
    model = model.to(device)
    model = model.to(memory_format=torch.channels_last)

    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=MIN_LEARNING_RATE,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    best_path, last_path = checkpoint_paths(fold)
    history_path = fold_report_dir / "history.csv"

    start_epoch = 0
    best_val_macro_f1 = -1.0
    history: list[dict[str, Any]] = []

    if resume and last_path.exists() and not force:
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_macro_f1 = float(checkpoint["best_val_macro_f1"])

        if history_path.exists():
            history = pd.read_csv(history_path).to_dict("records")

        print(
            f"Resume dari epoch {start_epoch + 1} | "
            f"best Macro F1 {best_val_macro_f1:.6f}"
        )

    for epoch in range(start_epoch, EPOCHS):
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
        )

        val_metrics, _, _, _ = validate_one_epoch(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
            description=f"Validation epoch {epoch + 1:02d}",
            return_probabilities=False,
        )

        row = {
            "fold": fold,
            "epoch": epoch + 1,
            "learning_rate": current_lr,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_f1_recyclable": val_metrics["f1_recyclable"],
            "val_f1_electronic": val_metrics["f1_electronic"],
            "val_f1_organic": val_metrics["f1_organic"],
        }
        history.append(row)
        write_history(history, history_path)

        is_best = val_metrics["macro_f1"] > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = val_metrics["macro_f1"]
            save_checkpoint(
                best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                fold=fold,
                epoch=epoch,
                best_val_macro_f1=best_val_macro_f1,
                metrics=val_metrics,
            )

        scheduler.step()

        save_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            fold=fold,
            epoch=epoch,
            best_val_macro_f1=best_val_macro_f1,
            metrics=val_metrics,
        )

        marker = " ← BEST" if is_best else ""
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"train F1 {train_metrics['macro_f1']:.6f} | "
            f"val F1 {val_metrics['macro_f1']:.6f} | "
            f"val acc {val_metrics['accuracy']:.6f}{marker}"
        )

    if not best_path.exists():
        raise RuntimeError(f"Checkpoint terbaik Fold {fold} tidak ditemukan.")

    report = finalize_fold_report(
        fold=fold,
        validation_df=validation_df,
        model=model,
        loader=validation_loader,
        criterion=criterion,
        device=device,
        best_path=best_path,
        fold_report_dir=fold_report_dir,
    )

    print("\nHasil final Fold", fold)
    print(f"- Best epoch : {report['best_epoch']}")
    print(f"- Accuracy   : {report['accuracy']:.6f}")
    print(f"- Macro F1   : {report['macro_f1']:.6f}")
    print(f"- Errors     : {report['errors']:,}")
    print(f"- Checkpoint : {best_path}")

    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    update_cv_summary()
    return report


# ============================================================
# CLI
# ============================================================


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B2 Fold 1-4 memakai manifest bersih."
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=[1],
        help="Fold yang dilatih. Contoh: --folds 1 2 3 4",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Lanjutkan dari checkpoint last jika tersedia.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mulai ulang fold dan timpa checkpoint/report lama.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    invalid_folds = sorted(set(args.folds) - {1, 2, 3, 4})
    if invalid_folds:
        raise ValueError(
            "Script ini sengaja hanya menerima Fold 1-4. "
            "Fold 0 dikunci karena cleaning berasal dari audit Fold 0. "
            f"Input tidak valid: {invalid_folds}"
        )

    set_seed(BASE_SEED)

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 88)
    print("EFFICIENTNET-B2 CROSS-VALIDATION — FOLD 1 SAMPAI 4")
    print("=" * 88)
    print(f"Device   : {device}")
    if device.type == "cuda":
        print(f"GPU      : {torch.cuda.get_device_name(0)}")
    print(f"Manifest : {MANIFEST_FILE}")
    print(f"Folds    : {args.folds}")
    print(f"Resume   : {args.resume}")
    print(f"Workers  : {NUM_WORKERS}")
    print(f"Pin mem  : {PIN_MEMORY}")
    print(f"Persistent workers: {PERSISTENT_WORKERS}")

    dataframe = load_and_validate_manifest()
    print(f"Data valid: {len(dataframe):,} gambar")

    all_reports: list[dict[str, Any]] = []

    for fold in args.folds:
        # Seed berbeda per fold, tetapi tetap reproducible.
        set_seed(BASE_SEED + fold)
        report = train_fold(
            dataframe=dataframe,
            fold=fold,
            device=device,
            resume=args.resume,
            force=args.force,
        )
        all_reports.append(report)

    print("\n" + "=" * 88)
    print("TRAINING YANG DIMINTA SELESAI")
    print("=" * 88)

    summary_df = pd.DataFrame(all_reports)[
        ["fold", "best_epoch", "accuracy", "macro_f1", "errors"]
    ]
    print(summary_df.to_string(index=False))
    print(f"\nRingkasan tersimpan di: {REPORT_DIR / 'fold_summary.csv'}")


if __name__ == "__main__":
    main()