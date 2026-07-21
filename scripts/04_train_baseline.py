from __future__ import annotations

import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm


# ============================================================
# KONFIGURASI
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

FOLDS_FILE = PROJECT_DIR / "splits" / "train_folds.csv"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports" / "training"

MODEL_NAME = "efficientnet_b0"
FOLD = 0
NUM_CLASSES = 3

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 2

EPOCHS = 8
EARLY_STOPPING_PATIENCE = 3

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
MIN_LEARNING_RATE = 1e-6

SEED = 42

CLASS_NAMES = [
    "Recyclable",
    "Electronic",
    "Organic",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Lebih cepat untuk ukuran input yang selalu sama.
    torch.backends.cudnn.benchmark = True


# ============================================================
# DATASET
# ============================================================

class WasteDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int):
        row = self.dataframe.iloc[index]

        image_path = Path(row["absolute_path"])
        label = int(row["label_id"])

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, label


# ============================================================
# TRANSFORM
# ============================================================

def get_train_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(
                degrees=10,
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.03,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


def get_valid_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    train_df: pd.DataFrame,
) -> torch.Tensor:
    counts = Counter(
        train_df["label_id"].astype(int).tolist()
    )

    total = len(train_df)

    weights = []

    for label_id in range(NUM_CLASSES):
        class_count = counts[label_id]

        weight = total / (
            NUM_CLASSES * class_count
        )

        weights.append(weight)

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


# ============================================================
# TRAIN SATU EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    epoch: int,
):
    model.train()

    total_loss = 0.0
    all_targets: list[int] = []
    all_predictions: list[int] = []

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch} | Train",
        unit="batch",
    )

    for images, targets in progress_bar:
        images = images.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True,
        )

        with torch.amp.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        predictions = logits.argmax(dim=1)

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size

        all_targets.extend(
            targets.detach().cpu().tolist()
        )

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        current_loss = total_loss / len(all_targets)

        progress_bar.set_postfix(
            loss=f"{current_loss:.4f}",
        )

    epoch_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_targets,
        all_predictions,
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    return epoch_loss, accuracy, macro_f1


# ============================================================
# VALIDATION
# ============================================================

@torch.inference_mode()
def validate(
    model,
    loader,
    criterion,
    device,
    epoch: int,
):
    model.eval()

    total_loss = 0.0

    all_targets: list[int] = []
    all_predictions: list[int] = []

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch} | Valid",
        unit="batch",
    )

    for images, targets in progress_bar:
        images = images.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        with torch.amp.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            logits = model(images)
            loss = criterion(logits, targets)

        predictions = logits.argmax(dim=1)

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size

        all_targets.extend(
            targets.cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        current_loss = total_loss / len(all_targets)

        progress_bar.set_postfix(
            loss=f"{current_loss:.4f}",
        )

    epoch_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_targets,
        all_predictions,
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    per_class_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    return {
        "loss": epoch_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "targets": all_targets,
        "predictions": all_predictions,
    }


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    validation_result: dict,
    class_weights: torch.Tensor,
    output_path: Path,
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model_name": MODEL_NAME,
        "fold": FOLD,
        "image_size": IMAGE_SIZE,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "val_loss": validation_result["loss"],
        "val_accuracy": validation_result["accuracy"],
        "val_macro_f1": validation_result["macro_f1"],
        "val_per_class_f1": (
            validation_result["per_class_f1"].tolist()
        ),
        "class_weights": class_weights.tolist(),
    }

    torch.save(
        checkpoint,
        output_path,
    )


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    set_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("BASELINE TRAINING BDC SATRIA DATA 2026")
    print("=" * 78)

    if not FOLDS_FILE.exists():
        raise FileNotFoundError(
            f"CSV fold tidak ditemukan:\n{FOLDS_FILE}"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device       : {device}")
    print(f"Model        : {MODEL_NAME}")
    print(f"Fold         : {FOLD}")
    print(f"Image size   : {IMAGE_SIZE}")
    print(f"Batch size   : {BATCH_SIZE}")
    print(f"Epoch maksimum: {EPOCHS}")

    if device.type == "cuda":
        print(
            f"GPU          : "
            f"{torch.cuda.get_device_name(0)}"
        )

        print(
            f"VRAM         : "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    print("\nMembaca data fold...")

    dataframe = pd.read_csv(FOLDS_FILE)

    train_df = dataframe[
        dataframe["fold"] != FOLD
    ].copy()

    valid_df = dataframe[
        dataframe["fold"] == FOLD
    ].copy()

    print(f"Train images : {len(train_df):,}")
    print(f"Valid images : {len(valid_df):,}")

    class_weights = calculate_class_weights(
        train_df
    )

    print("\nClass weights:")

    for class_id, class_name in enumerate(
        CLASS_NAMES
    ):
        print(
            f"- {class_name:<12}: "
            f"{class_weights[class_id]:.4f}"
        )

    train_dataset = WasteDataset(
        dataframe=train_df,
        transform=get_train_transform(),
    )

    valid_dataset = WasteDataset(
        dataframe=valid_df,
        transform=get_valid_transform(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
        drop_last=False,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
        drop_last=False,
    )

    print("\nMembuat model pretrained...")

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=NUM_CLASSES,
        drop_rate=0.2,
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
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

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    history: list[dict] = []

    checkpoint_path = (
        MODEL_DIR
        / f"best_{MODEL_NAME}_fold{FOLD}.pth"
    )

    history_path = (
        REPORT_DIR
        / f"history_{MODEL_NAME}_fold{FOLD}.csv"
    )

    print("\nTraining dimulai...\n")

    training_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_accuracy, train_macro_f1 = (
            train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                epoch=epoch,
            )
        )

        validation_result = validate(
            model=model,
            loader=valid_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
        )

        scheduler.step()

        epoch_duration = (
            time.time() - epoch_start
        ) / 60

        per_class_f1 = validation_result[
            "per_class_f1"
        ]

        epoch_record = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "train_macro_f1": train_macro_f1,
            "val_loss": validation_result["loss"],
            "val_accuracy": validation_result["accuracy"],
            "val_macro_f1": validation_result["macro_f1"],
            "val_f1_recyclable": per_class_f1[0],
            "val_f1_electronic": per_class_f1[1],
            "val_f1_organic": per_class_f1[2],
            "epoch_minutes": epoch_duration,
        }

        history.append(epoch_record)

        pd.DataFrame(history).to_csv(
            history_path,
            index=False,
            encoding="utf-8-sig",
        )

        print("\n" + "-" * 78)
        print(f"HASIL EPOCH {epoch}")
        print("-" * 78)

        print(
            f"Train Loss     : {train_loss:.5f}"
        )
        print(
            f"Train Accuracy : {train_accuracy:.5f}"
        )
        print(
            f"Train Macro F1 : {train_macro_f1:.5f}"
        )

        print(
            f"Valid Loss     : "
            f"{validation_result['loss']:.5f}"
        )
        print(
            f"Valid Accuracy : "
            f"{validation_result['accuracy']:.5f}"
        )
        print(
            f"Valid Macro F1 : "
            f"{validation_result['macro_f1']:.5f}"
        )

        print("\nF1 per kelas:")

        for class_name, score in zip(
            CLASS_NAMES,
            per_class_f1,
        ):
            print(
                f"- {class_name:<12}: "
                f"{score:.5f}"
            )

        print(
            f"\nDurasi epoch   : "
            f"{epoch_duration:.2f} menit"
        )

        if (
            validation_result["macro_f1"]
            > best_macro_f1
        ):
            best_macro_f1 = validation_result[
                "macro_f1"
            ]

            best_epoch = epoch
            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                validation_result=validation_result,
                class_weights=class_weights,
                output_path=checkpoint_path,
            )

            print(
                "\n✅ Model terbaik baru disimpan:"
            )
            print(checkpoint_path)

        else:
            epochs_without_improvement += 1

            print(
                "\nTidak ada peningkatan Macro F1."
            )

            print(
                f"Early stopping counter: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            print(
                "\nEarly stopping dijalankan."
            )
            break

    total_duration = (
        time.time() - training_start
    ) / 60

    print("\n" + "=" * 78)
    print("TRAINING SELESAI")
    print("=" * 78)

    print(f"Best epoch    : {best_epoch}")
    print(f"Best Macro F1 : {best_macro_f1:.6f}")
    print(f"Total waktu   : {total_duration:.2f} menit")
    print(f"Checkpoint    : {checkpoint_path}")
    print(f"History       : {history_path}")


if __name__ == "__main__":
    main()