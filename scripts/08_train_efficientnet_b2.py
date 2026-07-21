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
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm


# ============================================================
# KONFIGURASI PROYEK
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

FOLDS_FILE = PROJECT_DIR / "splits" / "train_folds.csv"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports" / "training"


# ============================================================
# KONFIGURASI EKSPERIMEN
# ============================================================

MODEL_NAME = "efficientnet_b2"

FOLD = 0
NUM_CLASSES = 3

IMAGE_SIZE = 260

# Aman untuk RTX 2050 4 GB.
BATCH_SIZE = 4

# Effective batch size = 4 × 4 = 16.
ACCUMULATION_STEPS = 4

NUM_WORKERS = 2

EPOCHS = 12
EARLY_STOPPING_PATIENCE = 4

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
MIN_LEARNING_RATE = 1e-6

LABEL_SMOOTHING = 0.03
DROP_RATE = 0.25
DROP_PATH_RATE = 0.10

MAX_GRAD_NORM = 1.0

SEED = 42

# True berarti training otomatis melanjutkan checkpoint terakhir.
RESUME_TRAINING = True

CLASS_NAMES = [
    "Recyclable",
    "Electronic",
    "Organic",
]

IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406,
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225,
]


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

    # Input seluruh batch memiliki ukuran yang sama.
    torch.backends.cudnn.benchmark = True


# ============================================================
# TRANSFORM PADDING
# ============================================================

class PadToSquare:
    """
    Menambahkan padding sampai gambar berbentuk persegi tanpa
    memotong ataupun mengubah proporsi objek.
    """

    def __init__(
        self,
        fill: tuple[int, int, int] = (114, 114, 114),
    ) -> None:
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size

        square_size = max(width, height)

        horizontal_padding = square_size - width
        vertical_padding = square_size - height

        padding_left = horizontal_padding // 2
        padding_right = horizontal_padding - padding_left

        padding_top = vertical_padding // 2
        padding_bottom = vertical_padding - padding_top

        return ImageOps.expand(
            image,
            border=(
                padding_left,
                padding_top,
                padding_right,
                padding_bottom,
            ),
            fill=self.fill,
        )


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
# AUGMENTASI
# ============================================================

def get_train_transform():
    return transforms.Compose(
        [
            PadToSquare(),

            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=InterpolationMode.BICUBIC,
            ),

            transforms.RandomHorizontalFlip(
                p=0.5,
            ),

            transforms.RandomRotation(
                degrees=7,
                interpolation=InterpolationMode.BILINEAR,
                fill=(114, 114, 114),
            ),

            transforms.ColorJitter(
                brightness=0.10,
                contrast=0.10,
                saturation=0.10,
                hue=0.02,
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
            PadToSquare(),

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
# CLASS WEIGHT
# ============================================================

def calculate_class_weights(
    train_df: pd.DataFrame,
) -> torch.Tensor:
    """
    Square-root inverse frequency.

    Lebih ringan daripada inverse-frequency penuh agar model
    tetap memperhatikan kelas Electronic tanpa terlalu
    mengorbankan Recyclable dan Organic.
    """

    class_counts = Counter(
        train_df["label_id"]
        .astype(int)
        .tolist()
    )

    total_samples = len(train_df)

    weights: list[float] = []

    for label_id in range(NUM_CLASSES):
        class_count = class_counts[label_id]

        inverse_frequency = (
            total_samples
            / (NUM_CLASSES * class_count)
        )

        weights.append(
            inverse_frequency ** 0.5
        )

    weights_tensor = torch.tensor(
        weights,
        dtype=torch.float32,
    )

    # Rata-rata bobot dibuat menjadi 1.
    weights_tensor = (
        weights_tensor
        / weights_tensor.mean()
    )

    return weights_tensor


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
) -> tuple[float, float, float]:
    model.train()

    total_loss = 0.0

    all_targets: list[int] = []
    all_predictions: list[int] = []

    optimizer.zero_grad(
        set_to_none=True,
    )

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch} | Train",
        unit="batch",
    )

    for batch_index, (images, targets) in enumerate(
        progress_bar
    ):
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

            raw_loss = criterion(
                logits,
                targets,
            )

            # Loss dibagi karena gradient accumulation.
            scaled_loss = (
                raw_loss
                / ACCUMULATION_STEPS
            )

        scaler.scale(
            scaled_loss
        ).backward()

        is_accumulation_boundary = (
            (batch_index + 1)
            % ACCUMULATION_STEPS
            == 0
        )

        is_last_batch = (
            batch_index + 1
            == len(loader)
        )

        if (
            is_accumulation_boundary
            or is_last_batch
        ):
            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM,
            )

            scaler.step(
                optimizer
            )

            scaler.update()

            optimizer.zero_grad(
                set_to_none=True,
            )

        predictions = logits.argmax(
            dim=1,
        )

        current_batch_size = images.size(0)

        total_loss += (
            raw_loss.item()
            * current_batch_size
        )

        all_targets.extend(
            targets
            .detach()
            .cpu()
            .tolist()
        )

        all_predictions.extend(
            predictions
            .detach()
            .cpu()
            .tolist()
        )

        running_loss = (
            total_loss
            / len(all_targets)
        )

        progress_bar.set_postfix(
            loss=f"{running_loss:.4f}",
        )

    epoch_loss = (
        total_loss
        / len(loader.dataset)
    )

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

    return (
        epoch_loss,
        accuracy,
        macro_f1,
    )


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
) -> dict:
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

            loss = criterion(
                logits,
                targets,
            )

        predictions = logits.argmax(
            dim=1,
        )

        current_batch_size = images.size(0)

        total_loss += (
            loss.item()
            * current_batch_size
        )

        all_targets.extend(
            targets.cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        running_loss = (
            total_loss
            / len(all_targets)
        )

        progress_bar.set_postfix(
            loss=f"{running_loss:.4f}",
        )

    epoch_loss = (
        total_loss
        / len(loader.dataset)
    )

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

def build_checkpoint(
    model,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    validation_result: dict,
    class_weights: torch.Tensor,
    best_macro_f1: float,
    best_epoch: int,
    epochs_without_improvement: int,
) -> dict:
    return {
        "epoch": epoch,
        "model_name": MODEL_NAME,
        "fold": FOLD,
        "image_size": IMAGE_SIZE,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "batch_size": BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS,
        "effective_batch_size": (
            BATCH_SIZE
            * ACCUMULATION_STEPS
        ),
        "label_smoothing": LABEL_SMOOTHING,
        "drop_rate": DROP_RATE,
        "drop_path_rate": DROP_PATH_RATE,
        "class_weights": (
            class_weights.tolist()
        ),
        "model_state_dict": (
            model.state_dict()
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "scheduler_state_dict": (
            scheduler.state_dict()
        ),
        "scaler_state_dict": (
            scaler.state_dict()
        ),
        "val_loss": validation_result["loss"],
        "val_accuracy": validation_result[
            "accuracy"
        ],
        "val_macro_f1": validation_result[
            "macro_f1"
        ],
        "val_per_class_f1": (
            validation_result[
                "per_class_f1"
            ].tolist()
        ),
        "best_macro_f1": best_macro_f1,
        "best_epoch": best_epoch,
        "epochs_without_improvement": (
            epochs_without_improvement
        ),
    }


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

    print("=" * 80)
    print("TRAINING EFFICIENTNET-B2 — BDC SATRIA DATA 2026")
    print("=" * 80)

    if not FOLDS_FILE.exists():
        raise FileNotFoundError(
            "train_folds.csv tidak ditemukan:\n"
            f"{FOLDS_FILE}"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device          : {device}")
    print(f"Model           : {MODEL_NAME}")
    print(f"Fold            : {FOLD}")
    print(f"Image size      : {IMAGE_SIZE}")
    print(f"Batch fisik     : {BATCH_SIZE}")
    print(
        f"Accumulation    : "
        f"{ACCUMULATION_STEPS}"
    )
    print(
        f"Effective batch : "
        f"{BATCH_SIZE * ACCUMULATION_STEPS}"
    )
    print(f"Epoch maksimum  : {EPOCHS}")
    print(f"Learning rate   : {LEARNING_RATE}")
    print(
        f"Label smoothing : "
        f"{LABEL_SMOOTHING}"
    )

    if device.type == "cuda":
        print(
            f"GPU             : "
            f"{torch.cuda.get_device_name(0)}"
        )

        print(
            f"VRAM            : "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

        torch.cuda.reset_peak_memory_stats()

    print("\nMembaca train_folds.csv...")

    dataframe = pd.read_csv(
        FOLDS_FILE
    )

    train_df = dataframe[
        dataframe["fold"] != FOLD
    ].copy()

    valid_df = dataframe[
        dataframe["fold"] == FOLD
    ].copy()

    print(
        f"Train images    : "
        f"{len(train_df):,}"
    )

    print(
        f"Valid images    : "
        f"{len(valid_df):,}"
    )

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

    print("\nMembuat EfficientNet-B2 pretrained...")

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=NUM_CLASSES,
        drop_rate=DROP_RATE,
        drop_path_rate=DROP_PATH_RATE,
    )

    model = model.to(
        device
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=LABEL_SMOOTHING,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=EPOCHS,
            eta_min=MIN_LEARNING_RATE,
        )
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    best_checkpoint_path = (
        MODEL_DIR
        / f"best_{MODEL_NAME}_fold{FOLD}.pth"
    )

    last_checkpoint_path = (
        MODEL_DIR
        / f"last_{MODEL_NAME}_fold{FOLD}.pth"
    )

    history_path = (
        REPORT_DIR
        / f"history_{MODEL_NAME}_fold{FOLD}.csv"
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    start_epoch = 1

    history: list[dict] = []

    # ========================================================
    # RESUME
    # ========================================================

    if (
        RESUME_TRAINING
        and last_checkpoint_path.exists()
    ):
        print("\nCheckpoint terakhir ditemukan.")
        print("Melanjutkan training...")

        last_checkpoint = torch.load(
            last_checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(
            last_checkpoint[
                "model_state_dict"
            ]
        )

        optimizer.load_state_dict(
            last_checkpoint[
                "optimizer_state_dict"
            ]
        )

        scheduler.load_state_dict(
            last_checkpoint[
                "scheduler_state_dict"
            ]
        )

        scaler.load_state_dict(
            last_checkpoint[
                "scaler_state_dict"
            ]
        )

        start_epoch = (
            int(last_checkpoint["epoch"])
            + 1
        )

        best_macro_f1 = float(
            last_checkpoint.get(
                "best_macro_f1",
                -1.0,
            )
        )

        best_epoch = int(
            last_checkpoint.get(
                "best_epoch",
                0,
            )
        )

        epochs_without_improvement = int(
            last_checkpoint.get(
                "epochs_without_improvement",
                0,
            )
        )

        if history_path.exists():
            history = (
                pd.read_csv(history_path)
                .to_dict("records")
            )

        print(
            f"Mulai dari epoch : "
            f"{start_epoch}"
        )

        print(
            f"Best Macro F1    : "
            f"{best_macro_f1:.6f}"
        )

    if start_epoch > EPOCHS:
        print(
            "\nTraining sebelumnya sudah mencapai "
            "jumlah epoch maksimum."
        )
        return

    print("\nTraining dimulai...\n")

    training_start = time.time()

    for epoch in range(
        start_epoch,
        EPOCHS + 1,
    ):
        epoch_start = time.time()

        current_learning_rate = (
            optimizer
            .param_groups[0]["lr"]
        )

        (
            train_loss,
            train_accuracy,
            train_macro_f1,
        ) = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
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
            time.time()
            - epoch_start
        ) / 60

        per_class_f1 = validation_result[
            "per_class_f1"
        ]

        epoch_record = {
            "epoch": epoch,
            "learning_rate": (
                current_learning_rate
            ),
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "train_macro_f1": train_macro_f1,
            "val_loss": validation_result[
                "loss"
            ],
            "val_accuracy": validation_result[
                "accuracy"
            ],
            "val_macro_f1": validation_result[
                "macro_f1"
            ],
            "val_f1_recyclable": (
                per_class_f1[0]
            ),
            "val_f1_electronic": (
                per_class_f1[1]
            ),
            "val_f1_organic": (
                per_class_f1[2]
            ),
            "epoch_minutes": epoch_duration,
        }

        history.append(
            epoch_record
        )

        pd.DataFrame(
            history
        ).to_csv(
            history_path,
            index=False,
            encoding="utf-8-sig",
        )

        print("\n" + "-" * 80)
        print(f"HASIL EPOCH {epoch}")
        print("-" * 80)

        print(
            f"Learning Rate  : "
            f"{current_learning_rate:.8f}"
        )

        print(
            f"Train Loss     : "
            f"{train_loss:.5f}"
        )

        print(
            f"Train Accuracy : "
            f"{train_accuracy:.5f}"
        )

        print(
            f"Train Macro F1 : "
            f"{train_macro_f1:.5f}"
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

        for class_name, class_score in zip(
            CLASS_NAMES,
            per_class_f1,
        ):
            print(
                f"- {class_name:<12}: "
                f"{class_score:.5f}"
            )

        print(
            f"\nDurasi epoch   : "
            f"{epoch_duration:.2f} menit"
        )

        improved = (
            validation_result["macro_f1"]
            > best_macro_f1
        )

        if improved:
            best_macro_f1 = float(
                validation_result["macro_f1"]
            )

            best_epoch = epoch
            epochs_without_improvement = 0

            best_checkpoint = build_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                validation_result=validation_result,
                class_weights=class_weights,
                best_macro_f1=best_macro_f1,
                best_epoch=best_epoch,
                epochs_without_improvement=(
                    epochs_without_improvement
                ),
            )

            torch.save(
                best_checkpoint,
                best_checkpoint_path,
            )

            print(
                "\n✅ Model terbaik baru disimpan:"
            )
            print(best_checkpoint_path)

        else:
            epochs_without_improvement += 1

            print(
                "\nTidak ada peningkatan Macro F1."
            )

            print(
                "Early stopping counter: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        # Selalu menyimpan checkpoint epoch terbaru.
        last_checkpoint = build_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            validation_result=validation_result,
            class_weights=class_weights,
            best_macro_f1=best_macro_f1,
            best_epoch=best_epoch,
            epochs_without_improvement=(
                epochs_without_improvement
            ),
        )

        torch.save(
            last_checkpoint,
            last_checkpoint_path,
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
        time.time()
        - training_start
    ) / 60

    print("\n" + "=" * 80)
    print("TRAINING SELESAI")
    print("=" * 80)

    print(
        f"Best epoch    : "
        f"{best_epoch}"
    )

    print(
        f"Best Macro F1 : "
        f"{best_macro_f1:.6f}"
    )

    print(
        f"Total waktu   : "
        f"{total_duration:.2f} menit"
    )

    if device.type == "cuda":
        peak_vram = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print(
            f"Peak VRAM     : "
            f"{peak_vram:.2f} GB"
        )

    print(
        f"Best model    : "
        f"{best_checkpoint_path}"
    )

    print(
        f"Last model    : "
        f"{last_checkpoint_path}"
    )

    print(
        f"History       : "
        f"{history_path}"
    )


if __name__ == "__main__":
    main()