from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm


# ============================================================
# KONFIGURASI PROYEK
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

FOLDS_FILE = (
    PROJECT_DIR
    / "splits"
    / "train_folds.csv"
)

MODEL_DIR = PROJECT_DIR / "models"

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "three_model_ensemble_fold0"
)

PREVIOUS_ENSEMBLE_DIR = (
    PROJECT_DIR
    / "reports"
    / "ensemble_fold0"
)


# ============================================================
# CHECKPOINT
# ============================================================

EFFICIENTNET_B0_CHECKPOINT = (
    MODEL_DIR
    / "best_efficientnet_b0_fold0.pth"
)

CONVNEXT_CHECKPOINT = (
    MODEL_DIR
    / "best_convnext_tiny_fold0.pth"
)

EFFICIENTNET_B2_CHECKPOINT = (
    MODEL_DIR
    / "best_efficientnet_b2_fold0.pth"
)


# ============================================================
# KONFIGURASI INFERENCE
# ============================================================

FOLD = 0
NUM_CLASSES = 3
NUM_WORKERS = 2

BATCH_SIZE_B0 = 16
BATCH_SIZE_CONVNEXT = 4
BATCH_SIZE_B2 = 4

# False berarti probabilitas lama akan dipakai jika valid.
FORCE_RECOMPUTE = False

CLASS_NAMES = [
    "Recyclable",
    "Electronic",
    "Organic",
]

MODEL_SHORT_NAMES = [
    "B0",
    "ConvNeXt",
    "B2",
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
# DATASET
# ============================================================

class WasteValidationDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform,
    ) -> None:
        self.dataframe = dataframe.reset_index(
            drop=True
        )
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int):
        row = self.dataframe.iloc[index]

        image_path = Path(
            row["absolute_path"]
        )

        label = int(
            row["label_id"]
        )

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, label, index


# ============================================================
# PADDING B2
# ============================================================

class PadToSquare:
    def __init__(
        self,
        fill: tuple[int, int, int] = (
            114,
            114,
            114,
        ),
    ) -> None:
        self.fill = fill

    def __call__(
        self,
        image: Image.Image,
    ) -> Image.Image:
        width, height = image.size

        square_size = max(
            width,
            height,
        )

        horizontal_padding = (
            square_size - width
        )

        vertical_padding = (
            square_size - height
        )

        left = horizontal_padding // 2
        right = horizontal_padding - left

        top = vertical_padding // 2
        bottom = vertical_padding - top

        return ImageOps.expand(
            image,
            border=(
                left,
                top,
                right,
                bottom,
            ),
            fill=self.fill,
        )


# ============================================================
# TRANSFORM MASING-MASING MODEL
# Harus sama dengan transform validation saat training.
# ============================================================

def get_b0_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                (224, 224),
                interpolation=(
                    InterpolationMode.BICUBIC
                ),
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


def get_convnext_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                256,
                interpolation=(
                    InterpolationMode.BICUBIC
                ),
            ),
            transforms.CenterCrop(
                (224, 224),
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


def get_b2_transform():
    return transforms.Compose(
        [
            PadToSquare(),
            transforms.Resize(
                (260, 260),
                interpolation=(
                    InterpolationMode.BICUBIC
                ),
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


# ============================================================
# MODEL FACTORY
# ============================================================

def create_b0_model():
    return timm.create_model(
        "efficientnet_b0",
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_rate=0.20,
    )


def create_convnext_model():
    return timm.create_model(
        "convnext_tiny",
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_path_rate=0.10,
    )


def create_b2_model():
    return timm.create_model(
        "efficientnet_b2",
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_rate=0.25,
        drop_path_rate=0.10,
    )


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(
    model_factory: Callable,
    checkpoint_path: Path,
    device: torch.device,
    display_name: str,
):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan:\n"
            f"{checkpoint_path}"
        )

    model = model_factory()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    print(f"\n{display_name}")
    print(
        f"- Best epoch : "
        f"{checkpoint.get('epoch')}"
    )
    print(
        f"- Macro F1   : "
        f"{checkpoint.get('val_macro_f1'):.6f}"
    )

    return model


# ============================================================
# DATALOADER
# ============================================================

def build_loader(
    validation_df: pd.DataFrame,
    transform,
    batch_size: int,
    device: torch.device,
) -> DataLoader:
    dataset = WasteValidationDataset(
        dataframe=validation_df,
        transform=transform,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=(
            NUM_WORKERS > 0
        ),
    )


# ============================================================
# INFERENCE
# ============================================================

@torch.inference_mode()
def predict_probabilities(
    model,
    loader: DataLoader,
    device: torch.device,
    model_name: str,
    total_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities_array = np.zeros(
        (total_samples, NUM_CLASSES),
        dtype=np.float32,
    )

    labels_array = np.zeros(
        total_samples,
        dtype=np.int64,
    )

    progress_bar = tqdm(
        loader,
        desc=f"Inference {model_name}",
        unit="batch",
    )

    for images, labels, indices in progress_bar:
        images = images.to(
            device,
            non_blocking=True,
        )

        with torch.amp.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            logits = model(images)

        probabilities = torch.softmax(
            logits.float(),
            dim=1,
        )

        indices_numpy = indices.numpy()

        probabilities_array[
            indices_numpy
        ] = probabilities.cpu().numpy()

        labels_array[
            indices_numpy
        ] = labels.numpy()

    return (
        probabilities_array,
        labels_array,
    )


# ============================================================
# CACHE
# ============================================================

def load_probability_cache(
    probability_path: Path,
    label_path: Path,
    expected_labels: np.ndarray,
) -> np.ndarray | None:
    if FORCE_RECOMPUTE:
        return None

    if (
        not probability_path.exists()
        or not label_path.exists()
    ):
        return None

    probabilities = np.load(
        probability_path
    )

    cached_labels = np.load(
        label_path
    )

    expected_shape = (
        len(expected_labels),
        NUM_CLASSES,
    )

    if probabilities.shape != expected_shape:
        print(
            f"Cache tidak valid: "
            f"{probability_path.name}"
        )
        return None

    if not np.array_equal(
        cached_labels,
        expected_labels,
    ):
        print(
            f"Urutan label cache berbeda: "
            f"{probability_path.name}"
        )
        return None

    print(
        f"✅ Menggunakan cache: "
        f"{probability_path}"
    )

    return probabilities


def save_probability_cache(
    probabilities: np.ndarray,
    labels: np.ndarray,
    probability_path: Path,
    label_path: Path,
) -> None:
    probability_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        probability_path,
        probabilities,
    )

    np.save(
        label_path,
        labels,
    )


# ============================================================
# METRIK
# ============================================================

def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    predictions = probabilities.argmax(
        axis=1
    )

    accuracy = accuracy_score(
        labels,
        predictions,
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )

    per_class_f1 = f1_score(
        labels,
        predictions,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "f1_recyclable": per_class_f1[0],
        "f1_electronic": per_class_f1[1],
        "f1_organic": per_class_f1[2],
        "predictions": predictions,
    }


# ============================================================
# PENCARIAN ENSEMBLE DUA MODEL
# ============================================================

def search_pairwise_weights(
    labels: np.ndarray,
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    name_a: str,
    name_b: str,
) -> pd.DataFrame:
    records: list[dict] = []

    for integer_weight in range(101):
        weight_a = integer_weight / 100
        weight_b = 1.0 - weight_a

        ensemble_probabilities = (
            weight_a * probabilities_a
            + weight_b * probabilities_b
        )

        metrics = calculate_metrics(
            labels,
            ensemble_probabilities,
        )

        records.append(
            {
                "model_a": name_a,
                "model_b": name_b,
                "weight_a": weight_a,
                "weight_b": weight_b,
                "accuracy": metrics[
                    "accuracy"
                ],
                "macro_f1": metrics[
                    "macro_f1"
                ],
                "f1_recyclable": metrics[
                    "f1_recyclable"
                ],
                "f1_electronic": metrics[
                    "f1_electronic"
                ],
                "f1_organic": metrics[
                    "f1_organic"
                ],
            }
        )

    return (
        pd.DataFrame(records)
        .sort_values(
            by=[
                "macro_f1",
                "accuracy",
            ],
            ascending=False,
        )
        .reset_index(drop=True)
    )


# ============================================================
# PENCARIAN ENSEMBLE TIGA MODEL
# Interval bobot 0.01, jumlah bobot selalu tepat 1.
# ============================================================

def search_three_model_weights(
    labels: np.ndarray,
    b0_probabilities: np.ndarray,
    convnext_probabilities: np.ndarray,
    b2_probabilities: np.ndarray,
) -> pd.DataFrame:
    records: list[dict] = []

    total_combinations = (
        (101 * 102) // 2
    )

    progress_bar = tqdm(
        total=total_combinations,
        desc="Mencari bobot 3 model",
        unit="kombinasi",
    )

    for b0_integer in range(101):
        remaining = 100 - b0_integer

        for convnext_integer in range(
            remaining + 1
        ):
            b2_integer = (
                100
                - b0_integer
                - convnext_integer
            )

            b0_weight = (
                b0_integer / 100
            )

            convnext_weight = (
                convnext_integer / 100
            )

            b2_weight = (
                b2_integer / 100
            )

            ensemble_probabilities = (
                b0_weight
                * b0_probabilities
                + convnext_weight
                * convnext_probabilities
                + b2_weight
                * b2_probabilities
            )

            metrics = calculate_metrics(
                labels,
                ensemble_probabilities,
            )

            records.append(
                {
                    "b0_weight": b0_weight,
                    "convnext_weight": (
                        convnext_weight
                    ),
                    "b2_weight": b2_weight,
                    "accuracy": metrics[
                        "accuracy"
                    ],
                    "macro_f1": metrics[
                        "macro_f1"
                    ],
                    "f1_recyclable": metrics[
                        "f1_recyclable"
                    ],
                    "f1_electronic": metrics[
                        "f1_electronic"
                    ],
                    "f1_organic": metrics[
                        "f1_organic"
                    ],
                }
            )

            progress_bar.update(1)

    progress_bar.close()

    return (
        pd.DataFrame(records)
        .sort_values(
            by=[
                "macro_f1",
                "accuracy",
            ],
            ascending=False,
        )
        .reset_index(drop=True)
    )


# ============================================================
# INFERENCE ATAU CACHE
# ============================================================

def get_or_create_probabilities(
    *,
    display_name: str,
    model_factory: Callable,
    checkpoint_path: Path,
    transform,
    batch_size: int,
    validation_df: pd.DataFrame,
    device: torch.device,
    expected_labels: np.ndarray,
    probability_cache: Path,
    label_cache: Path,
) -> np.ndarray:
    cached = load_probability_cache(
        probability_path=probability_cache,
        label_path=label_cache,
        expected_labels=expected_labels,
    )

    if cached is not None:
        return cached

    loader = build_loader(
        validation_df=validation_df,
        transform=transform,
        batch_size=batch_size,
        device=device,
    )

    model = load_model(
        model_factory=model_factory,
        checkpoint_path=checkpoint_path,
        device=device,
        display_name=display_name,
    )

    probabilities, labels = (
        predict_probabilities(
            model=model,
            loader=loader,
            device=device,
            model_name=display_name,
            total_samples=len(
                validation_df
            ),
        )
    )

    if not np.array_equal(
        labels,
        expected_labels,
    ):
        raise RuntimeError(
            f"Urutan label {display_name} "
            "tidak sesuai."
        )

    save_probability_cache(
        probabilities=probabilities,
        labels=labels,
        probability_path=(
            probability_cache
        ),
        label_path=label_cache,
    )

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return probabilities


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    print("=" * 82)
    print("EVALUASI ENSEMBLE TIGA MODEL — FOLD 0")
    print("=" * 82)

    if not FOLDS_FILE.exists():
        raise FileNotFoundError(
            f"File fold tidak ditemukan:\n"
            f"{FOLDS_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device : {device}")

    if device.type == "cuda":
        print(
            f"GPU    : "
            f"{torch.cuda.get_device_name(0)}"
        )

    dataframe = pd.read_csv(
        FOLDS_FILE
    )

    validation_df = dataframe[
        dataframe["fold"] == FOLD
    ].copy()

    validation_df = (
        validation_df
        .reset_index(drop=True)
    )

    expected_labels = (
        validation_df["label_id"]
        .astype(int)
        .to_numpy()
    )

    print(
        f"Validation images: "
        f"{len(validation_df):,}"
    )

    # ========================================================
    # CACHE B0 DAN CONVNEXT DARI EKSPERIMEN SEBELUMNYA
    # ========================================================

    previous_labels_cache = (
        PREVIOUS_ENSEMBLE_DIR
        / "labels.npy"
    )

    b0_probabilities = (
        get_or_create_probabilities(
            display_name=(
                "EfficientNet-B0"
            ),
            model_factory=(
                create_b0_model
            ),
            checkpoint_path=(
                EFFICIENTNET_B0_CHECKPOINT
            ),
            transform=(
                get_b0_transform()
            ),
            batch_size=BATCH_SIZE_B0,
            validation_df=validation_df,
            device=device,
            expected_labels=(
                expected_labels
            ),
            probability_cache=(
                PREVIOUS_ENSEMBLE_DIR
                / "efficientnet_probabilities.npy"
            ),
            label_cache=(
                previous_labels_cache
            ),
        )
    )

    convnext_probabilities = (
        get_or_create_probabilities(
            display_name=(
                "ConvNeXt-Tiny"
            ),
            model_factory=(
                create_convnext_model
            ),
            checkpoint_path=(
                CONVNEXT_CHECKPOINT
            ),
            transform=(
                get_convnext_transform()
            ),
            batch_size=(
                BATCH_SIZE_CONVNEXT
            ),
            validation_df=validation_df,
            device=device,
            expected_labels=(
                expected_labels
            ),
            probability_cache=(
                PREVIOUS_ENSEMBLE_DIR
                / "convnext_probabilities.npy"
            ),
            label_cache=(
                previous_labels_cache
            ),
        )
    )

    # ========================================================
    # PROBABILITAS B2
    # ========================================================

    b2_probabilities = (
        get_or_create_probabilities(
            display_name=(
                "EfficientNet-B2"
            ),
            model_factory=(
                create_b2_model
            ),
            checkpoint_path=(
                EFFICIENTNET_B2_CHECKPOINT
            ),
            transform=(
                get_b2_transform()
            ),
            batch_size=BATCH_SIZE_B2,
            validation_df=validation_df,
            device=device,
            expected_labels=(
                expected_labels
            ),
            probability_cache=(
                OUTPUT_DIR
                / "b2_probabilities.npy"
            ),
            label_cache=(
                OUTPUT_DIR
                / "labels.npy"
            ),
        )
    )

    # ========================================================
    # MODEL TUNGGAL
    # ========================================================

    model_probabilities = {
        "EfficientNet-B0": (
            b0_probabilities
        ),
        "ConvNeXt-Tiny": (
            convnext_probabilities
        ),
        "EfficientNet-B2": (
            b2_probabilities
        ),
    }

    single_model_records = []

    print("\n" + "=" * 82)
    print("HASIL MODEL TUNGGAL")
    print("=" * 82)

    for model_name, probabilities in (
        model_probabilities.items()
    ):
        metrics = calculate_metrics(
            expected_labels,
            probabilities,
        )

        single_model_records.append(
            {
                "model": model_name,
                "accuracy": metrics[
                    "accuracy"
                ],
                "macro_f1": metrics[
                    "macro_f1"
                ],
                "f1_recyclable": metrics[
                    "f1_recyclable"
                ],
                "f1_electronic": metrics[
                    "f1_electronic"
                ],
                "f1_organic": metrics[
                    "f1_organic"
                ],
            }
        )

        print(f"\n{model_name}")
        print(
            f"- Accuracy : "
            f"{metrics['accuracy']:.6f}"
        )
        print(
            f"- Macro F1 : "
            f"{metrics['macro_f1']:.6f}"
        )

    single_models_df = (
        pd.DataFrame(
            single_model_records
        )
        .sort_values(
            "macro_f1",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    single_models_df.to_csv(
        OUTPUT_DIR
        / "single_model_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # PAIRWISE ENSEMBLE
    # ========================================================

    print("\nMencari ensemble dua model...")

    pair_b0_convnext = (
        search_pairwise_weights(
            labels=expected_labels,
            probabilities_a=(
                b0_probabilities
            ),
            probabilities_b=(
                convnext_probabilities
            ),
            name_a="B0",
            name_b="ConvNeXt",
        )
    )

    pair_b0_b2 = (
        search_pairwise_weights(
            labels=expected_labels,
            probabilities_a=(
                b0_probabilities
            ),
            probabilities_b=(
                b2_probabilities
            ),
            name_a="B0",
            name_b="B2",
        )
    )

    pair_convnext_b2 = (
        search_pairwise_weights(
            labels=expected_labels,
            probabilities_a=(
                convnext_probabilities
            ),
            probabilities_b=(
                b2_probabilities
            ),
            name_a="ConvNeXt",
            name_b="B2",
        )
    )

    pair_results_df = (
        pd.concat(
            [
                pair_b0_convnext,
                pair_b0_b2,
                pair_convnext_b2,
            ],
            ignore_index=True,
        )
        .sort_values(
            by=[
                "macro_f1",
                "accuracy",
            ],
            ascending=False,
        )
        .reset_index(drop=True)
    )

    pair_results_df.to_csv(
        OUTPUT_DIR
        / "pairwise_weight_search.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # THREE-MODEL ENSEMBLE
    # ========================================================

    print("\nMencari ensemble tiga model...")

    three_model_results_df = (
        search_three_model_weights(
            labels=expected_labels,
            b0_probabilities=(
                b0_probabilities
            ),
            convnext_probabilities=(
                convnext_probabilities
            ),
            b2_probabilities=(
                b2_probabilities
            ),
        )
    )

    three_model_results_df.to_csv(
        OUTPUT_DIR
        / "three_model_weight_search.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_three_row = (
        three_model_results_df.iloc[0]
    )

    best_b0_weight = float(
        best_three_row[
            "b0_weight"
        ]
    )

    best_convnext_weight = float(
        best_three_row[
            "convnext_weight"
        ]
    )

    best_b2_weight = float(
        best_three_row[
            "b2_weight"
        ]
    )

    best_probabilities = (
        best_b0_weight
        * b0_probabilities
        + best_convnext_weight
        * convnext_probabilities
        + best_b2_weight
        * b2_probabilities
    )

    best_metrics = calculate_metrics(
        expected_labels,
        best_probabilities,
    )

    best_predictions = (
        best_metrics["predictions"]
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    best_confusion_matrix = (
        confusion_matrix(
            expected_labels,
            best_predictions,
            labels=[0, 1, 2],
        )
    )

    confusion_df = pd.DataFrame(
        best_confusion_matrix,
        index=[
            f"True_{name}"
            for name in CLASS_NAMES
        ],
        columns=[
            f"Pred_{name}"
            for name in CLASS_NAMES
        ],
    )

    confusion_df.to_csv(
        OUTPUT_DIR
        / "best_three_model_confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    # ========================================================
    # PERBANDINGAN PREDIKSI
    # ========================================================

    comparison_df = validation_df[
        [
            "relative_path",
            "absolute_path",
            "filename",
            "class",
            "label_id",
        ]
    ].copy()

    comparison_df[
        "b0_prediction"
    ] = b0_probabilities.argmax(
        axis=1
    )

    comparison_df[
        "convnext_prediction"
    ] = convnext_probabilities.argmax(
        axis=1
    )

    comparison_df[
        "b2_prediction"
    ] = b2_probabilities.argmax(
        axis=1
    )

    comparison_df[
        "ensemble_prediction"
    ] = best_predictions

    comparison_df[
        "ensemble_correct"
    ] = (
        best_predictions
        == expected_labels
    )

    comparison_df[
        "all_models_agree"
    ] = (
        (
            comparison_df[
                "b0_prediction"
            ]
            == comparison_df[
                "convnext_prediction"
            ]
        )
        & (
            comparison_df[
                "b0_prediction"
            ]
            == comparison_df[
                "b2_prediction"
            ]
        )
    )

    for class_id, class_name in enumerate(
        [
            "recyclable",
            "electronic",
            "organic",
        ]
    ):
        comparison_df[
            f"b0_prob_{class_name}"
        ] = b0_probabilities[
            :,
            class_id,
        ]

        comparison_df[
            f"convnext_prob_{class_name}"
        ] = convnext_probabilities[
            :,
            class_id,
        ]

        comparison_df[
            f"b2_prob_{class_name}"
        ] = b2_probabilities[
            :,
            class_id,
        ]

        comparison_df[
            f"ensemble_prob_{class_name}"
        ] = best_probabilities[
            :,
            class_id,
        ]

    comparison_df.to_csv(
        OUTPUT_DIR
        / "three_model_prediction_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    comparison_df[
        ~comparison_df["all_models_agree"]
    ].to_csv(
        OUTPUT_DIR
        / "three_model_disagreements.csv",
        index=False,
        encoding="utf-8-sig",
    )

    comparison_df[
        ~comparison_df["ensemble_correct"]
    ].to_csv(
        OUTPUT_DIR
        / "best_ensemble_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )

    np.save(
        OUTPUT_DIR
        / "best_ensemble_probabilities.npy",
        best_probabilities,
    )

    # ========================================================
    # RINGKASAN
    # ========================================================

    best_pair_row = (
        pair_results_df.iloc[0]
    )

    print("\n" + "=" * 82)
    print("ENSEMBLE DUA MODEL TERBAIK")
    print("=" * 82)

    print(
        f"Model A  : "
        f"{best_pair_row['model_a']}"
    )

    print(
        f"Model B  : "
        f"{best_pair_row['model_b']}"
    )

    print(
        f"Bobot A  : "
        f"{best_pair_row['weight_a']:.2f}"
    )

    print(
        f"Bobot B  : "
        f"{best_pair_row['weight_b']:.2f}"
    )

    print(
        f"Accuracy : "
        f"{best_pair_row['accuracy']:.6f}"
    )

    print(
        f"Macro F1 : "
        f"{best_pair_row['macro_f1']:.6f}"
    )

    print("\n" + "=" * 82)
    print("ENSEMBLE TIGA MODEL TERBAIK")
    print("=" * 82)

    print(
        f"Bobot EfficientNet-B0 : "
        f"{best_b0_weight:.2f}"
    )

    print(
        f"Bobot ConvNeXt-Tiny   : "
        f"{best_convnext_weight:.2f}"
    )

    print(
        f"Bobot EfficientNet-B2 : "
        f"{best_b2_weight:.2f}"
    )

    print(
        f"Accuracy              : "
        f"{best_metrics['accuracy']:.6f}"
    )

    print(
        f"Macro F1              : "
        f"{best_metrics['macro_f1']:.6f}"
    )

    print("\nF1 per kelas:")

    print(
        f"- Recyclable : "
        f"{best_metrics['f1_recyclable']:.6f}"
    )

    print(
        f"- Electronic : "
        f"{best_metrics['f1_electronic']:.6f}"
    )

    print(
        f"- Organic    : "
        f"{best_metrics['f1_organic']:.6f}"
    )

    print("\nConfusion matrix:")
    print(confusion_df.to_string())

    total_errors = int(
        (
            best_predictions
            != expected_labels
        ).sum()
    )

    print(
        f"\nJumlah salah ensemble: "
        f"{total_errors:,}"
    )

    print("\n10 konfigurasi tiga model terbaik:")

    print(
        three_model_results_df
        .head(10)
        .to_string(index=False)
    )

    print("\nHasil tersimpan di:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()