from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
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
# KONFIGURASI
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

FOLDS_FILE = PROJECT_DIR / "splits" / "train_folds.csv"

EFFICIENTNET_CHECKPOINT = (
    PROJECT_DIR
    / "models"
    / "best_efficientnet_b0_fold0.pth"
)

CONVNEXT_CHECKPOINT = (
    PROJECT_DIR
    / "models"
    / "best_convnext_tiny_fold0.pth"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "ensemble_fold0"
)

FOLD = 0
NUM_CLASSES = 3
NUM_WORKERS = 2

EFFICIENTNET_BATCH_SIZE = 16
CONVNEXT_BATCH_SIZE = 4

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
# DATASET
# ============================================================

class WasteValidationDataset(Dataset):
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

        return (
            image,
            label,
            index,
        )


# ============================================================
# TRANSFORM EFFICIENTNET
# Harus sama dengan validation saat training EfficientNet
# ============================================================

def get_efficientnet_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                (224, 224),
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
# TRANSFORM CONVNEXT
# Harus sama dengan validation saat training ConvNeXt
# ============================================================

def get_convnext_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                256,
                interpolation=InterpolationMode.BICUBIC,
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


# ============================================================
# LOAD MODEL
# ============================================================

def load_efficientnet(
    checkpoint_path: Path,
    device: torch.device,
):
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_rate=0.2,
    )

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

    print("\nEfficientNet-B0:")
    print(
        f"- Best epoch    : "
        f"{checkpoint.get('epoch')}"
    )
    print(
        f"- Checkpoint F1 : "
        f"{checkpoint.get('val_macro_f1'):.6f}"
    )

    return model


def load_convnext(
    checkpoint_path: Path,
    device: torch.device,
):
    model = timm.create_model(
        "convnext_tiny",
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_path_rate=0.10,
    )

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

    print("\nConvNeXt-Tiny:")
    print(
        f"- Best epoch    : "
        f"{checkpoint.get('epoch')}"
    )
    print(
        f"- Checkpoint F1 : "
        f"{checkpoint.get('val_macro_f1'):.6f}"
    )

    return model


# ============================================================
# INFERENCE
# ============================================================

@torch.inference_mode()
def predict_probabilities(
    model,
    loader,
    device: torch.device,
    model_label: str,
    total_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()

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
        desc=f"Inference {model_label}",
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

    return probabilities_array, labels_array


# ============================================================
# HITUNG METRIK
# ============================================================

def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    predictions = probabilities.argmax(axis=1)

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
# CARI BOBOT ENSEMBLE TERBAIK
# ============================================================

def search_best_weight(
    labels: np.ndarray,
    efficientnet_probabilities: np.ndarray,
    convnext_probabilities: np.ndarray,
) -> pd.DataFrame:
    records: list[dict] = []

    # Alpha = bobot EfficientNet
    # 1 - alpha = bobot ConvNeXt
    for alpha in np.linspace(
        0.0,
        1.0,
        101,
    ):
        ensemble_probabilities = (
            alpha
            * efficientnet_probabilities
            + (1.0 - alpha)
            * convnext_probabilities
        )

        metrics = calculate_metrics(
            labels,
            ensemble_probabilities,
        )

        records.append(
            {
                "efficientnet_weight": alpha,
                "convnext_weight": 1.0 - alpha,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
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

    results_df = pd.DataFrame(records)

    results_df = results_df.sort_values(
        by=[
            "macro_f1",
            "accuracy",
        ],
        ascending=False,
    ).reset_index(drop=True)

    return results_df


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    print("=" * 80)
    print("EVALUASI ENSEMBLE FOLD 0")
    print("EFFICIENTNET-B0 + CONVNEXT-TINY")
    print("=" * 80)

    required_files = [
        FOLDS_FILE,
        EFFICIENTNET_CHECKPOINT,
        CONVNEXT_CHECKPOINT,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"File tidak ditemukan:\n{file_path}"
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

    print("\nMembaca validation Fold 0...")

    dataframe = pd.read_csv(
        FOLDS_FILE,
    )

    validation_df = dataframe[
        dataframe["fold"] == FOLD
    ].copy()

    validation_df = validation_df.reset_index(
        drop=True
    )

    total_samples = len(validation_df)

    print(
        f"Jumlah validation: "
        f"{total_samples:,}"
    )

    # ========================================================
    # DATA LOADER EFFICIENTNET
    # ========================================================

    efficientnet_dataset = WasteValidationDataset(
        dataframe=validation_df,
        transform=get_efficientnet_transform(),
    )

    efficientnet_loader = DataLoader(
        efficientnet_dataset,
        batch_size=EFFICIENTNET_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )

    # ========================================================
    # DATA LOADER CONVNEXT
    # ========================================================

    convnext_dataset = WasteValidationDataset(
        dataframe=validation_df,
        transform=get_convnext_transform(),
    )

    convnext_loader = DataLoader(
        convnext_dataset,
        batch_size=CONVNEXT_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )

    # ========================================================
    # LOAD DAN INFERENCE EFFICIENTNET
    # ========================================================

    efficientnet_model = load_efficientnet(
        EFFICIENTNET_CHECKPOINT,
        device,
    )

    (
        efficientnet_probabilities,
        efficientnet_labels,
    ) = predict_probabilities(
        model=efficientnet_model,
        loader=efficientnet_loader,
        device=device,
        model_label="EfficientNet",
        total_samples=total_samples,
    )

    # Lepaskan model dari GPU sebelum memuat ConvNeXt
    del efficientnet_model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ========================================================
    # LOAD DAN INFERENCE CONVNEXT
    # ========================================================

    convnext_model = load_convnext(
        CONVNEXT_CHECKPOINT,
        device,
    )

    (
        convnext_probabilities,
        convnext_labels,
    ) = predict_probabilities(
        model=convnext_model,
        loader=convnext_loader,
        device=device,
        model_label="ConvNeXt",
        total_samples=total_samples,
    )

    del convnext_model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ========================================================
    # VALIDASI URUTAN LABEL
    # ========================================================

    if not np.array_equal(
        efficientnet_labels,
        convnext_labels,
    ):
        raise RuntimeError(
            "Urutan label EfficientNet dan ConvNeXt berbeda."
        )

    labels = efficientnet_labels

    # ========================================================
    # METRIK MODEL TUNGGAL
    # ========================================================

    efficientnet_metrics = calculate_metrics(
        labels,
        efficientnet_probabilities,
    )

    convnext_metrics = calculate_metrics(
        labels,
        convnext_probabilities,
    )

    print("\n" + "=" * 80)
    print("HASIL MODEL TUNGGAL")
    print("=" * 80)

    print("\nEfficientNet-B0")
    print(
        f"Accuracy : "
        f"{efficientnet_metrics['accuracy']:.6f}"
    )
    print(
        f"Macro F1 : "
        f"{efficientnet_metrics['macro_f1']:.6f}"
    )

    print("\nConvNeXt-Tiny")
    print(
        f"Accuracy : "
        f"{convnext_metrics['accuracy']:.6f}"
    )
    print(
        f"Macro F1 : "
        f"{convnext_metrics['macro_f1']:.6f}"
    )

    # ========================================================
    # SWEEP BOBOT
    # ========================================================

    print("\nMencari bobot ensemble terbaik...")

    weight_results_df = search_best_weight(
        labels=labels,
        efficientnet_probabilities=(
            efficientnet_probabilities
        ),
        convnext_probabilities=(
            convnext_probabilities
        ),
    )

    best_row = weight_results_df.iloc[0]

    best_efficientnet_weight = float(
        best_row["efficientnet_weight"]
    )

    best_convnext_weight = float(
        best_row["convnext_weight"]
    )

    best_probabilities = (
        best_efficientnet_weight
        * efficientnet_probabilities
        + best_convnext_weight
        * convnext_probabilities
    )

    best_metrics = calculate_metrics(
        labels,
        best_probabilities,
    )

    best_predictions = best_metrics[
        "predictions"
    ]

    # ========================================================
    # PERBANDINGAN KESALAHAN MODEL
    # ========================================================

    efficientnet_predictions = (
        efficientnet_metrics["predictions"]
    )

    convnext_predictions = (
        convnext_metrics["predictions"]
    )

    efficientnet_correct = (
        efficientnet_predictions == labels
    )

    convnext_correct = (
        convnext_predictions == labels
    )

    disagreement_mask = (
        efficientnet_predictions
        != convnext_predictions
    )

    comparison_df = validation_df[
        [
            "relative_path",
            "absolute_path",
            "filename",
            "class",
            "label_id",
        ]
    ].copy()

    comparison_df["true_label"] = labels

    comparison_df[
        "efficientnet_prediction"
    ] = efficientnet_predictions

    comparison_df[
        "convnext_prediction"
    ] = convnext_predictions

    comparison_df[
        "ensemble_prediction"
    ] = best_predictions

    comparison_df[
        "efficientnet_correct"
    ] = efficientnet_correct

    comparison_df[
        "convnext_correct"
    ] = convnext_correct

    comparison_df[
        "ensemble_correct"
    ] = best_predictions == labels

    comparison_df[
        "models_disagree"
    ] = disagreement_mask

    for class_id, class_name in enumerate(
        [
            "recyclable",
            "electronic",
            "organic",
        ]
    ):
        comparison_df[
            f"efficientnet_prob_{class_name}"
        ] = efficientnet_probabilities[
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
            f"ensemble_prob_{class_name}"
        ] = best_probabilities[
            :,
            class_id,
        ]

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    best_confusion_matrix = confusion_matrix(
        labels,
        best_predictions,
        labels=[0, 1, 2],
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

    # ========================================================
    # SIMPAN HASIL
    # ========================================================

    weight_results_df.to_csv(
        OUTPUT_DIR
        / "ensemble_weight_search.csv",
        index=False,
        encoding="utf-8-sig",
    )

    comparison_df.to_csv(
        OUTPUT_DIR
        / "model_prediction_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    comparison_df[
        comparison_df["models_disagree"]
    ].to_csv(
        OUTPUT_DIR
        / "model_disagreements.csv",
        index=False,
        encoding="utf-8-sig",
    )

    confusion_df.to_csv(
        OUTPUT_DIR
        / "best_ensemble_confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    np.save(
        OUTPUT_DIR
        / "efficientnet_probabilities.npy",
        efficientnet_probabilities,
    )

    np.save(
        OUTPUT_DIR
        / "convnext_probabilities.npy",
        convnext_probabilities,
    )

    np.save(
        OUTPUT_DIR
        / "labels.npy",
        labels,
    )

    # ========================================================
    # RINGKASAN
    # ========================================================

    efficientnet_only_correct = int(
        (
            efficientnet_correct
            & ~convnext_correct
        ).sum()
    )

    convnext_only_correct = int(
        (
            convnext_correct
            & ~efficientnet_correct
        ).sum()
    )

    both_wrong = int(
        (
            ~efficientnet_correct
            & ~convnext_correct
        ).sum()
    )

    print("\n" + "=" * 80)
    print("HASIL ENSEMBLE TERBAIK")
    print("=" * 80)

    print(
        f"Bobot EfficientNet : "
        f"{best_efficientnet_weight:.2f}"
    )

    print(
        f"Bobot ConvNeXt     : "
        f"{best_convnext_weight:.2f}"
    )

    print(
        f"Accuracy ensemble  : "
        f"{best_metrics['accuracy']:.6f}"
    )

    print(
        f"Macro F1 ensemble  : "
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

    print("\nPerbandingan kesalahan:")

    print(
        f"- Model berbeda prediksi : "
        f"{int(disagreement_mask.sum()):,}"
    )

    print(
        f"- Hanya EfficientNet benar: "
        f"{efficientnet_only_correct:,}"
    )

    print(
        f"- Hanya ConvNeXt benar    : "
        f"{convnext_only_correct:,}"
    )

    print(
        f"- Keduanya salah          : "
        f"{both_wrong:,}"
    )

    print("\nConfusion matrix ensemble:")
    print(confusion_df.to_string())

    print("\n10 bobot terbaik:")
    print(
        weight_results_df.head(10).to_string(
            index=False
        )
    )

    print("\nHasil tersimpan di:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()