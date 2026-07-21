from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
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
CHECKPOINT_FILE = (
    PROJECT_DIR
    / "models"
    / "best_efficientnet_b0_fold0.pth"
)

OUTPUT_DIR = PROJECT_DIR / "reports" / "error_analysis_fold0"

MODEL_NAME = "efficientnet_b0"
FOLD = 0
NUM_CLASSES = 3

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 2

CLASS_NAMES = [
    "Recyclable",
    "Electronic",
    "Organic",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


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

        return image, label, str(image_path), index


def get_validation_transform():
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
# VISUALISASI CONFUSION MATRIX
# ============================================================

def save_confusion_matrix_plot(
    matrix: np.ndarray,
    filename: Path,
    title: str,
    values_format: str,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )

    display.plot(
        ax=axis,
        values_format=values_format,
    )

    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(
        filename,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


# ============================================================
# CONTACT SHEET GAMBAR SALAH
# ============================================================

def make_error_contact_sheet(
    dataframe: pd.DataFrame,
    output_path: Path,
    max_images: int = 40,
    columns: int = 5,
) -> None:
    if dataframe.empty:
        return

    selected = dataframe.head(max_images).copy()

    tile_width = 230
    tile_height = 270

    rows = int(np.ceil(len(selected) / columns))

    sheet = Image.new(
        "RGB",
        (
            columns * tile_width,
            rows * tile_height,
        ),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for position, (_, row) in enumerate(
        selected.iterrows()
    ):
        column = position % columns
        row_number = position // columns

        left = column * tile_width
        top = row_number * tile_height

        image_path = Path(row["absolute_path"])

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")

                thumbnail = ImageOps.contain(
                    image,
                    (210, 190),
                )

        except Exception:
            thumbnail = Image.new(
                "RGB",
                (210, 190),
                "white",
            )

        image_left = left + (
            tile_width - thumbnail.width
        ) // 2

        image_top = top + 5

        sheet.paste(
            thumbnail,
            (image_left, image_top),
        )

        text_top = top + 200

        true_name = CLASS_NAMES[
            int(row["true_label"])
        ]

        predicted_name = CLASS_NAMES[
            int(row["predicted_label"])
        ]

        lines = [
            image_path.name[:28],
            f"True : {true_name}",
            f"Pred : {predicted_name}",
            f"Conf : {row['confidence']:.4f}",
            f"Margin: {row['probability_margin']:.4f}",
        ]

        for line_number, text in enumerate(lines):
            draw.text(
                (
                    left + 8,
                    text_top + line_number * 13,
                ),
                text,
                fill="black",
            )

    sheet.save(output_path)


# ============================================================
# INFERENCE VALIDATION
# ============================================================

@torch.inference_mode()
def run_inference(
    model,
    loader,
    device,
    validation_df: pd.DataFrame,
) -> pd.DataFrame:
    model.eval()

    records: list[dict] = []

    progress_bar = tqdm(
        loader,
        desc="Inference validation",
        unit="batch",
    )

    for images, labels, paths, indices in progress_bar:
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
        ).cpu()

        predictions = probabilities.argmax(dim=1)

        sorted_probabilities, _ = probabilities.sort(
            dim=1,
            descending=True,
        )

        margins = (
            sorted_probabilities[:, 0]
            - sorted_probabilities[:, 1]
        )

        for batch_index in range(len(labels)):
            dataframe_index = int(indices[batch_index])

            source_row = validation_df.iloc[
                dataframe_index
            ]

            probability_values = probabilities[
                batch_index
            ].tolist()

            true_label = int(labels[batch_index])
            predicted_label = int(
                predictions[batch_index]
            )

            records.append(
                {
                    "absolute_path": paths[batch_index],
                    "relative_path": source_row[
                        "relative_path"
                    ],
                    "filename": source_row["filename"],
                    "true_label": true_label,
                    "true_class": CLASS_NAMES[true_label],
                    "predicted_label": predicted_label,
                    "predicted_class": CLASS_NAMES[
                        predicted_label
                    ],
                    "correct": true_label
                    == predicted_label,
                    "confidence": max(
                        probability_values
                    ),
                    "probability_margin": float(
                        margins[batch_index]
                    ),
                    "prob_recyclable": probability_values[0],
                    "prob_electronic": probability_values[1],
                    "prob_organic": probability_values[2],
                }
            )

    return pd.DataFrame(records)


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    print("=" * 78)
    print("ERROR ANALYSIS EFFICIENTNET-B0 FOLD 0")
    print("=" * 78)

    if not FOLDS_FILE.exists():
        raise FileNotFoundError(
            f"Fold CSV tidak ditemukan:\n{FOLDS_FILE}"
        )

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(
            "Checkpoint tidak ditemukan:\n"
            f"{CHECKPOINT_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device     : {device}")
    print(f"Checkpoint : {CHECKPOINT_FILE}")

    dataframe = pd.read_csv(FOLDS_FILE)

    validation_df = dataframe[
        dataframe["fold"] == FOLD
    ].copy()

    validation_df = validation_df.reset_index(drop=True)

    print(f"Validation : {len(validation_df):,} gambar")

    validation_dataset = WasteValidationDataset(
        dataframe=validation_df,
        transform=get_validation_transform(),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )

    print("\nMemuat model...")

    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_rate=0.2,
    )

    # Checkpoint ini dibuat sendiri oleh pipeline lokal.
    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    print(
        f"Best epoch checkpoint : "
        f"{checkpoint.get('epoch')}"
    )

    print(
        f"Macro F1 checkpoint   : "
        f"{checkpoint.get('val_macro_f1'):.6f}"
    )

    predictions_df = run_inference(
        model=model,
        loader=validation_loader,
        device=device,
        validation_df=validation_df,
    )

    true_labels = predictions_df[
        "true_label"
    ].to_numpy()

    predicted_labels = predictions_df[
        "predicted_label"
    ].to_numpy()

    macro_f1 = f1_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    )

    raw_matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=[0, 1, 2],
    )

    normalized_matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=[0, 1, 2],
        normalize="true",
    )

    report_dictionary = classification_report(
        true_labels,
        predicted_labels,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    report_df = (
        pd.DataFrame(report_dictionary)
        .transpose()
        .reset_index()
        .rename(columns={"index": "class"})
    )

    errors_df = predictions_df[
        ~predictions_df["correct"]
    ].copy()

    errors_df = errors_df.sort_values(
        by=[
            "confidence",
            "probability_margin",
        ],
        ascending=False,
    )

    uncertain_df = predictions_df.sort_values(
        by="probability_margin",
        ascending=True,
    ).head(100)

    confusion_pairs = (
        errors_df.groupby(
            [
                "true_class",
                "predicted_class",
            ]
        )
        .size()
        .reset_index(name="count")
        .sort_values(
            "count",
            ascending=False,
        )
    )

    # ========================================================
    # SIMPAN CSV
    # ========================================================

    predictions_df.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    errors_df.to_csv(
        OUTPUT_DIR / "misclassified_images.csv",
        index=False,
        encoding="utf-8-sig",
    )

    uncertain_df.to_csv(
        OUTPUT_DIR / "most_uncertain_images.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report_df.to_csv(
        OUTPUT_DIR / "classification_report.csv",
        index=False,
        encoding="utf-8-sig",
    )

    confusion_pairs.to_csv(
        OUTPUT_DIR / "confusion_pairs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        raw_matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix_counts.csv",
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        normalized_matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix_normalized.csv",
        encoding="utf-8-sig",
    )

    # ========================================================
    # SIMPAN GAMBAR
    # ========================================================

    save_confusion_matrix_plot(
        matrix=raw_matrix,
        filename=OUTPUT_DIR
        / "confusion_matrix_counts.png",
        title="Confusion Matrix — Counts",
        values_format="d",
    )

    save_confusion_matrix_plot(
        matrix=normalized_matrix,
        filename=OUTPUT_DIR
        / "confusion_matrix_normalized.png",
        title="Confusion Matrix — Normalized",
        values_format=".3f",
    )

    make_error_contact_sheet(
        dataframe=errors_df,
        output_path=OUTPUT_DIR
        / "top_high_confidence_errors.png",
        max_images=40,
    )

    make_error_contact_sheet(
        dataframe=uncertain_df,
        output_path=OUTPUT_DIR
        / "most_uncertain_images.png",
        max_images=40,
    )

    # ========================================================
    # RINGKASAN
    # ========================================================

    total_images = len(predictions_df)
    total_errors = len(errors_df)
    accuracy = 1 - total_errors / total_images

    print("\n" + "=" * 78)
    print("HASIL ERROR ANALYSIS")
    print("=" * 78)

    print(f"Validation images : {total_images:,}")
    print(f"Prediksi benar    : {total_images - total_errors:,}")
    print(f"Prediksi salah    : {total_errors:,}")
    print(f"Accuracy          : {accuracy:.6f}")
    print(f"Macro F1          : {macro_f1:.6f}")

    print("\nConfusion matrix:")
    print(
        pd.DataFrame(
            raw_matrix,
            index=[
                f"True {name}"
                for name in CLASS_NAMES
            ],
            columns=[
                f"Pred {name}"
                for name in CLASS_NAMES
            ],
        ).to_string()
    )

    print("\nPasangan kesalahan terbesar:")

    if confusion_pairs.empty:
        print("Tidak ada kesalahan.")
    else:
        print(
            confusion_pairs.head(10).to_string(
                index=False
            )
        )

    print("\nLaporan tersimpan di:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()