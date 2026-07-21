from __future__ import annotations

from pathlib import Path

import pandas as pd
import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, Dataset


# ============================================================
# KONFIGURASI
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")
FOLDS_FILE = PROJECT_DIR / "splits" / "train_folds.csv"

MODEL_NAME = "efficientnet_b0"
NUM_CLASSES = 3
BATCH_SIZE = 8
NUM_WORKERS = 0  # Aman untuk sanity check di Windows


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

        return image, label, str(image_path)


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    print("=" * 72)
    print("SANITY CHECK BASELINE BDC SATRIA DATA 2026")
    print("=" * 72)

    if not FOLDS_FILE.exists():
        raise FileNotFoundError(
            f"CSV fold tidak ditemukan:\n{FOLDS_FILE}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device      : {device}")
    print(f"PyTorch     : {torch.__version__}")
    print(f"CUDA build  : {torch.version.cuda}")

    if device.type == "cuda":
        print(f"GPU         : {torch.cuda.get_device_name(0)}")
        print(
            "VRAM total  : "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    print("\nMembaca train_folds.csv...")

    dataframe = pd.read_csv(FOLDS_FILE)

    # Fold 0 digunakan sebagai validation awal
    train_df = dataframe[dataframe["fold"] != 0].copy()
    valid_df = dataframe[dataframe["fold"] == 0].copy()

    print(f"Train fold 0 : {len(train_df):,}")
    print(f"Valid fold 0 : {len(valid_df):,}")

    print("\nMemuat EfficientNet-B0 pretrained...")

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=NUM_CLASSES,
    )

    model = model.to(device)
    model.eval()

    data_config = resolve_model_data_config(model)

    transform = create_transform(
        **data_config,
        is_training=False,
    )

    dataset = WasteDataset(
        dataframe=valid_df,
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    print("\nMengambil satu batch gambar...")

    images, labels, paths = next(iter(loader))

    print(f"Shape gambar : {tuple(images.shape)}")
    print(f"Shape label  : {tuple(labels.shape)}")
    print(f"Label batch  : {labels.tolist()}")

    images = images.to(
        device,
        non_blocking=True,
    )

    labels = labels.to(
        device,
        non_blocking=True,
    )

    print("\nMenjalankan forward pass dengan AMP...")

    with torch.inference_mode():
        with torch.amp.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            logits = model(images)

    probabilities = torch.softmax(
        logits.float(),
        dim=1,
    )

    predictions = probabilities.argmax(dim=1)

    print(f"Shape output : {tuple(logits.shape)}")
    print(f"Prediksi     : {predictions.cpu().tolist()}")

    print("\nProbabilitas tiga gambar pertama:")

    for index in range(min(3, len(paths))):
        print(f"\n{Path(paths[index]).name}")
        print(
            f"Label asli  : {labels[index].item()}\n"
            f"Prediksi    : {predictions[index].item()}\n"
            f"Probabilitas: "
            f"{probabilities[index].cpu().tolist()}"
        )

    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        peak = torch.cuda.max_memory_allocated() / 1024**2

        print("\nPenggunaan VRAM:")
        print(f"- Allocated : {allocated:.2f} MB")
        print(f"- Reserved  : {reserved:.2f} MB")
        print(f"- Peak      : {peak:.2f} MB")

    print("\n" + "=" * 72)
    print("✅ SANITY CHECK BERHASIL")
    print("=" * 72)
    print("Pipeline gambar, fold, model, CUDA, dan AMP berjalan.")


if __name__ == "__main__":
    main()