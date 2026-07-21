from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError
from tqdm import tqdm


# ============================================================
# KONFIGURASI
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

TRAIN_DIR = PROJECT_DIR / "data" / "train"
TEST_DIR = PROJECT_DIR / "data" / "test"
REPORT_DIR = PROJECT_DIR / "reports"

EXPECTED_TRAIN = 26_527
EXPECTED_TEST = 1_458

VALID_CLASSES = {
    "0_Recyclable",
    "1_Electronic",
    "2_Organic",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}

# Jangan menerima gambar JPEG yang terpotong diam-diam.
ImageFile.LOAD_TRUNCATED_IMAGES = False


# ============================================================
# FUNGSI BANTUAN
# ============================================================

def print_stage(number: int, title: str) -> None:
    print("\n" + "=" * 75)
    print(f"TAHAP {number}: {title}")
    print("=" * 75)


def get_image_files(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def calculate_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()

    with file_path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            hasher.update(chunk)

    return hasher.hexdigest()


def inspect_image(image_path: Path) -> dict:
    """
    Membuka gambar dua kali:
    1. verify() memeriksa struktur file.
    2. load() memastikan pixel benar-benar dapat dibaca.
    """

    with Image.open(image_path) as image:
        image.verify()

    with Image.open(image_path) as image:
        image.load()

        width, height = image.size
        image_format = image.format or "UNKNOWN"
        image_mode = image.mode

    return {
        "width": width,
        "height": height,
        "format": image_format,
        "mode": image_mode,
        "aspect_ratio": round(width / height, 5) if height else None,
    }


# ============================================================
# AUDIT TRAIN
# ============================================================

def audit_train() -> tuple[pd.DataFrame, pd.DataFrame]:
    print_stage(1, "AUDIT DATA TRAIN")

    train_files = get_image_files(TRAIN_DIR)

    print(f"Folder train : {TRAIN_DIR}")
    print(f"Jumlah file  : {len(train_files):,}")

    records: list[dict] = []
    invalid_records: list[dict] = []

    for image_path in tqdm(
        train_files,
        desc="Memeriksa train",
        unit="gambar",
    ):
        relative_path = image_path.relative_to(TRAIN_DIR)

        class_name = (
            relative_path.parts[0]
            if len(relative_path.parts) > 1
            else "UNKNOWN"
        )

        base_record = {
            "class": class_name,
            "filename": image_path.name,
            "relative_path": str(relative_path),
            "size_bytes": image_path.stat().st_size,
        }

        try:
            properties = inspect_image(image_path)
            file_hash = calculate_sha256(image_path)

            records.append(
                {
                    **base_record,
                    **properties,
                    "sha256": file_hash,
                    "status": "valid",
                    "error": "",
                }
            )

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            SyntaxError,
        ) as error:
            invalid_record = {
                **base_record,
                "width": None,
                "height": None,
                "format": None,
                "mode": None,
                "aspect_ratio": None,
                "sha256": None,
                "status": "invalid",
                "error": str(error),
            }

            records.append(invalid_record)
            invalid_records.append(invalid_record)

    train_df = pd.DataFrame(records)
    invalid_df = pd.DataFrame(invalid_records)

    return train_df, invalid_df


# ============================================================
# AUDIT DUPLIKAT TRAIN
# ============================================================

def find_exact_duplicates(train_df: pd.DataFrame) -> pd.DataFrame:
    print_stage(2, "MENCARI DUPLIKAT IDENTIK PADA TRAIN")

    valid_df = train_df[
        (train_df["status"] == "valid")
        & train_df["sha256"].notna()
    ].copy()

    hash_groups = defaultdict(list)

    for _, row in valid_df.iterrows():
        hash_groups[row["sha256"]].append(row)

    duplicate_rows: list[dict] = []
    group_number = 0

    for file_hash, rows in hash_groups.items():
        if len(rows) < 2:
            continue

        group_number += 1

        classes = sorted(
            {
                row["class"]
                for row in rows
            }
        )

        cross_class = len(classes) > 1

        for row in rows:
            duplicate_rows.append(
                {
                    "duplicate_group": group_number,
                    "sha256": file_hash,
                    "duplicate_count": len(rows),
                    "cross_class": cross_class,
                    "classes_in_group": " | ".join(classes),
                    "class": row["class"],
                    "relative_path": row["relative_path"],
                }
            )

    duplicates_df = pd.DataFrame(duplicate_rows)

    print(f"Grup duplikat ditemukan : {group_number:,}")

    if not duplicates_df.empty:
        cross_class_groups = duplicates_df.loc[
            duplicates_df["cross_class"],
            "duplicate_group",
        ].nunique()

        print(
            "Duplikat lintas kelas    : "
            f"{cross_class_groups:,} grup"
        )
    else:
        print("Duplikat lintas kelas    : 0 grup")

    return duplicates_df


# ============================================================
# CEK INTEGRITAS TEST
# ============================================================

def audit_test() -> tuple[pd.DataFrame, list[int], list[str]]:
    print_stage(3, "MEMERIKSA INTEGRITAS DATA TEST")

    test_files = get_image_files(TEST_DIR)

    print(f"Folder test : {TEST_DIR}")
    print(f"Jumlah file : {len(test_files):,}")

    records: list[dict] = []
    numeric_ids: set[int] = set()
    invalid_names: list[str] = []

    for image_path in tqdm(
        test_files,
        desc="Memeriksa test",
        unit="gambar",
    ):
        relative_path = image_path.relative_to(TEST_DIR)

        try:
            image_id = int(image_path.stem)
            numeric_ids.add(image_id)
            filename_status = "valid"
        except ValueError:
            image_id = None
            filename_status = "invalid"
            invalid_names.append(image_path.name)

        try:
            properties = inspect_image(image_path)
            image_status = "valid"
            error_message = ""

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            SyntaxError,
        ) as error:
            properties = {
                "width": None,
                "height": None,
                "format": None,
                "mode": None,
                "aspect_ratio": None,
            }

            image_status = "invalid"
            error_message = str(error)

        records.append(
            {
                "id": image_id,
                "filename": image_path.name,
                "relative_path": str(relative_path),
                "size_bytes": image_path.stat().st_size,
                **properties,
                "filename_status": filename_status,
                "image_status": image_status,
                "error": error_message,
            }
        )

    expected_ids = set(range(1, EXPECTED_TEST + 1))
    missing_ids = sorted(expected_ids - numeric_ids)

    return pd.DataFrame(records), missing_ids, invalid_names


# ============================================================
# SIMPAN DAN TAMPILKAN HASIL
# ============================================================

def save_and_summarize(
    train_df: pd.DataFrame,
    invalid_train_df: pd.DataFrame,
    duplicates_df: pd.DataFrame,
    test_df: pd.DataFrame,
    missing_test_ids: list[int],
    invalid_test_names: list[str],
) -> None:
    print_stage(4, "MENYIMPAN LAPORAN")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        REPORT_DIR / "train_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    invalid_train_df.to_csv(
        REPORT_DIR / "invalid_train_images.csv",
        index=False,
        encoding="utf-8-sig",
    )

    duplicates_df.to_csv(
        REPORT_DIR / "exact_duplicates_train.csv",
        index=False,
        encoding="utf-8-sig",
    )

    test_df.to_csv(
        REPORT_DIR / "test_integrity.csv",
        index=False,
        encoding="utf-8-sig",
    )

    class_counts = Counter(train_df["class"])

    valid_train = int(
        (train_df["status"] == "valid").sum()
    )

    invalid_train = int(
        (train_df["status"] == "invalid").sum()
    )

    invalid_test = int(
        (test_df["image_status"] == "invalid").sum()
    )

    unknown_class_count = sum(
        count
        for class_name, count in class_counts.items()
        if class_name not in VALID_CLASSES
    )

    duplicate_groups = (
        duplicates_df["duplicate_group"].nunique()
        if not duplicates_df.empty
        else 0
    )

    cross_class_groups = (
        duplicates_df.loc[
            duplicates_df["cross_class"] == True,
            "duplicate_group",
        ].nunique()
        if not duplicates_df.empty
        else 0
    )

    print_stage(5, "RINGKASAN AUDIT")

    print("DATA TRAIN")
    print(f"Total ditemukan        : {len(train_df):,}")
    print(f"Gambar valid           : {valid_train:,}")
    print(f"Gambar rusak           : {invalid_train:,}")
    print(f"Folder kelas asing     : {unknown_class_count:,}")

    print("\nDistribusi kelas:")

    for class_name in sorted(VALID_CLASSES):
        count = class_counts.get(class_name, 0)
        percentage = (
            count / len(train_df) * 100
            if len(train_df)
            else 0
        )

        print(
            f"- {class_name:<20}: "
            f"{count:>6,} ({percentage:>6.2f}%)"
        )

    print("\nDUPLIKAT TRAIN")
    print(f"Grup duplikat identik  : {duplicate_groups:,}")
    print(f"Duplikat lintas kelas  : {cross_class_groups:,}")

    print("\nDATA TEST")
    print(f"Total ditemukan        : {len(test_df):,}")
    print(f"Gambar rusak           : {invalid_test:,}")
    print(f"ID test yang hilang    : {len(missing_test_ids):,}")
    print(f"Nama file tidak valid  : {len(invalid_test_names):,}")

    print("\nVALIDASI JUMLAH")

    if len(train_df) == EXPECTED_TRAIN:
        print("✅ Train sesuai: 26.527 gambar")
    else:
        print(
            f"⚠️ Train tidak sesuai: {len(train_df):,}"
        )

    if len(test_df) == EXPECTED_TEST:
        print("✅ Test sesuai: 1.458 gambar")
    else:
        print(
            f"⚠️ Test tidak sesuai: {len(test_df):,}"
        )

    print("\nLaporan tersimpan di:")

    for filename in [
        "train_audit.csv",
        "invalid_train_images.csv",
        "exact_duplicates_train.csv",
        "test_integrity.csv",
    ]:
        print(f"- {REPORT_DIR / filename}")


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"Folder train tidak ditemukan:\n{TRAIN_DIR}"
        )

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Folder test tidak ditemukan:\n{TEST_DIR}"
        )

    train_df, invalid_train_df = audit_train()

    duplicates_df = find_exact_duplicates(train_df)

    test_df, missing_test_ids, invalid_test_names = audit_test()

    save_and_summarize(
        train_df=train_df,
        invalid_train_df=invalid_train_df,
        duplicates_df=duplicates_df,
        test_df=test_df,
        missing_test_ids=missing_test_ids,
        invalid_test_names=invalid_test_names,
    )


if __name__ == "__main__":
    main()