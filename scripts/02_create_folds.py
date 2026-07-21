from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# KONFIGURASI
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

TRAIN_DIR = PROJECT_DIR / "data" / "train"
REPORT_DIR = PROJECT_DIR / "reports"
SPLIT_DIR = PROJECT_DIR / "splits"

TRAIN_AUDIT_FILE = REPORT_DIR / "train_audit.csv"
DUPLICATE_FILE = REPORT_DIR / "exact_duplicates_train.csv"

N_SPLITS = 5
RANDOM_STATE = 42

CLASS_TO_ID = {
    "0_Recyclable": 0,
    "1_Electronic": 1,
    "2_Organic": 2,
}


# ============================================================
# FUNGSI BANTUAN
# ============================================================

def print_stage(number: int, title: str) -> None:
    print("\n" + "=" * 75)
    print(f"TAHAP {number}: {title}")
    print("=" * 75)


def read_reports() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not TRAIN_AUDIT_FILE.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan:\n{TRAIN_AUDIT_FILE}"
        )

    if not DUPLICATE_FILE.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan:\n{DUPLICATE_FILE}"
        )

    train_df = pd.read_csv(TRAIN_AUDIT_FILE)
    duplicate_df = pd.read_csv(DUPLICATE_FILE)

    return train_df, duplicate_df


def get_cross_class_hashes(
    duplicate_df: pd.DataFrame,
) -> set[str]:
    cross_class_mask = (
        duplicate_df["cross_class"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    return set(
        duplicate_df.loc[
            cross_class_mask,
            "sha256",
        ].dropna()
    )


def build_absolute_path(relative_path: str) -> Path:
    return TRAIN_DIR / Path(relative_path)


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    print_stage(1, "MEMBACA HASIL AUDIT")

    train_df, duplicate_df = read_reports()

    print(f"Data audit train : {len(train_df):,}")
    print(f"Baris duplikat   : {len(duplicate_df):,}")

    print_stage(2, "MENYIAPKAN DATA VALID")

    train_df = train_df[
        train_df["status"].eq("valid")
    ].copy()

    train_df = train_df[
        train_df["class"].isin(CLASS_TO_ID)
    ].copy()

    train_df = train_df[
        train_df["sha256"].notna()
    ].copy()

    cross_class_hashes = get_cross_class_hashes(
        duplicate_df
    )

    conflict_df = train_df[
        train_df["sha256"].isin(cross_class_hashes)
    ].copy()

    clean_df = train_df[
        ~train_df["sha256"].isin(cross_class_hashes)
    ].copy()

    clean_df["label_id"] = (
        clean_df["class"]
        .map(CLASS_TO_ID)
        .astype(int)
    )

    clean_df["absolute_path"] = clean_df[
        "relative_path"
    ].apply(
        lambda path: str(
            build_absolute_path(path).resolve()
        )
    )

    print(f"Data valid awal       : {len(train_df):,}")
    print(f"Konflik label dibuang : {len(conflict_df):,}")
    print(f"Data untuk split      : {len(clean_df):,}")

    if not conflict_df.empty:
        print("\nGambar konflik:")

        for _, row in conflict_df.iterrows():
            print(
                f"- {row['class']}: "
                f"{row['relative_path']}"
            )

    print_stage(3, "MEMERIKSA FILE GAMBAR")

    missing_mask = ~clean_df["absolute_path"].apply(
        lambda path: Path(path).is_file()
    )

    missing_df = clean_df[missing_mask].copy()

    if not missing_df.empty:
        print(
            f"Ditemukan {len(missing_df):,} file "
            "yang tidak ada di folder."
        )

        for path in missing_df["absolute_path"].head(10):
            print(f"- {path}")

        raise FileNotFoundError(
            "Ada path gambar yang tidak ditemukan."
        )

    print("✅ Seluruh path gambar ditemukan.")

    print_stage(4, "MEMBUAT STRATIFIED GROUP 5-FOLD")

    clean_df = clean_df.reset_index(drop=True)
    clean_df["fold"] = -1

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    split_iterator = splitter.split(
        X=clean_df,
        y=clean_df["label_id"],
        groups=clean_df["sha256"],
    )

    for fold_number, (_, validation_indices) in enumerate(
        split_iterator
    ):
        clean_df.loc[
            validation_indices,
            "fold",
        ] = fold_number

    if (clean_df["fold"] < 0).any():
        raise RuntimeError(
            "Ada gambar yang belum mendapatkan fold."
        )

    clean_df["fold"] = clean_df["fold"].astype(int)

    print("✅ Fold berhasil dibuat.")

    print_stage(5, "MEMERIKSA DATA LEAKAGE")

    folds_per_hash = (
        clean_df
        .groupby("sha256")["fold"]
        .nunique()
    )

    leaked_groups = folds_per_hash[
        folds_per_hash > 1
    ]

    if len(leaked_groups) > 0:
        raise RuntimeError(
            f"Ditemukan {len(leaked_groups)} hash "
            "yang tersebar di beberapa fold."
        )

    print(
        "✅ Gambar duplikat identik tidak tersebar "
        "ke fold berbeda."
    )

    print_stage(6, "DISTRIBUSI SETIAP FOLD")

    distribution = (
        clean_df
        .groupby(["fold", "class"])
        .size()
        .unstack(fill_value=0)
    )

    distribution["Total"] = distribution.sum(axis=1)

    print(distribution.to_string())

    print("\nPersentase per kelas:")

    percentage_distribution = (
        distribution
        .drop(columns="Total")
        .div(
            distribution["Total"],
            axis=0,
        )
        .mul(100)
        .round(2)
    )

    print(percentage_distribution.to_string())

    print_stage(7, "MENYIMPAN HASIL")

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_columns = [
        "relative_path",
        "absolute_path",
        "filename",
        "class",
        "label_id",
        "sha256",
        "width",
        "height",
        "format",
        "mode",
        "size_bytes",
        "fold",
    ]

    clean_df[
        output_columns
    ].to_csv(
        SPLIT_DIR / "train_folds.csv",
        index=False,
        encoding="utf-8-sig",
    )

    conflict_df.to_csv(
        SPLIT_DIR / "excluded_label_conflicts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    distribution.to_csv(
        SPLIT_DIR / "fold_distribution.csv",
        encoding="utf-8-sig",
    )

    for fold_number in range(N_SPLITS):
        fold_train_df = clean_df[
            clean_df["fold"] != fold_number
        ]

        fold_valid_df = clean_df[
            clean_df["fold"] == fold_number
        ]

        fold_train_df[
            output_columns
        ].to_csv(
            SPLIT_DIR
            / f"fold_{fold_number}_train.csv",
            index=False,
            encoding="utf-8-sig",
        )

        fold_valid_df[
            output_columns
        ].to_csv(
            SPLIT_DIR
            / f"fold_{fold_number}_valid.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print("File yang dibuat:")

    for path in sorted(SPLIT_DIR.glob("*.csv")):
        print(f"- {path.name}")

    print_stage(8, "RINGKASAN")

    print(f"Total train resmi       : {len(train_df):,}")
    print(f"Dikeluarkan sementara   : {len(conflict_df):,}")
    print(f"Masuk ke 5-fold         : {len(clean_df):,}")
    print(f"Jumlah grup hash unik   : {clean_df['sha256'].nunique():,}")
    print(f"Jumlah fold             : {N_SPLITS}")
    print(f"Random state            : {RANDOM_STATE}")
    print(f"Lokasi hasil            : {SPLIT_DIR}")


if __name__ == "__main__":
    main()