from __future__ import annotations

from pathlib import Path

import pandas as pd


# ============================================================
# KONFIGURASI
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

REVIEW_FILE = (
    PROJECT_DIR
    / "reports"
    / "consensus_error_review"
    / "consensus_errors_review.csv"
)

TRAIN_FOLDS_FILE = (
    PROJECT_DIR
    / "splits"
    / "train_folds.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "auto_consensus_review"
)

CLASS_NAMES = {
    0: "Recyclable",
    1: "Electronic",
    2: "Organic",
}

CLASS_FOLDER_NAMES = {
    0: "0_Recyclable",
    1: "1_Electronic",
    2: "2_Organic",
}

CLASS_KEYS = {
    0: "recyclable",
    1: "electronic",
    2: "organic",
}


# ============================================================
# THRESHOLD OTOMATIS
# ============================================================

# RELABEL hanya untuk konsensus yang benar-benar kuat.
RELABEL_MEAN_CONFIDENCE = 0.97
RELABEL_MIN_MODEL_CONFIDENCE = 0.90
RELABEL_PROBABILITY_GAP = 0.70

# AMBIGUOUS untuk kasus yang cukup meyakinkan,
# tetapi belum aman untuk langsung mengganti label.
AMBIGUOUS_MEAN_CONFIDENCE = 0.88
AMBIGUOUS_MIN_MODEL_CONFIDENCE = 0.70
AMBIGUOUS_PROBABILITY_GAP = 0.40


# ============================================================
# FUNGSI BANTUAN
# ============================================================

def print_stage(number: int, title: str) -> None:
    print("\n" + "=" * 78)
    print(f"TAHAP {number}: {title}")
    print("=" * 78)


def get_probability(
    row: pd.Series,
    model_prefix: str,
    class_id: int,
) -> float:
    class_key = CLASS_KEYS[class_id]

    column_name = (
        f"{model_prefix}_prob_{class_key}"
    )

    return float(row[column_name])


def calculate_review_metrics(
    row: pd.Series,
) -> dict:
    original_label = int(row["label_id"])
    consensus_label = int(
        row["consensus_prediction"]
    )

    model_prefixes = [
        "b0",
        "convnext",
        "b2",
    ]

    consensus_probabilities = [
        get_probability(
            row,
            model_prefix,
            consensus_label,
        )
        for model_prefix in model_prefixes
    ]

    original_probabilities = [
        get_probability(
            row,
            model_prefix,
            original_label,
        )
        for model_prefix in model_prefixes
    ]

    mean_consensus = sum(
        consensus_probabilities
    ) / len(consensus_probabilities)

    minimum_consensus = min(
        consensus_probabilities
    )

    mean_original = sum(
        original_probabilities
    ) / len(original_probabilities)

    probability_gap = (
        mean_consensus - mean_original
    )

    return {
        "mean_consensus_confidence": mean_consensus,
        "minimum_model_confidence": minimum_consensus,
        "mean_original_confidence": mean_original,
        "probability_gap": probability_gap,
    }


def determine_decision(
    metrics: dict,
) -> str:
    mean_confidence = metrics[
        "mean_consensus_confidence"
    ]

    minimum_confidence = metrics[
        "minimum_model_confidence"
    ]

    probability_gap = metrics[
        "probability_gap"
    ]

    if (
        mean_confidence >= RELABEL_MEAN_CONFIDENCE
        and minimum_confidence
        >= RELABEL_MIN_MODEL_CONFIDENCE
        and probability_gap
        >= RELABEL_PROBABILITY_GAP
    ):
        return "RELABEL"

    if (
        mean_confidence
        >= AMBIGUOUS_MEAN_CONFIDENCE
        and minimum_confidence
        >= AMBIGUOUS_MIN_MODEL_CONFIDENCE
        and probability_gap
        >= AMBIGUOUS_PROBABILITY_GAP
    ):
        return "AMBIGUOUS"

    return "KEEP"


# ============================================================
# AUTO REVIEW
# ============================================================

def create_auto_review(
    review_df: pd.DataFrame,
) -> pd.DataFrame:
    output_records: list[dict] = []

    for _, row in review_df.iterrows():
        metrics = calculate_review_metrics(row)
        decision = determine_decision(metrics)

        consensus_label = int(
            row["consensus_prediction"]
        )

        output_record = row.to_dict()

        output_record.update(metrics)
        output_record["review_decision"] = decision

        if decision == "RELABEL":
            output_record[
                "reviewed_label_id"
            ] = consensus_label

            output_record[
                "reviewed_label_name"
            ] = CLASS_NAMES[consensus_label]

            output_record[
                "review_notes"
            ] = (
                "Auto-relabel: ketiga model sepakat "
                "dengan confidence dan probability gap "
                "di atas threshold konservatif."
            )

        elif decision == "AMBIGUOUS":
            output_record[
                "reviewed_label_id"
            ] = ""

            output_record[
                "reviewed_label_name"
            ] = ""

            output_record[
                "review_notes"
            ] = (
                "Auto-ambiguous: konsensus cukup kuat, "
                "tetapi belum memenuhi threshold relabel."
            )

        else:
            output_record[
                "reviewed_label_id"
            ] = ""

            output_record[
                "reviewed_label_name"
            ] = ""

            output_record[
                "review_notes"
            ] = (
                "Auto-keep: bukti model belum cukup kuat "
                "untuk mengganti label dataset."
            )

        output_records.append(output_record)

    return pd.DataFrame(output_records)


# ============================================================
# MEMBUAT MANIFEST BERSIH
# ============================================================

def create_clean_manifest(
    train_df: pd.DataFrame,
    reviewed_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_df = train_df.copy()

    review_lookup = (
        reviewed_df
        .set_index("relative_path")
        .to_dict("index")
    )

    ambiguous_paths: list[str] = []
    changes: list[dict] = []

    for index, row in clean_df.iterrows():
        relative_path = row["relative_path"]

        if relative_path not in review_lookup:
            continue

        review = review_lookup[relative_path]
        decision = review["review_decision"]

        if decision == "RELABEL":
            old_label = int(
                clean_df.at[index, "label_id"]
            )

            new_label = int(
                review["reviewed_label_id"]
            )

            clean_df.at[
                index,
                "label_id",
            ] = new_label

            clean_df.at[
                index,
                "class",
            ] = CLASS_FOLDER_NAMES[new_label]

            changes.append(
                {
                    "relative_path": relative_path,
                    "decision": "RELABEL",
                    "old_label_id": old_label,
                    "old_label_name": CLASS_NAMES[
                        old_label
                    ],
                    "new_label_id": new_label,
                    "new_label_name": CLASS_NAMES[
                        new_label
                    ],
                }
            )

        elif decision == "AMBIGUOUS":
            ambiguous_paths.append(
                relative_path
            )

            changes.append(
                {
                    "relative_path": relative_path,
                    "decision": "AMBIGUOUS",
                    "old_label_id": int(
                        row["label_id"]
                    ),
                    "old_label_name": CLASS_NAMES[
                        int(row["label_id"])
                    ],
                    "new_label_id": "",
                    "new_label_name": "",
                }
            )

    # Gambar ambigu tidak digunakan dalam manifest bersih.
    clean_df = clean_df[
        ~clean_df["relative_path"].isin(
            ambiguous_paths
        )
    ].copy()

    clean_df["label_id"] = (
        clean_df["label_id"].astype(int)
    )

    changes_df = pd.DataFrame(changes)

    return clean_df, changes_df


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    print("=" * 78)
    print("AUTO REVIEW KONSENSUS TIGA MODEL")
    print("=" * 78)

    if not REVIEW_FILE.exists():
        raise FileNotFoundError(
            "File review tidak ditemukan:\n"
            f"{REVIEW_FILE}"
        )

    if not TRAIN_FOLDS_FILE.exists():
        raise FileNotFoundError(
            "train_folds.csv tidak ditemukan:\n"
            f"{TRAIN_FOLDS_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print_stage(
        1,
        "MEMBACA DATA",
    )

    review_df = pd.read_csv(
        REVIEW_FILE
    )

    train_df = pd.read_csv(
        TRAIN_FOLDS_FILE
    )

    print(
        f"Kandidat review : {len(review_df):,}"
    )

    print(
        f"Manifest train  : {len(train_df):,}"
    )

    print_stage(
        2,
        "MENJALANKAN AUTO REVIEW",
    )

    reviewed_df = create_auto_review(
        review_df
    )

    summary = (
        reviewed_df[
            "review_decision"
        ]
        .value_counts()
        .rename_axis("decision")
        .reset_index(name="count")
    )

    print(summary.to_string(index=False))

    print_stage(
        3,
        "MEMBUAT MANIFEST BERSIH",
    )

    clean_df, changes_df = (
        create_clean_manifest(
            train_df=train_df,
            reviewed_df=reviewed_df,
        )
    )

    print(
        f"Data awal             : "
        f"{len(train_df):,}"
    )

    print(
        f"Data manifest bersih  : "
        f"{len(clean_df):,}"
    )

    print(
        f"Label diganti         : "
        f"{(reviewed_df['review_decision'] == 'RELABEL').sum():,}"
    )

    print(
        f"Gambar ambigu dibuang : "
        f"{(reviewed_df['review_decision'] == 'AMBIGUOUS').sum():,}"
    )

    print_stage(
        4,
        "MENYIMPAN HASIL",
    )

    reviewed_df.to_csv(
        OUTPUT_DIR
        / "consensus_errors_auto_review.csv",
        index=False,
        encoding="utf-8-sig",
    )

    clean_df.to_csv(
        OUTPUT_DIR
        / "train_folds_autoclean_for_final.csv",
        index=False,
        encoding="utf-8-sig",
    )

    changes_df.to_csv(
        OUTPUT_DIR
        / "autoclean_changes.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUTPUT_DIR
        / "auto_review_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("File yang dibuat:")

    for path in sorted(
        OUTPUT_DIR.glob("*.csv")
    ):
        print(f"- {path.name}")

    print_stage(
        5,
        "CATATAN PENTING",
    )

    print(
        "Manifest bersih ini hanya untuk kandidat "
        "final training."
    )

    print(
        "Jangan gunakan Fold 0 yang telah dibersihkan "
        "untuk mengklaim skor validasi baru."
    )

    print(
        "Keputusan cleaning berasal dari prediksi OOF "
        "Fold 0, sehingga evaluasi ulang pada Fold 0 "
        "tidak lagi independen."
    )


if __name__ == "__main__":
    main()