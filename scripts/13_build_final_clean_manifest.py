from __future__ import annotations

from pathlib import Path

import pandas as pd


# ============================================================
# KONFIGURASI
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

ORIGINAL_FOLDS_FILE = (
    PROJECT_DIR
    / "splits"
    / "train_folds.csv"
)

AUTO_REVIEW_FILE = (
    PROJECT_DIR
    / "reports"
    / "auto_consensus_review"
    / "consensus_errors_auto_review.csv"
)

MANUAL_AUDIT_FILE = (
    PROJECT_DIR
    / "reports"
    / "manual_relabel_audit"
    / "manual_relabel_audit.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "final_clean_manifest"
)

FINAL_MANIFEST_FILE = (
    PROJECT_DIR
    / "splits"
    / "train_folds_clean.csv"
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

VALID_MANUAL_DECISIONS = {
    "KEEP",
    "RELABEL",
    "AMBIGUOUS",
    "EXCLUDE",
}


# ============================================================
# FUNGSI BANTUAN
# ============================================================

def print_stage(
    number: int,
    title: str,
) -> None:
    print("\n" + "=" * 82)
    print(f"TAHAP {number}: {title}")
    print("=" * 82)


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""

    return str(value).strip()


def read_csv_checked(
    path: Path,
    display_name: str,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{display_name} tidak ditemukan:\n{path}"
        )

    dataframe = pd.read_csv(path)

    print(
        f"{display_name:<24}: "
        f"{len(dataframe):,} baris"
    )

    return dataframe


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: list[str],
    display_name: str,
) -> None:
    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{display_name} tidak memiliki kolom:\n"
            + "\n".join(
                f"- {column}"
                for column in missing_columns
            )
        )


def validate_unique_paths(
    dataframe: pd.DataFrame,
    display_name: str,
) -> None:
    duplicated = dataframe[
        dataframe["relative_path"].duplicated(
            keep=False
        )
    ]

    if not duplicated.empty:
        duplicate_paths = (
            duplicated["relative_path"]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            f"{display_name} memiliki relative_path "
            f"duplikat:\n"
            + "\n".join(
                f"- {path}"
                for path in duplicate_paths[:20]
            )
        )


def normalize_decision_column(
    dataframe: pd.DataFrame,
    column: str,
) -> pd.Series:
    return (
        dataframe[column]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )


# ============================================================
# VALIDASI MANUAL AUDIT
# ============================================================

def validate_manual_audit(
    manual_df: pd.DataFrame,
) -> pd.DataFrame:
    manual_df = manual_df.copy()

    manual_df["manual_decision"] = (
        normalize_decision_column(
            manual_df,
            "manual_decision",
        )
    )

    incomplete = manual_df[
        ~manual_df["manual_decision"].isin(
            VALID_MANUAL_DECISIONS
        )
    ]

    if not incomplete.empty:
        filenames = (
            incomplete["filename"]
            .astype(str)
            .tolist()
        )

        raise ValueError(
            "Audit manual belum lengkap atau "
            "memiliki keputusan tidak valid:\n"
            + "\n".join(
                f"- {filename}"
                for filename in filenames
            )
        )

    relabel_rows = manual_df[
        manual_df["manual_decision"]
        == "RELABEL"
    ].copy()

    invalid_relabels = []

    for _, row in relabel_rows.iterrows():
        final_label = row["final_label_id"]

        if pd.isna(final_label):
            invalid_relabels.append(
                str(row["filename"])
            )

            continue

        try:
            final_label = int(
                float(final_label)
            )

        except (TypeError, ValueError):
            invalid_relabels.append(
                str(row["filename"])
            )

            continue

        if final_label not in CLASS_NAMES:
            invalid_relabels.append(
                str(row["filename"])
            )

    if invalid_relabels:
        raise ValueError(
            "Kandidat RELABEL berikut tidak memiliki "
            "final_label_id yang valid:\n"
            + "\n".join(
                f"- {filename}"
                for filename in invalid_relabels
            )
        )

    return manual_df


# ============================================================
# MEMBANGUN KEPUTUSAN FINAL
# ============================================================

def build_final_review_decisions(
    auto_df: pd.DataFrame,
    manual_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Auto-review hanya digunakan untuk KEEP dan AMBIGUOUS.

    Semua kandidat auto RELABEL harus menggunakan keputusan
    audit manual sebagai keputusan final.
    """

    auto_df = auto_df.copy()

    auto_df["review_decision"] = (
        normalize_decision_column(
            auto_df,
            "review_decision",
        )
    )

    manual_lookup = (
        manual_df
        .set_index("relative_path")
    )

    final_records: list[dict] = []

    for _, row in auto_df.iterrows():
        relative_path = str(
            row["relative_path"]
        )

        auto_decision = normalize_text(
            row["review_decision"]
        ).upper()

        original_label = int(
            row["label_id"]
        )

        record = {
            "relative_path": relative_path,
            "filename": row["filename"],
            "original_label_id": original_label,
            "original_label_name": (
                CLASS_NAMES[original_label]
            ),
            "auto_decision": auto_decision,
            "final_decision": "",
            "final_label_id": original_label,
            "final_label_name": (
                CLASS_NAMES[original_label]
            ),
            "decision_source": "",
        }

        if auto_decision == "KEEP":
            record["final_decision"] = "KEEP"
            record["decision_source"] = (
                "AUTO_CONSERVATIVE"
            )

        elif auto_decision == "AMBIGUOUS":
            record["final_decision"] = (
                "AMBIGUOUS"
            )

            record["final_label_id"] = None
            record["final_label_name"] = ""
            record["decision_source"] = (
                "AUTO_CONSERVATIVE"
            )

        elif auto_decision == "RELABEL":
            if relative_path not in (
                manual_lookup.index
            ):
                raise ValueError(
                    "Kandidat auto RELABEL tidak "
                    "ditemukan pada audit manual:\n"
                    f"{relative_path}"
                )

            manual_row = manual_lookup.loc[
                relative_path
            ]

            manual_decision = normalize_text(
                manual_row[
                    "manual_decision"
                ]
            ).upper()

            record["final_decision"] = (
                manual_decision
            )

            record["decision_source"] = (
                "MANUAL_AUDIT"
            )

            if manual_decision == "RELABEL":
                final_label = int(
                    float(
                        manual_row[
                            "final_label_id"
                        ]
                    )
                )

                record["final_label_id"] = (
                    final_label
                )

                record["final_label_name"] = (
                    CLASS_NAMES[final_label]
                )

            elif manual_decision == "KEEP":
                record["final_label_id"] = (
                    original_label
                )

                record["final_label_name"] = (
                    CLASS_NAMES[original_label]
                )

            elif manual_decision in {
                "AMBIGUOUS",
                "EXCLUDE",
            }:
                record["final_label_id"] = None
                record["final_label_name"] = ""

            else:
                raise ValueError(
                    "Keputusan audit manual tidak "
                    f"valid: {manual_decision}"
                )

        else:
            raise ValueError(
                "Keputusan auto-review tidak valid:\n"
                f"{relative_path}: {auto_decision}"
            )

        final_records.append(record)

    return pd.DataFrame(final_records)


# ============================================================
# MEMBUAT MANIFEST BERSIH
# ============================================================

def apply_final_decisions(
    original_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    clean_df = original_df.copy()

    decision_lookup = (
        decisions_df
        .set_index("relative_path")
        .to_dict("index")
    )

    excluded_records: list[dict] = []
    relabeled_records: list[dict] = []
    paths_to_exclude: set[str] = set()

    for index, row in clean_df.iterrows():
        relative_path = str(
            row["relative_path"]
        )

        if relative_path not in decision_lookup:
            continue

        decision = decision_lookup[
            relative_path
        ]

        final_decision = decision[
            "final_decision"
        ]

        original_label = int(
            row["label_id"]
        )

        if final_decision == "RELABEL":
            final_label = int(
                decision["final_label_id"]
            )

            if final_label == original_label:
                raise ValueError(
                    "Keputusan RELABEL memiliki label "
                    "yang sama dengan label awal:\n"
                    f"{relative_path}"
                )

            clean_df.at[
                index,
                "label_id",
            ] = final_label

            clean_df.at[
                index,
                "class",
            ] = CLASS_FOLDER_NAMES[
                final_label
            ]

            relabeled_records.append(
                {
                    "relative_path": (
                        relative_path
                    ),
                    "filename": row[
                        "filename"
                    ],
                    "fold": int(row["fold"]),
                    "old_label_id": (
                        original_label
                    ),
                    "old_label_name": (
                        CLASS_NAMES[
                            original_label
                        ]
                    ),
                    "new_label_id": (
                        final_label
                    ),
                    "new_label_name": (
                        CLASS_NAMES[
                            final_label
                        ]
                    ),
                    "decision_source": (
                        decision[
                            "decision_source"
                        ]
                    ),
                }
            )

        elif final_decision in {
            "AMBIGUOUS",
            "EXCLUDE",
        }:
            paths_to_exclude.add(
                relative_path
            )

            excluded_records.append(
                {
                    "relative_path": (
                        relative_path
                    ),
                    "filename": row[
                        "filename"
                    ],
                    "fold": int(row["fold"]),
                    "label_id": (
                        original_label
                    ),
                    "label_name": (
                        CLASS_NAMES[
                            original_label
                        ]
                    ),
                    "reason": final_decision,
                    "decision_source": (
                        decision[
                            "decision_source"
                        ]
                    ),
                }
            )

        elif final_decision == "KEEP":
            continue

        else:
            raise ValueError(
                "Keputusan final tidak valid:\n"
                f"{relative_path}: {final_decision}"
            )

    clean_df = clean_df[
        ~clean_df["relative_path"].isin(
            paths_to_exclude
        )
    ].copy()

    clean_df = clean_df.reset_index(
        drop=True
    )

    clean_df["label_id"] = (
        clean_df["label_id"]
        .astype(int)
    )

    clean_df["fold"] = (
        clean_df["fold"]
        .astype(int)
    )

    relabeled_df = pd.DataFrame(
        relabeled_records
    )

    excluded_df = pd.DataFrame(
        excluded_records
    )

    return (
        clean_df,
        relabeled_df,
        excluded_df,
    )


# ============================================================
# VALIDASI MANIFEST FINAL
# ============================================================

def validate_final_manifest(
    original_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    relabeled_df: pd.DataFrame,
    excluded_df: pd.DataFrame,
) -> None:
    expected_size = (
        len(original_df)
        - len(excluded_df)
    )

    if len(clean_df) != expected_size:
        raise RuntimeError(
            "Jumlah manifest final tidak sesuai.\n"
            f"Expected: {expected_size:,}\n"
            f"Actual  : {len(clean_df):,}"
        )

    validate_unique_paths(
        clean_df,
        "Manifest final",
    )

    invalid_labels = clean_df[
        ~clean_df["label_id"].isin(
            CLASS_NAMES.keys()
        )
    ]

    if not invalid_labels.empty:
        raise RuntimeError(
            "Manifest final memiliki label "
            "di luar 0, 1, dan 2."
        )

    expected_classes = (
        clean_df["label_id"]
        .map(CLASS_FOLDER_NAMES)
    )

    class_mismatch = clean_df[
        clean_df["class"]
        != expected_classes
    ]

    if not class_mismatch.empty:
        raise RuntimeError(
            "Kolom class dan label_id tidak konsisten."
        )

    if clean_df[
        "absolute_path"
    ].isna().any():
        raise RuntimeError(
            "Manifest final memiliki absolute_path kosong."
        )

    excluded_paths = set(
        excluded_df.get(
            "relative_path",
            pd.Series(dtype=str),
        )
    )

    remaining_excluded = clean_df[
        clean_df["relative_path"].isin(
            excluded_paths
        )
    ]

    if not remaining_excluded.empty:
        raise RuntimeError(
            "Ada gambar yang seharusnya dikeluarkan "
            "tetapi masih ada di manifest."
        )

    relabeled_paths = set(
        relabeled_df.get(
            "relative_path",
            pd.Series(dtype=str),
        )
    )

    if excluded_paths & relabeled_paths:
        raise RuntimeError(
            "Ada path yang sekaligus direlabel "
            "dan dikeluarkan."
        )


# ============================================================
# RINGKASAN DISTRIBUSI
# ============================================================

def create_distribution_table(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    distribution = (
        dataframe
        .groupby(
            [
                "fold",
                "label_id",
            ]
        )
        .size()
        .unstack(
            fill_value=0
        )
        .reindex(
            columns=[0, 1, 2],
            fill_value=0,
        )
        .rename(
            columns={
                0: "Recyclable",
                1: "Electronic",
                2: "Organic",
            }
        )
    )

    distribution["Total"] = (
        distribution.sum(axis=1)
    )

    distribution = (
        distribution
        .reset_index()
    )

    return distribution


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    print("=" * 82)
    print("MEMBANGUN MANIFEST TRAIN BERSIH FINAL — BDC 2026")
    print("=" * 82)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FINAL_MANIFEST_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print_stage(
        1,
        "MEMBACA FILE",
    )

    original_df = read_csv_checked(
        ORIGINAL_FOLDS_FILE,
        "Manifest original",
    )

    auto_df = read_csv_checked(
        AUTO_REVIEW_FILE,
        "Auto-review",
    )

    manual_df = read_csv_checked(
        MANUAL_AUDIT_FILE,
        "Audit manual",
    )

    print_stage(
        2,
        "VALIDASI STRUKTUR",
    )

    validate_required_columns(
        original_df,
        [
            "relative_path",
            "absolute_path",
            "filename",
            "class",
            "label_id",
            "fold",
        ],
        "Manifest original",
    )

    validate_required_columns(
        auto_df,
        [
            "relative_path",
            "filename",
            "label_id",
            "review_decision",
        ],
        "Auto-review",
    )

    validate_required_columns(
        manual_df,
        [
            "relative_path",
            "filename",
            "label_id",
            "manual_decision",
            "final_label_id",
        ],
        "Audit manual",
    )

    validate_unique_paths(
        original_df,
        "Manifest original",
    )

    validate_unique_paths(
        auto_df,
        "Auto-review",
    )

    validate_unique_paths(
        manual_df,
        "Audit manual",
    )

    manual_df = validate_manual_audit(
        manual_df
    )

    print("✅ Struktur dan keputusan audit valid.")

    print_stage(
        3,
        "MEMBANGUN KEPUTUSAN FINAL",
    )

    decisions_df = (
        build_final_review_decisions(
            auto_df=auto_df,
            manual_df=manual_df,
        )
    )

    decision_summary = (
        decisions_df[
            "final_decision"
        ]
        .value_counts()
        .rename_axis("decision")
        .reset_index(name="count")
    )

    print(
        decision_summary.to_string(
            index=False
        )
    )

    print_stage(
        4,
        "MENERAPKAN KEPUTUSAN",
    )

    (
        clean_df,
        relabeled_df,
        excluded_df,
    ) = apply_final_decisions(
        original_df=original_df,
        decisions_df=decisions_df,
    )

    validate_final_manifest(
        original_df=original_df,
        clean_df=clean_df,
        relabeled_df=relabeled_df,
        excluded_df=excluded_df,
    )

    print(
        f"Data original : {len(original_df):,}"
    )

    print(
        f"Direlabel     : {len(relabeled_df):,}"
    )

    print(
        f"Dikeluarkan   : {len(excluded_df):,}"
    )

    print(
        f"Data final    : {len(clean_df):,}"
    )

    print_stage(
        5,
        "DISTRIBUSI FOLD FINAL",
    )

    distribution_df = (
        create_distribution_table(
            clean_df
        )
    )

    print(
        distribution_df.to_string(
            index=False
        )
    )

    print_stage(
        6,
        "MENYIMPAN FILE",
    )

    clean_df.to_csv(
        FINAL_MANIFEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    decisions_df.to_csv(
        OUTPUT_DIR
        / "final_review_decisions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    relabeled_df.to_csv(
        OUTPUT_DIR
        / "relabeled_images.csv",
        index=False,
        encoding="utf-8-sig",
    )

    excluded_df.to_csv(
        OUTPUT_DIR
        / "excluded_images.csv",
        index=False,
        encoding="utf-8-sig",
    )

    decision_summary.to_csv(
        OUTPUT_DIR
        / "final_decision_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    distribution_df.to_csv(
        OUTPUT_DIR
        / "final_fold_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("File utama:")

    print(
        f"- {FINAL_MANIFEST_FILE}"
    )

    print("\nFile audit:")

    for output_file in sorted(
        OUTPUT_DIR.glob("*.csv")
    ):
        print(
            f"- {output_file.name}"
        )

    print_stage(
        7,
        "CATATAN EVALUASI",
    )

    print(
        "Manifest original tidak diubah."
    )

    print(
        "File gambar asli tidak dipindah "
        "atau dihapus."
    )

    print(
        "Checkpoint dan skor Fold 0 lama tetap "
        "digunakan sebagai hasil Fold 0."
    )

    print(
        "Jangan melatih ulang lalu mengevaluasi "
        "Fold 0 memakai cleaning yang berasal "
        "dari prediksi Fold 0 tersebut."
    )

    print(
        "Manifest bersih dapat digunakan untuk "
        "melatih Fold 1 sampai Fold 4 dan untuk "
        "final training seluruh data."
    )

    print("\n✅ MANIFEST FINAL BERHASIL DIBUAT")


if __name__ == "__main__":
    main()