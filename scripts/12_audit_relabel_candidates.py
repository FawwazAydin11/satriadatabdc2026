from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd


# ============================================================
# KONFIGURASI
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

AUTO_REVIEW_FILE = (
    PROJECT_DIR
    / "reports"
    / "auto_consensus_review"
    / "consensus_errors_auto_review.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "manual_relabel_audit"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "manual_relabel_audit.csv"
)

CLASS_NAMES = {
    0: "Recyclable",
    1: "Electronic",
    2: "Organic",
}

CLASS_KEYS = {
    0: "recyclable",
    1: "electronic",
    2: "organic",
}


# ============================================================
# FUNGSI BANTUAN
# ============================================================

def print_separator() -> None:
    print("\n" + "=" * 78)


def normalize_text(value) -> str:
    """
    Mengubah nilai kosong/NaN menjadi string kosong.
    """

    if pd.isna(value):
        return ""

    return str(value).strip()


def get_probability(
    row: pd.Series,
    model_prefix: str,
    label_id: int,
) -> float:
    """
    Mengambil probabilitas suatu kelas dari hasil model.
    """

    class_key = CLASS_KEYS[label_id]

    column_name = (
        f"{model_prefix}_prob_{class_key}"
    )

    return float(row[column_name])


def show_model_probabilities(
    row: pd.Series,
) -> None:
    """
    Menampilkan probabilitas dari ketiga model.
    """

    model_names = [
        ("b0", "EfficientNet-B0"),
        ("convnext", "ConvNeXt-Tiny"),
        ("b2", "EfficientNet-B2"),
    ]

    print("\nProbabilitas model:")

    print(
        f"{'Model':<20}"
        f"{'Recyclable':>13}"
        f"{'Electronic':>13}"
        f"{'Organic':>13}"
    )

    print("-" * 59)

    for model_prefix, model_name in model_names:
        recyclable = get_probability(
            row,
            model_prefix,
            0,
        )

        electronic = get_probability(
            row,
            model_prefix,
            1,
        )

        organic = get_probability(
            row,
            model_prefix,
            2,
        )

        print(
            f"{model_name:<20}"
            f"{recyclable:>13.4f}"
            f"{electronic:>13.4f}"
            f"{organic:>13.4f}"
        )


def save_progress(
    dataframe: pd.DataFrame,
) -> None:
    """
    Menyimpan hasil audit ke CSV.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )


def initialize_audit_columns(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Membuat kolom audit sebagai object agar dapat menerima
    teks, angka, maupun nilai kosong tanpa error Pandas.
    """

    dataframe = dataframe.copy()

    dataframe["manual_decision"] = pd.Series(
        [""] * len(dataframe),
        index=dataframe.index,
        dtype="object",
    )

    dataframe["final_label_id"] = pd.Series(
        [""] * len(dataframe),
        index=dataframe.index,
        dtype="object",
    )

    dataframe["final_label_name"] = pd.Series(
        [""] * len(dataframe),
        index=dataframe.index,
        dtype="object",
    )

    dataframe["reviewed_at"] = pd.Series(
        [""] * len(dataframe),
        index=dataframe.index,
        dtype="object",
    )

    return dataframe


def restore_previous_progress(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    """
    Mengambil keputusan yang sudah disimpan dari proses
    sebelumnya, jika file output sudah ada.
    """

    if not OUTPUT_FILE.exists():
        return candidates

    try:
        previous = pd.read_csv(
            OUTPUT_FILE,
            dtype=str,
            keep_default_na=False,
        )

    except Exception as error:
        print(
            "\nPeringatan: progress lama gagal dibaca."
        )

        print(error)

        return candidates

    if "relative_path" not in previous.columns:
        print(
            "\nPeringatan: progress lama tidak memiliki "
            "kolom relative_path."
        )

        return candidates

    previous = previous.drop_duplicates(
        subset=["relative_path"],
        keep="last",
    )

    previous_lookup = previous.set_index(
        "relative_path"
    )

    columns_to_restore = [
        "manual_decision",
        "final_label_id",
        "final_label_name",
        "reviewed_at",
    ]

    restored_count = 0

    for index, row in candidates.iterrows():
        relative_path = str(
            row["relative_path"]
        )

        if relative_path not in previous_lookup.index:
            continue

        previous_row = previous_lookup.loc[
            relative_path
        ]

        for column in columns_to_restore:
            if column not in previous_row.index:
                continue

            candidates.at[
                index,
                column,
            ] = normalize_text(
                previous_row[column]
            )

        if normalize_text(
            candidates.at[
                index,
                "manual_decision",
            ]
        ):
            restored_count += 1

    if restored_count > 0:
        print(
            f"Progress lama dipulihkan: "
            f"{restored_count} gambar."
        )

    return candidates


def load_candidates() -> pd.DataFrame:
    """
    Membaca sembilan kandidat yang sebelumnya mendapat
    keputusan RELABEL otomatis.
    """

    if not AUTO_REVIEW_FILE.exists():
        raise FileNotFoundError(
            "File auto-review tidak ditemukan:\n"
            f"{AUTO_REVIEW_FILE}"
        )

    dataframe = pd.read_csv(
        AUTO_REVIEW_FILE
    )

    required_columns = [
        "relative_path",
        "absolute_path",
        "filename",
        "label_id",
        "consensus_prediction",
        "review_decision",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            "Kolom berikut tidak ditemukan:\n"
            + "\n".join(missing_columns)
        )

    candidates = dataframe[
        dataframe["review_decision"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("RELABEL")
    ].copy()

    candidates = candidates.reset_index(
        drop=True
    )

    candidates = initialize_audit_columns(
        candidates
    )

    candidates = restore_previous_progress(
        candidates
    )

    return candidates


def print_instructions() -> None:
    print(
        """
Pilihan keputusan:

K = Pertahankan label asli
C = Gunakan label konsensus model
0 = Tetapkan sebagai Recyclable
1 = Tetapkan sebagai Electronic
2 = Tetapkan sebagai Organic
A = Ambiguous / tidak dapat dipastikan
X = Exclude / tidak layak digunakan
S = Lewati sementara
Q = Simpan dan keluar
"""
    )


def open_image(
    image_path: Path,
) -> None:
    """
    Membuka gambar dengan aplikasi default Windows.
    """

    if not image_path.exists():
        print(
            "\nPERINGATAN: file gambar tidak ditemukan."
        )

        return

    try:
        os.startfile(str(image_path))

        print(
            "\nGambar dibuka dengan aplikasi Photos."
        )

        print(
            "Gunakan Alt+Tab apabila jendela gambar "
            "berada di belakang VS Code."
        )

    except OSError as error:
        print(
            f"\nGagal membuka gambar: {error}"
        )


def get_user_choice() -> str:
    """
    Meminta pilihan keputusan sampai input valid.
    """

    valid_choices = {
        "K",
        "C",
        "0",
        "1",
        "2",
        "A",
        "X",
        "S",
        "Q",
    }

    while True:
        choice = input(
            "\nKeputusan [K/C/0/1/2/A/X/S/Q]: "
        ).strip().upper()

        if choice in valid_choices:
            return choice

        print(
            "Pilihan tidak dikenali. "
            "Masukkan K, C, 0, 1, 2, A, X, S, atau Q."
        )


def resolve_decision(
    choice: str,
    original_label: int,
    consensus_label: int,
) -> tuple[str, int | None]:
    """
    Mengubah input pengguna menjadi keputusan final
    dan label final.
    """

    if choice == "K":
        return "KEEP", original_label

    if choice == "C":
        if consensus_label == original_label:
            return "KEEP", original_label

        return "RELABEL", consensus_label

    if choice in {"0", "1", "2"}:
        selected_label = int(choice)

        if selected_label == original_label:
            return "KEEP", selected_label

        return "RELABEL", selected_label

    if choice == "A":
        return "AMBIGUOUS", None

    if choice == "X":
        return "EXCLUDE", None

    raise ValueError(
        f"Pilihan tidak dapat diproses: {choice}"
    )


def show_summary(
    candidates: pd.DataFrame,
) -> None:
    """
    Menampilkan ringkasan hasil audit.
    """

    decisions = (
        candidates["manual_decision"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace(
            "",
            "BELUM DIREVIEW",
        )
    )

    summary = decisions.value_counts()

    print("\nRingkasan keputusan:")
    print(summary.to_string())


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    print("=" * 78)
    print("AUDIT MANUAL KANDIDAT RELABEL — BDC 2026")
    print("=" * 78)

    candidates = load_candidates()

    total_candidates = len(candidates)

    reviewed_count = sum(
        bool(
            normalize_text(value)
        )
        for value in candidates[
            "manual_decision"
        ]
    )

    print(
        f"\nTotal kandidat    : "
        f"{total_candidates}"
    )

    print(
        f"Sudah direview    : "
        f"{reviewed_count}"
    )

    print(
        f"Belum direview    : "
        f"{total_candidates - reviewed_count}"
    )

    print(
        f"Hasil disimpan di : "
        f"{OUTPUT_FILE}"
    )

    print_instructions()

    if total_candidates == 0:
        print(
            "Tidak ada kandidat RELABEL yang ditemukan."
        )

        return

    for index, row in candidates.iterrows():
        existing_decision = normalize_text(
            row["manual_decision"]
        ).upper()

        # Kandidat yang sudah direview tidak ditampilkan lagi.
        if existing_decision:
            continue

        image_path = Path(
            str(row["absolute_path"])
        )

        original_label = int(
            row["label_id"]
        )

        consensus_label = int(
            row["consensus_prediction"]
        )

        print_separator()

        print(
            f"GAMBAR {index + 1}/{total_candidates}"
        )

        print(
            f"File            : "
            f"{row['filename']}"
        )

        print(
            f"Path            : "
            f"{image_path}"
        )

        print(
            f"Label asli      : "
            f"{original_label} — "
            f"{CLASS_NAMES[original_label]}"
        )

        print(
            f"Konsensus model : "
            f"{consensus_label} — "
            f"{CLASS_NAMES[consensus_label]}"
        )

        if (
            "mean_consensus_confidence"
            in row.index
            and not pd.isna(
                row[
                    "mean_consensus_confidence"
                ]
            )
        ):
            print(
                f"Mean confidence : "
                f"{float(row['mean_consensus_confidence']):.4f}"
            )

        show_model_probabilities(
            row
        )

        open_image(
            image_path
        )

        choice = get_user_choice()

        if choice == "Q":
            save_progress(
                candidates
            )

            print(
                "\nProgress sudah disimpan."
            )

            print(
                "Audit dihentikan sementara."
            )

            show_summary(
                candidates
            )

            return

        if choice == "S":
            print(
                "Gambar dilewati sementara."
            )

            save_progress(
                candidates
            )

            continue

        decision, final_label_id = (
            resolve_decision(
                choice=choice,
                original_label=(
                    original_label
                ),
                consensus_label=(
                    consensus_label
                ),
            )
        )

        candidates.at[
            index,
            "manual_decision",
        ] = decision

        candidates.at[
            index,
            "reviewed_at",
        ] = datetime.now().isoformat(
            timespec="seconds"
        )

        if final_label_id is None:
            candidates.at[
                index,
                "final_label_id",
            ] = ""

            candidates.at[
                index,
                "final_label_name",
            ] = ""

        else:
            candidates.at[
                index,
                "final_label_id",
            ] = int(final_label_id)

            candidates.at[
                index,
                "final_label_name",
            ] = CLASS_NAMES[
                int(final_label_id)
            ]

        save_progress(
            candidates
        )

        if final_label_id is None:
            print(
                f"Disimpan: {decision}"
            )

        else:
            print(
                f"Disimpan: {decision} → "
                f"{final_label_id} — "
                f"{CLASS_NAMES[final_label_id]}"
            )

    print_separator()
    print("AUDIT SELESAI")

    save_progress(
        candidates
    )

    show_summary(
        candidates
    )

    print(
        f"\nHasil tersimpan di:\n"
        f"{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()