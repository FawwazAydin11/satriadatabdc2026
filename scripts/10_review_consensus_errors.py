from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps


# ============================================================
# KONFIGURASI
# ============================================================

PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")

COMPARISON_FILE = (
    PROJECT_DIR
    / "reports"
    / "three_model_ensemble_fold0"
    / "three_model_prediction_comparison.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "consensus_error_review"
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

CONTACT_SHEET_COLUMNS = 4
CONTACT_SHEET_ROWS = 4
IMAGES_PER_PAGE = (
    CONTACT_SHEET_COLUMNS
    * CONTACT_SHEET_ROWS
)

TILE_WIDTH = 330
TILE_HEIGHT = 320

HEADER_HEIGHT = 70
IMAGE_BOX_WIDTH = 300
IMAGE_BOX_HEIGHT = 215


# ============================================================
# FUNGSI BANTUAN
# ============================================================

def print_stage(
    number: int,
    title: str,
) -> None:
    print("\n" + "=" * 80)
    print(f"TAHAP {number}: {title}")
    print("=" * 80)


def parse_boolean(value) -> bool:
    """
    Menangani kolom boolean yang mungkin terbaca sebagai
    True/False maupun string.
    """

    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def load_font(
    size: int,
    bold: bool = False,
):
    """
    Mencoba memakai Arial di Windows.
    Kalau tidak tersedia, gunakan font bawaan Pillow.
    """

    possible_paths = []

    if bold:
        possible_paths.extend(
            [
                Path(r"C:\Windows\Fonts\arialbd.ttf"),
                Path(r"C:\Windows\Fonts\segoeuib.ttf"),
            ]
        )
    else:
        possible_paths.extend(
            [
                Path(r"C:\Windows\Fonts\arial.ttf"),
                Path(r"C:\Windows\Fonts\segoeui.ttf"),
            ]
        )

    for font_path in possible_paths:
        if font_path.exists():
            return ImageFont.truetype(
                str(font_path),
                size=size,
            )

    return ImageFont.load_default()


TITLE_FONT = load_font(22, bold=True)
LABEL_FONT = load_font(15, bold=True)
TEXT_FONT = load_font(14)
SMALL_FONT = load_font(12)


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


def calculate_consensus_confidence(
    row: pd.Series,
) -> float:
    consensus_label = int(
        row["consensus_prediction"]
    )

    b0_probability = get_probability(
        row,
        "b0",
        consensus_label,
    )

    convnext_probability = get_probability(
        row,
        "convnext",
        consensus_label,
    )

    b2_probability = get_probability(
        row,
        "b2",
        consensus_label,
    )

    return (
        b0_probability
        + convnext_probability
        + b2_probability
    ) / 3


def truncate_text(
    text: str,
    max_length: int,
) -> str:
    if len(text) <= max_length:
        return text

    return text[: max_length - 3] + "..."


# ============================================================
# MEMBUAT CONTACT SHEET
# ============================================================

def create_contact_sheet_page(
    dataframe: pd.DataFrame,
    output_path: Path,
    page_title: str,
    page_number: int,
    total_pages: int,
) -> None:
    sheet_width = (
        CONTACT_SHEET_COLUMNS
        * TILE_WIDTH
    )

    sheet_height = (
        HEADER_HEIGHT
        + CONTACT_SHEET_ROWS
        * TILE_HEIGHT
    )

    sheet = Image.new(
        "RGB",
        (
            sheet_width,
            sheet_height,
        ),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    draw.text(
        (20, 12),
        page_title,
        fill="black",
        font=TITLE_FONT,
    )

    draw.text(
        (20, 42),
        (
            f"Halaman {page_number}/{total_pages} "
            f"— {len(dataframe)} gambar"
        ),
        fill="black",
        font=TEXT_FONT,
    )

    for position, (_, row) in enumerate(
        dataframe.iterrows()
    ):
        column_number = (
            position
            % CONTACT_SHEET_COLUMNS
        )

        row_number = (
            position
            // CONTACT_SHEET_COLUMNS
        )

        tile_left = (
            column_number
            * TILE_WIDTH
        )

        tile_top = (
            HEADER_HEIGHT
            + row_number
            * TILE_HEIGHT
        )

        # Garis pembatas tile
        draw.rectangle(
            [
                tile_left + 4,
                tile_top + 4,
                tile_left + TILE_WIDTH - 4,
                tile_top + TILE_HEIGHT - 4,
            ],
            outline="gray",
            width=1,
        )

        image_path = Path(
            row["absolute_path"]
        )

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")

                thumbnail = ImageOps.contain(
                    image,
                    (
                        IMAGE_BOX_WIDTH,
                        IMAGE_BOX_HEIGHT,
                    ),
                )

        except Exception:
            thumbnail = Image.new(
                "RGB",
                (
                    IMAGE_BOX_WIDTH,
                    IMAGE_BOX_HEIGHT,
                ),
                "white",
            )

            thumbnail_draw = ImageDraw.Draw(
                thumbnail
            )

            thumbnail_draw.text(
                (20, 90),
                "Gambar gagal dibuka",
                fill="red",
                font=TEXT_FONT,
            )

        image_left = (
            tile_left
            + (
                TILE_WIDTH
                - thumbnail.width
            )
            // 2
        )

        image_top = (
            tile_top + 8
        )

        sheet.paste(
            thumbnail,
            (
                image_left,
                image_top,
            ),
        )

        text_left = tile_left + 12
        text_top = tile_top + 228

        true_label = int(
            row["label_id"]
        )

        predicted_label = int(
            row["consensus_prediction"]
        )

        true_class = CLASS_NAMES[
            true_label
        ]

        predicted_class = CLASS_NAMES[
            predicted_label
        ]

        filename = truncate_text(
            str(row["filename"]),
            34,
        )

        confidence = float(
            row["consensus_confidence"]
        )

        b0_probability = get_probability(
            row,
            "b0",
            predicted_label,
        )

        convnext_probability = get_probability(
            row,
            "convnext",
            predicted_label,
        )

        b2_probability = get_probability(
            row,
            "b2",
            predicted_label,
        )

        draw.text(
            (text_left, text_top),
            filename,
            fill="black",
            font=LABEL_FONT,
        )

        draw.text(
            (
                text_left,
                text_top + 21,
            ),
            f"Label asli : {true_class}",
            fill="black",
            font=TEXT_FONT,
        )

        draw.text(
            (
                text_left,
                text_top + 40,
            ),
            f"Prediksi   : {predicted_class}",
            fill="red",
            font=TEXT_FONT,
        )

        draw.text(
            (
                text_left,
                text_top + 59,
            ),
            (
                f"Mean confidence: "
                f"{confidence:.4f}"
            ),
            fill="black",
            font=SMALL_FONT,
        )

        draw.text(
            (
                text_left,
                text_top + 76,
            ),
            (
                f"B0 {b0_probability:.3f} | "
                f"Conv {convnext_probability:.3f} | "
                f"B2 {b2_probability:.3f}"
            ),
            fill="black",
            font=SMALL_FONT,
        )

    sheet.save(
        output_path,
        quality=95,
    )


def create_contact_sheets(
    dataframe: pd.DataFrame,
) -> None:
    contact_sheet_dir = (
        OUTPUT_DIR
        / "contact_sheets"
    )

    contact_sheet_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    grouped = dataframe.groupby(
        [
            "label_id",
            "consensus_prediction",
        ],
        sort=True,
    )

    for (
        true_label,
        predicted_label,
    ), group_df in grouped:
        group_df = group_df.sort_values(
            by="consensus_confidence",
            ascending=False,
        ).reset_index(drop=True)

        true_class = CLASS_NAMES[
            int(true_label)
        ]

        predicted_class = CLASS_NAMES[
            int(predicted_label)
        ]

        total_pages = math.ceil(
            len(group_df)
            / IMAGES_PER_PAGE
        )

        for page_index in range(
            total_pages
        ):
            start_index = (
                page_index
                * IMAGES_PER_PAGE
            )

            end_index = (
                start_index
                + IMAGES_PER_PAGE
            )

            page_df = group_df.iloc[
                start_index:end_index
            ]

            safe_true = true_class.lower()
            safe_predicted = (
                predicted_class.lower()
            )

            filename = (
                f"true_{safe_true}"
                f"__pred_{safe_predicted}"
                f"__page_{page_index + 1:02d}.jpg"
            )

            page_title = (
                f"Label {true_class} "
                f"→ Konsensus {predicted_class}"
            )

            create_contact_sheet_page(
                dataframe=page_df,
                output_path=(
                    contact_sheet_dir
                    / filename
                ),
                page_title=page_title,
                page_number=page_index + 1,
                total_pages=total_pages,
            )


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main() -> None:
    print("=" * 80)
    print("REVIEW KESALAHAN KONSENSUS TIGA MODEL")
    print("=" * 80)

    if not COMPARISON_FILE.exists():
        raise FileNotFoundError(
            "File perbandingan prediksi tidak ditemukan:\n"
            f"{COMPARISON_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print_stage(
        1,
        "MEMBACA HASIL ENSEMBLE",
    )

    dataframe = pd.read_csv(
        COMPARISON_FILE
    )

    dataframe[
        "all_models_agree"
    ] = dataframe[
        "all_models_agree"
    ].apply(parse_boolean)

    dataframe[
        "ensemble_correct"
    ] = dataframe[
        "ensemble_correct"
    ].apply(parse_boolean)

    print(
        f"Total validation: "
        f"{len(dataframe):,}"
    )

    print_stage(
        2,
        "MENCARI KESALAHAN KONSENSUS",
    )

    consensus_errors = dataframe[
        (
            dataframe[
                "all_models_agree"
            ]
        )
        & (
            ~dataframe[
                "ensemble_correct"
            ]
        )
    ].copy()

    consensus_errors[
        "consensus_prediction"
    ] = consensus_errors[
        "b0_prediction"
    ].astype(int)

    # Validasi bahwa semua model memang sepakat
    agreement_check = (
        (
            consensus_errors[
                "b0_prediction"
            ]
            == consensus_errors[
                "convnext_prediction"
            ]
        )
        & (
            consensus_errors[
                "b0_prediction"
            ]
            == consensus_errors[
                "b2_prediction"
            ]
        )
    )

    if not agreement_check.all():
        raise RuntimeError(
            "Ada baris yang ditandai sepakat, "
            "tetapi prediksi model berbeda."
        )

    consensus_errors[
        "consensus_confidence"
    ] = consensus_errors.apply(
        calculate_consensus_confidence,
        axis=1,
    )

    consensus_errors[
        "original_class"
    ] = consensus_errors[
        "label_id"
    ].map(CLASS_NAMES)

    consensus_errors[
        "consensus_class"
    ] = consensus_errors[
        "consensus_prediction"
    ].map(CLASS_NAMES)

    consensus_errors[
        "review_decision"
    ] = ""

    consensus_errors[
        "reviewed_label_id"
    ] = ""

    consensus_errors[
        "reviewed_label_name"
    ] = ""

    consensus_errors[
        "review_notes"
    ] = ""

    consensus_errors = (
        consensus_errors
        .sort_values(
            by=[
                "label_id",
                "consensus_prediction",
                "consensus_confidence",
            ],
            ascending=[
                True,
                True,
                False,
            ],
        )
        .reset_index(drop=True)
    )

    print(
        f"Kesalahan konsensus: "
        f"{len(consensus_errors):,}"
    )

    print_stage(
        3,
        "RINGKASAN PASANGAN KESALAHAN",
    )

    pair_summary = (
        consensus_errors
        .groupby(
            [
                "original_class",
                "consensus_class",
            ]
        )
        .agg(
            count=(
                "filename",
                "size",
            ),
            mean_confidence=(
                "consensus_confidence",
                "mean",
            ),
            min_confidence=(
                "consensus_confidence",
                "min",
            ),
            max_confidence=(
                "consensus_confidence",
                "max",
            ),
        )
        .reset_index()
        .sort_values(
            by="count",
            ascending=False,
        )
    )

    print(
        pair_summary.to_string(
            index=False
        )
    )

    print_stage(
        4,
        "MENYIMPAN CSV REVIEW",
    )

    review_columns = [
        "relative_path",
        "absolute_path",
        "filename",
        "label_id",
        "original_class",
        "consensus_prediction",
        "consensus_class",
        "consensus_confidence",
        "b0_prediction",
        "convnext_prediction",
        "b2_prediction",
        "b0_prob_recyclable",
        "b0_prob_electronic",
        "b0_prob_organic",
        "convnext_prob_recyclable",
        "convnext_prob_electronic",
        "convnext_prob_organic",
        "b2_prob_recyclable",
        "b2_prob_electronic",
        "b2_prob_organic",
        "review_decision",
        "reviewed_label_id",
        "reviewed_label_name",
        "review_notes",
    ]

    review_file = (
        OUTPUT_DIR
        / "consensus_errors_review.csv"
    )

    consensus_errors[
        review_columns
    ].to_csv(
        review_file,
        index=False,
        encoding="utf-8-sig",
    )

    pair_summary.to_csv(
        OUTPUT_DIR
        / "consensus_error_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"CSV review: {review_file}")

    print_stage(
        5,
        "MEMBUAT CONTACT SHEET",
    )

    create_contact_sheets(
        consensus_errors
    )

    contact_sheet_files = list(
        (
            OUTPUT_DIR
            / "contact_sheets"
        ).glob("*.jpg")
    )

    print(
        f"Contact sheet dibuat: "
        f"{len(contact_sheet_files):,}"
    )

    print_stage(
        6,
        "SELESAI",
    )

    print(
        f"Jumlah kandidat review : "
        f"{len(consensus_errors):,}"
    )

    print(
        f"Lokasi output          : "
        f"{OUTPUT_DIR}"
    )

    print("\nKolom review_decision dapat diisi dengan:")

    print(
        "- KEEP       : label asli dianggap benar"
    )

    print(
        "- RELABEL    : label asli diduga salah"
    )

    print(
        "- AMBIGUOUS  : gambar memiliki lebih dari "
        "satu interpretasi"
    )

    print(
        "- EXCLUDE    : gambar tidak layak digunakan"
    )

    print(
        "\nJangan memindahkan atau menghapus gambar "
        "sebelum review selesai."
    )


if __name__ == "__main__":
    main()