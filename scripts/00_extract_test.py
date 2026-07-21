from pathlib import Path
import zipfile

from tqdm import tqdm


PROJECT_DIR = Path(r"D:\Satria Data\BDC 2026")
OUTPUT_DIR = PROJECT_DIR / "data" / "test"

EXPECTED_TEST_FILES = 1_458


def find_test_zip() -> Path:
    candidates = sorted(
        path
        for path in PROJECT_DIR.glob("*.zip")
        if "test" in path.name.lower()
    )

    if not candidates:
        raise FileNotFoundError(
            "File ZIP test tidak ditemukan di:\n"
            f"{PROJECT_DIR}"
        )

    if len(candidates) > 1:
        print("Ditemukan beberapa ZIP test:")

        for index, path in enumerate(candidates, start=1):
            print(f"{index}. {path.name}")

        print(f"\nMenggunakan: {candidates[0].name}")

    return candidates[0]


def main() -> None:
    test_zip = find_test_zip()

    print("=" * 70)
    print("EKSTRAK DATA TEST BDC SATRIA DATA 2026")
    print("=" * 70)
    print(f"File ZIP : {test_zip}")
    print(f"Tujuan   : {OUTPUT_DIR}")

    if not zipfile.is_zipfile(test_zip):
        raise ValueError(
            f"File bukan ZIP valid:\n{test_zip}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(test_zip, "r") as archive:
        members = [
            member
            for member in archive.infolist()
            if not member.is_dir()
        ]

        print(f"Jumlah file dalam ZIP: {len(members):,}\n")

        extracted = 0
        skipped = 0

        for member in tqdm(
            members,
            desc="Mengekstrak test",
            unit="file",
        ):
            target_path = OUTPUT_DIR / member.filename

            if (
                target_path.exists()
                and target_path.is_file()
                and target_path.stat().st_size == member.file_size
            ):
                skipped += 1
                continue

            archive.extract(member, OUTPUT_DIR)
            extracted += 1

    extracted_files = [
        path
        for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
    ]

    print("\n" + "=" * 70)
    print("EKSTRAKSI SELESAI")
    print("=" * 70)
    print(f"File baru diekstrak : {extracted:,}")
    print(f"File dilewati       : {skipped:,}")
    print(f"Total file hasil    : {len(extracted_files):,}")
    print(f"Lokasi hasil        : {OUTPUT_DIR}")

    if len(extracted_files) == EXPECTED_TEST_FILES:
        print("\n✅ Jumlah test sesuai: 1.458 file.")
    else:
        print(
            "\n⚠️ Jumlah test belum sesuai.\n"
            f"Ditemukan : {len(extracted_files):,}\n"
            f"Seharusnya: {EXPECTED_TEST_FILES:,}"
        )


if __name__ == "__main__":
    main()