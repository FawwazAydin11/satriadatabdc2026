from pathlib import Path
import zipfile

from tqdm import tqdm


ZIP_PATH = Path(
    r"D:\Satria Data\BDC 2026\train-20260715T133414Z-1-001.zip"
)

OUTPUT_DIR = Path(
    r"D:\Satria Data\BDC 2026\data\train"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("EKSTRAK DATA TRAIN BDC SATRIA DATA 2026")
print("=" * 70)
print(f"File ZIP : {ZIP_PATH}")
print(f"Tujuan   : {OUTPUT_DIR}")

with zipfile.ZipFile(ZIP_PATH, "r") as archive:
    members = archive.infolist()

    print(f"Jumlah file: {len(members):,}\n")

    extracted = 0
    skipped = 0

    for member in tqdm(
        members,
        desc="Mengekstrak train",
        unit="file",
    ):
        target_path = OUTPUT_DIR / member.filename

        # Melewati file yang sudah pernah diekstrak dengan ukuran sama
        if (
            target_path.exists()
            and target_path.is_file()
            and target_path.stat().st_size == member.file_size
        ):
            skipped += 1
            continue

        archive.extract(member, OUTPUT_DIR)
        extracted += 1

print("\n" + "=" * 70)
print("EKSTRAKSI SELESAI")
print("=" * 70)
print(f"File baru diekstrak : {extracted:,}")
print(f"File dilewati       : {skipped:,}")
print(f"Lokasi hasil        : {OUTPUT_DIR}")