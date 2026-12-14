import csv
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SOURCE_PATH = BASE_DIR / "cybershield_600_messages.csv"
OUTPUT_PATH = BASE_DIR / "mit_appinventor_dataset.csv"
LABEL_MAP = {
    "likely legitimate": "legitimate",
    "phishing": "phishing",
    "spam": "phishing",
}


def main() -> None:
    with SOURCE_PATH.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != [
            "id",
            "text",
            "language",
            "label",
            "source",
            "is_simulated",
        ]:
            raise ValueError(f"Unexpected source columns: {reader.fieldnames}")

        rows = [
            {
                "text": row["text"].strip(),
                "label": LABEL_MAP[row["label"].strip().lower()],
            }
            for row in reader
            if row["text"].strip() and row["label"].strip()
        ]

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Exported {len(rows)} rows to {OUTPUT_PATH.name}.")


if __name__ == "__main__":
    main()
