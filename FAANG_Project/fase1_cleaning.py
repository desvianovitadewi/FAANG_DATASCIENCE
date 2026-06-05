from __future__ import annotations

from pathlib import Path

from faang_utils import (
    CLEANING_SUMMARY_PATH,
    OUTLIER_SUMMARY_PATH,
    PROCESSED_DATA_PATH,
    load_and_clean_all_stocks,
    save_cleaned_outputs,
)


def main() -> None:
    cleaned_all, summary_frame = load_and_clean_all_stocks()
    save_cleaned_outputs(cleaned_all, summary_frame)

    print("FAANG cleaning selesai.")
    print(f"Cleaned dataset: {Path(PROCESSED_DATA_PATH)}")
    print(f"Cleaning summary: {Path(CLEANING_SUMMARY_PATH)}")
    print(f"Outlier summary: {Path(OUTLIER_SUMMARY_PATH)}")


if __name__ == "__main__":
    main()
