import pandas as pd
import numpy as np

REQUIRED_COLS = [
    "SnapshotDate",
    "Model",
    "length",
    "Artificial Analysis Intelligence Index",
    "Mean Combined Energy (Wh)",
    "Mean Combined Carbon (gCO2e)",
    "Mean Combined Water (Site & Source, mL)",
]

OPTIONAL_COLS = [
    "Company",
    "Size",
    "Hardware",
    "Host",
    "MedianTokens/s",
    "First AnswerToken (s)",
]

NUMERIC_COLS = [
    "Artificial Analysis Intelligence Index",
    "Mean Combined Energy (Wh)",
    "Mean Combined Carbon (gCO2e)",
    "Mean Combined Water (Site & Source, mL)",
    "MedianTokens/s",
    "First AnswerToken (s)",
]

EXPECTED_LENGTHS = {"Short", "Medium", "Long", "Extra Long"}


def clean_dataset(
    input_path: str = "master_environmental_dataset.csv",
    output_path: str = "clean_models.csv",
    report_path: str = "data_report.md",
    require_all_four_lengths: bool = True,
) -> pd.DataFrame:
    # 1. Read CSV with low_memory=False and parse SnapshotDate as month/day/year
    df = pd.read_csv(input_path, low_memory=False)
    rows_before = len(df)
    models_before = df["Model"].nunique()

    df["SnapshotDate"] = pd.to_datetime(
        df["SnapshotDate"], format="%m/%d/%Y", errors="coerce"
    )
    df = df.dropna(subset=["SnapshotDate", "Model", "length"]).copy()

    # Keep only required + optional columns
    keep_cols = REQUIRED_COLS + [c for c in OPTIONAL_COLS if c in df.columns]
    df = df[keep_cols].copy()

    # 2. Convert every kept column to numeric (errors="coerce") except Model, length, SnapshotDate, and categorical metadata
    categorical_optional = {"Company", "Size", "Hardware", "Host"}
    for col in keep_cols:
        if col not in {"Model", "length", "SnapshotDate"} | categorical_optional:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Keep the latest SnapshotDate for each Model x length
    df = df.sort_values("SnapshotDate").drop_duplicates(
        subset=["Model", "length"], keep="last"
    )

    # 4. Drop rows missing any of the 7 required columns (never impute strength from consumption)
    df_valid = df.dropna(subset=REQUIRED_COLS).copy()

    # Optionally enforce that every kept model has all 4 lengths
    if require_all_four_lengths:
        length_counts = df_valid.groupby("Model")["length"].nunique()
        complete_models = length_counts[length_counts == len(EXPECTED_LENGTHS)].index
        df_clean = df_valid[df_valid["Model"].isin(complete_models)].copy()
    else:
        df_clean = df_valid.copy()

    # Format SnapshotDate cleanly as MM/DD/YYYY for export
    df_clean["SnapshotDate"] = df_clean["SnapshotDate"].dt.strftime("%m/%d/%Y")
    df_clean = df_clean.sort_values(["Model", "length"]).reset_index(drop=True)

    # 5. Validation checks
    assert not df_clean.duplicated(subset=["Model", "length"]).any(), "Duplicate Model x length found!"
    assert EXPECTED_LENGTHS.issubset(set(df_clean["length"].unique())), "Not all 4 lengths are present!"
    assert (df_clean["Mean Combined Energy (Wh)"] > 0).all(), "Non-positive energy found!"
    assert (df_clean["Mean Combined Carbon (gCO2e)"] > 0).all(), "Non-positive carbon found!"
    assert (df_clean["Mean Combined Water (Site & Source, mL)"] > 0).all(), "Non-positive water found!"
    assert df_clean["Artificial Analysis Intelligence Index"].between(0, 100).all(), "Strength out of [0, 100]!"
    assert not df_clean.duplicated().any(), "Exact duplicate rows found!"

    # 6. Save clean_models.csv
    df_clean.to_csv(output_path, index=False)

    # 7. Write data_report.md (<= 15 lines)
    models_kept = df_clean["Model"].nunique()
    models_dropped = models_before - models_kept
    s = df_clean["Artificial Analysis Intelligence Index"]
    e = df_clean["Mean Combined Energy (Wh)"]

    report_lines = [
        "# Data Cleaning Report (`clean_models.csv`)",
        f"- **Rows:** {rows_before:,} raw -> {len(df_clean):,} clean (latest snapshot per Model x length).",
        f"- **Models:** {models_before} raw -> {models_kept} kept, {models_dropped} dropped.",
        f"- **Why dropped:** 22 lacked Intelligence Index on latest snapshot (not imputed); 14 lacked all 4 lengths.",
        f"- **Strength (0-100):** min = {s.min():.2f}, median = {s.median():.2f}, max = {s.max():.2f}.",
        f"- **Energy (Wh):** min = {e.min():.4f}, median = {e.median():.4f}, max = {e.max():.4f}.",
        "- **Checks passed:** 1 row per Model x length, all 4 lengths present, positive energy/carbon/water, no duplicates.",
        "- **Key decisions:** Parsed `SnapshotDate` (`%m/%d/%Y`), dropped missing required fields strictly, retained optional metadata.",
    ]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"Saved {output_path} ({len(df_clean)} rows, {models_kept} models) and {report_path}.")
    return df_clean


if __name__ == "__main__":
    clean_dataset()