# Owner: Person 3
# Builds task_scores.csv from the organisers' master_environmental_dataset.csv (no outside data).
# One row per model: Coding, Math, Instructions (0-100 benchmark scores).
#   python make_task_scores.py
import pandas as pd

MASTER = "master_environmental_dataset.csv"
CLEAN = "clean_models.csv"
OUT = "task_scores.csv"

LIVECODE = "LiveCodeBench (Coding)"
SCICODE = "SciCode (Coding)"
AIME = "AIME 2025 (Competition Math)"
IFBENCH = "IFBench (Instruction Following)"


def to_number(col):
    # the dataset stores scores like "85%"
    return pd.to_numeric(col.astype(str).str.replace("%", "", regex=False), errors="coerce")


def main():
    d = pd.read_csv(MASTER, low_memory=False)
    d["SnapshotDate"] = pd.to_datetime(d["SnapshotDate"], format="%m/%d/%Y", errors="coerce")
    d = d.dropna(subset=["SnapshotDate", "Model"]).sort_values("SnapshotDate")
    keep = pd.read_csv(CLEAN)["Model"].unique()
    d = d[d["Model"].isin(keep)]
    for c in [LIVECODE, SCICODE, AIME, IFBENCH]:
        d[c] = to_number(d[c])
    # latest non-empty value for each model
    last = d.groupby("Model")[[LIVECODE, SCICODE, AIME, IFBENCH]].last()
    out = pd.DataFrame({
        "Model": last.index,
        "Coding": last[[LIVECODE, SCICODE]].mean(axis=1).values,   # average of LiveCodeBench and SciCode
        "Math": last[AIME].values,                                  # AIME 2025
        "Instructions": last[IFBENCH].values,                       # IFBench
    })
    out.round(1).to_csv(OUT, index=False)
    print(f"Saved {OUT}: {len(out)} models, missing values:")
    print(out[["Coding", "Math", "Instructions"]].isna().sum().to_string())


if __name__ == "__main__":
    main()
