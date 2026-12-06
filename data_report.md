# Data Cleaning Report (`clean_models.csv`)
- **Rows:** 59,926 raw -> 184 clean (latest snapshot per Model x length).
- **Models:** 82 raw -> 46 kept, 36 dropped.
- **Why dropped:** 22 lacked Intelligence Index on latest snapshot (not imputed); 14 lacked all 4 lengths.
- **Strength (0-100):** min = 6.00, median = 26.50, max = 45.00.
- **Energy (Wh):** min = 0.0840, median = 3.7997, max = 45.2137.
- **Checks passed:** 1 row per Model x length, all 4 lengths present, positive energy/carbon/water, no duplicates.
- **Key decisions:** Parsed `SnapshotDate` (`%m/%d/%Y`), dropped missing required fields strictly, retained optional metadata.
