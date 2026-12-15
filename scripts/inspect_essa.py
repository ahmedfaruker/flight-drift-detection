"""Print a short summary of one daily ESSA feather file.

Usage:
    pip install pandas pyarrow
    python scripts/inspect_essa.py data/essa/ESSA_20210901.feather
"""
import sys

import pandas as pd

TIME_NAMES = ["time", "timestamp", "event_time"]
ID_NAMES = ["icao24", "callsign", "flight_id"]


def main(path):
    df = pd.read_feather(path)
    print("rows, cols:", df.shape)

    print("\n--- columns: dtype, missing % ---")
    missing = (df.isna().mean() * 100).round(2)
    print(pd.DataFrame({"dtype": df.dtypes.astype(str), "missing_%": missing}).to_string())

    print("\n--- first rows ---")
    print(df.head(3).T.to_string())

    print("\n--- numeric ranges ---")
    print(df.describe(include="number").T[["min", "50%", "max"]].to_string())

    ids = [c for c in ID_NAMES if c in df.columns]
    time_col = next((c for c in TIME_NAMES if c in df.columns), None)
    if not ids or time_col is None:
        print("\nid or time column not recognised, send the column list above")
        return

    print("\n--- tracks grouped by", ids, "---")
    df = df.sort_values(ids + [time_col])
    groups = df.groupby(ids, sort=False)
    print("track count:", groups.ngroups)
    print("points per track:")
    print(groups.size().describe().round(1).to_string())

    step = groups[time_col].diff().dropna()
    if pd.api.types.is_timedelta64_dtype(step):
        step = step.dt.total_seconds()
    print("\nmost common time steps in seconds (share):")
    print(step.value_counts(normalize=True).head(5).round(3).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
