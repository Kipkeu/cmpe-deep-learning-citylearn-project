# src/data_loading.py

import pandas as pd
from pathlib import Path


def load_and_merge_data(data_path: str) -> pd.DataFrame:
    """
    Load all building CSVs and merge with weather data.
    Returns a single DataFrame containing:
    - building features
    - weather features
    - building_idx
    - heating_demand
    """

    data_path = Path(data_path)

    # Load buildings
    building_files = list(data_path.glob("resstock-amy2018-2021-release-1-*.csv"))
    dfs = []

    for f in building_files:
        df = pd.read_csv(f)
        df["building_id"] = f.stem
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)

    # Load weather
    weather_df = pd.read_csv(data_path / "weather.csv")

    # Repeat weather per building
    num_buildings = full_df["building_id"].nunique()
    weather_repeated = pd.concat([weather_df] * num_buildings, ignore_index=True)

    # Merge by row order
    full_df = pd.concat(
        [full_df.reset_index(drop=True),
         weather_repeated.reset_index(drop=True)],
        axis=1
    )

    # Encode building index
    full_df["building_idx"] = full_df["building_id"].astype("category").cat.codes
    full_df = full_df.drop(columns=["building_id"])

    return full_df
