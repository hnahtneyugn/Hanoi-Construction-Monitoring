import rasterio
import numpy as np

for year in [2018, 2019, 2020, 2021, 2022, 2023]:
    with rasterio.open(f"../../data/final_labels/label_{year}.tif") as src:
        label = src.read(1)
    total_pixels = label.size
    background = (label == 0).sum()
    print(f"{year}: total={total_pixels}, background={background}, "
          f"background_pct={100*background/total_pixels:.2f}%")