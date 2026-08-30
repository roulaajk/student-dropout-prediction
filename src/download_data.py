"""
Download the UCI 'Predict Students' Dropout and Academic Success' dataset.

Source: UCI Machine Learning Repository, dataset 697.
Licence: CC BY 4.0 — free to use and redistribute with attribution.
"""

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"
DEST = Path("data/raw")


def download():
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"Downloading from {URL}")
    with urlopen(URL) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(DEST)
        print("Extracted:")
        for name in archive.namelist():
            print(f"  {name}")


if __name__ == "__main__":
    download()
