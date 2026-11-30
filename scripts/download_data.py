"""
Downloads COIL-20 into data/. By default this is the unprocessed version
(5 objects, 72 photos each), which is what the results were made with.

    python scripts/download_data.py
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--processed", action="store_true", help="the cropped 20 object version instead")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    url = BASE_URL + ("coil-20-proc.zip" if args.processed else "coil-20-unproc.zip")

    with urllib.request.urlopen(url) as response:
        payload = response.read()

    count = 0
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in archive.namelist():
            if name.lower().endswith(".png"):
                (out / Path(name).name).write_bytes(archive.read(name))
                count += 1
    print(f"saved {count} images to {out}/")


if __name__ == "__main__":
    main()
