"""
Download selected CIC-IDS2017 MachineLearningCSV files into data/raw/CIC-IDS2017/.

Default files downloaded:
  1. Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv      (Benign + DDoS)
  2. Monday-WorkingHours.pcap_ISCX.csv                     (Benign-only day)
  3. Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv  (Benign + PortScan, for unseen-attack eval)

Pass --all to download all 8 CSV files.
"""

from __future__ import annotations

import argparse
import pathlib
import urllib.request

BASE_URL = "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main"

DEFAULT_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
]

ALL_FILES = [
    *DEFAULT_FILES,
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
]


def download_files(files: list[str], out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[SKIP] {name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        url = f"{BASE_URL}/{name}"
        print(f"[DOWN] {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"[DONE] {name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CIC-IDS2017 CSV files.")
    parser.add_argument("--all", action="store_true", help="Download all 8 CSV files.")
    parser.add_argument(
        "--out-dir",
        default=str(pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" / "CIC-IDS2017"),
        help="Target directory for CSV files.",
    )
    args = parser.parse_args()
    target_files = ALL_FILES if args.all else DEFAULT_FILES
    download_files(target_files, pathlib.Path(args.out_dir))


if __name__ == "__main__":
    main()
