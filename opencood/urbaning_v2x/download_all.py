"""
Download all UrbanIng-V2X sequences, labels and metadata from Harvard Dataverse.

The CARLA digital twin is skipped. Files that already exist with the right
MD5 are skipped too, so the script can simply be started again after a break.

Usage: python download_all.py <download_dir>
"""
import os
import subprocess
import sys

from pyDataverse.api import NativeApi
from urbaning.data.download import compute_md5

URL = "https://dataverse.harvard.edu"
DOI = "doi:10.7910/DVN/A9LPY7"


def download(file_id, path, md5, tries=3):
    """Download one file with curl; True once its MD5 is right."""
    for attempt in range(tries):
        subprocess.run(["curl", "-sS", "-L", "--retry", "5", "-o", path,
                        f"{URL}/api/access/datafile/{file_id}"], check=False)
        if compute_md5(path) == md5:
            return True
        print(f"MD5 mismatch, retry {attempt + 1}: {os.path.basename(path)}",
              flush=True)
    return False


def main():
    out = sys.argv[1]
    files = NativeApi(URL).get_dataset(DOI).json()["data"]["latestVersion"]["files"]
    files = [f for f in files if "digital_twin" not in f["label"]]
    print(f"{len(files)} files to check", flush=True)

    for i, f in enumerate(files, 1):
        folder = os.path.join(out, f.get("directoryLabel", ""))
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f["label"])
        md5 = f["dataFile"]["md5"]

        if os.path.isfile(path) and compute_md5(path) == md5:
            print(f"({i}/{len(files)}) skip {f['label']}", flush=True)
            continue
        if not download(f["dataFile"]["id"], path, md5):
            print(f"FAILED {f['label']}", flush=True)
            continue
        size_gb = os.path.getsize(path) / 1e9
        print(f"({i}/{len(files)}) ok {f['label']} {size_gb:.2f} GB", flush=True)
    print("DOWNLOAD ALL DONE", flush=True)


if __name__ == "__main__":
    main()
