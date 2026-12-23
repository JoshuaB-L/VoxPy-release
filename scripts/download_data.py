#!/usr/bin/env python3
"""Download the VoxPy input data from Zenodo (https://doi.org/10.5281/zenodo.25241797)
and put the files where the configuration files expect them.

usage: python scripts/download_data.py [--whole]
"""
import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/api/records/25241797"
ROOT = Path(__file__).resolve().parent.parent
SUBPLOT = "scanpos_1_britz_oak_1cm_leaf_wood_transect_tree_id.asc"
WHOLE = "scanpos_1_britz_oak_1cm_leaf_wood.asc"
CLOUDS = {SUBPLOT: "data/voxpy/britz_oak_1cm_segmented_transect/asc/tree_id",
          WHOLE: "data/voxpy/britz_oak_1cm_segmented_whole"}


def download(entry, target):
    """Stream one file of the record to target and check its md5 sum."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part, digest = target.with_name(target.name + ".part"), hashlib.md5()
    print(f"downloading {entry['key']} ({entry['size'] / 1e6:.0f} MB)", flush=True)
    with urllib.request.urlopen(entry["links"]["self"]) as source, open(part, "wb") as out:
        for chunk in iter(lambda: source.read(1 << 22), b""):
            out.write(chunk)
            digest.update(chunk)
    if entry["checksum"] != "md5:" + digest.hexdigest():
        part.unlink()
        raise SystemExit(f"checksum of {entry['key']} does not match, please try again")
    part.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--whole", action="store_true", help="also download the whole-plot point cloud (8.5 GB)")
    args = parser.parse_args()
    with urllib.request.urlopen(RECORD) as reply:
        files = {f["key"]: f for f in json.load(reply)["files"]}

    archive = ROOT / "data" / "input_data.zip"
    if not archive.exists():
        download(files["input_data.zip"], archive)
    prefix = "input_data/input/calibration_models/"
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith(prefix) and not name.endswith("/"):
                target = ROOT / "input" / "calibration_models" / name[len(prefix):]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
    for name, folder in CLOUDS.items():
        target = ROOT / folder / name
        if (name == SUBPLOT or args.whole) and not target.exists():
            download(files[name], target)
    print("done")


if __name__ == "__main__":
    main()
