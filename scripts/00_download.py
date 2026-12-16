"""Download the raw THINGS-EEG2 recordings and the THINGSplus labels (about 140 GB)."""

import argparse
import json
import shutil
import urllib.request
import zipfile

from eeg2concept import config

FIGSHARE_ARTICLE = "https://api.figshare.com/v2/articles/18470912"
LABEL_FILES = {
    "image_metadata.npy": "https://osf.io/download/qkgtf/",
    "category53_wide-format.tsv": "https://osf.io/download/pa9ry/",
}


def download(url, path):
    """Download one file unless it exists."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    partial.rename(path)


def main():
    """Download the labels and the recordings of the chosen participants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participants", type=int, nargs="*", default=config.PARTICIPANTS)
    participants = parser.parse_args().participants
    for name, url in LABEL_FILES.items():
        download(url, config.DATA / name)
    with urllib.request.urlopen(FIGSHARE_ARTICLE) as response:
        links = {file["name"]: file["download_url"] for file in json.load(response)["files"]}
    for participant in participants:
        folder = f"sub-{participant:02d}"
        if (config.DATA / "raw" / folder).exists():
            continue
        archive = config.DATA / "raw" / f"{folder}.zip"
        download(links[archive.name], archive)
        with zipfile.ZipFile(archive) as file:
            file.extractall(archive.parent)
        archive.unlink()
        print(f"{folder}: ready", flush=True)


if __name__ == "__main__":
    main()
