#!/usr/bin/env python
"""Download the FaceForensics++ public data release.

Example:
    python scripts/faceforensics_download_v4.py data/raw/faceforensics -d original -c c23 -t videos

This script only downloads files after the user confirms the FaceForensics terms
of use. Dataset access and split assignments remain the responsibility of the
user.
"""
import argparse
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from tqdm import tqdm


FILELIST_URL = "misc/filelist.json"
DEEPFAKE_DETECTION_URL = "misc/deepfake_detection_filenames.json"
DEEPFEAKES_DETECTION_URL = DEEPFAKE_DETECTION_URL
DEEPFAKES_MODEL_NAMES = ("decoder_A.h5", "decoder_B.h5", "encoder.h5")

DATASETS = {
    "original_youtube_videos": "misc/downloaded_youtube_videos.zip",
    "original_youtube_videos_info": "misc/downloaded_youtube_videos_info.zip",
    "original": "original_sequences/youtube",
    "DeepFakeDetection_original": "original_sequences/actors",
    "Deepfakes": "manipulated_sequences/Deepfakes",
    "DeepFakeDetection": "manipulated_sequences/DeepFakeDetection",
    "Face2Face": "manipulated_sequences/Face2Face",
    "FaceShifter": "manipulated_sequences/FaceShifter",
    "FaceSwap": "manipulated_sequences/FaceSwap",
    "NeuralTextures": "manipulated_sequences/NeuralTextures",
}

ALL_DATASETS = (
    "original",
    "DeepFakeDetection_original",
    "Deepfakes",
    "DeepFakeDetection",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
)
COMPRESSION = ("raw", "c23", "c40")
TYPE = ("videos", "masks", "models")
SERVERS = ("EU", "EU2", "CA")

SERVER_URLS = {
    "EU": "http://canis.vc.in.tum.de:8100/",
    "EU2": "http://kaldir.vc.in.tum.de/faceforensics/",
    "CA": "http://falas.cmpt.sfu.ca:8100/",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download FaceForensics++ v2 public data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("output_path", help="Output directory.")
    parser.add_argument(
        "-d",
        "--dataset",
        default="all",
        choices=tuple(DATASETS) + ("all",),
        help="Dataset category to download.",
    )
    parser.add_argument(
        "-c",
        "--compression",
        default="raw",
        choices=COMPRESSION,
        help="Video compression level.",
    )
    parser.add_argument(
        "-t",
        "--type",
        dest="type",
        default="videos",
        choices=TYPE,
        help="File type to download.",
    )
    parser.add_argument(
        "-n",
        "--num_videos",
        "--num-videos",
        type=int,
        default=None,
        dest="num_videos",
        help="Limit download to the first N filenames.",
    )
    parser.add_argument(
        "--server",
        default="EU",
        choices=SERVERS,
        help="Download server.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive Terms-of-Use confirmation.",
    )
    args = parser.parse_args()

    server_url = SERVER_URLS[args.server]
    args.tos_url = server_url + "webpage/FaceForensics_TOS.pdf"
    args.base_url = server_url + "v3/"
    args.deepfakes_model_url = args.base_url + "manipulated_sequences/Deepfakes/models/"
    return args


def reporthook(start_time):
    def hook(count, block_size, total_size):
        if count == 0:
            return
        elapsed = max(time.time() - start_time, 0.001)
        downloaded = count * block_size
        percent = int(downloaded * 100 / total_size) if total_size > 0 else 0
        speed = downloaded / elapsed / 1024
        sys.stdout.write(
            "\rProgress: {}%, {:.1f} MB, {:.1f} KB/s, {:.0f} seconds passed".format(
                percent,
                downloaded / (1024 * 1024),
                speed,
                elapsed,
            )
        )
        sys.stdout.flush()

    return hook


def download_file(url, out_file, report_progress=False):
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.is_file():
        print("WARNING: skipping existing file " + str(out_file))
        return

    fd, temporary = tempfile.mkstemp(dir=str(out_file.parent), suffix=".part")
    os.close(fd)
    try:
        if report_progress:
            urllib.request.urlretrieve(url, temporary, reporthook=reporthook(time.time()))
        else:
            urllib.request.urlretrieve(url, temporary)
        Path(temporary).replace(out_file)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def download_files(filenames, base_url, output_path, report_progress=True):
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    iterator = tqdm(filenames) if report_progress else filenames
    for filename in iterator:
        download_file(
            base_url + filename,
            output_path / filename,
            report_progress=False,
        )


def load_json(url):
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read().decode("utf-8"))


def confirm_terms(args):
    if getattr(args, "yes", False):
        return
    print("By pressing Enter, you confirm that you have agreed to the FaceForensics terms of use:")
    print(args.tos_url)
    try:
        input("Press Enter to continue, or CTRL-C to exit: ")
    except KeyboardInterrupt:
        print("\nDownload cancelled.")
        raise SystemExit(0)


def main(args):
    confirm_terms(args)

    datasets = [args.dataset] if args.dataset != "all" else list(ALL_DATASETS)
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    for dataset in datasets:
        dataset_path = DATASETS[dataset]

        if "original_youtube_videos" in dataset:
            print("Downloading original YouTube videos.")
            is_info = "info" in dataset
            destination = output_path / ("downloaded_videos_info.zip" if is_info else "downloaded_videos.zip")
            download_file(args.base_url + "/" + dataset_path, destination, report_progress=True)
            continue

        print(
            'Downloading {} of dataset "{}"'.format(
                args.type,
                dataset_path,
            )
        )

        if "DeepFakeDetection" in dataset_path or "actors" in dataset_path:
            filepaths = load_json(args.base_url + "/" + DEEPFAKE_DETECTION_URL)
            filelist = filepaths["actors"] if "actors" in dataset_path else filepaths["DeepFakesDetection"]
        else:
            file_pairs = load_json(args.base_url + "/" + FILELIST_URL)
            filelist = []
            for pair in file_pairs:
                if "original" in dataset_path:
                    filelist.extend(pair)
                else:
                    filelist.append("_".join(pair))
                    if args.type != "models":
                        filelist.append("_".join(reversed(pair)))

        if args.num_videos is not None and args.num_videos > 0:
            print("Downloading the first {} videos".format(args.num_videos))
            filelist = filelist[: args.num_videos]

        if args.type == "videos":
            base_url = args.base_url + "{}/{}/videos/".format(dataset_path, args.compression)
            destination = output_path / dataset_path / args.compression / "videos"
            print("Output path:", destination)
            download_files(
                [filename + ".mp4" for filename in filelist],
                base_url,
                destination,
            )
        elif args.type == "masks":
            if "original" in dataset:
                print("Masks are only available for manipulated data; skipping original.")
                continue
            if "FaceShifter" in dataset:
                print("Masks are not available for FaceShifter; skipping.")
                continue
            base_url = args.base_url + "{}/masks/videos/".format(dataset_path)
            destination = output_path / dataset_path / "masks" / "videos"
            print("Output path:", destination)
            download_files(
                [filename + ".mp4" for filename in filelist],
                base_url,
                destination,
            )
        else:
            if dataset != "Deepfakes":
                print("Models are only available for Deepfakes; skipping.")
                continue
            destination = output_path / dataset_path / "models"
            print("Output path:", destination)
            for folder in tqdm(filelist):
                folder_url = args.deepfakes_model_url + folder + "/"
                folder_destination = destination / folder
                download_files(
                    DEEPFAKES_MODEL_NAMES,
                    folder_url,
                    folder_destination,
                    report_progress=False,
                )


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments)
