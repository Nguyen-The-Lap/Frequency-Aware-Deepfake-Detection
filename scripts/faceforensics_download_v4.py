#!/usr/bin/env python
"""Download the FaceForensics++ public data release.

Example:
    python scripts/faceforensics_download_v4.py -d original -c c23 -t videos -n 10

This script only downloads files after the user confirms the FaceForensics terms
of use. Dataset access and split assignments remain the responsibility of the
user.
"""

import argparse
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path

from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


GIB = 1024**3
TOTAL_LIMIT_BYTES = 12 * GIB
DIRECTORY_LIMITS = {
    "downloads": 8 * GIB,
    "extracted": 3 * GIB,
    "temp": 1 * GIB,
}
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
REQUEST_TIMEOUT_SECONDS = 60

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
        description="Download FaceForensics++ v2 data within strict storage quotas.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "output_path",
        nargs="?",
        default="data/FaceForensics++",
        help="Dataset root; downloaded files are placed in its downloads/ directory.",
    )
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


def _file_sizes(root):
    sizes = {name: 0 for name in DIRECTORY_LIMITS}
    total = 0
    if not root.exists():
        return sizes, total

    for path in root.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"Symlinks are not allowed in the dataset root: {path}")
        if not path.is_file():
            continue
        size = path.stat().st_size
        total += size
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if relative.parts and relative.parts[0] in sizes:
            sizes[relative.parts[0]] += size
    return sizes, total


class StorageBudget:
    """Track bytes written by this process and enforce per-directory and root limits."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.directories = {
            name: self.root / name for name in (*DIRECTORY_LIMITS, "metadata")
        }
        self.root.mkdir(parents=True, exist_ok=True)
        for directory in self.directories.values():
            if directory.is_symlink():
                raise RuntimeError(
                    f"Dataset directory must not be a symlink: {directory}"
                )
            directory.mkdir(parents=True, exist_ok=True)

        self.used, self.total_used = _file_sizes(self.root)
        self._check_existing_usage()

    def _check_existing_usage(self):
        for name, limit in DIRECTORY_LIMITS.items():
            if self.used[name] > limit:
                raise RuntimeError(
                    f"{name}/ already uses {self.used[name]} bytes; "
                    f"its limit is {limit} bytes."
                )
        if self.total_used > TOTAL_LIMIT_BYTES:
            raise RuntimeError(
                f"Dataset root already uses {self.total_used} bytes; "
                f"the total limit is {TOTAL_LIMIT_BYTES} bytes."
            )

    def require_capacity(self, directory_name, additional_bytes):
        if additional_bytes < 0:
            raise ValueError("additional_bytes must not be negative")
        self.require_directory_capacity(directory_name, additional_bytes)
        if self.total_used + additional_bytes > TOTAL_LIMIT_BYTES:
            raise RuntimeError(
                "Dataset total quota exceeded: "
                f"{self.total_used} + {additional_bytes} > {TOTAL_LIMIT_BYTES} bytes."
            )

    def require_directory_capacity(self, directory_name, additional_bytes):
        if additional_bytes < 0:
            raise ValueError("additional_bytes must not be negative")
        if directory_name not in DIRECTORY_LIMITS:
            raise ValueError(
                f"No per-directory quota configured for {directory_name!r}"
            )
        directory_limit = DIRECTORY_LIMITS[directory_name]
        if self.used[directory_name] + additional_bytes > directory_limit:
            raise RuntimeError(
                f"{directory_name}/ quota exceeded: "
                f"{self.used[directory_name]} + {additional_bytes} > {directory_limit} bytes."
            )

    def record_write(self, directory_name, byte_count):
        self.used[directory_name] += byte_count
        self.total_used += byte_count

    def record_move(self, source_name, destination_name, byte_count):
        self.used[source_name] -= byte_count
        self.used[destination_name] += byte_count


def _safe_destination(root, filename):
    relative = Path(filename)
    if (
        relative.is_absolute()
        or len(relative.parts) != 1
        or relative.name in {"", ".", ".."}
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError(f"Unsafe filename from dataset file list: {filename!r}")
    destination = (Path(root) / filename).resolve()
    if not destination.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Download path escapes its destination: {filename!r}")
    return destination


def download_file(url, out_file, budget, report_progress=False):
    out_file = Path(out_file)
    if out_file.is_file():
        logger.warning(f"Skipping existing file: {out_file}")
        return

    downloads_root = budget.directories["downloads"].resolve()
    if not out_file.resolve().is_relative_to(downloads_root):
        raise ValueError(f"Download destination must be inside downloads/: {out_file}")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if not out_file.resolve().is_relative_to(downloads_root):
        raise ValueError(f"Download destination must be inside downloads/: {out_file}")

    temporary_root = budget.directories["temp"]
    temporary = temporary_root / f"{out_file.name}.{time.time_ns()}.part"
    written = 0
    try:
        with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                expected_size = int(content_length)
                budget.require_capacity("temp", expected_size)
                budget.require_directory_capacity("downloads", expected_size)

            start_time = time.time()
            with temporary.open("xb") as target:
                while True:
                    chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    budget.require_capacity("temp", len(chunk))
                    target.write(chunk)
                    budget.record_write("temp", len(chunk))
                    written += len(chunk)
                    if report_progress:
                        elapsed = max(time.time() - start_time, 0.001)
                        speed = written / elapsed / 1024
                        sys.stdout.write(
                            f"\rDownloaded {written / (1024 * 1024):.1f} MiB, "
                            f"{speed:.1f} KiB/s"
                        )
                        sys.stdout.flush()
            if content_length is not None and written != expected_size:
                raise OSError(
                    f"Incomplete download from {url}: expected {expected_size} bytes, "
                    f"received {written}."
                )

        budget.require_directory_capacity("downloads", written)
        temporary.rename(out_file)
        budget.record_move("temp", "downloads", written)
        if report_progress:
            print()
    except Exception:
        if temporary.exists():
            temporary.unlink()
            budget.used["temp"] -= written
            budget.total_used -= written
        raise


def download_files(filenames, base_url, output_path, budget, report_progress=True):
    output_path = Path(output_path)
    downloads_root = budget.directories["downloads"].resolve()
    if not output_path.resolve().is_relative_to(downloads_root):
        raise ValueError(f"Download directory must be inside downloads/: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)
    if not output_path.resolve().is_relative_to(downloads_root):
        raise ValueError(f"Download directory must be inside downloads/: {output_path}")
    iterator = tqdm(filenames) if report_progress else filenames
    for filename in iterator:
        download_file(
            base_url + filename,
            _safe_destination(output_path, filename),
            budget,
            report_progress=False,
        )


def load_json(url):
    with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def confirm_terms(args):
    if getattr(args, "yes", False):
        return
    logger.info(
        "By pressing Enter, you confirm that you have agreed to the FaceForensics terms of use:"
    )
    logger.info(args.tos_url)
    try:
        input("Press Enter to continue, or CTRL-C to exit: ")
    except KeyboardInterrupt:
        logger.info("\nDownload cancelled.")
        raise SystemExit(0)


def main(args):
    confirm_terms(args)

    datasets = [args.dataset] if args.dataset != "all" else list(ALL_DATASETS)
    budget = StorageBudget(args.output_path)
    output_path = budget.directories["downloads"]

    for dataset in datasets:
        dataset_path = DATASETS[dataset]

        if "original_youtube_videos" in dataset:
            logger.info("Downloading original YouTube videos.")
            is_info = "info" in dataset
            destination = output_path / (
                "downloaded_videos_info.zip" if is_info else "downloaded_videos.zip"
            )
            download_file(
                args.base_url + "/" + dataset_path,
                destination,
                budget,
                report_progress=True,
            )
            continue

        logger.info(
            'Downloading {} of dataset "{}"'.format(
                args.type,
                dataset_path,
            )
        )

        if "DeepFakeDetection" in dataset_path or "actors" in dataset_path:
            filepaths = load_json(args.base_url + "/" + DEEPFAKE_DETECTION_URL)
            filelist = (
                filepaths["actors"]
                if "actors" in dataset_path
                else filepaths["DeepFakesDetection"]
            )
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
            logger.info("Downloading the first {} videos".format(args.num_videos))
            filelist = filelist[: args.num_videos]

        if args.type == "videos":
            base_url = args.base_url + "{}/{}/videos/".format(
                dataset_path, args.compression
            )
            destination = output_path / dataset_path / args.compression / "videos"
            logger.info("Output path: %s", destination)
            download_files(
                [filename + ".mp4" for filename in filelist],
                base_url,
                destination,
                budget,
            )
        elif args.type == "masks":
            if "original" in dataset:
                logger.info(
                    "Masks are only available for manipulated data; skipping original."
                )
                continue
            if "FaceShifter" in dataset:
                logger.info("Masks are not available for FaceShifter; skipping.")
                continue
            base_url = args.base_url + "{}/masks/videos/".format(dataset_path)
            destination = output_path / dataset_path / "masks" / "videos"
            logger.info("Output path: %s", destination)
            download_files(
                [filename + ".mp4" for filename in filelist],
                base_url,
                destination,
                budget,
            )
        else:
            if dataset != "Deepfakes":
                logger.info("Models are only available for Deepfakes; skipping.")
                continue
            destination = output_path / dataset_path / "models"
            logger.info("Output path: %s", destination)
            for folder in tqdm(filelist):
                folder_url = args.deepfakes_model_url + folder + "/"
                folder_destination = _safe_destination(destination, folder)
                download_files(
                    DEEPFAKES_MODEL_NAMES,
                    folder_url,
                    folder_destination,
                    budget,
                    report_progress=False,
                )


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments)
