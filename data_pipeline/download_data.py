"""
download_data.py
================
Downloads the MovieLens 100K dataset from the GroupLens mirror.
Extracts the archive into ``data/raw/``.

Usage:
    python -m data_pipeline.download_data
"""

import os
import io
import zipfile
import logging
from pathlib import Path

import requests
from tqdm import tqdm

# Project-level config
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAW_DATA_DIR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MOVIELENS_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATASET_DIR_NAME = "ml-100k"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")


def download_movielens_100k(target_dir: Path = RAW_DATA_DIR, force: bool = False) -> Path:
    """
    Download and extract MovieLens 100K.

    Parameters
    ----------
    target_dir : Path
        Directory where the dataset will be extracted.
    force : bool
        Re-download even if files already exist.

    Returns
    -------
    Path
        Path to the extracted dataset directory.
    """
    dataset_path = target_dir / DATASET_DIR_NAME

    if dataset_path.exists() and not force:
        logger.info("Dataset already exists at %s — skipping download.", dataset_path)
        return dataset_path

    target_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MovieLens 100K from %s …", MOVIELENS_100K_URL)

    response = requests.get(MOVIELENS_100K_URL, stream=True, timeout=120)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    buffer = io.BytesIO()

    with tqdm(total=total_size, unit="B", unit_scale=True, desc="Downloading") as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            buffer.write(chunk)
            pbar.update(len(chunk))

    logger.info("Extracting archive …")
    buffer.seek(0)
    with zipfile.ZipFile(buffer, "r") as zf:
        zf.extractall(target_dir)

    logger.info("Dataset extracted to %s", dataset_path)
    return dataset_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    download_movielens_100k()
