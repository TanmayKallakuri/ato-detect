"""Print instructions for obtaining the real RBA login dataset.

This script performs no network access and contains no credentials. It only
prints where to get the dataset and where the engine expects it to land.
"""

from __future__ import annotations

MESSAGE = """\
ATO Detection Engine -- dataset download help
=============================================

The engine is built around the public Risk-Based Authentication (RBA) login
dataset. It is not committed to this repo because of its size; download it
yourself with the Kaggle CLI:

    kaggle datasets download -d dasgroup/rba-dataset -p data/raw --unzip

After it unzips, the engine expects the CSV at:

    data/raw/rba-dataset.csv

The Kaggle CLI needs an API token configured first; see
https://www.kaggle.com/docs/api for setup. This script does not handle
credentials.

Mirrors, if Kaggle is unavailable:
  - GitHub:  das-group/rba-dataset
  - Zenodo:  record 6782156 (https://zenodo.org/record/6782156)

No internet connection is required to develop against the engine: a small
synthetic fixture is committed at data/fixtures/synthetic_logins.csv and the
pipeline and tests can run entirely against it.
"""


def print_download_help() -> None:
    """Print dataset download instructions to stdout."""
    print(MESSAGE)


if __name__ == "__main__":
    print_download_help()
