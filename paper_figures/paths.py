"""Where the figure scripts find the fly-route checkout and their own inputs."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def find_repo():
    """The fly-route checkout: FLYPRIOR_REPO if set, else the checkout this folder is part of, else
    ~/Projects/fly-route (for a copy of this folder kept outside the repository)."""
    if "FLYPRIOR_REPO" in os.environ:
        return Path(os.environ["FLYPRIOR_REPO"])
    for parent in HERE.parents:
        if (parent / "flyprior").is_dir() and (parent / "results").is_dir():
            return parent
    return Path.home() / "Projects/fly-route"


REPO = find_repo()
