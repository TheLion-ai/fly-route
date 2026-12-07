"""Download and verify FlyPrior v3 caches.

Example: python scripts/download_data_v3.py --datasets cifar100 m_eurosat ade20k
"""

import argparse
import json
from pathlib import Path

from flyprior.data.v3_datasets import DATASETS, build_cache, data_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data_root())
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    completed = set()
    for name in args.datasets:
        if name in completed:
            continue
        print(f"Preparing {name} in {root}", flush=True)
        manifest = build_cache(name, root)
        dataset = manifest["dataset"]
        completed.add(dataset)
        print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
