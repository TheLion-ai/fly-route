"""Download the inputs of the Hoeller cross-check into $FLYPRIOR_DATA/hoeller/.

Usage: python scripts/fetch_hoeller.py [--root $FLYPRIOR_DATA]

What is fetched, and why from two places:

- reiserlab/visualpathways, pinned at VISUALPATHWAYS_SHA. The repository holds the code of
  Hoeller et al. and the published per-cell-type results, but no connectivity matrix: its
  pipeline builds a per-neuron matrix from neuPrint (male-cns:v1.0, needs an access token)
  into a git-ignored cache. From it we take the published per-type layers and FF/lateral/FB
  fractions (results/tables/TableS1_VPN_in_out_summary.csv, one row per right optic-lobe
  cell-type instance) and the R7/R8 fill-in edge lists their matrix merges in (params/).
- The public male-cns v1.0 flat-connectome release (gs://flyem-male-cns, Janelia), the
  same connectome their neuPrint queries read, without a token. Objects are pinned by GCS
  generation and checked against the md5 GCS reports for that generation.

The algorithm reference (connectome_interpreter and the navis fork it calls) is code, not
data; its pinned commits are recorded in the manifest for traceability but nothing is
downloaded from them. Every file's sha256 goes to <root>/hoeller/manifest.json. Safe to
re-run: files whose sha256 matches the manifest are skipped.
"""

import argparse
import base64
import hashlib
import json
import os
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

VISUALPATHWAYS = "reiserlab/visualpathways"
VISUALPATHWAYS_SHA = "23f6ac131529b5f56894c6eeb9b88b17894fc00d"  # main, 2026-08-28
VISUALPATHWAYS_FILES = [
    "results/tables/TableS1_VPN_in_out_summary.csv",
    "params/edge_list_OLR_filled_in_082925_v1.csv.gz",
    "params/edge_list_OLL_filled_in_082925_v1.csv.gz",
]
# Pinned in visualpathways' requirements-lock.txt / pyproject.toml at the sha above.
REFERENCE_CODE = {
    "connectome_interpreter": {
        "repo": "YijieYin/connectome_interpreter",
        "commit": "623f86fccf45b95633b3ec58ca3143381bd12015",
        "used": "external_paths.compute_flow_hitting_time, find_instance_flow; compress_paths",
    },
    "navis": {
        "repo": "artxz/navis",
        "commit": "93de9aff5ca913407f9d85983a9f4e3c6a8c5dd5",
        "used": "models.network_models.BayesianTraversalModel, linear_activation_p",
    },
}

GCS_BUCKET = "flyem-male-cns"
GCS_PREFIX = "v1.0/connectome-data/flat-connectome/"
# name -> (generation, md5 as reported by the GCS JSON API for that generation)
GCS_FILES = {
    "body-annotations-male-cns-v1.0-minconf-0.5.feather": (
        "1780494878811468",
        "UKdxh3DFciDxYLpPQxq4ng==",
    ),
    "body-neurotransmitters-male-cns-v1.0.feather": (
        "1780894899156750",
        "PYQrEv5cSe763lKNfdJKHw==",
    ),
    "connectome-weights-male-cns-v1.0-minconf-0.5.feather": (
        "1780494887545976",
        "8w6dzKJc/QIb8eez2XVZng==",
    ),
    "syn-partners-male-cns-v1.0-minconf-0.5-significant-only.feather": (
        "1780494917774871",
        "pbz0bYqLglq4yjJzxHeV4w==",
    ),
}


def github_raw(path: str) -> str:
    return f"https://raw.githubusercontent.com/{VISUALPATHWAYS}/{VISUALPATHWAYS_SHA}/{path}"


def gcs_media(name: str, generation: str) -> str:
    obj = urllib.request.quote(GCS_PREFIX + name, safe="")
    return (
        f"https://storage.googleapis.com/download/storage/v1/b/{GCS_BUCKET}/o/{obj}"
        f"?generation={generation}&alt=media"
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, md5_b64: str | None = None) -> dict:
    """Stream url to dest via a .part file; verify md5 when given. Returns the manifest entry."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h_sha, h_md5, n = hashlib.sha256(), hashlib.md5(), 0
    with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:
        for chunk in iter(lambda: r.read(1 << 22), b""):
            f.write(chunk)
            h_sha.update(chunk)
            h_md5.update(chunk)
            n += len(chunk)
    if md5_b64 is not None and base64.b64encode(h_md5.digest()).decode() != md5_b64:
        part.unlink()
        raise RuntimeError(f"md5 mismatch for {url}")
    part.replace(dest)
    return {
        "url": url,
        "bytes": n,
        "sha256": h_sha.hexdigest(),
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def fetch(url: str, dest: Path, key: str, files: dict, md5_b64: str | None = None) -> None:
    old = files.get(key)
    if old and dest.exists() and old["url"] == url and sha256(dest) == old["sha256"]:
        logger.info(f"{key}: present, sha256 matches")
        return
    logger.info(f"{key}: downloading")
    files[key] = download(url, dest, md5_b64)
    logger.info(f"{key}: {files[key]['bytes']:,} bytes, sha256 {files[key]['sha256'][:12]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=os.environ.get("FLYPRIOR_DATA"))
    args = ap.parse_args()
    if args.root is None:
        ap.error("pass --root or set FLYPRIOR_DATA")
    out = Path(args.root) / "hoeller"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    files = manifest.setdefault("files", {})

    for path in VISUALPATHWAYS_FILES:
        key = f"visualpathways/{path}"
        fetch(github_raw(path), out / key, key, files)
    for name, (generation, md5) in GCS_FILES.items():
        key = f"malecns_v1.0/{name}"
        fetch(gcs_media(name, generation), out / key, key, files, md5_b64=md5)

    manifest.update(
        visualpathways={"repo": VISUALPATHWAYS, "commit": VISUALPATHWAYS_SHA},
        malecns={"bucket": f"gs://{GCS_BUCKET}/{GCS_PREFIX}", "release": "male-cns v1.0"},
        reference_code=REFERENCE_CODE,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    logger.info(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
