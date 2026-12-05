"""Check the member 5 export and sample a patch distance grid without loading PyTorch."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_export(folder):
    rows = read_json(folder / "manifest.json")
    chunks = read_json(folder / "file_index.json")
    arrays = {}
    for chunk in chunks:
        if chunk["kind"] != "raw_nearest_distance":
            continue
        path = folder / chunk["path"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != chunk["sha256"]:
                raise ValueError(f"Invalid checksum: {path}")
        grids = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(grids.shape) != chunk["shape"] or str(grids.dtype) != chunk["dtype"]:
            raise ValueError(f"Shape or dtype mismatch: {path}")
        if not np.isfinite(grids).all() or np.any(grids < 0):
            raise ValueError(f"Invalid distances: {path}")
        arrays[chunk["path"]] = grids
    offset_set = {(name, i) for name, grids in arrays.items() for i in range(len(grids))}
    entries = [r for r in rows if "distance_file" in r]
    offsets = [(r["distance_file"], r["distance_index"]) for r in entries]
    if len(offsets) != len(set(offsets)) or set(offsets) != offset_set:
        raise ValueError("Manifest does not provide an individual row for every raw distance grid.")
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Duplicate image IDs")
    for r in entries:
        grid = arrays[r["distance_file"]][r["distance_index"]]
        if grid.shape != (r["patch_height"], r["patch_width"]) or not np.isfinite(r["raw_score"]):
            raise ValueError(f"Invalid manifest grid or score: {r['id']}")
    return entries, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--id", help="Exact ID from manifest.json, for example vial/test_public/good/000_regular.png")
    args = parser.parse_args()
    entries, arrays = verify_export(args.export)
    print("Verified rows by role:", dict(Counter(r["role"] for r in entries)))
    row = next((r for r in entries if r["id"] == args.id), None) if args.id else entries[0]
    if row is None:
        parser.error(f"ID absent from export: {args.id}")
    patch_distance = arrays[row["distance_file"]][row["distance_index"]]
    print(row["id"], "shape", patch_distance.shape,
          "raw PatchCore image score", row["raw_score"], "maximum patch distance", float(patch_distance.max()))


if __name__ == "__main__":
    main()
