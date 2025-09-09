#!/usr/bin/env python3
import os
import sys
import argparse
import numpy as np
from typing import Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
from plyfile import PlyData


def find_ply_files(split_dir: str) -> list[Tuple[str, str]]:
    """
    Return list of (uid, ply_path) for files like <split_dir>/03001627-<uid>.ply
    """
    if not os.path.isdir(split_dir):
        return []
    out = []
    for fn in os.listdir(split_dir):
        if not fn.endswith(".ply"):
            continue
        path = os.path.join(split_dir, fn)
        if not os.path.isfile(path):
            continue
        # Expect <synset>-<uid>.ply; keep the basename without ext as uid-ish key
        uid = os.path.splitext(fn)[0]  # e.g. "03001627-1c2c..."
        out.append((uid, path))
    out.sort()
    return out


def normalize_xyz(xyz: np.ndarray) -> np.ndarray:
    """
    Mean-center and scale by max radius (per-sample).
    xyz: (N,3) float32
    """
    if xyz.size == 0:
        return xyz
    eps = 1e-9
    centroid = xyz.mean(axis=0, keepdims=True)          # (1,3)
    centered = xyz - centroid                            # (N,3)
    radii = np.linalg.norm(centered, axis=1)            # (N,)
    m = max(float(radii.max()) if radii.size else 0.0, eps)
    return centered / m


def load_xyz_from_ply(ply_path: str) -> np.ndarray:
    """
    Read x,y,z from .ply -> (N,3) float32 numpy array.
    """
    ply = PlyData.read(ply_path)
    if "vertex" not in ply:
        raise ValueError(f"No 'vertex' element in {ply_path}")
    v = ply["vertex"].data
    x = v["x"].astype(np.float32)
    y = v["y"].astype(np.float32)
    z = v["z"].astype(np.float32)
    xyz = np.stack([x, y, z], axis=-1)
    return xyz


def process_one(ply_path: str, out_path: str, k: int, seed: int | None) -> tuple[str, bool, str]:
    """
    Returns (out_path, done, msg)
    - done=True if written or already exists
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.isfile(out_path):
        return (out_path, True, "exists")

    try:
        xyz = load_xyz_from_ply(ply_path)               # (N,3)
        xyz = normalize_xyz(xyz)                         # (N,3)
        N = xyz.shape[0]
        if N < k:
            return (out_path, False, f"has only {N} points (< {k})")

        rng = np.random.default_rng(seed)
        idx = rng.choice(N, size=k, replace=False)       # without replacement
        xyz_k = xyz[idx].astype(np.float32)

        np.save(out_path, xyz_k)
        return (out_path, True, "written")
    except Exception as e:
        return (out_path, False, f"error: {e}")


def main():
    p = argparse.ArgumentParser(description="Precompute 1024-point normalized centroids from Gaussian .ply files.")
    p.add_argument("--gs-root", type=str, default="/home/ubuntu/GSD/data/gaussian_splats/03001627",
                   help="Root folder containing train/ and val/ with .ply files.")
    p.add_argument("--out-root", type=str, default="/home/ubuntu/GSD/data/centroids1024/03001627",
                   help="Output root where train/ and val/ .npy files will be written.")
    p.add_argument("--splits", type=str, default="train,val", help="Comma-separated splits to process.")
    p.add_argument("--k", type=int, default=1024, help="Number of points to subsample.")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed (per-file seed is derived).")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 8, help="Number of parallel workers.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing .npy files.")
    args = p.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits:
        print("No splits specified.", file=sys.stderr)
        sys.exit(1)

    all_jobs = []
    for split in splits:
        in_dir = os.path.join(args.gs_root, split)
        out_dir = os.path.join(args.out_root, split)
        files = find_ply_files(in_dir)
        print(f"[{split}] found {len(files)} .ply files under {in_dir}")
        for uid, ply_path in files:
            out_path = os.path.join(out_dir, f"{uid}.npy")
            if (not args.overwrite) and os.path.isfile(out_path):
                # Skip now; still report as done below, but no job
                continue
            # derive per-file seed to keep determinism while varying across files
            per_file_seed = None if args.seed is None else (abs(hash(uid)) ^ args.seed) & 0x7FFFFFFF
            all_jobs.append((ply_path, out_path, args.k, per_file_seed))

    # Pre-mark skipped (already exists)
    already = 0
    for split in splits:
        out_dir = os.path.join(args.out_root, split)
        in_dir = os.path.join(args.gs_root, split)
        for uid, _ in find_ply_files(in_dir):
            out_path = os.path.join(out_dir, f"{uid}.npy")
            if os.path.isfile(out_path) and not args.overwrite:
                already += 1

    print(f"Total to process: {len(all_jobs)} | already present: {already}")

    # Parallel processing
    wrote, failed = 0, 0
    if all_jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_one, *job) for job in all_jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                out_path, ok, msg = fut.result()
                if ok:
                    wrote += 1
                else:
                    failed += 1
                if i % 100 == 0 or (not ok):
                    print(f"[{i}/{len(all_jobs)}] {out_path}: {msg}")

    print(f"Done. wrote={wrote}, failed={failed}, skipped={already}")

    # Sanity summary per split
    for split in splits:
        out_dir = os.path.join(args.out_root, split)
        n = len([f for f in os.listdir(out_dir) if f.endswith(".npy")]) if os.path.isdir(out_dir) else 0
        print(f"[{split}] npy files at {out_dir}: {n}")


if __name__ == "__main__":
    main()