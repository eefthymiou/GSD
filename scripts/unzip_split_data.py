import os
import re
import glob
import zipfile
import numpy as np
from plyfile import PlyData, PlyElement
from sklearn.model_selection import train_test_split
import argparse
import random

def unzip_category_archives(zip_dir, extract_root, zip_glob="03001627_*.zip"):
    """
    Unzips all archives matching `zip_glob` found in `zip_dir` into `extract_root/<zip_stem>/`.
    Returns a list of extraction directories.
    """
    os.makedirs(extract_root, exist_ok=True)
    zip_paths = sorted(glob.glob(os.path.join(zip_dir, zip_glob)))
    extracted_dirs = []

    for zp in zip_paths:
        stem = os.path.splitext(os.path.basename(zp))[0]  # e.g., 03001627_0
        out_dir = os.path.join(extract_root, stem)
        os.makedirs(out_dir, exist_ok=True)
        with zipfile.ZipFile(zp, 'r') as zf:
            zf.extractall(out_dir)
        extracted_dirs.append(out_dir)
        print(f"Unzipped {zp} -> {out_dir}")
    return extracted_dirs

def find_all_plys(dirs):
    """Recursively find all .ply files under a list of directories."""
    ply_paths = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "*.ply"), recursive=True):
            ply_paths.append(p)
    return sorted(ply_paths)

def load_ply_data(ply_path):
    """Load Gaussian splat data from a PLY file"""
    gs_vertex = PlyData.read(ply_path)['vertex']
    
    # Load centroids [x,y,z]
    x = gs_vertex['x'].astype(np.float32)
    y = gs_vertex['y'].astype(np.float32)
    z = gs_vertex['z'].astype(np.float32)
    centroids = np.stack((x, y, z), axis=-1)  # [n, 3]

    # Load opacity
    opacity = gs_vertex['opacity'].astype(np.float32).reshape(-1, 1)

    # Load scales [sx, sy, sz]
    scale_names = sorted([p.name for p in gs_vertex.properties 
                         if p.name.startswith("scale_")], 
                         key=lambda x: int(x.split("_")[-1]))
    scales = np.zeros((centroids.shape[0], len(scale_names)), dtype=np.float32)
    for idx, attr_name in enumerate(scale_names):
        scales[:, idx] = gs_vertex[attr_name].astype(np.float32)

    # Load rotations [q0, q1, q2, q3]
    rot_names = sorted([p.name for p in gs_vertex.properties 
                       if p.name.startswith("rot")], 
                       key=lambda x: int(x.split("_")[-1]))
    rots = np.zeros((centroids.shape[0], len(rot_names)), dtype=np.float32)
    for idx, attr_name in enumerate(rot_names):
        rots[:, idx] = gs_vertex[attr_name].astype(np.float32)
    rots = rots / (np.linalg.norm(rots, axis=1, keepdims=True) + 1e-9)

    # Load spherical harmonics [dc0, dc1, dc2]
    sh_base = np.zeros((centroids.shape[0], 3), dtype=np.float32)
    sh_base[:, 0] = gs_vertex['f_dc_0'].astype(np.float32)
    sh_base[:, 1] = gs_vertex['f_dc_1'].astype(np.float32)
    sh_base[:, 2] = gs_vertex['f_dc_2'].astype(np.float32)

    return centroids, opacity, scales, rots, sh_base

def save_ply_data(path, centroids, opacity, scales, rots, sh_base):
    """Save Gaussian splat data to a PLY file"""
    n = centroids.shape[0]
    vertex_data = np.zeros(n, dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4'),
        ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
    ])
    
    vertex_data['x'] = centroids[:, 0]
    vertex_data['y'] = centroids[:, 1]
    vertex_data['z'] = centroids[:, 2]
    vertex_data['opacity'] = opacity.flatten()
    vertex_data['scale_0'] = scales[:, 0]
    vertex_data['scale_1'] = scales[:, 1]
    vertex_data['scale_2'] = scales[:, 2]
    vertex_data['rot_0'] = rots[:, 0]
    vertex_data['rot_1'] = rots[:, 1]
    vertex_data['rot_2'] = rots[:, 2]
    vertex_data['rot_3'] = rots[:, 3]
    vertex_data['f_dc_0'] = sh_base[:, 0]
    vertex_data['f_dc_1'] = sh_base[:, 1]
    vertex_data['f_dc_2'] = sh_base[:, 2]
    
    vertex_element = PlyElement.describe(vertex_data, 'vertex')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    PlyData([vertex_element], text=False).write(path)

def process_files(ply_paths, output_dir, target_samples=10000, val_size=0.2, seed=42):
    """
    Process a list of PLY files (across multiple zips), downsample each, and split into train/val.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(output_dir, 'train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'val'), exist_ok=True)

    # Shuffle for random file-level split (stable via seed)
    ply_paths = list(ply_paths)
    rng.shuffle(ply_paths)

    # Split file list into train/val
    n_total = len(ply_paths)
    split_idx = int(n_total * (1 - val_size))
    train_files = ply_paths[:split_idx]
    val_files = ply_paths[split_idx:]

    def ds_and_save(files, subset):
        for file_path in files:
            try:
                centroids, opacity, scales, rots, sh_base = load_ply_data(file_path)
            except Exception as e:
                print(f"Failed to read {file_path}: {e}")
                continue

            n_points = centroids.shape[0]
            if n_points < target_samples:
                print(f"Skipping {os.path.basename(file_path)} - only {n_points} points (need {target_samples})")
                continue

            # Downsample without replacement using numpy RNG
            idx = rng.choice(n_points, size=target_samples, replace=False)
            centroids_ds = centroids[idx]
            opacity_ds = opacity[idx]
            scales_ds = scales[idx]
            rots_ds = rots[idx]
            sh_base_ds = sh_base[idx]

            # Build a stable filename: keep original base, add subset tag just by folder
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            save_path = os.path.join(output_dir, subset, f'{base_name}.ply')
            save_ply_data(save_path, centroids_ds, opacity_ds, scales_ds, rots_ds, sh_base_ds)
            print(f"Processed {base_name}.ply -> {subset} with {target_samples} samples")

    ds_and_save(train_files, 'train')
    ds_and_save(val_files, 'val')
    print(f"Done. Train files: {len(train_files)}, Val files: {len(val_files)} (before size filtering).")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip_dir", type=str, default="/home/ubuntu/GSD/data/",
                        help="Directory containing 03001627_*.zip")
    parser.add_argument("--extract_root", type=str, default="/home/ubuntu/GSD/data/all_plys/",
                        help="Where to extract archives")
    parser.add_argument("--zip_glob", type=str, default="03001627_*.zip",
                        help="Glob pattern to match zips")
    parser.add_argument("--output_dir", type=str, default="/home/ubuntu/GSD/data/gaussian_splats/03001627",
                        help="Output directory with train/ and val/")
    parser.add_argument("--target_samples", type=int, default=10000,
                        help="Number of splats to keep per file")
    parser.add_argument("--val_size", type=float, default=0.2,
                        help="Fraction of files for validation split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # 1) Unzip all matching archives into separate subfolders
    extracted_dirs = unzip_category_archives(args.zip_dir, args.extract_root, args.zip_glob)

    # 2) Gather all .ply files across both zips
    ply_paths = find_all_plys(extracted_dirs)
    if not ply_paths:
        print("No .ply files found after extraction. Check paths and zip contents.")
        return

    # 3) Downsample + split into train/val
    process_files(
        ply_paths=ply_paths,
        output_dir=args.output_dir,
        target_samples=args.target_samples,
        val_size=args.val_size,
        seed=args.seed
    )

if __name__ == "__main__":
    main()
