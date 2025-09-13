import os
import torch
import numpy as np
from torch.utils.data import Dataset
from plyfile import PlyData

class EmbeddingLoader(Dataset):
    """
    Loads standardized μ embeddings from:
      emb_root/
        <synset_id>/
          latent_mu_stats.pt
          <split>/
            <synset_id>-<uid>/pooled_emb_0.pt

    Args:
      emb_root: root directory containing per-synset subfolders
      split:    "train", "val"
      synsets:  optional iterable of synset_ids to include (e.g., ["03001627"])
      latent_filename: filename inside each <synset-uid> dir (default "pooled_emb_0.pt")
      strict:   if True, raise on missing files / empty dataset
    """

    def __init__(
        self,
        emb_root: str,
        split: str = "train",
        synsets=None,
        latent_filename: str = "pooled_emb_0.pt",
        strict: bool = False,
    ):
        super().__init__()
        self.emb_root = os.path.expanduser(emb_root)
        self.split = split
        self.latent_filename = latent_filename
        self.strict = strict

        # Gather synset dirs
        all_synsets = [d for d in sorted(os.listdir(self.emb_root))
                       if os.path.isdir(os.path.join(self.emb_root, d))]
        if synsets is not None:
            synset_set = set(synsets)
            syn_dirs = [s for s in all_synsets if s in synset_set]
        else:
            syn_dirs = all_synsets

        items = []
        stats_map = {}

        for synset_id in syn_dirs:
            syn_root = os.path.join(self.emb_root, synset_id)

            # Load stats if present
            stats_path = os.path.join(syn_root, "latent_mu_stats.pt")
            stats = None
            if os.path.isfile(stats_path):
                try:
                    stats = torch.load(stats_path, weights_only=True)
                except TypeError:
                    stats = torch.load(stats_path)
            stats_map[synset_id] = stats

            split_dir = os.path.join(syn_root, self.split)
            if not os.path.isdir(split_dir):
                if strict:
                    raise FileNotFoundError(f"Split directory not found: {split_dir}")
                else:
                    continue

            # Scan <synset_id>-<uid> subfolders
            for sub in sorted(os.listdir(split_dir)):
                subdir = os.path.join(split_dir, sub)
                if not os.path.isdir(subdir):
                    continue
                if "-" in sub:
                    prefix, uid = sub.split("-", 1)
                    if prefix != synset_id:
                        continue
                else:
                    uid = sub

                emb_path = os.path.join(subdir, self.latent_filename)
                if not os.path.isfile(emb_path):
                    if self.strict:
                        raise FileNotFoundError(f"Missing embedding: {emb_path}")
                    continue

                items.append((synset_id, uid, emb_path))

        if self.strict and not items:
            raise RuntimeError(f"No embeddings found under {self.emb_root}/*/{self.split}")

        self.items = items
        self.stats_map = stats_map
        print(f"[EmbeddingLoader] Ready: {len(self.items)} items from {self.emb_root}/{split}")

    def __len__(self):
        return len(self.items)

    def _load_tensor(self, path: str) -> torch.Tensor:
        try:
            obj = torch.load(path, weights_only=True)
        except TypeError:
            obj = torch.load(path)

        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, dict):
            for k in ("embedding", "latent", "pooled_emb_0", "tensor", "z", "mu_std"):
                v = obj.get(k, None)
                if isinstance(v, torch.Tensor):
                    return v
            tensors = [v for v in obj.values() if isinstance(v, torch.Tensor)]
            if len(tensors) == 1:
                return tensors[0]
        raise ValueError(f"Unrecognized tensor format at: {path}")

    def __getitem__(self, idx):
        synset_id, uid, emb_path = self.items[idx]
        emb = self._load_tensor(emb_path).float()
        return {
            "embedding": emb,                       # shape [D]
            "synset_id": synset_id,
            "uid": uid,
            "name": f"{synset_id}-{uid}",
            "mu_stats": self.stats_map.get(synset_id, None),
        }

class EmbeddingWithGaussiansLoader(EmbeddingLoader):
    """
    Extends EmbeddingLoader to load embeddings AND precomputed 1024-point normalized centroids from .npy files.

    Layout:
      <cs_root>/<split>/<synset_id>-<uid>.npy

    Example:
      cs_root = "data/centroids1024/03001627"
      train -> data/centroids1024/03001627/train/03001627-<uid>.npy
      val   -> data/centroids1024/03001627/val/03001627-<uid>.npy

    Each sample returns:
      {
        "name": f"{synset_id}-{uid}",
        "synset_id": synset_id,
        "uid": uid,
        "embedding": FloatTensor[D],
        "gs_centroids_1024": FloatTensor[1024,3],
        "mu_stats": dict (only if available),
      }
    """

    def __init__(
        self,
        emb_root: str,
        split: str = "train",
        synsets=None,
        latent_filename: str = "pooled_emb_0.pt",
        strict: bool = False,
        *,
        cs_root: str,                 # directory containing train/, val/, (optional) test/
        centroids_ext: str = ".npy",
    ):
        self.strict = strict
        self.centroids_ext = centroids_ext if centroids_ext.startswith(".") else f".{centroids_ext}"
        self.cs_split_dir = os.path.join(os.path.expanduser(cs_root), split)

        # Build embedding items via parent: (synset_id, uid, emb_path)
        super().__init__(
            emb_root=emb_root,
            split=split,
            synsets=synsets,
            latent_filename=latent_filename,
            strict=strict,
        )

        # Attach centroid-1024 paths; filter if missing
        new_items = []
        missing = 0
        for (synset_id, uid, emb_path) in self.items:
            cs_path = os.path.join(self.cs_split_dir, f"{synset_id}-{uid}{self.centroids_ext}")
            if os.path.isfile(cs_path):
                new_items.append((synset_id, uid, emb_path, cs_path))
            else:
                if self.strict:
                    raise FileNotFoundError(f"Missing centroids: {cs_path}")
                missing += 1
        self.items = new_items
        if missing > 0:
            print(f"[EmbeddingWithGaussiansLoader] Skipped {missing} samples without centroids in {self.cs_split_dir}")

    # ---------- Centroid loader ----------
    @staticmethod
    def _load_centroids_1024(npy_path: str) -> torch.Tensor:
        arr = np.load(npy_path)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32, copy=False)
        t = torch.from_numpy(arr)
        if t.ndim != 2 or t.shape[1] != 3:
            raise ValueError(f"Bad centroid shape in {npy_path}: {tuple(t.shape)}")
        return t.contiguous()

    # ---------- Dataset ----------
    def __getitem__(self, idx):
        synset_id, uid, emb_path, cs_path = self.items[idx]

        # Always load embedding
        emb = self._load_tensor(emb_path).float()

        # Always load precomputed 1024 centroids
        cs_1024 = self._load_centroids_1024(cs_path)

        sample = {
            "name": f"{synset_id}-{uid}",
            "synset_id": synset_id,
            "uid": uid,
            "embedding": emb,
            "gs_centroids_1024": cs_1024,
        }
        if getattr(self, "stats", None) is not None:
            sample["mu_stats"] = self.stats
        return sample