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