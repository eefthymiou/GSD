import os
import torch
from torch.utils.data import Dataset

class EmbeddingLoader(Dataset):
    """
    Loads standardized μ embeddings from:
      emb_root/
        latent_mu_stats.pt
        <split>/
          <synset_id>/
            <synset_id>-<uid>/pooled_emb_0.pt

    Args:
      emb_root: root directory (contains latent_mu_stats.pt and split folders)
      split:    "train" or "val" (or "test")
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

        # Load global stats if present (useful for unstandardization at inference)
        self.stats_path = os.path.join(self.emb_root, "latent_mu_stats.pt")
        self.stats = None
        if os.path.isfile(self.stats_path):
            try:
                self.stats = torch.load(self.stats_path, weights_only=True)
            except TypeError:
                self.stats = torch.load(self.stats_path)

        split_dir = os.path.join(self.emb_root, self.split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        # Filter synsets if provided
        all_synsets = [d for d in sorted(os.listdir(split_dir))
                       if os.path.isdir(os.path.join(split_dir, d))]
        if synsets is not None:
            synset_set = set(synsets)
            syn_dirs = [s for s in all_synsets if s in synset_set]
        else:
            syn_dirs = all_synsets

        items = []
        for synset_id in syn_dirs:
            syn_dir = os.path.join(split_dir, synset_id)
            # subdirs named like "<synset_id>-<uid>"
            for sub in sorted(os.listdir(syn_dir)):
                subdir = os.path.join(syn_dir, sub)
                if not os.path.isdir(subdir):
                    continue
                # Expect "synset-uid"
                if "-" in sub:
                    prefix, uid = sub.split("-", 1)
                    if prefix != synset_id:
                        # skip weird dirs that don't match synset prefix
                        continue
                else:
                    # if no dash, treat whole folder as uid (fallback)
                    uid = sub

                emb_path = os.path.join(subdir, self.latent_filename)
                if not os.path.isfile(emb_path):
                    if self.strict:
                        raise FileNotFoundError(f"Missing embedding: {emb_path}")
                    continue

                items.append((synset_id, uid, emb_path))

        if self.strict and not items:
            raise RuntimeError(f"No embeddings found under {split_dir}")

        self.items = items
        print(f"[EmbeddingLoader] Ready: {len(self.items)} items from {split_dir}")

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
            # common keys
            for k in ("embedding", "latent", "pooled_emb_0", "tensor", "z", "mu_std"):
                v = obj.get(k, None)
                if isinstance(v, torch.Tensor):
                    return v
            # fallback: single tensor in dict
            tensors = [v for v in obj.values() if isinstance(v, torch.Tensor)]
            if len(tensors) == 1:
                return tensors[0]
        raise ValueError(f"Unrecognized tensor format at: {path}")

    def __getitem__(self, idx):
        synset_id, uid, emb_path = self.items[idx]
        emb = self._load_tensor(emb_path).float()   # standardized μ (for LDM)
        return {
            "embedding": emb,                       # shape [D]
            "synset_id": synset_id,
            "uid": uid,
            "name": f"{synset_id}-{uid}",
            # Optional convenience: expose stats if you loaded them
            "mu_stats": self.stats,                 # None or dict with mu_global_mean/std
        }