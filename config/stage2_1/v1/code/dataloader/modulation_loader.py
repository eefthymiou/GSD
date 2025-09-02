import os
import torch
from torch.utils.data import Dataset

class MyModulationLoader(Dataset):
    """
    data_path:
        e.g. '/home/ubuntu/DiffGS/data/my_data/train' (or '.../test')
        Contains .ply files named like '03001627-<id>.ply'
    data_latent_path:
        e.g. '/home/ubuntu/latents/03001627'
        Contains per-<id>/pooled_emb_0.pt
    latent_filename:
        filename of the latent inside each <id> dir (default 'pooled_emb_0.pt')
    strict:
        if True, __init__ will raise if any .ply doesn't have a matching latent.
        if False, missing latents are silently skipped.
    """

    def __init__(self, data_path, data_latent_path, context_path=None, split_file=None,
                 pc_size=None, latent_filename="pooled_emb_0.pt", strict=False):
        super().__init__()

        self.data_path = os.path.expanduser(data_path)
        self.data_latent_path = os.path.expanduser(data_latent_path)
        self.latent_filename = latent_filename
        self.strict = strict

        # Collect .ply files only (deterministic order)
        ply_files = [
            f for f in os.listdir(self.data_path)
            if f.endswith(".ply") and os.path.isfile(os.path.join(self.data_path, f))
        ]
        ply_files.sort()

        # Build (name, latent_path) pairs.
        # From '03001627-<id>.ply' -> name='<id>', latent at '<data_latent_path>/<id>/pooled_emb_0.pt'
        items = []
        for f in ply_files:
            fname = os.path.splitext(f)[0]  # '03001627-<id>'
            # Split on the first '-' only, in case ids ever contain '-'
            if '-' not in fname:
                if self.strict:
                    raise ValueError(f"Unexpected filename (no '-'): {f}")
                else:
                    continue
            category, id_part = fname.split('-', 1)
            name = id_part  # what you want to return, e.g. '9ff6c78f309d...'

            latent_dir = os.path.join(self.data_latent_path, name)
            latent_path = os.path.join(latent_dir, self.latent_filename)

            if not os.path.isfile(latent_path):
                if self.strict:
                    raise FileNotFoundError(f"Missing latent for {f}: {latent_path}")
                else:
                    # Skip samples without a matching latent if not strict
                    continue

            items.append((name, latent_path))

        if self.strict and len(items) != len(ply_files):
            missing = len(ply_files) - len(items)
            raise RuntimeError(f"{missing} item(s) missing latents in {self.data_latent_path}")

        self.items = items
        print(f"[MyModulationLoader] Ready: {len(self.items)} items from {self.data_path}")

    def __len__(self):
        return len(self.items)

    def _load_latent(self, latent_path):
        obj = torch.load(latent_path)
        # Accept common shapes: raw tensor or dict-wrapped
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, dict):
            # Try a few likely keys
            for k in ("latent", "embedding", "pooled_emb_0", "tensor", "z"):
                if k in obj:
                    v = obj[k]
                    if isinstance(v, torch.Tensor):
                        return v
            # If dict has a single tensor value, take it
            tensor_vals = [v for v in obj.values() if isinstance(v, torch.Tensor)]
            if len(tensor_vals) == 1:
                return tensor_vals[0]
        raise ValueError(f"Unrecognized latent format at: {latent_path}")

    def __getitem__(self, idx):
        name, latent_path = self.items[idx]
        latent = self._load_latent(latent_path)
        return {
            "latent": latent,
            "name": name,
        }
