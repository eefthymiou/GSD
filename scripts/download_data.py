from huggingface_hub import snapshot_download
import os

snapshot_download(
    repo_id="ShapeNet/ShapeSplatsV1",
    repo_type="dataset",
    local_dir="YOUR_HF_TOKEN",
    token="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",  
    allow_patterns=["03001627_0.zip", "03001627_1.zip"]
)
