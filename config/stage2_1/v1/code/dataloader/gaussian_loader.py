import os
import torch
import torch.utils.data

import pandas as pd 
import numpy as np

from plyfile import PlyData
import math

def read_gaussian_attribute(vertex):
    x = vertex["x"].astype(np.float32)
    y = vertex["y"].astype(np.float32)
    z = vertex["z"].astype(np.float32)
    data = np.stack((x, y, z), axis=-1)  # [n, 3]

    opacity = vertex["opacity"].astype(np.float32).reshape(-1, 1)
    data = np.concatenate((data, opacity), axis=-1)

    # Scale (no exp here)
    scale_names = [p.name for p in vertex.properties if p.name.startswith("scale_")]
    scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
    scales = np.zeros((data.shape[0], len(scale_names)))
    for idx, attr_name in enumerate(scale_names):
        scales[:, idx] = vertex[attr_name].astype(np.float32)

    data = np.concatenate((data, scales), axis=-1)

    # Rotation (no normalization here)
    rot_names = [p.name for p in vertex.properties if p.name.startswith("rot")]
    rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
    rots = np.zeros((data.shape[0], len(rot_names)))
    for idx, attr_name in enumerate(rot_names):
        rots[:, idx] = vertex[attr_name].astype(np.float32)

    data = np.concatenate((data, rots), axis=-1)

    # SH features (raw)
    features_dc = np.zeros((data.shape[0], 3, 1))
    features_dc[:, 0, 0] = vertex["f_dc_0"].astype(np.float32)
    features_dc[:, 1, 0] = vertex["f_dc_1"].astype(np.float32)
    features_dc[:, 2, 0] = vertex["f_dc_2"].astype(np.float32)

    features = features_dc.reshape(-1, 3)
    data = np.concatenate((data, features), axis=1)

    return data


class MyGaussianLoader(torch.utils.data.Dataset):
    
    def __init__(
        self,
        data_path
    ):
        self.data_path = data_path
        self.path_names = [f for f in os.listdir(data_path)]
        
        print(len(self.path_names))

    def norm_gs(self, gs):
        """Normalize the point cloud data. Returns gs and normalization metadata."""
        gs_xyz = gs[..., :3]
        centroid = np.mean(gs_xyz, axis=0)
        gsc_xyz = gs_xyz - centroid
        m = np.max(np.sqrt(np.sum(gs_xyz**2, axis=1)))
        gs_xyz = gs_xyz / m
        gs[..., :3] = gs_xyz
    
        # Scale: exp + normalize
        gs[..., 4:7] = np.exp(gs[..., 4:7])
        gs[..., 4:7] = gs[..., 4:7] / m
        
        # Rotation normalization
        rots = gs[..., 7:11]
        norms = np.linalg.norm(rots, axis=1, keepdims=True) + 1e-9
        rots = rots / norms
        
        # SH normalization
        sh = gs[..., 11:14]
        sh = sh * 0.28209479177387814
        sh = np.clip(sh, -0.5, 0.5)
        sh = 2 * sh / math.sqrt(3)
        gs[..., 11:14] = sh
    
        return gs


    def __getitem__(self, idx):
        filename = self.path_names[idx]  
        gaussian_file_path = os.path.join(self.data_path, filename)
    
        gaussian = PlyData.read(gaussian_file_path)
        vertex = gaussian["vertex"]
        gs = read_gaussian_attribute(vertex)
    
        gs = self.norm_gs(gs)
        gs = torch.from_numpy(gs).float()
    
        x = {
            'gs': gs,
            'name': os.path.splitext(filename)[0] 
        }
        return x
    
    def __len__(self):
        return len(self.path_names)    