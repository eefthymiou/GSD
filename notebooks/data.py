from plyfile import PlyData, PlyElement
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns
import math
from datetime import datetime

path = "/home/ubuntu/DiffGS/data/my_data/train/03001627-9fe840a156a5647c9ce67e77fac3db9.ply"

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

    # scales = np.exp(scales)
    
    data = np.concatenate((data, scales), axis=-1)

    # Rotation (no normalization here)
    rot_names = [p.name for p in vertex.properties if p.name.startswith("rot")]
    rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
    rots = np.zeros((data.shape[0], len(rot_names)))
    for idx, attr_name in enumerate(rot_names):
        rots[:, idx] = vertex[attr_name].astype(np.float32)

    rots = rots / (np.linalg.norm(rots, axis=1, keepdims=True) + 1e-9)
    # always set the first to be positive
    signs_vector = np.sign(rots[:, 0])
    rots = rots * signs_vector[:, None]
        
    data = np.concatenate((data, rots), axis=-1)

    # SH features (raw)
    features_dc = np.zeros((data.shape[0], 3, 1))
    features_dc[:, 0, 0] = vertex["f_dc_0"].astype(np.float32)
    features_dc[:, 1, 0] = vertex["f_dc_1"].astype(np.float32)
    features_dc[:, 2, 0] = vertex["f_dc_2"].astype(np.float32)

    features = features_dc.reshape(-1, 3)
    data = np.concatenate((data, features), axis=1)

    return data

def pc_norm2_gs(gs): 
    pc_xyz = gs[..., :3]
    centroid = np.mean(pc_xyz, axis=0)
    pc_xyz = pc_xyz - centroid
    
    m = np.max(np.sqrt(np.sum(pc_xyz**2, axis=1)))
    pc_xyz = pc_xyz / m
    
    # inside a sphere
    gs[..., :3] = pc_xyz

    # gs[..., 4:7] = np.exp(gs[..., 4:7])
    # gs[..., 4:7] = gs[..., 4:7] / m

    gs[..., 4:7] = np.log(np.exp(gs[..., 4:7]) / m)
    
    # SH normalization
    sh = gs[..., 11:14]
    sh = sh * 0.28209479177387814
    sh = np.clip(sh, -0.5, 0.5)
    sh = 2 * sh / math.sqrt(3)
    gs[..., 11:14] = sh

    return gs

def pc_denorm2_gs(gs):

    # SH inverse
    sh = gs[..., 11:14]
    sh = sh * (math.sqrt(3) / 2)
    sh = np.clip(sh, -0.5, 0.5)
    sh = sh / 0.28209479177387814
    gs[..., 11:14] = sh

    # gs[..., 4:7] = np.log(gs[..., 4:7])
    
    return gs

def store(data, path):
    centroids = data[:, :3]
    opacity = data[:, 3:4]
    scales = data[:, 4:7]
    rots = data[:, 7:11]
    sh_base = data[:, 11:14]
    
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

    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    vertex_element = PlyElement.describe(vertex_data, 'vertex')
    PlyData([vertex_element], text=False).write(path)


plydata = PlyData.read(path) 
vertex = plydata['vertex']
data = read_gaussian_attribute(vertex)
gs = pc_norm2_gs(data)
gs = pc_denorm2_gs(gs)
store(gs,f"store/gaussian{datetime.now()}.ply")

    