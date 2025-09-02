import numpy as np
from plyfile import PlyData, PlyElement
import torch
import os
import torch
import random
import numpy as np
import traceback
from multiprocessing import Pool
from fnmatch import fnmatch
import math

def denorm_gs(gs):
    """Reverse the gs_norm_gs normalization."""
    # SH inverse
    sh = gs[..., 11:14]
    sh = sh * (math.sqrt(3) / 2)
    sh = np.clip(sh, -0.5, 0.5)
    sh = sh / 0.28209479177387814
    gs[..., 11:14] = sh

    # Rotatation inverse
    rots = gs[..., 7:11]
    
    # Scale inverse
    gs[..., 4:7] = np.log(gs[..., 4:7])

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

def convert(data, path):
    xyz = data[:, :3]
    normals = np.zeros_like(xyz)
    f_dc = data[:, 3:6]
    f_rest = data[:, 6:51]
    opacities = data[:,51:52]
    scale = data[:,52:55]
    rotation = data[:,55:59]

    # rotation[:,1:] = gt[:,56:]

    def construct_list_of_attributes():
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(3):
            l.append('f_dc_{}'.format(i))
        for i in range(45):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(3):
            l.append('scale_{}'.format(i))
        for i in range(4):
            l.append('rot_{}'.format(i))
        return l


    write_path = path

    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(write_path), exist_ok=True)

    dtype_full = [(attribute, 'f4') for attribute in construct_list_of_attributes()]
    elements = np.empty(xyz.shape[0], dtype=dtype_full)
    attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
    elements[:] = list(map(tuple, attributes))
    el = PlyElement.describe(elements, 'vertex')
    PlyData([el]).write(write_path)