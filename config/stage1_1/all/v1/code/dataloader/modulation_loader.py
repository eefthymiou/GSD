import os
import random
import torch
import torch.utils.data
import numpy as np

from tqdm import tqdm

class MyModulationLoader(torch.utils.data.Dataset):
    def __init__(self, data_path, context_path=None, split_file=None, pc_size=None):
        super().__init__()
        
        self.data_path = data_path
        self.path_names = [f for f in os.listdir(data_path)]
        
        print(len(self.path_names))

    def __getitem__(self, idx):
        filename = self.path_names[idx]  
        latent_file_path = os.path.join(self.data_path, filename)

        latent = np.load(latent_file_path)
        latent = torch.from_numpy(latent).float()
    
        return {
            "latent" : latent,
            "name": os.path.splitext(filename)[0] 
        }
        
    def __len__(self):
        return len(self.path_names)