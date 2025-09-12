#!/usr/bin/env python3

import torch.nn as nn
import torch
import torch.nn.functional as F
import torch.nn.init as init
import numpy as np
from torch.autograd import Function
# from torch.cuda.amp import custom_bwd, custom_fwd
import math

inverse_sigmoid = lambda x: np.log(x / (1 - x))

try:
    from torch.amp import custom_fwd, custom_bwd  # torch >= 2.0
    AMP_KW = dict(device_type='cuda')
except ImportError:
    from torch.cuda.amp import custom_fwd, custom_bwd  # legacy path
    AMP_KW = {}

class _TruncExp(Function):  # pylint: disable=abstract-method
    @staticmethod
    @custom_fwd(cast_inputs=torch.float32, **AMP_KW)
    def forward(ctx, x):  # pylint: disable=arguments-differ
        ctx.save_for_backward(x)
        return torch.exp(x)

    @staticmethod
    @custom_bwd(**AMP_KW)
    def backward(ctx, g):  # pylint: disable=arguments-differ
        (x,) = ctx.saved_tensors
        return g * torch.exp(torch.clamp(x, max=15))


class ColorLayer(nn.Module):

    def __init__(self, hidden_dim=512):
        super().__init__()
        # self.feature_channels = {"shs": 48}
        self.feature_channels = {"shs": 3}
        self.clip_scaling = 0.2
        self.init_scaling = -5.0
        self.init_density = 0.1

        self.out_layers = nn.ModuleList()
        for key, out_ch in self.feature_channels.items():
            layer = nn.Linear(hidden_dim, out_ch)
            
            # initialize
            # if key == "scaling":
            #     nn.init.constant_(layer.bias, self.init_scaling)
            # elif key == "rotation":
            #     # nn.init.constant_(layer.bias, 0)
            #     nn.init.constant_(layer.bias[0], 1.0)
            # elif key == "opacity":
            #     nn.init.constant_(layer.bias, inverse_sigmoid(self.init_density))
            # elif key == "shs":
            #     nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            #     nn.init.zeros_(layer.bias)
            # else:
            #     nn.init.constant_(layer.weight, 0)
            #     nn.init.constant_(layer.bias, 0)

            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            nn.init.zeros_(layer.bias)
            
            self.out_layers.append(layer)

    def forward(self, x):
        ret = {}
        for k, layer in zip(self.feature_channels.keys(), self.out_layers):
            v = layer(x)
            if k == "rotation":
                v = torch.nn.functional.normalize(v, dim=-1)
            elif k == "scaling":
                v = trunc_exp(v)
                if self.clip_scaling is not None:
                    v = torch.clamp(v, min=0, max=self.clip_scaling)
            elif k == "opacity":
                v = torch.sigmoid(v)
            # elif k == "shs":
            #     v = torch.reshape(v, (v.shape[0], -1, 3))
            ret[k] = v
        return ret

class DecoderMLP(nn.Module):
    def __init__(self, input_size, hidden_dim=512, skip_connection=True):
        super().__init__()
        self.skip_connection = skip_connection
        skip_dim = hidden_dim + input_size if skip_connection else hidden_dim

        self.block1 = nn.Sequential(
            nn.Linear(input_size, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        self.block2 = nn.Sequential(
            nn.Linear(skip_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

    def forward(self, x):
        block1_out = self.block1(x)
        if self.skip_connection:
            x = torch.cat([x, block1_out], dim=-1)
        else:
            x = block1_out
        return self.block2(x)


class RotationDecoder(nn.Module):
    def __init__(self, latent_size=256, hidden_dim=512, input_size=None):
        super().__init__()
        self.input_size = latent_size + 3 if input_size is None else input_size
        self.mlp = DecoderMLP(input_size=self.input_size, hidden_dim=hidden_dim)

        self.rotation_head = nn.Linear(hidden_dim, 4)
        nn.init.normal_(self.rotation_head.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.rotation_head.bias, 0.0)
        self.rotation_head.bias.data[0] = 1.0  # Identity quaternion

    def forward(self, x):
        # if torch.isnan(x).any():
        #     print("Input x has NaNs")
        
        x = self.mlp(x)
    
        # if torch.isnan(x).any():
        #     print("MLP output has NaNs")
    
        rot = self.rotation_head(x)
    
        # if torch.isnan(rot).any():
        #     print("rotation_head output has NaNs")
    
       
        rot = F.normalize(rot, dim=-1, eps=1e-6)
        return rot

class ScaleDecoder(nn.Module):
    def __init__(self, latent_size=256, hidden_dim=512, input_size=None):
        super().__init__()
        self.input_size = latent_size + 3 if input_size is None else input_size
        self.mlp = DecoderMLP(input_size=self.input_size, hidden_dim=hidden_dim)

        self.scale_head = nn.Linear(hidden_dim, 3)
        nn.init.constant_(self.scale_head.bias, math.log(math.exp(0.01) - 1))  # Stable init

    def forward(self, x):
        x = self.mlp(x)
        scale = self.scale_head(x)
        scale = F.softplus(scale)
        return scale

class ColorDecoder(nn.Module):
    def __init__(self, latent_size=256, hidden_dim=512,
                 skip_connection=True, tanh_act=False,
                 geo_init=True, input_size=None
                 ):
        super().__init__()
        self.latent_size = latent_size
        self.input_size = latent_size+3 if input_size is None else input_size
        self.skip_connection = skip_connection
        self.tanh_act = tanh_act

        skip_dim = hidden_dim+self.input_size if skip_connection else hidden_dim 

        self.block1 = nn.Sequential(
            nn.Linear(self.input_size, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        self.block2 = nn.Sequential(
            nn.Linear(skip_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        
        self.color_layer = ColorLayer(hidden_dim=hidden_dim)


    def forward(self, x):
        '''
        x: concatenated xyz and shape features, shape: B, N, D+3 
        '''        
        block1_out = self.block1(x)

        # skip connection, concat 
        if self.skip_connection:
            block2_in = torch.cat([x, block1_out], dim=-1) 
        else:
            block2_in = block1_out

        block2_out = self.block2(block2_in)

        out_ret = self.color_layer(block2_out)

        out = out_ret['shs']
        
        if self.tanh_act:
            out = torch.tanh(out) * 0.577
        
        return out



class OccDecoder(nn.Module):
    def __init__(self, latent_size=256, hidden_dim=512,
                 skip_connection=True, tanh_act=False,
                 geo_init=True, input_size=None
                 ):
        super().__init__()
        self.latent_size = latent_size
        self.input_size = latent_size+3 if input_size is None else input_size
        self.skip_connection = skip_connection
        self.tanh_act = tanh_act

        skip_dim = hidden_dim+self.input_size if skip_connection else hidden_dim 

        self.block1 = nn.Sequential(
            nn.Linear(self.input_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.block2 = nn.Sequential(
            nn.Linear(skip_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )


        self.block3 = nn.Linear(hidden_dim, 1)

        if geo_init:
            for m in self.block3.modules():
                if isinstance(m, nn.Linear):
                    init.normal_(m.weight, mean=2 * np.sqrt(np.pi) / np.sqrt(hidden_dim), std=0.000001)
                    init.constant_(m.bias, -0.5)

            for m in self.block2.modules():
                if isinstance(m, nn.Linear):
                    init.normal_(m.weight, mean=0.0, std=np.sqrt(2) / np.sqrt(hidden_dim))
                    init.constant_(m.bias, 0.0)

            for m in self.block1.modules():
                if isinstance(m, nn.Linear):
                    init.normal_(m.weight, mean=0.0, std=np.sqrt(2) / np.sqrt(hidden_dim))
                    init.constant_(m.bias, 0.0)


    def forward(self, x):
        '''
        x: concatenated xyz and shape features, shape: B, N, D+3 
        '''        
        block1_out = self.block1(x)

        # skip connection, concat 
        if self.skip_connection:
            block2_in = torch.cat([x, block1_out], dim=-1) 
        else:
            block2_in = block1_out

        block2_out = self.block2(block2_in)

        out = self.block3(block2_out)

        if self.tanh_act:
            out = nn.Tanh()(out)

        out = torch.abs(out)
        return out