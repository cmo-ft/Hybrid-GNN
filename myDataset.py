"""
Fix Me: define your own dataloader with the function: get_dataloader
"""
import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import torch_geometric
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union
from torch_geometric.data import Data
from torch_geometric.data.separate import separate
import copy
import warnings
import random
import math
from config import args

# constants
c = 0.2998
n_water = 1.35  # for pure water
c_n = c / n_water
costh = 1 / n_water
tanth = math.sqrt(1 - costh*costh) / costh
sinth = costh * tanth


loader_cache = [None] * (args.num_slices_train + args.num_slices_test + args.num_slices_apply)
def get_dataloader(loaderType, data_slice_id, num_slices, data_size, batch_size):
    loader = None
    batch_id = data_slice_id if loaderType=="train" else \
                (args.num_slices_train + data_slice_id) if loaderType=='test' else \
                    args.num_slices_train + args.num_slices_test + data_slice_id
    batch = torch.load(f'{args.fileList[0]}/batch_{batch_id}.pt')
    if type(loader_cache[batch_id])==type(None):
        if loaderType=="train":
            loader = torch_geometric.loader.DataLoader(batch, batch_size=batch_size, shuffle=True)

        elif loaderType=='test':
            loader = torch_geometric.loader.DataLoader(batch, batch_size=batch_size, shuffle=False)

        elif loaderType=='apply':
            loader = torch_geometric.loader.DataLoader(batch, batch_size=batch_size, shuffle=False)
        loader_cache[batch_id] = loader
    else:
        loader = loader_cache[batch_id]
    return loader

