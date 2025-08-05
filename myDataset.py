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


# class MyDataset(torch_geometric.data.Dataset):
#     def __init__(self, data_id, transform=None, pre_transform=None, pre_filter=None, dataAug=False):
#         self.data_dir = args.fileList[0]
#         super().__init__(self.data_dir, transform, pre_transform, pre_filter)
#         self.data = torch.load(f'{self.data_dir}/batch_{data_id}.pt')
#         self.datAug = dataAug

#     @property
#     def processed_file_names(self):
#         return [self.data_dir]


#     def len(self) -> int:
#         self.size = len(self._data)
#         return 2 * len(self._data) if self.datAug else len(self._data)

#     def get(self, idx: int) -> Data:
#         if self.len() == 1:
#             return copy.copy(self._data)

#         if not hasattr(self, '_data_list') or self._data_list is None:
#             self._data_list = self.len() * [None]
#         elif self._data_list[idx] is not None:
#             return copy.copy(self._data_list[idx])
            
#         dataAug = idx // self.size
#         idx = idx % self.size


#         # data = copy.deepcopy(self._data[idx])
#         data = self._data[idx].clone()
#         data.y = data.lep_direction
#         data.pos = data.x[:,2:5].clone()

#         # Data augmentation
#         dataAug = int(random.random()*20) if self.datAug else dataAug
#         dataAug1 = dataAug % 4
#         dataAug2 = dataAug // 4
#         binary = bin(dataAug1)
#         if int(binary[-1])==1:
#             data.pos[:,2] *= -1
#             data.y[:,2] *= -1
#             data.inject[:,2] *= -1
#         if dataAug1>1 and int(binary[-2])==1:
#             data.pos[:,0] *= -1
#             data.y[:,0] *= -1
#             data.inject[:,0] *= -1
        
#         theta = dataAug2 * 2*np.pi/5.
#         csin, sin = np.cos(theta), np.sin(theta)
#         trans=torch.tensor([[csin,-sin],[sin,csin]]).type(torch.float)
#         data.pos[:,[0,1]] = torch.mm( data.pos[:,[0,1]], trans)
#         data.y[:,[0,1]] = torch.mm( data.y[:,[0,1]], trans)
#         data.inject[:,[0,1]] = torch.mm( data.inject[:,[0,1]], trans)

#         # nhits for weight
#         data.nhits = torch.log10(1 + data.x[:,0]).clone()
#         data.weight = (data.nhits).view(-1,1)

#         # # Feature transform
#         # nhits
#         # data.x[:, 0] = torch.log10(1 + data.x[:, 0])
#         data.x[:, 0] /= data.x[:,0].clip(0, 100)
#         data.x[:, 0] /= data.x[:,0].sum()
#         data.x[:, 1] = data.x[:, 1] / 1. * c

#         data.inject = data.inject/1
#         data.pos = data.pos/1
#         data.x[:, 2:5] = data.pos
#         norm_dist = data.pos.norm(dim=1).view(-1,1)
#         data.x = torch.cat([data.x[:, 0:1], norm_dist, data.x[:, 1:]], dim=1)

#         return  data

#     @property
#     def data(self) -> Any:
#         msg1 = ("It is not recommended to directly access the internal "
#                 "storage format `data` of an 'InMemoryDataset'.")
#         msg2 = ("The given 'InMemoryDataset' only references a subset of "
#                 "examples of the full dataset, but 'data' will contain "
#                 "information of the full dataset.")
#         msg3 = ("The data of the dataset is already cached, so any "
#                 "modifications to `data` will not be reflected when accessing "
#                 "its elements. Clearing the cache now by removing all "
#                 "elements in `dataset._data_list`.")
#         msg4 = ("If you are absolutely certain what you are doing, access the "
#                 "internal storage via `InMemoryDataset._data` instead to "
#                 "suppress this warning. Alternatively, you can access stacked "
#                 "individual attributes of every graph via "
#                 "`dataset.{attr_name}`.")
#         msg = msg1
#         if self._indices is not None:
#             msg += f' {msg2}'
#         if self._data_list is not None:
#             msg += f' {msg3}'
#             self._data_list = None
#         msg += f' {msg4}'

#         warnings.warn(msg)
#         return self._data

#     @data.setter
#     def data(self, value: Any):
#         self._data = value
#         self._data_list = None

# def nested_iter(node: Union[Mapping, Sequence]) -> Iterable:
#     if isinstance(node, Mapping):
#         for key, value in node.items():
#             for inner_key, inner_value in nested_iter(value):
#                 yield inner_key, inner_value
#     elif isinstance(node, Sequence):
#         for i, inner_value in enumerate(node):
#             yield i, inner_value
#     else:
#         yield None, node
