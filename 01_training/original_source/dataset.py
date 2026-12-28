from torch_geometric.data import Data, InMemoryDataset
import torch
from torch import Tensor
import os
import os.path as osp
from ase.io import read
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from typing import Optional, Tuple, NamedTuple, List

locpot_norm = rel = torch.full((100,), float('nan'), dtype=torch.float)
locpot_norm[6]  = 2.9725    # C
locpot_norm[29] = 52.6912   # Cu
locpot_norm[1]  = 36.8918   # H
locpot_norm[8]  = 51.4471   # O
locpot_norm[7]  = 34.7419   # N
class newDataset(InMemoryDataset):
    def __init__(self, root='dataset/', name='custom', transform=None, pre_transform=None, pre_filter=None, config = None):
        self.name = name
        self.folder = osp.join(root, self.name)
        # self.precision = torch.float32 if config.dtype == "32" else torch.float64
        self.config = config
        
        super(newDataset, self).__init__(self.folder, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0])
    
    @property
    def raw_file_names(self):
        return [f for f in os.listdir(self.raw_dir) if f.endswith('.xyz')] 
    
    @property
    def processed_file_names(self):
        return f'{self.name}_pyg.pt'
    
    def process(self):
        
        data_list=[]
        for raw_file_name in self.raw_file_names:
            file_path = os.path.join(self.raw_dir, raw_file_name)
            atoms_list = read(file_path, index=':')
            for atoms in atoms_list:
                positions = torch.tensor(atoms.get_positions(), dtype=torch.float)
                n_atoms = torch.tensor(len(atoms),dtype=torch.long)
                z = torch.tensor(atoms.numbers, dtype=torch.long)
                force = torch.tensor(atoms.get_forces(), dtype=torch.float)  #受力
                energy = torch.tensor([atoms.get_potential_energy()], dtype=torch.float)  #还有一个grand_energy，energy+(4.6+potential)*ne
                grand_energy = torch.tensor([atoms.info['grand_energy']])
                potential = torch.tensor([atoms.info['che_pot']],dtype=torch.float) #化学势
                loc_pot = torch.tensor(atoms.get_array('locpot'),dtype=torch.float)  #局域电势
                loc_pot_norm = locpot_norm[z]
                loc_pot_rel = (loc_pot+loc_pot_norm)
                cell = torch.tensor(atoms.get_cell(), dtype=torch.float)
                ne = torch.tensor([atoms.info['deltaN']],dtype=torch.float) #相对中性体系的电子数
                d_loc_pot = torch.stack([torch.tensor(atoms.get_array('dlocpot_dx'),dtype=torch.float),torch.tensor(atoms.get_array('dlocpot_dy'),dtype=torch.float),torch.tensor(atoms.get_array('dlocpot_dz'),dtype=torch.float)],dim=-1) 
                #局域电势的导数
                data_dict = {
                    'pos':positions,
                    'natoms':n_atoms,
                    'z':z,
                    'force':force,
                    'energy':energy,
                    'potential':potential,
                    'loc_pot':loc_pot_rel,
                    'cell':cell,
                    'ne':ne,
                    'd_loc_pot':d_loc_pot,
                    'grand_energy':grand_energy  
                }
                data=Data(**data_dict)
                data_list.append(data)
        data, slices = self.collate(data_list)
        print('Saving...')
        torch.save((data, slices), self.processed_paths[0])


    def get_idx_split(self, data_size, train_size=None, valid_size=None, seed=None):
      ids = shuffle(list(range(data_size)))
      if train_size is not None and valid_size is None:
          train_idx = ids[:train_size]
          
          return train_idx
      if valid_size is not None and train_size is None:
          valid_idx = ids[:valid_size]
          return valid_idx
  
      if train_size is not None and valid_size is not None:
          train_idx, valid_idx = train_test_split(ids, train_size=train_size, test_size=valid_size, random_state=seed)
        #   print('idx',train_idx, valid_idx)
          test_idx = [idx for idx in ids if idx not in train_idx and idx not in valid_idx]
          split_dict = {'train': train_idx, 'valid': valid_idx, 'test': test_idx}
          return split_dict

      return {'train': [], 'valid': [], 'test': []}
    
"""
### 数据注释
pos 原子坐标
natoms 原子数目
z 核电荷数
force 受力(energy的导数)
energy 体系能量
potential 化学势(费米能级)   全局信息
loc_pot 局域电势
d_loc_pot 局域电势的梯度
cell 晶胞参数
ne 体系和zpc的电子数差
grand_energy energy+(4.6+potential)*ne 体系自由能
"""

def get_pic_datasets(root, config):
   
    dataset = newDataset(root=root, transform=None, pre_transform=None)
    # print(dataset.data)

 
    split_idx = dataset.get_idx_split(len(dataset.data.energy), train_size=config.train_size, valid_size=config.valid_size, seed=config.seed)
    train_dataset, valid_dataset, test_dataset = dataset[split_idx['train']], dataset[split_idx['valid']], dataset[split_idx['test']]

    return train_dataset, valid_dataset, test_dataset

class GraphData(NamedTuple):
    pos: Tensor
    batch: Tensor
    z: Tensor
    # potential:Tensor
    natoms: Tensor
    ne: Tensor
    edge_index: Tensor#Tuple[Tensor, Tensor]
    edge_attr: Tensor
    edge_vec: Tensor
    edge_index2:Tensor
    edge_attr2:Tensor
    edge_vec2: Tensor
    cell: Tensor = None
    cell_offsets: Tensor = None
    displacement: Optional[Tensor] = None
    pbc: Optional[Tensor] = None