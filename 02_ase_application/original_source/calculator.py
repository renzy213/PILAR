import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
# print(torch.cuda.is_available())
from wrapper import LOCAL_AlphaNet
import numpy as np
from ase.calculators.calculator import Calculator
from torch_geometric.data import Data
from collections import OrderedDict

class Config:
    def __init__(self, task, use_global_context=False, use_loc_pot_features=False,a=1,b=0,main_chi1 = 64,chi2 = 32,mp_chi1=48,hidden_channels_chi = 96):
        self.dtype = "32"
        self.eps = 1e-8
        self.num_layers = 4
        self.hidden_channels = 128
        self.a = a
        self.b = b
        self.head = 16
        self.cutoff = 6
        self.readout = 'sum'
        self.main_chi1 = main_chi1
        self.chi2 = chi2
        self.use_sigmoid = False
        self.output_dim = 1
        self.task = task
        self.use_loc_pot_features = use_loc_pot_features
        self.num_radial = 8
        self.mp_chi1 = mp_chi1
        self.use_global_context = use_global_context
        self.global_context_layers = 4
        self.compute_forces = False
        self.compute_stress = False
        self.use_pbc = True
        self.hidden_channels_chi = hidden_channels_chi
        self.has_dropout_flag = True
        self.has_norm_before_flag = True
        self.has_norm_after_flag = False
        self.reduce_mode="sum"
config1 = Config(task='loc_pot',use_loc_pot_features=False,use_global_context=True,a=4,b=0,main_chi1 = 32,chi2 = 16,mp_chi1=24,hidden_channels_chi = 48)
config2 = Config(task='energy',use_loc_pot_features=True,use_global_context=False)

class AlphaNeteqCalculator(Calculator):
    implemented_properties = ['energy', 'free_energy', 'forces', 'stress']
    def __init__(self, ckpt_path, device='cpu', precision='32', **kwargs):
        Calculator.__init__(self, **kwargs)

        self._last_che_pot = None
        
        self.model =LOCAL_AlphaNet(config1,config2,ckpt_path=None)
        self.model.eval()
        ckpt = torch.load(ckpt_path, map_location=torch.device(device))
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_k = k[len("model."):]   # 删掉第一个 "model."
            else:
                new_k = k
            new_state_dict[new_k] = v
        self.model.load_state_dict(new_state_dict)
        self.device = torch.device(device)
        self.model.to(self.device)
        
    
    def calculate(self, atoms=None, properties=None, system_changes=[]):
        Calculator.calculate(self, atoms, properties, system_changes)
        properties = properties or ['energy']
        z = torch.tensor(atoms.numbers, dtype=torch.long, device=self.device)
        pos = torch.tensor(atoms.get_positions(), dtype=torch.float, device=self.device,requires_grad=True)
        potential = torch.tensor([atoms.info['che_pot']],dtype=torch.float, device=self.device)
        cell = torch.tensor(atoms.get_cell(), dtype=torch.float, device=self.device)
        natoms = torch.tensor([len(atoms)], dtype=torch.int64, device=self.device)
        batch = torch.zeros_like(z).to(self.device)
        data = Data(
            pos=pos,
            z=z,
            natoms=natoms,
            batch=batch,
            potential=potential,
            cell=cell,
        )
        grand_pred, forces, ne_pred, energy_pred =  self.model(data,prefix="infer")
        self.results['energy'] = grand_pred.detach().cpu().item()
        # self.results['energy'] = energy_pred.detach().cpu().item()
        self.results['forces'] = forces.detach().cpu().numpy()

        atoms.info['ne'] = ne_pred.detach().cpu().item()
        atoms.info['energy_2'] = energy_pred.detach().cpu().item()


    def check_state(self, atoms, tol=1e-15):

        system_changes = super().check_state(atoms, tol=tol)

        new_che = atoms.info.get('che_pot', None)
        old_che = self._last_che_pot

        if new_che != old_che:
            system_changes.append('che_pot')
            self._last_che_pot = new_che

        return system_changes