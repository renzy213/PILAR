from alphanet_eq import AlphaNet
import torch
from torch import Tensor
from typing import Any as AlphaConfig
from typing import Optional
from graph import process_positions_and_edges
from torch import nn
from typing import Optional, Tuple, List, NamedTuple

class AlphaNetWrapper(torch.nn.Module):
    def __init__(
        self,
        config: AlphaConfig
    ):
        super(AlphaNetWrapper, self).__init__()
        self.model = AlphaNet(config)
        self.cutoff = config.cutoff
        self.compute_forces = config.compute_forces
        self.compute_stress = config.compute_stress
        self.use_pbc = config.use_pbc
        self.precision =  torch.float32 if config.dtype == "32" else torch.float64

    def reset_parameters(self):
        self.model.reset_parameters()
    
    def forward(self, 
            pos: Tensor,
            z: Tensor,
            batch: Tensor,
            natoms: Tensor,
            ne: Tensor,
            cell: Optional[Tensor] = None,
            loc_pot_input: Optional[Tensor] = None,
            d_loc_pot_input:Optional[Tensor] = None,
            prefix: str = 'infer'):
    
        processed_data = process_positions_and_edges(
            pos=pos,
            z=z,
            natoms=natoms,
            batch=batch,
            ne=ne,
            cell=cell,
            compute_forces=self.compute_forces,
            compute_stress=self.compute_stress,
            use_pbc=self.use_pbc,
            cutoff=self.cutoff,
            dtype=self.precision
        )
       
        output = self.model(processed_data, prefix,loc_pot_input=loc_pot_input,d_loc_pot_input=d_loc_pot_input)

       
        return output
    
    


    
class pretrain(nn.Module):
    def __init__(self, config,ckpt_path=None,device=torch.device('cuda') if torch.cuda.is_available() else torch.device("cpu")):
        super(pretrain, self).__init__()
        self.model=self._load_model(ckpt_path,device,config).to(device)

    def forward(self,data,prefix: str):
        loc_pot= data.loc_pot
        d_loc_pot=torch.zeros_like(data.d_loc_pot,device=data.d_loc_pot.device)
        energy_pred, _,ne_pred = self.model(pos=data.pos,z=data.z,natoms=data.natoms,batch=data.batch,ne=data.potential,cell=data.cell, loc_pot_input=loc_pot, d_loc_pot_input=d_loc_pot,prefix=prefix)
        grand_pred = (4.6+data.potential) * ne_pred + energy_pred
        forces = self.cal_forces(grand_pred, data.pos,prefix)
        return grand_pred, forces, ne_pred, energy_pred

    def cal_forces(self, energy, positions, prefix: str = 'infer'):
 
        graph = (prefix == "train")
        grad_outputs = torch.jit.annotate(List[Optional[torch.Tensor]], [torch.ones_like(energy)])
        forces = torch.autograd.grad(
            outputs=[energy],
            inputs=[positions],
            grad_outputs=grad_outputs,
            create_graph=graph,
            retain_graph=graph,
            allow_unused=True
        )[0]
        assert forces is not None, "Gradient should not be None"
        return -forces

    @staticmethod
    def _load_model(ckpt_path,device,config):
        pretrained_state_dict = torch.load(ckpt_path, map_location=device) #预训练aqcat的路径
        model=AlphaNetWrapper(config)
        model.reset_parameters()
        model_state_dict = model.state_dict()
        model_state_dict.update(pretrained_state_dict)
        model.load_state_dict(model_state_dict)
        model.to(device)
        return model

class LOCAL_AlphaNet(nn.Module):
    def __init__(self, config1,config2,ckpt_path=None,device=torch.device('cuda') if torch.cuda.is_available() else torch.device("cpu")):
        super(LOCAL_AlphaNet, self).__init__()
        self.model1 = AlphaNetWrapper(config1).to(device)
        self.model1.reset_parameters()
        if ckpt_path is not None:
            self.model2 = self._load_model2(ckpt_path,device,config2).to(device)
        else:
            self.model2 = AlphaNetWrapper(config2)
            self.model2.reset_parameters()
            self.model2.to(device)

    def forward(self,data,prefix: str):
        loc_pot_pred, d_loc_pot_pred = self.model1(pos=data.pos,z=data.z,natoms=data.natoms,batch=data.batch,ne=data.potential,cell=data.cell,prefix=prefix)
        energy_pred, _,ne_pred = self.model2(pos=data.pos,z=data.z,natoms=data.natoms,batch=data.batch,ne=data.potential,cell=data.cell, loc_pot_input=loc_pot_pred, d_loc_pot_input=d_loc_pot_pred,prefix=prefix)
        grand_pred = (4.6+data.potential) * ne_pred + energy_pred
        forces = self.cal_forces(grand_pred, data.pos,prefix)
        return grand_pred, forces, ne_pred, energy_pred


    def cal_forces(self, energy, positions, prefix: str = 'infer'):
 
        graph = (prefix == "train")
        grad_outputs = torch.jit.annotate(List[Optional[torch.Tensor]], [torch.ones_like(energy)])
        forces = torch.autograd.grad(
            outputs=[energy],
            inputs=[positions],
            grad_outputs=grad_outputs,
            create_graph=graph,
            retain_graph=graph,
            allow_unused=True
        )[0]
        assert forces is not None, "Gradient should not be None"
        return -forces

        
    @staticmethod
    def _load_model2(ckpt_path,device,config2):
        ckpt = torch.load(ckpt_path, map_location=device)
        inner_sd = {
    k.replace('model.model.model.', 'model.'): v  
    for k, v in ckpt['state_dict'].items()
    if k.startswith('model.model.model.')
}
        model2 = AlphaNetWrapper(config2)
        model2.reset_parameters()
        model2.load_state_dict(inner_sd)
        model2.to(device)
        return model2
# class LOCAL_AlphaNet(nn.Module):
#     def __init__(self, config1, config2, ckpt_path=None,device=torch.device('cuda') if torch.cuda.is_available() else torch.device("cpu"),two_step=False):
#         super(LOCAL_AlphaNet, self).__init__()
#         self.two_step = two_step
#         if two_step:
#             self.model1=self._load_model1(ckpt_path,device,config1).to(device)
#             self._freeze_params(self.model1)
#         else:
#             self.model1=AlphaNetWrapper(config1).to(device)
#         self.model2=AlphaNetWrapper(config2).to(device)
        

#     def reset_parameters(self):
#         self.model1.reset_parameters()
#         self.model2.reset_parameters()

#     def forward(self,data,prefix: str):

#         # pos1 = data.pos.detach().clone()
#         loc_pot_pred, d_loc_pot_pred = self.model1(pos=data.pos,z=data.z,natoms=data.natoms,batch=data.batch,ne=data.potential,cell=data.cell,prefix=prefix)
#         # loc_pot_pred = loc_pot_pred.detach()
#         # d_loc_pot_pred = d_loc_pot_pred.detach()
#         energy_pred, _ = self.model2(pos=data.pos,z=data.z,natoms=data.natoms,batch=data.batch,ne=data.potential,cell=data.cell, loc_pot_input=loc_pot_pred, d_loc_pot_input=d_loc_pot_pred,prefix=prefix)
#         # potential = -self.cal_forces(energy_pred, data.ne,prefix='train')

#         forces = self.cal_forces(energy_pred, data.pos,prefix)
#         # if self.two_step:
#         return energy_pred, forces
#         # else:
#         #     return energy_pred, forces, data.loc_pot


#     def cal_forces(self, energy, positions, prefix: str = 'infer'):
 
#         graph = (prefix == "train")
#         grad_outputs = torch.jit.annotate(List[Optional[torch.Tensor]], [torch.ones_like(energy)])
#         forces = torch.autograd.grad(
#             outputs=[energy],
#             inputs=[positions],
#             grad_outputs=grad_outputs,
#             create_graph=graph,
#             retain_graph=graph,
#             allow_unused=True
#         )[0]
#         assert forces is not None, "Gradient should not be None"
#         return -forces
    
#     @staticmethod
#     def _freeze_params(model: nn.Module):
#         for p in model.parameters():
#             p.requires_grad = False
#         print('[model1] Parameters frozen (requires_grad=False).')

#     @staticmethod
#     def _load_model1(ckpt_path,device,config1):
#         ckpt = torch.load(ckpt_path, map_location=device)
#         inner_sd = {k.replace('model.', '', 1): v
#             for k, v in ckpt['state_dict'].items()
#             if k.startswith('model.')}
#         model1 = AlphaNetWrapper(config1)
#         model1.load_state_dict(inner_sd)
#         model1.to(device)
#         return model1

# class test_AlphaNet(nn.Module):
#     def __init__(self, config,device=torch.device('cuda') if torch.cuda.is_available() else torch.device("cpu")):
#         super(test_AlphaNet, self).__init__()

#         self.model2=AlphaNetWrapper(config).to(device)
        

#     def reset_parameters(self):

#         self.model2.reset_parameters()

#     def forward(self,data,prefix: str):


#         loc_pot_pred= data.potential[data.batch]

#         # d_loc_pot_pred = d_loc_pot_pred.detach()
#         energy_pred, _ = self.model2(pos=data.pos,z=data.z,natoms=data.natoms,batch=data.batch,ne=data.potential,cell=data.cell, loc_pot_input=loc_pot_pred, d_loc_pot_input=None,prefix=prefix)
#         # potential = -self.cal_forces(energy_pred, data.ne,prefix='train')

#         forces = self.cal_forces(energy_pred, data.pos,prefix)

#         return energy_pred, forces



#     def cal_forces(self, energy, positions, prefix: str = 'infer'):
 
#         graph = (prefix == "train")
#         grad_outputs = torch.jit.annotate(List[Optional[torch.Tensor]], [torch.ones_like(energy)])
#         forces = torch.autograd.grad(
#             outputs=[energy],
#             inputs=[positions],
#             grad_outputs=grad_outputs,
#             create_graph=graph,
#             retain_graph=graph,
#             allow_unused=True
#         )[0]
#         assert forces is not None, "Gradient should not be None"
#         return -forces
    
#     @staticmethod
#     def _freeze_params(model: nn.Module):
#         for p in model.parameters():
#             p.requires_grad = False
#         print('[model1] Parameters frozen (requires_grad=False).')

#     @staticmethod
#     def _load_model1(ckpt_path,device,config1):
#         ckpt = torch.load(ckpt_path, map_location=device)
#         inner_sd = {k.replace('model.', '', 1): v
#             for k, v in ckpt['state_dict'].items()
#             if k.startswith('model.')}
#         model1 = AlphaNetWrapper(config1)
#         model1.load_state_dict(inner_sd)
#         model1.to(device)
#         return model1