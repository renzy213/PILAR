import torch
import pytorch_lightning as pl
from torch_geometric.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

class Trainer_energy(pl.LightningModule):
    def __init__(self, model, train_dataset, valid_dataset, test_dataset):
        super().__init__()
        self.model = model
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.test_dataset = test_dataset
        # self.target = config.data.target

        # if config.energy_loss == 'mse':
        self.energy_loss = torch.nn.L1Loss()
        # elif config.energy_loss == 'mae':
        #     self.energy_loss = torch.nn.L1Loss()
        # else:
        #     raise ValueError(f'Unknown energy loss: {config.train.energy_loss}')

        # if self.config.compute_forces:
        #     if config.force_loss == 'mse':
        self.force_loss = torch.nn.L1Loss()
        self.potential_loss = torch.nn.L1Loss()
        self.ne_loss = torch.nn.L1Loss(reduction = "none")
            # elif config.force_loss == 'mae':
            #     self.force_loss = torch.nn.L1Loss()
            # else:
            #     raise ValueError(f'Unknown force loss: {config.train.force_loss}')

        # if config.energy_metric == 'mse':
        #     self.energy_metric = torch.nn.MSELoss()
        # elif config.energy_metric == 'mae':
        #     self.energy_metric = torch.nn.L1Loss()
        # else:
        #     raise ValueError(f'Unknown energy metric: {config.train.energy_metric}')

        # if self.config.compute_forces:
        #     if config.force_metric == 'mse':
        #         self.force_metric = torch.nn.MSELoss()
        #     elif config.force_metric == 'mae':
        #         self.force_metric = torch.nn.L1Loss()
        #     else:
        #         raise ValueError(f'Unknown force metric: {config.train.force_metric}')
        # if self.config.compute_stress:
        #      if config.stress_loss == 'mse':
        #         self.stress_loss = torch.nn.MSELoss()
        #      elif config.stress_loss == 'mae':
        #         self.stress_loss = torch.nn.L1Loss()
        #      else:
        #         raise ValueError(f'Unknown force loss: {config.train.force_loss}')
        
        
    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        batch_data = batch
        batch_data.pos.requires_grad = True 
        batch_data.ne.requires_grad = True 
        model_outputs = self.model(batch_data,prefix='train')
        #   model_outputs = self.model(batch_data.pos, batch_data.z, batch_data.batch, batch_data.natoms, batch_data.cell, "train")
    #    else:
    #         print('pbc wrong')
            # model_outputs = self.model(batch_data.pos, batch_data.z, batch_data.batch, batch_data.natoms, prefix =  "train")
       
        e_loss, f_loss, ne_loss = 0.0, 0.0, 0.0
       
        grand = model_outputs[0]
        grand_loss = self.potential_loss(grand.squeeze(),batch_data.grand_energy)
        energy = model_outputs[3]
        e_loss = self.energy_loss(energy.squeeze(), batch_data.energy)
        forces = model_outputs[1]
        f_loss = self.force_loss(forces, batch_data.force)
        # potential = model_outputs[2]
        # p_loss = self.potential_loss(potential.squeeze(),batch_data.potential)

    #    if self.config.compute_forces:
    #    forces = model_outputs[1]
           
    #    f_loss = self.force_loss(forces, batch_data.d_loc_pot)
    #    if self.config.compute_stress:
    #        stress = model_outputs[2]
    #        s_loss = self.stress_loss(stress, reshape_stress_tensor(batch_data.stress).to(batch_data.pos.device))

    #    loss = (4 * e_loss + 
    #            1 * f_loss )
        loss = e_loss + 100 * f_loss + 4 * grand_loss
        self.log('train_loss', loss, prog_bar=True, batch_size=16)
       
        self.log('train_energy_loss', e_loss, prog_bar=True, batch_size=16)
       
    # #    if self.config.compute_forces:
        self.log('train_force_loss', f_loss, prog_bar=True, batch_size=16)
        self.log('train_grand_loss',grand_loss, prog_bar=True, batch_size=16)
        # self.log('train_potential_loss', p_loss, prog_bar=True, batch_size=32)
    #    if self.config.compute_stress:
    #        self.log('train_stress_loss', s_loss, prog_bar=True)
   
        return loss


    def validation_step(self, batch, batch_idx):
        with torch.enable_grad():
            batch_data = batch
            batch_data.ne.requires_grad = True
            batch_data.pos.requires_grad = True
            
        # if self.config.model.use_pbc:
            model_outputs =  self.model(batch_data,prefix= "infer")
        # else:
        #     print('pbc wrong')
            # model_outputs = self.model(batch_data.pos, batch_data.z, batch_data.batch, batch_data.natoms, prefix ="infer")
            e_loss, f_loss, p_loss = 0.0, 0.0, 0.0
        

            grand = model_outputs[0]
            grand_loss = self.potential_loss(grand.squeeze(),batch_data.grand_energy)
            energy = model_outputs[3]
            e_loss = self.energy_loss(energy.squeeze(), batch_data.energy)
            forces = model_outputs[1]
            f_loss = self.force_loss(forces, batch_data.force)
            # potential = model_outputs[2]
            # p_loss = self.potential_loss(potential.squeeze(),batch_data.potential)

        #         1 * f_loss )
            loss =  e_loss + 100*f_loss + 4 * grand_loss
            self.log('val_loss', loss, prog_bar=True, batch_size=16)
       
            self.log('val_energy_loss', e_loss, prog_bar=True, batch_size=16)
       
    # #    if self.config.compute_forces:
            self.log('val_force_loss', f_loss, prog_bar=True, batch_size=16)
            self.log('val_grand_loss',grand_loss, prog_bar=True, batch_size=16)
            # self.log('train_potential_loss', p_loss, prog_bar=True, batch_size=32)
    
            return loss

    def test_step(self, batch, batch_idx):
        with torch.enable_grad():
            batch_data = batch
            batch_data.pos.requires_grad = True
            batch_data.ne.requires_grad = True
        # if self.config.model.use_pbc:
            model_outputs =  self.model(batch_data,prefix= "infer")
        # else:
        #     print('pbc wrong')
            # model_outputs = self.model(batch_data.pos, batch_data.z, batch_data.batch, batch_data.natoms, prefix ="infer")
            e_loss, f_loss, p_loss = 0.0, 0.0, 0.0
        

            grand = model_outputs[0]
            grand_loss = self.potential_loss(grand.squeeze(),batch_data.grand_energy)
            energy = model_outputs[3]
            e_loss = self.energy_loss(energy.squeeze(), batch_data.energy)
            forces = model_outputs[1]
            f_loss = self.force_loss(forces, batch_data.force)
            # potential = model_outputs[2]
            # p_loss = self.potential_loss(potential.squeeze(),batch_data.potential)

        #         1 * f_loss )
            loss = e_loss + 100*f_loss + 4 * grand_loss
            self.log('test_loss', loss, prog_bar=True, batch_size=16)
       
            self.log('test_energy_loss', e_loss, prog_bar=True, batch_size=16)
       
    # #    if self.config.compute_forces:
            self.log('test_force_loss', f_loss, prog_bar=True, batch_size=16)
            self.log('test_grand_loss',grand_loss, prog_bar=True, batch_size=16)
            # self.log('train_potential_loss', p_loss, prog_bar=True, batch_size=32)
    
            return loss

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=2e-4, weight_decay=0.0)

        # if self.config.train.scheduler == 'steplr':
        # scheduler = StepLR(optimizer, step_size=150, gamma=0.9)
        # elif self.config.train.scheduler == 'cosineannealinglr':
        scheduler = CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-8)
        # else:
        #     raise ValueError(f'Unknown scheduler: {self.config.train.scheduler}')

        return [optimizer], [scheduler]

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=16, shuffle=False)

    def val_dataloader(self):
        return DataLoader(self.valid_dataset, batch_size=16)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=16)
