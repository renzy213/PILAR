from dataset import get_pic_datasets
import torch
from pydantic_settings import BaseSettings
from typing import Optional
from wrapper import pretrain,LOCAL_AlphaNet
from torch_geometric.loader import DataLoader
import pytorch_lightning as pl
class DataConfig(BaseSettings):
    """Hyperparameter schema for dataset."""
    root: str = "dataset/"
    dataset_name: str = "qm9"
    target: str = "U0"
    train_size: Optional[int] = None
    valid_size: Optional[int] = None
    test_size: Optional[int] = None
    train_dataset: Optional[str] = None
    valid_dataset: Optional[str] = None
    test_dataset: Optional[str] = None
    seed: int = 42
configd = DataConfig(root="/WORK/PUBLIC/xiaohai_work/renzy/new_train/train/",train_size=18268,valid_size=9134)
train_dataset, valid_dataset, test_dataset = train_dataset, valid_dataset, test_dataset = get_pic_datasets(root="/WORK/PUBLIC/xiaohai_work/renzy/new_train/train/",config=configd)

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


# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
config1 = Config(task='loc_pot',use_loc_pot_features=False,use_global_context=True,a=4,b=0,main_chi1 = 32,chi2 = 16,mp_chi1=24,hidden_channels_chi = 48)
config2 = Config(task='energy',use_loc_pot_features=True,use_global_context=False)

import torch
from torch.optim import Adam, AdamW
from torch_geometric.data import DataLoader
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, CosineAnnealingLR
import pytorch_lightning as pl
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
    

from pytorch_lightning.callbacks import ModelCheckpoint
ckpt_path="/WORK/PUBLIC/xiaohai_work/renzy/new_train/train/model/epoch=71-val_loss=3.2203-val_energy_loss=0.8683-val_force_loss=0.0158.ckpt"
model =LOCAL_AlphaNet(config1,config2,ckpt_path)
checkpoint_callback = ModelCheckpoint(
        dirpath='./e_checkpoint',
        filename='{epoch}-{val_loss:.4f}-{val_grand_loss:.4f}-{val_force_loss:.4f}-{val_energy_loss:.4f}',
        save_top_k=-1,
    every_n_epochs=1,  
    save_on_train_epoch_end=True,  
        monitor='val_loss',
        mode='min'
    )

trainer = pl.Trainer(
        strategy='ddp_find_unused_parameters_true',
        accelerator="gpu" ,
        max_epochs=400,
        callbacks=[checkpoint_callback],
        enable_checkpointing=True,
        gradient_clip_val=1.0,
        default_root_dir='./e_save',
        accumulate_grad_batches=1,
    )
model = Trainer_energy( model, train_dataset, valid_dataset, test_dataset)
trainer.fit(model)