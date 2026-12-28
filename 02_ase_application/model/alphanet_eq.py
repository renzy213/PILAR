
import math
from math import pi
from typing import Optional, Tuple, List, NamedTuple
from typing import Literal
import torch
from torch import nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Embedding
from torch_geometric.nn.conv import MessagePassing
from torch_scatter import scatter
from graph import GraphData
from torch_geometric.nn import Set2Set


class rbf_emb(nn.Module):
    r_max: float
    prefactor: float

    def __init__(self,  num_basis=8, r_max = 5.0, trainable=True):
        r"""Radial Bessel Basis, as proposed in DimeNet: https://arxiv.org/abs/2003.03123


        Parameters
        ----------
        r_max : float
            Cutoff radius

        num_basis : int
            Number of Bessel Basis functions

        trainable : bool
            Train the :math:`n \pi` part or not.
        """
        super(rbf_emb, self).__init__()

        self.trainable = trainable
        self.num_basis = num_basis

        self.r_max = r_max
        self.prefactor = 2.0 / self.r_max

        bessel_weights = (
            torch.linspace(start=1.0, end=num_basis, steps=num_basis) * math.pi
        )
        if self.trainable:
            self.bessel_weights = nn.Parameter(bessel_weights)
        else:
            self.register_buffer("bessel_weights", bessel_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate Bessel Basis for input x.

        Parameters
        ----------
        x : torch.Tensor
            Input
        """
        numerator = torch.sin(self.bessel_weights * x.unsqueeze(-1) / self.r_max)

        return self.prefactor * (numerator / x.unsqueeze(-1))
        
class _rbf_emb(nn.Module):
    '''
    modified: delete cutoff with r
    '''

    def __init__(self, num_rbf, rbound_upper, rbf_trainable=False):
        super().__init__()
        self.rbound_upper = rbound_upper
        self.rbound_lower = 0
        self.num_rbf = num_rbf
        self.rbf_trainable = rbf_trainable
        self.pi = pi
        means, betas = self._initial_params()

        self.register_buffer("means", means)
        self.register_buffer("betas", betas)

    def _initial_params(self):
        start_value = torch.exp(torch.scalar_tensor(-self.rbound_upper))
        end_value = torch.exp(torch.scalar_tensor(-self.rbound_lower))
        means = torch.linspace(start_value, end_value, self.num_rbf)
        betas = torch.tensor([(2 / self.num_rbf * (end_value - start_value)) ** -2] *
                             self.num_rbf)
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist):
        dist = dist.unsqueeze(-1)
        rbounds = 0.5 * \
                  (torch.cos(dist * self.pi / self.rbound_upper) + 1.0)
        rbounds = rbounds * (dist < self.rbound_upper).float()
        return rbounds * torch.exp(-self.betas * torch.square((torch.exp(-dist) - self.means)))


class NeighborEmb(MessagePassing):
    propagate_type = {
        'x': Tensor,
        'norm': Tensor
    }
    
    def __init__(self, hid_dim: int):
        super(NeighborEmb, self).__init__(aggr='add')
        self.embedding = nn.Embedding(95, hid_dim)
        self.hid_dim = hid_dim
        self.ln_emb = nn.LayerNorm(hid_dim, elementwise_affine=False)

    def forward(
        self,
        z: Tensor,
        s: Tensor,
        edge_index: Tensor,
        embs: Tensor
    ) -> Tensor:
        s_neighbors = self.ln_emb(self.embedding(z))
        s_neighbors = self.propagate(edge_index, x=s_neighbors, norm=embs)
        s = s + s_neighbors
        return s

    def message(self, x_j: Tensor, norm: Tensor) -> Tensor:
        return norm.view(-1, self.hid_dim) * x_j


class S_vector(MessagePassing):
    propagate_type = {
        'x': Tensor,
        'norm': Tensor
    }
    
    def __init__(self, hid_dim: int):
        super(S_vector, self).__init__(aggr='add')
        self.hid_dim = hid_dim
        self.lin1 = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim, elementwise_affine=False),
            nn.SiLU())

    def forward(
        self,
        s: Tensor,
        v: Tensor,
        edge_index: Tensor,
        emb: Tensor
    ) -> Tensor:
        s = self.lin1(s)
        emb = emb.unsqueeze(1) * v
        v = self.propagate(edge_index, x=s, norm=emb)
        return v.view(-1, 3, self.hid_dim)

    def message(self, x_j: Tensor, norm: Tensor) -> Tensor:
        x_j = x_j.unsqueeze(1)
        a = norm.view(-1, 3, self.hid_dim) * x_j
        return a.view(-1, 3 * self.hid_dim)

class EquiMessagePassing(MessagePassing):

    propagate_type = {
        'xh': Tensor,
        'vec': Tensor,
        'rbfh_ij': Tensor,
        'r_ij': Tensor
    }

    def __init__(
            self,
            hidden_channels,
            num_radial,
            hidden_channels_chi=96,
            head: int = 16,
            chi1: int = 32,
            chi2: int = 8,
            has_dropout_flag: bool = False,
            has_norm_before_flag=True,
            has_norm_after_flag=False,
            complex_type = torch.complex64,
            reduce_mode='sum',
            device=torch.device('cuda') if torch.cuda.is_available() else torch.device("cpu")
    ):
        super(EquiMessagePassing, self).__init__(aggr="add", node_dim=0)

        self.device = device
        self.complex_type = complex_type
        self.reduce_mode = reduce_mode
        self.chi1 = chi1
        self.chi2 = chi2
        self.head = head
        self.hidden_channels = hidden_channels
        self.hidden_channels_chi = hidden_channels_chi
        self.scale = nn.Linear(self.hidden_channels, self.hidden_channels_chi * 2)
        self.num_radial = num_radial
        self.dir_proj = nn.Sequential(
            nn.Linear(3 * self.hidden_channels + self.num_radial, self.hidden_channels * 3), nn.SiLU(inplace=True),
            nn.Linear(self.hidden_channels * 3, self.hidden_channels * 3), )

        self.x_proj = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels * 3),
        )
        self.rbf_proj = nn.Linear(num_radial, hidden_channels * 3)
        self.x_layernorm = nn.LayerNorm(hidden_channels)
        self.diagonal = nn.Sequential(
            nn.Linear(hidden_channels * 3, hidden_channels_chi // 2),
            nn.SiLU(),
            nn.Linear(hidden_channels_chi // 2, self.chi2),
        )
        self.has_dropout_flag = has_dropout_flag
        self.has_norm_before_flag = has_norm_before_flag
        self.has_norm_after_flag = has_norm_after_flag

        if self.has_norm_after_flag:
            self.dx_layer_norm = nn.LayerNorm(self.chi1)
        if self.has_norm_before_flag:
            self.dx_layer_norm = nn.LayerNorm(self.chi1 + self.hidden_channels)
        self.dropout = nn.Dropout(p=0.5)
        self.diachi1 = torch.nn.Parameter(torch.randn((self.chi1), device=self.device))
        self.scale2 = nn.Sequential(
            nn.Linear(self.chi1, hidden_channels//2),
        )

        self.kernel_real = torch.nn.Parameter(torch.randn((self.head + 1, (self.hidden_channels_chi) // self.head, self.chi2)))
        self.kernel_imag = torch.nn.Parameter(torch.randn((self.head + 1, (self.hidden_channels_chi) // self.head, self.chi2)))
        
        self.fc_mps = nn.Linear(self.chi1, self.chi1)#.to(torch.cfloat)
        self.fc_dx = nn.Linear(self.chi1, hidden_channels)#.to(torch.cfloat)
        self.dia = nn.Linear(self.chi1, self.chi1)#.to(torch.cfloat)
      
        self.unitary = torch.nn.Parameter(torch.randn((self.chi1, self.chi1), device=self.device))
        self.activation = nn.SiLU()

        self.inv_sqrt_3 = 1 / math.sqrt(3.0)
        self.inv_sqrt_h = 1 / math.sqrt(hidden_channels)
        self.x_layernorm = nn.LayerNorm(hidden_channels)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.x_proj[0].weight)
        self.x_proj[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.x_proj[2].weight)
        self.x_proj[2].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.rbf_proj.weight)
        self.rbf_proj.bias.data.fill_(0)
        self.x_layernorm.reset_parameters()
        

        nn.init.xavier_uniform_(self.dir_proj[0].weight)
        self.dir_proj[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.dir_proj[2].weight)
        self.dir_proj[2].bias.data.fill_(0)

    def forward(
        self,
        x: Tensor,
        vec: Tensor,
        edge_index: Tensor,
        edge_rbf: Tensor,
        weight: Tensor,
        edge_vector: Tensor,
        rope: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if rope is not None:
            real, imag = torch.split(x, [self.hidden_channels//2, self.hidden_channels//2], dim=-1)
            dy_pre = torch.complex(real=real, imag=imag)
            dy_pre = dy_pre* rope
            x = torch.cat([dy_pre.real, dy_pre.imag], dim=-1)
        xh = self.x_proj(self.x_layernorm(x))

        rbfh = self.rbf_proj(edge_rbf)
        weight = self.dir_proj(weight)
        rbfh = rbfh * weight
        # propagate_type: (xh: Tensor, vec: Tensor, rbfh_ij: Tensor, r_ij: Tensor)
        dx, dvec = self.propagate(
            edge_index,
            xh=xh,
            vec=vec,
            rbfh_ij=rbfh,
            r_ij=edge_vector,
            size=None,
            # rotation = unitary,
        )
        if self.has_norm_before_flag:
            dx = self.dx_layer_norm(dx)

        dx, dy = torch.split(dx, [self.chi1, self.hidden_channels], dim=-1)

        if self.has_norm_after_flag:
            dx = self.dx_layer_norm(dx)

        dx = self.scale2(dx)

        dx = torch.complex(torch.cos(dx), torch.sin(dx))
        
        return dx, dy, dvec

    def message(self, xh_j, vec_j, rbfh_ij, r_ij):
        x, xh2, xh3 = torch.split(xh_j * rbfh_ij, self.hidden_channels, dim=-1)
        xh2 = xh2 * self.inv_sqrt_3
        
        real, imagine = torch.split(self.scale(x), self.hidden_channels_chi, dim=-1)
        real = real.reshape(x.shape[0], self.head, (self.hidden_channels_chi) // self.head)
        imagine = imagine.reshape(x.shape[0], self.head, (self.hidden_channels_chi) // self.head)
        if self.has_dropout_flag:
            real = self.dropout(real)
            imagine = self.dropout(imagine)

        # complex invariant quantum state
        phi = torch.complex(real, imagine)
        q = phi
        a = torch.ones(q.shape[0], 1, (self.hidden_channels_chi) // self.head, device=self.device, dtype= self.complex_type)
        kernel = (torch.complex(self.kernel_real, self.kernel_imag) / math.sqrt((self.hidden_channels) // self.head)).expand(q.shape[0], -1, -1, -1)
        equation = 'ijl, ijlk->ik'
        conv = torch.einsum(equation, torch.cat([a, q], dim=1), kernel.to( self.complex_type))
        a = 1.0 * self.activation(self.diagonal(rbfh_ij))
        b = a.unsqueeze(-1) * self.diachi1.unsqueeze(0).unsqueeze(0) + torch.ones(kernel.shape[0], self.chi2, self.chi1, device=self.device)
        dia = self.dia(b)
        equation = 'ik,ikl->il'
        kernel = torch.einsum(equation, conv, dia.to(self.complex_type))
        kernel_real,kernel_imag = kernel.real,kernel.imag
        kernel_real,kernel_imag  = self.fc_mps(kernel_real),self.fc_mps(kernel_imag)
        kernel = torch.angle(torch.complex(kernel_real, kernel_imag))
        agg = torch.cat([kernel, x], dim=-1)
        vec = vec_j * xh2.unsqueeze(1) + xh3.unsqueeze(1) * r_ij.unsqueeze(2)
        vec = vec * self.inv_sqrt_h

        return agg, vec

    def aggregate(
            self,
            features: Tuple[torch.Tensor, torch.Tensor],
            index: torch.Tensor,
            ptr: Optional[torch.Tensor],
            dim_size: Optional[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, vec = features
        x = scatter(x, index, dim=self.node_dim, dim_size=dim_size, reduce=self.reduce_mode)
        vec = scatter(vec, index, dim=self.node_dim, dim_size=dim_size)
        return x, vec

    def update(
            self, inputs: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return inputs


class FTE(nn.Module):
    def __init__(self, hidden_channels):
        super().__init__()
        self.hidden_channels = hidden_channels

        self.vec_proj = nn.Linear(
            hidden_channels, hidden_channels * 2, bias=False
        )
        self.act = nn.SiLU()
        self.xvec_proj = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels * 3)
         
        )

        self.inv_sqrt_2 = 1 / math.sqrt(2.0)
        self.inv_sqrt_h = 1 / math.sqrt(hidden_channels)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.vec_proj.weight)
        nn.init.xavier_uniform_(self.xvec_proj[0].weight)
        self.xvec_proj[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.xvec_proj[2].weight)
        self.xvec_proj[2].bias.data.fill_(0)

    def forward(self, x, vec):
        vec = self.vec_proj(vec)
        vec1, vec2 = torch.split(
            vec, self.hidden_channels, dim=-1
        )

        scalar = torch.norm(vec1, dim=-2, p=1)
        vec_dot = (vec1 * vec2).sum(dim=1)
        vec_dot = vec_dot * self.inv_sqrt_h

        x_vec_h = self.xvec_proj(
            torch.cat(
                [x, scalar], dim=-1
            )
        )
        xvec1, xvec2, xvec3 = torch.split(
            x_vec_h, self.hidden_channels, dim=-1
        )

        dx = xvec1 + xvec2 + vec_dot
        dx = dx * self.inv_sqrt_2

        dvec = xvec3.unsqueeze(1) * vec2

        return dx, dvec


class aggregate_pos(MessagePassing):

    def __init__(self, aggr='mean'):
        super(aggregate_pos, self).__init__(aggr=aggr)

    def forward(self, vector, edge_index):
        v = self.propagate(edge_index, x=vector)

        return v


class AlphaNet(nn.Module):
    def __init__(self, config, device=torch.device('cuda') if torch.cuda.is_available() else torch.device("cpu")):
        super(AlphaNet, self).__init__()
        self.device = device
        self.complex_type = torch.complex64 if config.dtype == "32" else torch.complex128
        self.eps = config.eps
        self.num_layers = config.num_layers
        self.hidden_channels = config.hidden_channels
        self.a = nn.Parameter(torch.ones(108) * config.a)
        self.b = nn.Parameter(torch.ones(108) * config.b)
        self.cutoff = config.cutoff
        self.readout = config.readout
        self.chi1 = config.main_chi1
        self.use_sigmoid = config.use_sigmoid
        self.num_targets = config.output_dim if config.output_dim != 0 else 1
        self.task = getattr(config, 'task', 'energy')
        self.use_loc_pot_features = getattr(config, 'use_loc_pot_features', False)
        self.long_range = getattr(config, 'long_range', False)

        self.z_emb_ln = nn.LayerNorm(config.hidden_channels, elementwise_affine=False)
        self.z_emb = Embedding(95, config.hidden_channels)
        
        # Stage2: 分离的标量/向量注入
        if self.use_loc_pot_features:
            self.loc_pot_scalar_emb = nn.Sequential(
                nn.Linear(1, config.hidden_channels // 4),
                nn.SiLU(),
                nn.Linear(config.hidden_channels // 4, config.hidden_channels)
            )
            # self.loc_pot_scalar_emb = nn.Linear(1, config.hidden_channels)
            self.loc_pot_vector_net = nn.Sequential(
                nn.Linear(1, config.hidden_channels // 4),
                nn.SiLU(),
                nn.Linear(config.hidden_channels // 4, config.hidden_channels)
            )
            if self.task == 'energy':
                self.last_layer_ne = nn.Linear(config.hidden_channels, 1)
                self.last_layer_ne_quantum = nn.Linear(self.chi1 * 2, self.num_targets)

        
        # Quantum 初始化
        self.kernel1 = nn.Parameter(torch.randn(config.hidden_channels, self.chi1 * 2))

        
        # 径向函数
        self.radial_emb = rbf_emb(config.num_radial, config.cutoff)
        self.radial_lin = nn.Sequential(
            nn.Linear(config.num_radial, config.hidden_channels),
            nn.SiLU(),
            nn.Linear(config.hidden_channels, config.hidden_channels)
        )
        self.pi = math.pi
        self.neighbor_emb = NeighborEmb(config.hidden_channels)
        self.S_vector = S_vector(config.hidden_channels)
        self.lin = nn.Sequential(
            nn.Linear(3, config.hidden_channels // 4),
            nn.SiLU(),
            nn.Linear(config.hidden_channels // 4, 1)
        )
        
        # 全局上下文（Stage1）
        
        self.use_global_context = getattr(config, 'use_global_context', False)
        self.global_context_layers = getattr(config, 'global_context_layers', 2)
        
        if self.use_global_context:
            self.gc_heads = getattr(config, 'gc_num_heads', 4) #Hg
            H = config.hidden_channels

            self.pool_heads = getattr(config, "pool_heads", 4)            
            self.pool_temp  = getattr(config, "pool_temp", 1.0)           
            self.pool_ln    = nn.LayerNorm(H, elementwise_affine=False)   
            self.pool_q = nn.Parameter(torch.randn(self.pool_heads, H) * 0.02)
            self.pool_score_mlp = nn.Sequential(
                                                nn.Linear(H, H // 2),
                                                nn.Tanh(),
                                                nn.Linear(H // 2, self.pool_heads)
                                                )
            self.pool_fuse = nn.Linear(self.pool_heads * H, H)

            self.gc_qk_total = 2*H
            self.gc_key_dim = self.gc_qk_total // self.gc_heads
            self.gc_v_total = H
            self.gc_value_dim = self.gc_v_total // self.gc_heads
            # base_qk =  config.hidden_channels // 4
            # 原有的 MLP 保留（用于生成上下文）
            self.global_ctx_mlp = nn.Sequential(
                nn.Linear(H, H),
                nn.SiLU(),
                nn.Linear(H, self.chi1))
    
            self.attn_q = nn.Linear(H, self.gc_qk_total, bias=False)
            self.attn_k = nn.Linear(2*H, self.gc_qk_total, bias=False)
            self.attn_v = nn.Linear(2*H, self.gc_v_total, bias=False)  
            self.attn_out = nn.Linear(self.gc_v_total, H, bias=False)
            #ne_embedding
            self.ne_embedding2 = nn.Sequential(
                nn.Linear(1, config.hidden_channels // 2),
                nn.ReLU(),
                nn.Linear(config.hidden_channels // 2, config.hidden_channels)
            )
            self.gc_norm = nn.LayerNorm(self.chi1, elementwise_affine=False)

        self.ne_embedding = nn.Sequential(
                nn.Linear(1, config.hidden_channels // 2),
                nn.ReLU(),
                nn.Linear(config.hidden_channels // 2, config.hidden_channels)
            )
        # 消息传递层
        self.message_layers = nn.ModuleList()
        self.FTEs = nn.ModuleList()
        self.kernels_real = []
        self.kernels_imag = []
        for _ in range(config.num_layers):
            self.message_layers.append(EquiMessagePassing(
                hidden_channels=config.hidden_channels,
                num_radial=config.num_radial,
                head=config.head,
                chi2=config.chi2,
                chi1=config.mp_chi1,
                has_dropout_flag=config.has_dropout_flag,
                has_norm_before_flag=config.has_norm_before_flag,
                has_norm_after_flag=config.has_norm_after_flag,
                hidden_channels_chi=config.hidden_channels_chi,
                complex_type=self.complex_type,
                device=device,
                reduce_mode=config.reduce_mode
            ))
            self.FTEs.append(FTE(config.hidden_channels))
            self.kernels_real.append(torch.randn(config.hidden_channels, self.chi1, self.chi1))
            self.kernels_imag.append(torch.randn(config.hidden_channels, self.chi1, self.chi1))
        self.kernels_real = nn.Parameter(torch.stack(self.kernels_real))
        self.kernels_imag = nn.Parameter(torch.stack(self.kernels_imag))
        
        # 输出头
        self.last_layer = nn.Linear(config.hidden_channels, self.num_targets)
        self.last_layer_quantum = nn.Linear(self.chi1 * 2, self.num_targets)
        if self.task == 'loc_pot':
            self.vec_output_head = nn.Linear(config.hidden_channels, 1, bias=False)
        
        self.reset_parameters()

    def reset_parameters(self):
        self.z_emb.reset_parameters()
        for layer in self.message_layers:
            layer.reset_parameters()
        for layer in self.FTEs:
            layer.reset_parameters()
        self.last_layer.reset_parameters()
        self.last_layer_quantum.reset_parameters()
        for layer in self.radial_lin:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
        for layer in self.lin:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
        if hasattr(self, 'global_ctx_mlp'):
            for layer in self.global_ctx_mlp:
                if hasattr(layer, 'reset_parameters'):
                    layer.reset_parameters()
        if hasattr(self, 'loc_pot_scalar_emb'):
            for layer in self.loc_pot_scalar_emb:
                if hasattr(layer, 'reset_parameters'):
                    layer.reset_parameters()
        if hasattr(self, 'loc_pot_vector_net'):
            for layer in self.loc_pot_vector_net:
                if hasattr(layer, 'reset_parameters'):
                    layer.reset_parameters()
        if hasattr(self, 'vec_output_head'):
            self.vec_output_head.reset_parameters()
        if hasattr(self,'ne_embedding'):
            for layer in self.ne_embedding:
                if isinstance(layer, nn.Linear):
                    layer.reset_parameters()
        if hasattr(self,'ne_embedding2'):
            for layer in self.ne_embedding2:
                if isinstance(layer, nn.Linear):
                    layer.reset_parameters()
        if hasattr(self, 'attn_q'): self.attn_q.reset_parameters()
        if hasattr(self, 'attn_k'): self.attn_k.reset_parameters()
        if hasattr(self, 'attn_v'): self.attn_v.reset_parameters()
        if hasattr(self, 'attn_out'): self.attn_out.reset_parameters()
        if hasattr(self, "pool_score_mlp"):
            for layer in self.pool_score_mlp:
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
        if hasattr(self, "pool_fuse"):
            self.pool_fuse.reset_parameters()
        if hasattr(self, "pool_q"):
            with torch.no_grad():
                nn.init.xavier_uniform_(self.pool_q)
        if hasattr(self,'last_layer_ne'):self.last_layer_ne.reset_parameters()
        if hasattr(self,'self.last_layer_ne_quantum'):self.self.last_layer_ne_quantum.reset_parameters()


    def forward(self, data,prefix: str, loc_pot_input=None, d_loc_pot_input=None):
        pos = data.pos
        batch = data.batch
        z = data.z.long()
        edge_index = data.edge_index
        dist = data.edge_attr
        vecs = data.edge_vec
        
        z_emb = self.z_emb_ln(self.z_emb(z))
        radial_emb = self.radial_emb(dist)
        radial_hidden = self.radial_lin(radial_emb)
        rbounds = 0.5 * (torch.cos(dist * self.pi / self.cutoff) + 1.0)
        radial_hidden = rbounds.unsqueeze(-1) * radial_hidden

        s = self.neighbor_emb(z, z_emb, edge_index, radial_hidden)
        vec = torch.zeros(s.size(0), 3, s.size(1), device=s.device)
        
        # if hasattr(data, 'ne') and data.ne is not None:
        #     ne_broadcast = data.ne[data.batch]
        #     ne_emb = self.ne_embedding(ne_broadcast.unsqueeze(-1))  
        #     s = s + ne_emb

        # Stage2: 注入预测的 loc_pot 和 d_loc_pot
        if self.use_loc_pot_features and loc_pot_input is not None:
            if d_loc_pot_input is not None:
                s = s + self.loc_pot_scalar_emb(loc_pot_input.unsqueeze(-1))
                d_norm = torch.norm(d_loc_pot_input, dim=-1, keepdim=True) + self.eps
                d_dir = d_loc_pot_input / d_norm
                d_mag = self.loc_pot_vector_net(d_norm)
                vec = d_dir.unsqueeze(-1) * d_mag.unsqueeze(-2)

            if d_loc_pot_input is None:
                s = s + self.loc_pot_scalar_emb(loc_pot_input.unsqueeze(-1))


        j, i = edge_index[0], edge_index[1]
        edge_diff = vecs / (dist.unsqueeze(1) + self.eps)
        mean = scatter(pos[edge_index[0]], edge_index[1], reduce='mean', dim=0)
        edge_cross = torch.cross(pos[i] - mean[i], pos[j] - mean[i])
        edge_vertical = torch.cross(edge_diff, edge_cross)
        edge_frame = torch.cat((edge_diff.unsqueeze(-1), edge_cross.unsqueeze(-1), edge_vertical.unsqueeze(-1)), dim=-1)

        S_i_j = self.S_vector(s, edge_diff.unsqueeze(-1), edge_index, radial_hidden)
        scalrization1 = torch.sum(S_i_j[i].unsqueeze(2) * edge_frame.unsqueeze(-1), dim=1)
        scalrization2 = torch.sum(S_i_j[j].unsqueeze(2) * edge_frame.unsqueeze(-1), dim=1)
        scalrization1[:, 1, :] = torch.abs(scalrization1[:, 1, :].clone())
        scalrization2[:, 1, :] = torch.abs(scalrization2[:, 1, :].clone())

        scalar3 = (self.lin(torch.permute(scalrization1, (0, 2, 1))) + 
                  torch.permute(scalrization1, (0, 2, 1))[:, :, 0].unsqueeze(2)).squeeze(-1) / math.sqrt(self.hidden_channels)
        scalar4 = (self.lin(torch.permute(scalrization2, (0, 2, 1))) + 
                  torch.permute(scalrization2, (0, 2, 1))[:, :, 0].unsqueeze(2)).squeeze(-1) / math.sqrt(self.hidden_channels)
        edge_weight = torch.cat((scalar3, scalar4), dim=-1) * rbounds.unsqueeze(-1)
        edge_weight = torch.cat((edge_weight, radial_hidden, radial_emb), dim=-1)
        
        quantum = torch.einsum('ik,bi->bk', self.kernel1, z_emb)
        real, imagine = torch.split(quantum, self.chi1, dim=-1)
        quantum = torch.complex(real, imagine)

        rope = None
        for id, (message_layer, fte) in enumerate(zip(self.message_layers, self.FTEs)):
            if rope is None:
                rope, ds, dvec = message_layer(s, vec, edge_index, radial_emb, edge_weight, edge_diff, None)
            else:
                rope, ds, dvec = message_layer(s, vec, edge_index, radial_emb, edge_weight, edge_diff, rope)
            s = s + ds
            vec = vec + dvec
            
            kernel_real = self.kernels_real[id]
            kernel_imag = self.kernels_imag[id]
            kerneli = torch.complex(kernel_real, kernel_imag)
            quantum = torch.einsum('ikl,bi,bl->bk', kerneli, s.to(self.complex_type), quantum)
            quantum = quantum / (quantum.abs() + self.eps)
            
            if self.use_global_context and (id >= self.num_layers - self.global_context_layers):
            # if self.use_global_context:

                B = int(batch.max().item()) + 1
                H = s.size(-1)
                graph_rep = scatter(s, batch, dim=0, reduce='mean')            # [B, H]
                # s_pool = self.pool_ln(s)
                # score_q = torch.einsum('nh,kh->nk', s_pool, self.pool_q)
                # score_m = self.pool_score_mlp(s_pool)
                # score   = (score_q + score_m) / max(self.pool_temp, 1e-6)
                # mx = scatter(score, batch, dim=0, reduce='max')[batch]
                # w  = torch.exp(score - mx)
                # Z  = scatter(w, batch, dim=0, reduce='sum')
                # head_pool = scatter(w.unsqueeze(-1) * s.unsqueeze(1), batch, dim=0, reduce='sum') / (Z.unsqueeze(-1) + 1e-9)

                # graph_rep = self.pool_fuse(head_pool.reshape(head_pool.size(0), -1))

                if hasattr(data, 'ne') and data.ne is not None:
                    ne_in = data.ne.view(B, 1)                                  # [B, 1]
                else:
                    ne_in = torch.zeros(B, 1, device=s.device)                  # [B, 1]
                ne_embB = self.ne_embedding2(ne_in)                              # [B, H]

                gv_input = torch.cat([graph_rep, ne_embB], dim=-1)              # [B, 2H]
                kB = self.attn_k(gv_input).view(B, self.gc_heads, self.gc_key_dim)   # [B, H_g, d_k]
                vB = self.attn_v(gv_input).view(B, self.gc_heads, self.gc_value_dim) # [B, H_g, d_v]
                qN = self.attn_q(s).view(s.size(0), self.gc_heads, self.gc_key_dim)  # [N, H_g, d_k]
                # kB = self.attn_k(gv_input)                                      # [B, d]
                # vB = self.attn_v(gv_input)                                      # [B, H]


                # qN = self.attn_q(s)                                             # [N, d]
                scale = math.sqrt(self.gc_key_dim)
                score = (qN * kB[batch]).sum(-1) / scale                        # [N, H_g]
                alpha = F.softmax(score, dim=-1)                                    # [N, 1] in (0,1)


                ctx_heads = alpha.unsqueeze(-1) * vB[batch]                     # [N, H_g, d_v]
                ctx = ctx_heads.reshape(s.size(0), self.gc_v_total)             # [N, H_g*d_v]
                ctx = self.attn_out(ctx)                                        # [N, H]

                global_context = self.global_ctx_mlp(ctx)                       # [N, C=chi1]
                global_context = self.gc_norm(global_context)


                gate = torch.sigmoid(global_context)                            # [N, C]
                quantum = quantum * gate.to(self.complex_type)
            else:
                gate = torch.ones(s.size(0), self.chi1, device=s.device)

            #print(gate, s.shape)
            ds, dvec = fte(s, vec)
            ds = (ds.view(-1,self.hidden_channels//self.chi1,self.chi1) * gate.unsqueeze(1)).view(-1,self.hidden_channels)#.to(self.complex_type)
            
            s = s + ds 
            vec = vec + dvec

        
        # if self.task == 'loc_pot':
        #     ne_broadcast = data.ne[data.batch]
        #     ne_emb = self.ne_embedding(ne_broadcast.unsqueeze(-1))  
        #     s = s + ne_emb

        # if self.task == 'loc_pot':
        #     out_scalar = self.last_layer(s) + self.last_layer_quantum(torch.cat([quantum.real, quantum.imag], dim=-1)) / self.chi1
        #     if out_scalar.dim() == 2:
        #         out_scalar = self.a[z].unsqueeze(1) * out_scalar + self.b[z].unsqueeze(1)
        #     else:
        #         out_scalar = (self.a[z] * out_scalar + self.b[z]).unsqueeze(1)
        #     loc_pot_pred = out_scalar.squeeze(-1)
        #     return loc_pot_pred, None
            # d_loc_pot_pred = -self.cal_forces(loc_pot_pred,pos,prefix)
            # return loc_pot_pred, d_loc_pot_pred
        if self.task == 'loc_pot':
            out_scalar = self.last_layer(s) + self.last_layer_quantum(torch.cat([quantum.real, quantum.imag], dim=-1)) / self.chi1
            if out_scalar.dim() == 2:
                out_scalar = self.a[z].unsqueeze(1) * out_scalar + self.b[z].unsqueeze(1)
            else:
                out_scalar = (self.a[z] * out_scalar + self.b[z]).unsqueeze(1)
            loc_pot_pred = out_scalar.squeeze(-1)
            d_loc_pot_pred = self.vec_output_head(vec).squeeze(-1)
            return loc_pot_pred, d_loc_pot_pred
        elif self.task == 'energy':
            s_final = self.last_layer(s) + self.last_layer_quantum(torch.cat([quantum.real, quantum.imag], dim=-1)) / self.chi1
            if s_final.dim() == 2:
                s_final = (self.a[z].unsqueeze(1) * s_final + self.b[z].unsqueeze(1))
            elif s_final.dim() == 1:
                s_final = (self.a[z] * s_final + self.b[z]).unsqueeze(1)
            else:
                raise ValueError(f"Unexpected shape of s: {s_final.shape}")
            energy_pred = scatter(s_final, batch, dim=0, reduce=self.readout).squeeze()
            if self.use_sigmoid:
                energy_pred = torch.sigmoid((energy_pred - 0.5) * 5)
            if self.use_loc_pot_features: 
                s_final_ne = self.last_layer_ne(s) + self.last_layer_ne_quantum(torch.cat([quantum.real, quantum.imag], dim=-1)) / self.chi1
                s_final_ne = nn.Tanh()(s_final_ne)
                if s_final_ne.dim() == 2:
                    s_final_ne = (torch.ones_like(z,device=z.device).unsqueeze(1) * s_final_ne )
                elif s_final_ne.dim() == 1:
                    s_final_ne = (torch.ones_like(z,device=z.device) * s_final_ne).unsqueeze(1)
                ne_pred = scatter(s_final_ne, batch, dim=0, reduce='sum').squeeze()
                if self.long_range:
                    return energy_pred, None, ne_pred,s_final_ne
                else:
                    return energy_pred, None, ne_pred
            else:
                return energy_pred, None
        else:
            raise ValueError(f"Unknown task: {self.task}")

    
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
    
    def cal_stress_and_force(self, energy: Tensor,positions: Tensor, displacement: Optional[Tensor], cell: Tensor, prefix: str) -> Tuple[Tensor, Tensor]:
        if displacement is None:
         raise ValueError("displacement cannot be None for stress calculation")      
        graph = (prefix == "train")
        grad_outputs = torch.jit.annotate(List[Optional[torch.Tensor]], [torch.ones_like(energy)])
        output = torch.autograd.grad(
            [energy],
            [displacement, positions],
            grad_outputs=grad_outputs,
            create_graph=graph,
            retain_graph=graph,
            allow_unused=True
        )
        virial = output[0] if output[0] is not None else torch.zeros((3, 3), device=cell.device) 
        assert virial is not None, "Virial tensor should not be None"
        volume = torch.abs(torch.linalg.det(cell))
        volume_expanded = volume.reshape(-1, 1, 1)
        stress = virial / volume_expanded
        force =output[1]
        
        assert force is not None, "Forces tensor should not be None"
        return stress, -force

