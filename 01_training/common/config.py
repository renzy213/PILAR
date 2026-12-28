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

config1 = Config(task='loc_pot', use_loc_pot_features=False, use_global_context=True, a=4, b=0, main_chi1=32, chi2=16, mp_chi1=24, hidden_channels_chi=48)
config2 = Config(task='energy', use_loc_pot_features=True, use_global_context=False)
