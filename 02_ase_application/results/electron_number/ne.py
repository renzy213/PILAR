from ase.io import read,write
import os
import sys
module_dir = os.path.abspath('/home/renzhenyu/alphanet/alphanet_eq')
sys.path.insert(0, module_dir)
from calculator import AlphaNeteqCalculator
ckpt_path = '/home/renzhenyu/alphanet/alphanet_eq/ckpt/epoch=381-val_loss=1.1057-val_grand_loss=0.0136-val_force_loss=0.0090-val_energy_loss=0.1466.ckpt'
cal = AlphaNeteqCalculator(ckpt_path=ckpt_path,device='cpu')
atoms1 = read('/home/renzhenyu/alphanet/umbrella/re-1/mlff_us_window_005_d_2.40/traj.traj',index=":116")
print(len(atoms1))
for i, atoms in enumerate(atoms1):
    atoms.calc = cal
    atoms.get_potential_energy()

    ne = atoms.info["ne"]
    print(f"frame {i + 1}/{len(atoms1)}, ne = {ne}", flush=True)

    with open("ne3.dat", "a") as f:
        f.write(f"{i} {ne}\n")