"""Run the original ASE calculator; energy is the predicted grand potential."""
import argparse
import json
from pathlib import Path
import sys
APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP / 'model'))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--structure', type=Path, default=APP / 'results/neb_wsl/-1/CONTCAR_IS')
    p.add_argument('--potential', type=float, default=-1.0)
    p.add_argument('--checkpoint', type=Path, default=next((ROOT / 'weights').glob('epoch=381-*.ckpt')))
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--output', type=Path, default=Path('runs/single_point.json'))
    args = p.parse_args()
    import torch
    from ase.io import read
    from calculator import AlphaNeteqCalculator
    torch.set_num_threads(args.threads)
    atoms = read(args.structure)
    atoms.info['che_pot'] = args.potential
    atoms.calc = AlphaNeteqCalculator(str(args.checkpoint), device='cpu')
    result = {'potential_V': args.potential, 'grand_energy_eV': atoms.get_potential_energy(),
              'deltaN': atoms.info['ne'], 'energy_head_eV': atoms.info['energy_2'],
              'forces_eV_per_A': atoms.get_forces(apply_constraint=False).tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'forces_eV_per_A'}, indent=2))
    print('Saved:', args.output)

if __name__ == '__main__':
    main()
