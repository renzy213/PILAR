"""Run a single ASE + PLUMED umbrella window with user-supplied sampling settings."""
import argparse
import json
import math
from pathlib import Path
import sys
APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP / 'model'))


def positive_float(value):
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError('expected a finite positive number')
    return x


def positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--potential', type=float, choices=[-0.5, -1, -1.5, -2], required=True, help='electrode potential (V)')
    p.add_argument('--iw', type=int, required=True, choices=range(9), help='window index in the input structure set')
    p.add_argument('--checkpoint', type=Path, help='model checkpoint (default: bundled epoch 381)')
    p.add_argument('--init-dir', type=Path)
    p.add_argument('--output', type=Path, default=Path('runs/umbrella'))
    p.add_argument('--kappa', type=positive_float, required=True, help='harmonic force constant (eV/A^2)')
    p.add_argument('--equil-steps', type=int, required=True, help='number of equilibration steps (>= 0)')
    p.add_argument('--prod-steps', type=positive_int, required=True, help='number of production steps')
    p.add_argument('--temperature', type=positive_float, required=True, help='temperature (K)')
    p.add_argument('--timestep-fs', type=positive_float, required=True, help='MD time step (fs)')
    p.add_argument('--friction', type=positive_float, required=True, help='Langevin friction (1/fs)')
    p.add_argument('--cu-index', type=int, default=54, help='ASE zero-based index')
    p.add_argument('--c-index', type=int, default=64, help='ASE zero-based index')
    p.add_argument('--print-stride', type=positive_int, required=True, help='MD steps between COLVAR records')
    p.add_argument('--traj-stride', type=positive_int, required=True, help='MD steps between trajectory frames')
    p.add_argument('--threads', type=positive_int, default=2)
    p.add_argument('--dry-run', action='store_true', help='check inputs and print settings without running MD')
    args = p.parse_args()
    if args.equil_steps < 0:
        p.error('--equil-steps must be nonnegative')
    if args.checkpoint is None:
        args.checkpoint = next((ROOT / 'weights').glob('epoch=381-*.ckpt'), None)
    if args.checkpoint is None or not args.checkpoint.is_file():
        p.error('checkpoint not found, specify --checkpoint')
    kappa = args.kappa
    prod_steps = args.prod_steps
    init_dir = args.init_dir or APP / 'umbrella_inputs' / ('U' + format(args.potential, 'g'))
    prefix = 'init_window_%03d_d_' % args.iw
    matches = list(init_dir.glob(prefix + '*.xyz'))
    if len(matches) != 1:
        p.error(f'expected one {prefix}*.xyz in {init_dir}, found {len(matches)}')
    init_file = matches[0]
    try:
        center = positive_float(init_file.stem[len(prefix):])
    except (ValueError, argparse.ArgumentTypeError):
        p.error(f'invalid Cu-C window center in {init_file.name}')
    from ase.io import read, write
    from ase import units
    atoms = read(init_file)
    atoms.info['che_pot'] = args.potential
    if atoms[args.cu_index].symbol != 'Cu' or atoms[args.c_index].symbol != 'C':
        p.error('Check Cu and C atom indices against the supplied structure')
    settings = {'potential_V': args.potential, 'center_A': float(center), 'kappa_eV_A2': kappa,
                'equilibration_steps': args.equil_steps, 'production_steps': prod_steps,
                'temperature_K': args.temperature, 'timestep_fs': args.timestep_fs,
                'friction_per_fs': args.friction, 'initial_structure': str(init_file.resolve()),
                'initial_distance_A': atoms.get_distance(args.cu_index, args.c_index, mic=False),
                'cu_index': args.cu_index, 'c_index': args.c_index,
                'checkpoint': str(args.checkpoint.resolve()), 'cv_pbc': False,
                'print_stride': args.print_stride, 'trajectory_stride': args.traj_stride}
    print(json.dumps(settings, indent=2))
    if args.dry_run:
        return
    import torch
    from calculator import AlphaNeteqCalculator
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.io.trajectory import Trajectory
    from ase.calculators.plumed import Plumed
    torch.set_num_threads(args.threads)
    tag = ('k' + str(kappa)).replace('.', 'p')
    wdir = args.output.resolve() / ('U%g' % args.potential) / ('window_%03d_d_%.2f_%s' % (args.iw, center, tag))
    wdir.mkdir(parents=True, exist_ok=False)
    (wdir / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    timestep = args.timestep_fs * units.fs
    plumed_input = [
        f'UNITS LENGTH=A TIME={1/(1000 * units.fs)} ENERGY={units.mol/units.kJ}',
        f'd: DISTANCE ATOMS={args.cu_index+1},{args.c_index+1} NOPBC',
        f'umb: RESTRAINT ARG=d AT={center:.8f} KAPPA={kappa:.8f}',
        f'PRINT STRIDE={args.print_stride} ARG=d,umb.bias FILE={wdir}/COLVAR']
    base_calc = AlphaNeteqCalculator(str(args.checkpoint), device='cpu')
    atoms.calc = Plumed(calc=base_calc, input=plumed_input, timestep=timestep,
                        atoms=atoms, kT=units.kB*args.temperature, log=str(wdir / 'plumed.log'))
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature)
    dyn = Langevin(atoms, timestep=timestep, temperature_K=args.temperature,
                   friction=args.friction/units.fs, logfile=str(wdir / 'md.log'))
    with Trajectory(str(wdir / 'traj.traj'), 'w', atoms) as traj:
        dyn.attach(traj.write, interval=args.traj_stride)
        dyn.run(args.equil_steps)
        dyn.run(prod_steps)
        write(wdir / 'final.xyz', atoms)
    print('Done:', wdir)

if __name__ == '__main__':
    main()
