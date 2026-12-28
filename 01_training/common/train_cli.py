"""Portable entry point; historical numerical model and splitting algorithm retained."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[2]
PRETRAIN = ROOT / 'weights/epoch=71-val_loss=3.2203-val_energy_loss=0.8683-val_force_loss=0.0158.ckpt'

def main(use_pretrained):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / '01_training/data')
    parser.add_argument('--output', type=Path, default=Path('runs') / ('with_pretrained' if use_pretrained else 'from_scratch'))
    parser.add_argument('--train-size', type=int, default=18268)
    parser.add_argument('--valid-size', type=int, default=9134)
    parser.add_argument('--split-seed', type=int, default=42, help='Original preceding shuffle remains unseeded.')
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--accelerator', choices=['gpu', 'cpu', 'auto'], default='gpu')
    parser.add_argument('--devices', default='auto', help='auto or a positive integer')
    parser.add_argument('--strategy', default='ddp_find_unused_parameters_true')
    parser.add_argument('--threads', type=int, default=None)
    parser.add_argument('--fast-dev-run', action='store_true', help='Check one training and validation batch.')
    if use_pretrained:
        parser.add_argument('--pretrained', type=Path, default=PRETRAIN)
    args = parser.parse_args()
    if args.accelerator == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from dataset import get_pic_datasets
    from wrapper import LOCAL_AlphaNet
    from config import config1, config2
    from trainer import Trainer_energy
    if args.threads:
        torch.set_num_threads(args.threads)
    data_root = args.data_root.resolve()
    if not (data_root / 'custom/raw').is_dir() and not (data_root / 'custom/processed/custom_pyg.pt').is_file():
        parser.error('Data root must contain custom/raw/*.xyz or custom/processed/custom_pyg.pt')
    ckpt = str(args.pretrained.resolve()) if use_pretrained else None
    if ckpt is not None and not Path(ckpt).is_file():
        parser.error('Pretrained checkpoint not found: ' + ckpt)
    args.output.mkdir(parents=True, exist_ok=True)
    configd = SimpleNamespace(train_size=args.train_size, valid_size=args.valid_size, seed=args.split_seed)
    train_data, valid_data, test_data = get_pic_datasets(root=str(data_root), config=configd)
    # Record this run's split without altering the historical split procedure.
    rank = os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0'))
    split = {k: list(map(int, d.indices())) for k, d in [('train', train_data), ('valid', valid_data), ('test', test_data)]}
    (args.output / ('split_rank_' + rank + '.json')).write_text(json.dumps(split), encoding='utf-8')
    run = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run.update(use_pretrained=use_pretrained, pretrained_checkpoint=ckpt, historical_split_preserved=True)
    (args.output / ('arguments_rank_' + rank + '.json')).write_text(json.dumps(run, indent=2), encoding='utf-8')
    model = LOCAL_AlphaNet(config1, config2, ckpt)
    task = Trainer_energy(model, train_data, valid_data, test_data)
    callback = ModelCheckpoint(
        dirpath=str(args.output / 'e_checkpoint'),
        filename='{epoch}-{val_loss:.4f}-{val_grand_loss:.4f}-{val_force_loss:.4f}-{val_energy_loss:.4f}',
        save_top_k=-1, every_n_epochs=1, save_on_train_epoch_end=True, monitor='val_loss', mode='min')
    trainer = pl.Trainer(
        strategy=args.strategy, accelerator=args.accelerator,
        devices=args.devices if args.devices == 'auto' else int(args.devices),
        max_epochs=args.epochs, callbacks=[callback], enable_checkpointing=True,
        gradient_clip_val=1.0, default_root_dir=str(args.output / 'e_save'),
        accumulate_grad_batches=1, inference_mode=False, fast_dev_run=args.fast_dev_run)
    trainer.fit(task)
