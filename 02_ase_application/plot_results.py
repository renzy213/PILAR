"""Replot archived scientific results; no model inference or WHAM recomputation."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
APP=Path(__file__).resolve().parent

def table(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('runs/plots'))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    data=APP/'results/plot_data'
    pmf=table(data/'pmf.csv');neb=table(data/'neb.csv')
    for rows,value,xkey,name,ylabel in [(pmf,'pmf_eV','distance_A','pmf','PMF (eV)'),(neb,'relative_to_first_eV','image_index','neb','Grand potential relative to first image (eV)')]:
        fig,axes=plt.subplots(2,2,figsize=(9,7))
        for ax,u in zip(axes.flat,[-0.5,-1,-1.5,-2]):
            for method,color in [('ML','#1f77b4'),('DFT','#d95f02')]:
                subset=[r for r in rows if r['method']==method and float(r['potential_V'])==u]
                x=np.array([float(r[xkey]) for r in subset]);y=np.array([float(r[value]) for r in subset])
                good=np.isfinite(x)&np.isfinite(y)
                if not np.any(good):continue
                ax.plot(x[good],y[good],'-o',ms=3,label=method,color=color)
                if name=='pmf':
                    err=np.array([float(r['reported_error_eV']) for r in subset]);ok=good&np.isfinite(err)
                    ax.errorbar(x[ok],y[ok],yerr=err[ok],fmt='none',capsize=2,color=color)
            ax.set_title(f'U = {u:g} V');ax.set_xlabel('Cu-C distance (Angstrom)' if name=='pmf' else 'Image index')
            ax.set_ylabel(ylabel);ax.legend(frameon=False);ax.tick_params(direction='in')
        fig.tight_layout();fig.savefig(args.output/(name+'.png'),dpi=220);fig.savefig(args.output/(name+'.pdf'));plt.close(fig)
    rows=table(data/'electron_number.csv');fig,ax=plt.subplots(figsize=(7,4))
    for label in dict.fromkeys(r['series'] for r in rows):
        group=[r for r in rows if r['series']==label]
        ax.plot([float(r['frame_index']) for r in group],[float(r['deltaN']) for r in group],label=label)
    ax.set(xlabel='Frame index',ylabel='Excess electron number');ax.legend(frameon=False);fig.tight_layout()
    fig.savefig(args.output/'electron_number.png',dpi=220);plt.close(fig)
    rows=table(APP/'results/local_features/locpot_compare_norm_elem.csv');fig,ax=plt.subplots(figsize=(5,5))
    for element in sorted(set(r['sym'] for r in rows)):
        group=[r for r in rows if r['sym']==element]
        ax.scatter([float(r['locpot_xyz_n_elem']) for r in group],[float(r['locpot_calc_n_elem']) for r in group],s=3,alpha=.35,label=element)
    ax.set(xlabel='DFT local potential (normalized by element)',ylabel='Learned scalar (normalized by element)');ax.legend(frameon=False);fig.tight_layout()
    fig.savefig(args.output/'local_features.png',dpi=220);plt.close(fig)
    all_stats=np.loadtxt(APP/'results/plot_projects/chepot_fmax.csv',delimiter=',')
    co2_stats=np.loadtxt(APP/'results/plot_projects/chepot_fmax_CO2.csv',delimiter=',')
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    axes[0].hist(all_stats[:,1],bins=50,color='#1f77b4')
    axes[0].set(xlabel='Potential (V)',ylabel='Record count')
    axes[1].hist(co2_stats[:,2],bins=50,color='#d95f02')
    axes[1].set(xlabel='Maximum atomic force (eV/Angstrom)',ylabel='CO2 record count')
    fig.tight_layout();fig.savefig(args.output/'dataset_distribution.png',dpi=220);plt.close(fig)
    print('Figures:',args.output)

if __name__=='__main__':main()
