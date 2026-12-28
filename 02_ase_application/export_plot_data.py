"""Export portable tables from archived results without evaluating or changing a model."""
import ast
import csv
import json
from pathlib import Path
import numpy as np
from ase.io import read
APP = Path(__file__).resolve().parent
RESULTS = APP / 'results'
OUT = RESULTS / 'plot_data'

def save(name, fields, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(fields);writer.writerows(rows)

def main():
    OUT.mkdir(exist_ok=True)
    pmf_rows=[]
    for src in json.loads((RESULTS/'pmf/sources.json').read_text()):
        path=APP.parent/src['file']
        for line in path.read_text().splitlines():
            if line.startswith('#Window'):break
            if not line.strip() or line.startswith('#'):continue
            values=line.split()
            pmf_rows.append([src['method'],src['potential_V'],*map(float,values[:3]),path.relative_to(APP).as_posix()])
    save('pmf.csv',['method','potential_V','distance_A','pmf_eV','reported_error_eV','source'],pmf_rows)
    neb_rows=[]
    for folder in sorted((RESULTS/'neb_plot_sources').iterdir()):
        if not folder.is_dir():continue
        notebook=json.loads((folder/'read.ipynb').read_text(encoding='utf-8-sig'))
        dft=None
        for cell in notebook['cells']:
            if cell['cell_type']!='code':continue
            tree=ast.parse(''.join(cell['source']))
            for n in ast.walk(tree):
                if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='E_DFT' for t in n.targets):
                    dft=ast.literal_eval(n.value)
        filename='neb_final_new.xyz' if folder.name=='-2' else 'neb_final.xyz'
        images=read(folder/filename,index=':')
        energies=[a.get_potential_energy() for a in images]
        for method,values,source in [('ML',energies,filename),('DFT',dft,'read.ipynb:E_DFT')]:
            if values is None:continue
            for i,e in enumerate(values):
                neb_rows.append([method,float(folder.name),i,e,e-values[0],f'results/neb_plot_sources/{folder.name}/{source}'])
    save('neb.csv',['method','potential_V','image_index','grand_energy_eV','relative_to_first_eV','source'],neb_rows)
    electron=[]
    for name,label,offset in [('fcp_nelect.dat','DFT on DFT trajectory',728),('ne3.dat','ML on ML trajectory',0),('ne2.dat','ML on DFT trajectory',0)]:
        values=np.loadtxt(RESULTS/'electron_number'/name)
        for i,row in enumerate(values):electron.append([label,i+1,row[0],row[1]-offset,name])
    save('electron_number.csv',['series','frame_index','original_first_column','deltaN','source'],electron)
    print('Exported:',OUT)

if __name__=='__main__':main()
