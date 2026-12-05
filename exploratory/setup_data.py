"""Copy the datasets from data/ to the locations the exploratory scripts expect.

The exploratory scripts predate the data/ folder and read files next to themselves.
Run this once (python exploratory/setup_data.py); the copies are gitignored.
"""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data')

COPIES = {
    'bcm_source.parquet': ['data_binary.parquet'],
    'bm_target.csv': ['Beam_Membrane/dataset_BM_extended.csv'],
    'tbcm_target.parquet': ['JASA/dataset_JASA.parquet'],
    'extras/bm_f0_spl.csv': ['Beam_Membrane/dataset_BM.csv'],
    'extras/bcm_male_54k.csv': ['TBCM/dataset_BCM.csv', 'Beam_Membrane/dataset_BCM.csv'],
    'extras/tbcm_f0_spl.csv': ['TBCM/dataset_TBCM.csv'],
}

for src, dests in COPIES.items():
    for dest in dests:
        d = os.path.join(HERE, dest)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(os.path.join(DATA, src), d)
        print(f'data/{src} -> exploratory/{dest}')
