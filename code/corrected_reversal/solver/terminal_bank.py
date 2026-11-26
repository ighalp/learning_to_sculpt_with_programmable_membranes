"""Build the terminal prior using only the 24 training trajectories."""
import numpy as np
from forward import root
rows=[]
for seed in range(2000,2024):
    with np.load(root/'data'/f'{seed}.npz') as trajectory:
        rows.append({key:trajectory[key][-1] for key in ('X','u','e')})
np.savez_compressed(root/'terminal_bank.npz',**{key:np.stack([row[key] for row in rows]) for key in rows[0]})
