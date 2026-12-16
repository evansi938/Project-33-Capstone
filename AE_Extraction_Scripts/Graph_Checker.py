# Code is a slightly modfied version of the feature extraction step 5 from https://github.com/evansi938/Project-33-Capstone/blob/main/feature_extraction/extract_22.ipynb

import torch
from pathlib import Path
import os
import torch

passed = 0
failed = 0
missing = 0
graph_folder = Path('ae_pt_files')

i = 0
for file in os.listdir(graph_folder):
    i = i + 1
    pt_path = graph_folder / (str(i) + '.pt')
    if not pt_path.exists():
        missing += 1
        print(pt_path, 'Missing graph')
        continue

    try:
        
        graph = torch.load(pt_path, weights_only=False)
        if graph.x.ndim != 2 or graph.x.shape[1] != 22 or len(graph.x) == 0:
            raise ValueError('Incorrect feature dimensions')
        passed += 1
    except Exception as error:
        failed += 1
        print(pt_path.name, error)

print('Passed:', passed)
print('Failed:', failed)
print('Missing:', missing)