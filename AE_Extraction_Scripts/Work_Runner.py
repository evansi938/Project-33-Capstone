# Code is a slightly modfied version of the feature extraction step 4 from https://github.com/evansi938/Project-33-Capstone/blob/main/feature_extraction/extract_22.ipynb to ensure consistency with feature engineering process

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import time
import subprocess

WORKER_COUNT = 2
TIMEOUT_SECONDS = 300

graph_folder = Path('ae_pt_files')
worker_path = Path('scripts/Worker.py')

# run the worker for one PE file and return its status
def process_file(item):
    file = item[0]
    i = item[1]
    graph_path = graph_folder / (str(i) + '.pt')

    if graph_path.exists():
        print(i, 'Already extracted')
        return

    command = [
        sys.executable,
        str(worker_path),
        file,
        str(1),
        str(graph_path)
    ]

    start_time = time.time()
    try:
        subprocess.run(command, timeout=TIMEOUT_SECONDS, check=True)
        if graph_path.exists():
            status = 'success'
        else:
            status = 'failed'
    except subprocess.TimeoutExpired:
        status = 'timeout'
    except Exception as error:
        status = 'failed'
        print(error)

    graph_path.with_suffix('.pt.tmp').unlink(missing_ok=True)
    seconds = round(time.time() - start_time, 1)
    #print(i, status, seconds)
    return [i, file, status, seconds]

i = 1
files = []
folder = '/workspaces/MDAECrafting/SelectedMalware/output/minimal/'
for file in os.listdir(folder):
    files.append([folder + file, i])
    i += 1
with open("FileMapping.txt", "w") as log:
    for file in files:
        log.write("%s\n" %file)

with ThreadPoolExecutor(max_workers=WORKER_COUNT) as pool:
    results = pool.map(process_file, files)

# for result in results:
#     print(result)