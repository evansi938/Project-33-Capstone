import csv
import sys
import time
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

filtered_csv = Path('data/samples10k/sampled_metadata.csv')
output_folder = filtered_csv.parent
graph_folder = output_folder / 'graphs'
worker_path = Path('extract_worker.py')

output_folder.mkdir(parents=True, exist_ok=True)
graph_folder.mkdir(parents=True, exist_ok=True)

TEST_SIZE = None
WORKER_COUNT = 4
TIMEOUT_SECONDS = 1200

print('Python:', sys.executable)
assert filtered_csv.exists(), 'Check the filtered CSV path'

with open(filtered_csv, 'r', newline='') as file:
    pe_files = list(csv.DictReader(file))

print('Accepted PE files:', len(pe_files))


extraction_log = output_folder / 'extraction_log.csv'
diagnostic_log = output_folder / 'diagnostic_log.txt'

with open(diagnostic_log, 'a') as log_file:
    print('Start:', time.ctime(), file=log_file)

if not extraction_log.exists():
    with open(extraction_log, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['number', 'filename', 'status', 'seconds'])


# Read the last logged result for each file before resuming.
previous_status = {}
with open(extraction_log, 'r', newline='') as file:
    for row in csv.DictReader(file):
        previous_status[row['filename']] = row['status']


# run the worker for one PE file and return its status
def process_file(item):
    i, pe = item
    graph_path = graph_folder / (pe['filename'] + '.pt')

    if graph_path.exists():
        #print(i, 'Already extracted')   #skipping fro nowwwwwwww
        return

    # Skip previous errors. Retry files that reached the old timeout.
    status = previous_status.get(pe['filename'])
    #if status not in ('failed', 'timeout'):
    #if status == 'failed':
        #print(i, ' not skipping Skipping previous', filename, status, pe['filename'])
        #return just fo rnow..................
    print(i, 'Retrying:', pe['filename'],'Previous status:', status, flush=True)

    command = [
        sys.executable,
        str(worker_path),
        pe['sample_file_path'],
        pe['label'],
        str(graph_path)
    ]

    start_time = time.time()
    try:
        # redirect worker warnings and errors to the diagnostic log
        with open(diagnostic_log, 'a') as log_file:
            subprocess.run(command, timeout=TIMEOUT_SECONDS, check=True, stderr=log_file)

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
    print(i, status, seconds)
    return [i, pe['filename'], status, seconds]


with ThreadPoolExecutor(max_workers=WORKER_COUNT) as pool:
    for result in pool.map(process_file, enumerate(pe_files[:TEST_SIZE])):
        if result is not None:
            with open(extraction_log, 'a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(result)

print('Extraction completed')


import torch

passed = 0
failed = 0
missing = 0

for i, pe in enumerate(pe_files[:TEST_SIZE]):
    pt_path = graph_folder / (pe['filename'] + '.pt')
    if not pt_path.exists():
        missing += 1
        print(i, 'Missing graph')
        continue

    try:
        # only load pt files we created ourselves
        graph = torch.load(pt_path, weights_only=False,
                           map_location='cpu')
        if graph.x.ndim != 2 or graph.x.shape[1] != 22 or len(graph.x) == 0:
            raise ValueError('Incorrect feature dimensions')
        passed += 1
    except Exception as error:
        failed += 1
        print(pt_path.name, error)

print('Passed:', passed)
print('Failed:', failed)
print('Missing:', missing)

with open(diagnostic_log, 'a') as log_file:
    print('End:', time.ctime(), file=log_file)
