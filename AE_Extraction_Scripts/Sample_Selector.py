import os
import random
import shutil

source = 'DikeDataset/files/malware/'
dest = 'SelectedMalware/'
files = os.listdir(source)
num_files = 1000

for file in random.sample(files, num_files):
    shutil.move(os.path.join(source, file), dest)