import csv
import os
from pathlib import Path
from datetime import datetime

import pefile

input_folder = Path('data/extracted')
output_folder = Path('data/filtered')
samples_folder = input_folder / 'samples'
metadata_csv = input_folder / 'samples.csv'
filtered_csv = output_folder / 'filtered_pe.csv'
filter_log = output_folder / 'filter_log.csv'

output_folder.mkdir(parents=True, exist_ok=True)


accepted = 0
rejected = 0

# keep the accepted list temporary until all CSV rows have been processed
temp_csv = output_folder / 'filtered_pe.csv.tmp'
start_time = datetime.now()

with open(metadata_csv, 'r', newline='') as metadata_file, \
     open(temp_csv, 'w', newline='') as accepted_file, \
     open(filter_log, 'w', newline='') as log_file:

    reader = csv.DictReader(metadata_file)
    accepted_writer = csv.writer(accepted_file)
    log_writer = csv.writer(log_file)
    accepted_writer.writerow(['file_path', 'filename', 'label', 'architecture', 'size'])
    log_writer.writerow(['number', 'file_path', 'file_id', 'size', 'architecture', 'status', 'reason'])

    for number, row in enumerate(reader, start=1):
        file_id = row['id']
        file_path = samples_folder / file_id
        expected_size = int(row['length'])

        # the file ID is the filename and length is the expected size in bytes
        if not file_path.is_file():
            log_writer.writerow([number, str(file_path), file_id, expected_size, '', 'error', 'Missing file'])
            raise ValueError('Check file retrieval for ID ' + file_id)

        actual_size = os.path.getsize(file_path)
        if actual_size != expected_size:
            log_writer.writerow([number, str(file_path), file_id, actual_size, '', 'error', 'File size mismatch'])
            raise ValueError('File size mismatch for ID ' + file_id)

        if row['list'] == 'Whitelist':
            label = 0
        elif row['list'] == 'Blacklist':
            label = 1
        else:
            log_writer.writerow([number, str(file_path), file_id, actual_size, '', 'error', 'Unknown label'])
            raise ValueError('Unknown label for ID ' + file_id)

        architecture = ''
        try:
            pe = pefile.PE(str(file_path), fast_load=True)
            try:
                machine = pe.FILE_HEADER.Machine
                header_format = pe.OPTIONAL_HEADER.Magic

                # check both the target machine and the PE32 or PE32+ format
                if machine == 0x14c and header_format == 0x10b:
                    architecture = 'x86'
                elif machine == 0x8664 and header_format == 0x20b:
                    architecture = 'x64'
                else:
                    raise ValueError('Unsupported architecture or PE header format')

                if not pe.sections: #updated check below, can be remved
                    raise ValueError('PE file has no sections')
                #some file had no exe section and we got error and missed the extraction.
                has_executable_section = False

                for section in pe.sections:
                    if section.Characteristics & 0x20000000: # this bit value represents the section is excutable.
                        has_executable_section = True
                        break

                if not has_executable_section:
                    raise ValueError('PE has no executable sections')


                # 0x0002 is the executable image flag in the PE file header
                if (pe.FILE_HEADER.Characteristics & 0x0002) == 0:
                    raise ValueError('PE is not marked as executable')

                clr_header_index = 14
                # check if the common language runtime header entry exists in the data directory
                if len(pe.OPTIONAL_HEADER.DATA_DIRECTORY) > clr_header_index:
                    clr_header = pe.OPTIONAL_HEADER.DATA_DIRECTORY[clr_header_index]
                    if clr_header.VirtualAddress != 0:
                        raise ValueError('.NET file: excluded from native CFG analysis')
            finally:
                pe.close()

        except Exception as error:
            log_writer.writerow([number, str(file_path), file_id, actual_size, architecture, 'rejected', str(error)])
            rejected += 1
            continue

        accepted_writer.writerow([str(file_path), file_id, label, architecture, actual_size])
        log_writer.writerow([number, str(file_path), file_id, actual_size, architecture, 'accepted', ''])
        accepted += 1

    end_time = datetime.now()
    duration = end_time - start_time
    log_writer.writerow(['Start time', start_time, 'End time', end_time, 'Duration', duration, ""])

# change from temporary to permanent after filtration is finished
temp_csv.replace(filtered_csv)
print('Accepted:', accepted)
print('Rejected:', rejected)
print('Filtered CSV:', filtered_csv)
print('Filter log:', filter_log)
