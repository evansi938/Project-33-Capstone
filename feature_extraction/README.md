# MalDetect: Feature extraction

This repository contains the feature extraction part of our capstone project. We use angr to generate CFGs from PE files, calculate the features and save the graphs as PT files.

## Notebooks

- `extract4.ipynb`: Filter the PE files, generate CFGs and calculate 4 structural features for each node.
- `extract_22.ipynb`: Use the previously filtered PE list and calculate 22 features for each node. The graphs are saved directly as PT files without creating intermediate JSON files.

## Setup

Install the required libraries using:

```bash
pip install -r requirements.txt
```

Run the 4 feature notebook first to generate the filtered CSV file. Update the dataset and output paths in both notebooks before running them.

The extraction process and code explanations are included in the notebooks.
