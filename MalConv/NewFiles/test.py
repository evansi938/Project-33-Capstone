import os
import sys
import yaml
import torch
import pandas as pd

from src.util import ExeDataset
from src.model import MalConv
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix


if len(sys.argv) != 5:
    print("Usage: python3 test.py CONFIG CHECKPOINT TEST_CSV TEST_DATA_DIR")
    sys.exit(1)

config_path = sys.argv[1]
checkpoint_path = sys.argv[2]
test_label_path = sys.argv[3]
test_data_path = os.path.join(sys.argv[4], "")

with open(config_path, "r") as config_file:
    conf = yaml.safe_load(config_file)

first_n_byte = conf["first_n_byte"]
batch_size = conf["batch_size"]

test_table = pd.read_csv(test_label_path, header=None, dtype={0: str})
file_names = test_table[0].str.upper().tolist()
labels = test_table[1].astype(int).tolist()

test_dataset = ExeDataset(
    file_names, test_data_path, labels, first_n_byte
)

test_loader = DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
)

device = torch.device("cpu")
if conf["use_gpu"] and torch.cuda.is_available():
    device = torch.device("cuda")

# Load the trusted checkpoint from our training run.
model = torch.load(checkpoint_path, map_location=device, weights_only=False)
model = model.to(device)
model.eval()

actual_labels = []
predicted_labels = []
probabilities = []

with torch.no_grad():
    for batch_data in test_loader:
        exe_input = batch_data[0].long().to(device)
        label = batch_data[1].reshape(-1)

        output = model(exe_input)
        probability = torch.sigmoid(output).reshape(-1)
        prediction = (probability >= 0.5).long()

        actual_labels.extend(label.cpu().tolist())
        predicted_labels.extend(prediction.cpu().tolist())
        probabilities.extend(probability.cpu().tolist())

print("Test samples:", len(actual_labels))
print("Accuracy:", accuracy_score(actual_labels, predicted_labels))
print("Precision:", precision_score(actual_labels, predicted_labels, zero_division=0))
print("Recall:", recall_score(actual_labels, predicted_labels, zero_division=0))
print("F1-score:", f1_score(actual_labels, predicted_labels, zero_division=0))
print("ROC-AUC:", roc_auc_score(actual_labels, probabilities))
print("Confusion matrix:")
print(confusion_matrix(actual_labels, predicted_labels, labels=[0, 1]))

results = pd.DataFrame({
    "file_name": file_names,
    "actual_label": actual_labels,
    "predicted_label": predicted_labels,
    "malware_probability": probabilities
})

results.to_csv("test_predictions.csv", index=False)
print("Predictions saved to test_predictions.csv")
