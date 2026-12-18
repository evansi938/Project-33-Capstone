import json
import subprocess

import pandas as pd


filtered_csv = "data/filtered/filtered_pe.csv"
metadata_csv = "data/extracted/samples.csv"
output_csv = "data/filtered_pe_with_values.csv"
diec = "diec"


def match_files():
    filtered = pd.read_csv(filtered_csv, dtype={"filename": str})
    metadata = pd.read_csv(metadata_csv, dtype={"id": str})
    metadata = metadata[["id", "total", "positives", "entropy"]]
    metadata = metadata.dropna(subset=["id"])
    metadata = metadata.rename(columns={"id": "filename"})

    # Match each filename to one metadata row.
    prepared = filtered.merge(metadata, on="filename", validate="one_to_one")
    print("Rows in filtered CSV:", len(filtered), flush=True)
    print("Rows after matching:", len(prepared), flush=True)
    if len(filtered) != len(prepared):
        raise SystemExit("Some filtered IDs are missing from the metadata.")

    # Convert the counts to numbers so we can divide them.
    positives = pd.to_numeric(prepared["positives"], errors="coerce")
    totals = pd.to_numeric(prepared["total"], errors="coerce")
    ratios = []
    for row in range(len(prepared)):
        positive = positives.iloc[row]
        total = totals.iloc[row]
        ratio = None

        # Blanks, negative counts, and fractions leave the ratio blank.
        if total > 0 and positive >= 0 and positive <= total:
            if positive % 1 == 0 and total % 1 == 0:
                ratio = positive / total

        ratios.append(ratio)

    prepared["antivirus_ratio"] = ratios
    return prepared


def add_packed_column(prepared):
    packed_values = []
    for file_path in prepared["file_path"]:
        command = [diec, "-j", file_path]
        try:
            output = subprocess.check_output(command, text=True, timeout=60)
            report = json.loads(output)
            scans = report["detects"]
            if not scans:
                raise ValueError("DiE returned no scan result.")

            packed = 0
            for scan in scans:
                for detection in scan["values"]:
                    if detection["type"].lower() == "packer":
                        packed = 1
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
            raise SystemExit(f"Could not scan {file_path}: {error}") from None

        packed_values.append(packed)

    prepared["packed"] = packed_values


if __name__ == "__main__":
    prepared = match_files()
    add_packed_column(prepared)
    prepared.to_csv(output_csv, index=False)
    print("Saved", len(prepared), "rows to", output_csv)
