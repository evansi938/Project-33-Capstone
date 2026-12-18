# Replace samples that do not have valid CFGs.
# Select unused replacements from the same stratification group.

from pathlib import Path
import csv
import shutil
import subprocess
import sys
import time

import pandas as pd
import torch

sample_folder = Path("data/samples10k")
graph_folder = sample_folder / "graphs"
pe_folder = sample_folder / "pe_files"
output_folder = sample_folder / "replacement_results"
worker = sample_folder.parent.parent / "extract_worker.py"

seed = 49
timeout = 1200
max_attempts = 3

# Read the original sample and the full filtered population.
original = pd.read_csv(sample_folder / "sampled_metadata.csv",
                       dtype={"filename": str})
population = pd.read_csv(sample_folder.parent / "filtered_pe_with_values.csv",
                         dtype={"filename": str})

output_folder.mkdir(exist_ok=True)
updated_csv = output_folder / "sampled_metadata.csv"
replacement_log = output_folder / "replacement_log.csv"
temporary = output_folder / "temporary_graphs"
temporary.mkdir(exist_ok=True)
complete_marker = output_folder / "replacement_complete.txt"
complete_marker.unlink(missing_ok=True)

# Resume from the last saved sample if 04 was already run.
if updated_csv.exists():
    sampled = pd.read_csv(updated_csv, dtype={"filename": str})
else:
    sampled = original.copy()
    sampled.to_csv(updated_csv, index=False)

assert len(sampled) == len(original)
assert sampled["filename"].is_unique

# Recreate the original groups using the full population.
def quartile_groups(values):
    q1 = values.quantile(0.25)
    q2 = values.quantile(0.50)
    q3 = values.quantile(0.75)

    labels = []
    for value in values:
        if pd.isna(value) or value <= q1:
            labels.append("Q1")
        elif value <= q2:
            labels.append("Q2")
        elif value <= q3:
            labels.append("Q3")
        else:
            labels.append("Q4")
    return labels


population["entropy_group"] = quartile_groups(population["entropy"])
population["antivirus_group"] = quartile_groups(population["antivirus_ratio"])

median_size = population["size"].median()
population["size_group"] = "large"
population.loc[population["size"] <= median_size, "size_group"] = "small"

group_columns = [
    "label", "architecture", "entropy_group",
    "size_group", "antivirus_group", "packed"
]
population["group"] = population[group_columns].astype(str).agg("|".join, axis=1)

# Verify that the original group assignments have not changed.
original_groups = population.set_index("filename")["group"]
assert original["filename"].map(original_groups).equals(original["group"])
assert sampled["filename"].map(original_groups).equals(sampled["group"])
assert sampled.groupby("group").size().equals(original.groupby("group").size())

# Read the latest extraction result for each original file.
log = pd.read_csv(sample_folder / "extraction_log.csv",
                  dtype={"filename": str})
latest = log.drop_duplicates("filename", keep="last")
latest_status = dict(zip(latest["filename"], latest["status"]))

# Validate a graph created by the local extraction worker.
def valid_graph(path, label):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        graph = torch.load(path, weights_only=False, map_location="cpu")
        return (graph.x.ndim == 2 and graph.x.shape[1] == 22
                and len(graph.x) > 0 and int(graph.y.item()) == int(label))
    except Exception:
        return False


# Find missing graphs. Check an existing graph if its status is contradictory.
missing = []
for index, row in sampled.iterrows():
    filename = row["filename"]
    graph_path = graph_folder / (filename + ".pt")
    if not graph_path.is_file() or graph_path.stat().st_size == 0:
        missing.append(index)
    elif latest_status.get(filename) in ["failed", "timeout"]:
        if not valid_graph(graph_path, row["label"]):
            missing.append(index)

print("Samples to replace:", len(missing), flush=True)

# Do not reuse original sample IDs or replacement candidates already attempted.
used = set(original["filename"]) | set(sampled["filename"])
log_columns = ["old_filename", "new_filename", "group", "status", "seconds"]

if replacement_log.exists():
    previous = pd.read_csv(replacement_log, dtype={"new_filename": str})
    if list(previous.columns) != log_columns:
        raise SystemExit("Review the existing replacement log before continuing.")
    used.update(previous["new_filename"])
else:
    with replacement_log.open("w", newline="") as file:
        csv.writer(file).writerow(log_columns)

candidates = population[~population["filename"].isin(used)]
candidates = candidates.sample(n=len(candidates), random_state=seed)

# Replace each missing sample, one at a time.
for index in missing:
    old = sampled.loc[index]
    old_id = old["filename"]
    group = old["group"]

    same_group = candidates[candidates["group"] == group]
    attempts = 0

    for _, candidate in same_group.iterrows():
        new_id = candidate["filename"]
        if new_id in used:
            continue

        new_pe = pe_folder / new_id
        new_graph = graph_folder / (new_id + ".pt")
        if new_pe.exists() or new_graph.exists():
            continue
        if attempts == max_attempts:
            break

        used.add(new_id)
        attempts += 1
        temp_graph = temporary / (new_id + ".pt")
        start = time.time()
        status = "failed"

        print("Trying", old_id, "->", new_id, flush=True)

        try:
            # Run the existing static analysis script, not the PE file.
            command = [sys.executable, str(worker), candidate["file_path"],
                       str(candidate["label"]), str(temp_graph)]

            with (output_folder / "diagnostic_log.txt").open("a") as log_file:
                print("Candidate:", new_id, file=log_file, flush=True)
                subprocess.run(command, timeout=timeout, check=True,
                               stderr=log_file)

            if not valid_graph(temp_graph, candidate["label"]):
                raise ValueError("Invalid graph")

            shutil.copyfile(candidate["file_path"], new_pe)
            temp_graph.rename(new_graph)
            status = "success"

        except subprocess.TimeoutExpired:
            status = "timeout"
        except Exception as error:
            print("Failed:", error, flush=True)
            new_pe.unlink(missing_ok=True)
        finally:
            temp_graph.unlink(missing_ok=True)
            temp_graph.with_suffix(".pt.tmp").unlink(missing_ok=True)

        seconds = round(time.time() - start, 1)

        if status == "success":
            # Update the whole metadata row and save progress immediately.
            candidate["sample_file_path"] = str(new_pe)
            sampled.loc[index] = candidate[sampled.columns]
            temp_csv = updated_csv.with_suffix(".csv.tmp")
            sampled.to_csv(temp_csv, index=False)
            temp_csv.replace(updated_csv)

        # Record every attempt, including failed and timed-out candidates.
        with replacement_log.open("a", newline="") as file:
            csv.writer(file).writerow([old_id, new_id, group, status, seconds])

        print(status, seconds, flush=True)

        if status == "success":
            # Metadata and replacement log are saved. Remove only the old PE.
            if not old_id.isdigit() or old_id in set(sampled["filename"]):
                raise SystemExit("Unsafe old sample ID. Cleanup stopped.")
            old_pe = pe_folder / old_id
            if old_pe.is_symlink() or (old_pe.exists() and not old_pe.is_file()):
                raise SystemExit("Unexpected old sample path. Cleanup stopped.")
            old_pe.unlink(missing_ok=True)
            print("Removed old PE:", old_id, flush=True)
            break

# Check that the original group distribution is preserved.
assert len(sampled) == len(original)
assert sampled["filename"].is_unique
assert sampled.groupby("group").size().equals(original.groupby("group").size())

remaining = 0
for index in missing:
    row = sampled.loc[index]
    graph_path = graph_folder / (row["filename"] + ".pt")
    if not valid_graph(graph_path, row["label"]):
        remaining += 1

print("Samples:", len(sampled))
print("Remaining missing or invalid graphs:", remaining)
print("Updated sample:", updated_csv)

if remaining > 0:
    print("Run 04 again to try unused candidates for unresolved samples.")
else:
    # Remove only discarded PE files after the final sample is verified.
    keep = set(sampled["filename"])
    attempts_log = pd.read_csv(replacement_log,
                               dtype={"old_filename": str, "new_filename": str})

    discarded = set(original["filename"]) - keep
    discarded.update(attempts_log.loc[attempts_log["status"] == "success",
                                      "old_filename"].dropna())
    discarded.update(attempts_log.loc[attempts_log["status"] != "success",
                                      "new_filename"].dropna())
    discarded -= keep

    # Never delete a file still listed in the updated sample.
    assert all(name.isdigit() for name in discarded)
    existing = {path.name for path in pe_folder.iterdir()
                if path.is_file() and not path.is_symlink()}
    if not keep <= existing:
        raise SystemExit("Some final PE files are missing. Cleanup stopped.")

    removed = 0
    for filename in sorted(discarded & existing):
        (pe_folder / filename).unlink()
        removed += 1

    existing = {path.name for path in pe_folder.iterdir()
                if path.is_file() and not path.is_symlink()}
    assert keep <= existing
    print("Unused PE files removed:", removed)
    print("PE files remaining:", len(existing))
    if existing - keep:
        print("Other unused PE files left for manual review:", len(existing - keep))

    complete_marker.write_text("All sample groups restored. No missing graphs.\n")
    print("Replacement complete. Now stratify the sampels. ")
