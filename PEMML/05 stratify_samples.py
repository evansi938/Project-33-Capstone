 # Read the completed sample metadata from 04.
# Split every stratification group into training, validation and testing.

from pathlib import Path
import pandas as pd

sample_folder = Path("data/samples10k")
output_folder = sample_folder / "stratified_splits"
seed = 49

# Read the updated sample from the replacement step.
if not (sample_folder / "replacement_results" / "replacement_complete.txt").is_file():
    raise SystemExit("Finish the sample replacement in 04 first.")

sampled = pd.read_csv(sample_folder / "replacement_results" / "sampled_metadata.csv",
                      dtype={"filename": str})

# Do not create training splits while any graphs are still missing.
assert len(sampled) == 10000, "Expected 10,000 samples."
assert sampled["filename"].is_unique, "Duplicate sample IDs."
for filename in sampled["filename"]:
    graph = sample_folder / "graphs" / (filename + ".pt")
    if not graph.is_file() or graph.stat().st_size == 0:
        raise SystemExit("Missing graph: " + filename + ". Finish 04 first.")

total_files = len(sampled)
train_size = total_files * 70 // 100
validation_size = total_files * 15 // 100
test_size = total_files - train_size - validation_size

# Count how many samples belong to each original stratification group.
group_sizes = sampled.groupby("group").size()
# Shuffle the group order so equal remainders are not always resolved alphabetically.
group_sizes = group_sizes.sample(n=len(group_sizes), random_state=seed)

# Give 70% of each group to training.
train_counts = group_sizes * 70 // 100
train_remainders = group_sizes * 70 % 100

# Give the extra training spots to groups with the largest remainders.
spots_left = train_size - train_counts.sum()
for group in train_remainders.nlargest(spots_left).index:
    train_counts[group] += 1

# Split the remaining 30% between validation and testing.
remaining_counts = group_sizes - train_counts
remaining_total = remaining_counts.sum()

validation_counts = remaining_counts * validation_size // remaining_total
validation_remainders = remaining_counts * validation_size % remaining_total

spots_left = validation_size - validation_counts.sum()
for group in validation_remainders.nlargest(spots_left).index:
    validation_counts[group] += 1

# Shuffle each group and divide it into the three splits.
train_groups = []
validation_groups = []
test_groups = []

for group, rows in sampled.groupby("group"):
    rows = rows.sample(n=len(rows), random_state=seed)

    train_count = train_counts[group]
    validation_count = validation_counts[group]
    validation_end = train_count + validation_count

    train_groups.append(rows.iloc[:train_count])
    validation_groups.append(rows.iloc[train_count:validation_end])
    test_groups.append(rows.iloc[validation_end:])

# Combine all the groups and shuffle each final split.
train = pd.concat(train_groups)
validation = pd.concat(validation_groups)
test = pd.concat(test_groups)

train = train.sample(n=len(train), random_state=seed)
validation = validation.sample(n=len(validation), random_state=seed)
test = test.sample(n=len(test), random_state=seed)

# Check that every sample appears exactly once.
assert len(train) == train_size
assert len(validation) == validation_size
assert len(test) == test_size

all_splits = pd.concat([train, validation, test])
assert len(all_splits) == total_files
assert all_splits["filename"].is_unique

# Save the new CSV files separately from the original split.
output_folder.mkdir(exist_ok=True)

train.to_csv(output_folder / "train.csv", index=False)
validation.to_csv(output_folder / "validation.csv", index=False)
test.to_csv(output_folder / "test.csv", index=False)

print("Training files:", len(train))
print("Validation files:", len(validation))
print("Testing files:", len(test))
print("Saved to:", output_folder)
