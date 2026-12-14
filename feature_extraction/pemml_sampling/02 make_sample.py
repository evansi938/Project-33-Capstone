import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


prepared_csv = Path("keep your path here ")
output_folder = Path("keep your path here ")
sample_size = 10_000
seed = 49


def quartile_groups(values):
    # divide the values in 4 quartiles.
    first_cutoff = values.quantile(0.25)
    second_cutoff = values.quantile(0.50)
    third_cutoff = values.quantile(0.75)

    labels = []
    for value in values:
        if pd.isna(value) or value <= first_cutoff:
            labels.append("Q1")
        elif value <= second_cutoff:
            labels.append("Q2")
        elif value <= third_cutoff:
            labels.append("Q3")
        else:
            labels.append("Q4")
    return labels


def main():
    # read metadata and check input.
    files = pd.read_csv(prepared_csv, dtype={"filename": str})
    total_files = len(files)

    if sample_size < 1 or sample_size > total_files:
        raise SystemExit("Choose a sample size between 1 and the number of rows.")
    if files["filename"].isna().any() or files["filename"].duplicated().any():
        raise SystemExit("The prepared CSV needs a unique filename on every row.")
    if not files["packed"].isin([0, 1]).all():
        raise SystemExit("The packed column must contain 0 or 1 for every file.")
    if output_folder.exists():
        raise SystemExit(f"Choose a new output folder. This one exists: {output_folder}")

    #  adding entrophy, quartile group then size fro groups.
    files["entropy_group"] = quartile_groups(files["entropy"])
    files["antivirus_group"] = quartile_groups(files["antivirus_ratio"])

    median_size = files["size"].median()
    size_groups = []
    for size in files["size"]:
        if size <= median_size:
            size_groups.append("small")
        else:
            size_groups.append("large")
    files["size_group"] = size_groups

    # group it.
    group_columns = [
        "label",
        "architecture",
        "entropy_group",
        "size_group",
        "antivirus_group",
        "packed",
    ]
    groups = list(files.groupby(group_columns, sort=True))

    # calculate the shares
    counts = []
    remainders = []
    for group_key, rows in groups:
        files_in_group = len(rows)
        share = files_in_group * sample_size
        count = share // total_files
        remainder = share % total_files
        counts.append(count)
        remainders.append(remainder)

    # biggest remainder takws the remaining spot.
    spots_left = sample_size - sum(counts)
    for spot in range(spots_left):
        biggest_remainder = max(remainders)
        group_index = remainders.index(biggest_remainder)
        counts[group_index] += 1
        remainders[group_index] = -1  # This group already got its extra spot.

    # choose files from each group
    print("Group order: label | architecture | entropy | size | antivirus | packed")
    print("Group,Dataset total,Selected")
    selected_groups = []

    for index in range(len(groups)):
        group_key, rows = groups[index]
        count = counts[index]

        group_parts = []
        for value in group_key:
            group_parts.append(str(value))
        group_name = "|".join(group_parts)
        print(f"{group_name},{len(rows)},{count}")

        if count > 0:
            if count == len(rows):
                selected = rows
            else:
                # This picks a repeatable random subset of the group's rows.
                selected, unused = train_test_split(
                    rows, train_size=count, random_state=seed
                )
            selected = selected.copy()
            selected["group"] = group_name
            selected_groups.append(selected)

    sampled = pd.concat(selected_groups, ignore_index=True)
    print(f"TOTAL,{total_files},{len(sampled)}")

    # check for missing PE files
    # for file_path in sampled["file_path"]:
    #     if not Path(file_path).is_file():
    #         raise SystemExit(f"PE file is missing: {file_path}")

    pe_folder = output_folder / "pe_files"
    sample_paths = []
    for filename in sampled["filename"]:
        sample_paths.append(str(pe_folder / filename))
    sampled["sample_file_path"] = sample_paths

    # 70% for training
    try:
        train, remaining = train_test_split(
            sampled,
            test_size=0.30,
            random_state=seed,
            stratify=sampled["label"],
        )
        split_labels = remaining["label"]
        if len(remaining) // 2 < split_labels.nunique():
            # The smaller split cannot fit every label in a tiny sample.
            print("Validation/test split is too small to stratify by label.")
            split_labels = None

        validation, test = train_test_split(
            remaining,
            test_size=0.50,
            random_state=seed,
            stratify=split_labels,
        )
    except ValueError as error:
        raise SystemExit(f"Could not split the sample by label. {error}")

    # copy the files and save the four CSVs.
    pe_folder.mkdir(parents=True)
    for row in sampled.itertuples(index=False):
        shutil.copyfile(row.file_path, row.sample_file_path)

    sampled.to_csv(output_folder / "sampled_metadata.csv", index=False)
    train.to_csv(output_folder / "train.csv", index=False)
    validation.to_csv(output_folder / "validation.csv", index=False)
    test.to_csv(output_folder / "test.csv", index=False)

    print("Saved", len(sampled), "PE files and their CSVs in", output_folder)
    print("Training files:", len(train))
    print("Validation files:", len(validation))
    print("Test files:", len(test))


if __name__ == "__main__":
    main()
