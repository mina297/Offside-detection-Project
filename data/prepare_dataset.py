"""
Prepare the image dataset for the offside detection project.

Source: "A Dataset & Methodology for Computer Vision based Offside Detection in Soccer"
(Panse & Mahabaleshwarkar, ACM MMSports 2020),
https://github.com/Neerajj9/Computer-Vision-based-Offside-Detection-in-Soccer

Steps:
1. Download and extract the dataset zip (skipped if already present).
2. Keep only annotated images (30 images are marked "Skip" in the annotations).
3. Remove exact duplicate images.
4. Group near-duplicate images (same match and camera view) so that a group
   never appears in both the train and the test split.
5. Split the groups into train (about 70%) and test (about 30%) with a fixed seed.
6. Copy the images into data/train and data/test and write the annotation files.

Run from the project root:  python data/prepare_dataset.py
"""
import os
import csv
import json
import random
import shutil
import zipfile
import urllib.request

import cv2
import numpy as np

DATA_DIR = "data"
RAW_DIR = os.path.join(DATA_DIR, "raw")
ZIP_PATH = os.path.join(RAW_DIR, "Offside_detection_dataset.zip")
EXTRACT_DIR = os.path.join(RAW_DIR, "offside_dataset")
ZIP_URL = ("https://drive.usercontent.google.com/download"
           "?id=1yvi1dqyHsOuBXNoL-A2uXE8oBf0l0c8A&export=download&confirm=t")

TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
ANNOTATIONS_DIR = os.path.join(DATA_DIR, "annotations")

DUPLICATE_THRESHOLD = 0.5      # mean absolute difference of thumbnails: identical images
SAME_GROUP_THRESHOLD = 10.0    # below this, images come from the same match and camera view
TEST_FRACTION = 0.3
RANDOM_SEED = 42


def download_and_extract():
    os.makedirs(RAW_DIR, exist_ok=True)
    if os.path.exists(EXTRACT_DIR):              # already extracted: nothing to download
        return
    if not os.path.exists(ZIP_PATH):
        print("Downloading dataset (about 220 MB)...")
        request = urllib.request.Request(ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request) as response, open(ZIP_PATH, "wb") as file:
            shutil.copyfileobj(response, file)
    if not os.path.exists(EXTRACT_DIR):
        print("Extracting...")
        with zipfile.ZipFile(ZIP_PATH) as archive:
            for name in archive.namelist():
                if name.startswith("/") or ".." in name:
                    raise ValueError(f"Unsafe path in zip file: {name}")
            archive.extractall(EXTRACT_DIR)


def make_thumbnail(image_path):
    # Small grayscale version of the image, used only to compare images with each other
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def find_root(parent, index):
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def main():
    download_and_extract()
    image_dir = os.path.join(EXTRACT_DIR, "Offside_Images")
    with open(os.path.join(EXTRACT_DIR, "final_data.json"), encoding="utf-8") as file:
        annotations = json.load(file)

    # 1. Keep only annotated images
    annotated = {entry["Image_ID"]: entry["Pose"] for entry in annotations if isinstance(entry["Pose"], dict)}
    names = sorted(annotated, key=lambda name: int(name.split(".")[0]))
    print(f"Annotated images: {len(names)} (skipped {len(annotations) - len(names)})")

    # 2. Pairwise distance between all thumbnails
    thumbnails = np.array([make_thumbnail(os.path.join(image_dir, name)) for name in names])
    distance = np.array([np.abs(thumbnails - thumbnail).mean(axis=1) for thumbnail in thumbnails])

    # 3. Remove exact duplicates (keep the image with the lowest ID)
    keep = []
    for i in range(len(names)):
        if not any(distance[i, j] < DUPLICATE_THRESHOLD for j in keep):
            keep.append(i)
    print(f"Removed {len(names) - len(keep)} exact duplicates")

    # 4. Group near-duplicates with union-find
    parent = {i: i for i in keep}
    for a in keep:
        for b in keep:
            if a < b and distance[a, b] < SAME_GROUP_THRESHOLD:
                parent[find_root(parent, a)] = find_root(parent, b)
    groups = {}
    for i in keep:
        groups.setdefault(find_root(parent, i), []).append(i)
    group_list = sorted(groups.values(), key=lambda members: members[0])
    print(f"Groups of similar images: {len(group_list)}")

    # 5. Split whole groups into train and test
    random.Random(RANDOM_SEED).shuffle(group_list)
    test_target = round(TEST_FRACTION * len(keep))
    split_of = {}
    test_count = 0
    for group_id, members in enumerate(group_list):
        split = "test" if test_count < test_target else "train"
        if split == "test":
            test_count += len(members)
        for i in members:
            split_of[i] = (split, group_id)

    # 6. Copy images and write annotation files
    for folder in (TRAIN_DIR, TEST_DIR, ANNOTATIONS_DIR):
        os.makedirs(folder, exist_ok=True)
    rows = []
    for i in keep:
        split, group_id = split_of[i]
        destination = TRAIN_DIR if split == "train" else TEST_DIR
        shutil.copy2(os.path.join(image_dir, names[i]), os.path.join(destination, names[i]))
        rows.append({"image_id": names[i], "split": split, "group": group_id})
    rows.sort(key=lambda row: int(row["image_id"].split(".")[0]))

    with open(os.path.join(ANNOTATIONS_DIR, "split.csv"), "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image_id", "split", "group"])
        writer.writeheader()
        writer.writerows(rows)

    kept_annotations = {names[i]: annotated[names[i]] for i in keep}
    with open(os.path.join(ANNOTATIONS_DIR, "player_keypoints.json"), "w", encoding="utf-8") as file:
        json.dump(kept_annotations, file)

    train_count = sum(1 for row in rows if row["split"] == "train")
    print(f"Train images: {train_count}, test images: {len(rows) - train_count}")


if __name__ == "__main__":
    main()
