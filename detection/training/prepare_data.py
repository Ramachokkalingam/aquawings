"""Download and build the training pictures. No account or key needed.

    python prepare_data.py dataset

Two public sources, both turned into YOLO format with everyone labelled "person":

  SeaDronesSee  swimmers filmed from drones, cropped so each person is a useful size
  COCO          ordinary photos, mostly of people in or near water

The general COCO model finds people in flood photos but misses swimmers seen from the
air. A model trained only on SeaDronesSee does the reverse. Training on both covers both.
"""

import argparse
import collections
import json
import random
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

DRONE = "https://huggingface.co/datasets/dronefreak/SeaDronesSee/resolve/main/data/images/"
COCO = "https://s3.amazonaws.com/images.cocodataset.org/"
WATER_WORDS = ("swimming", "in the water", "in water", "river", "flood", "wading",
               "in the ocean", "lake", "in the pool", "in a pool")


def fetch(url, tries=4):
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(1 + attempt)


def save(root, split, name, jpeg, boxes):
    """boxes: (centre x, centre y, width, height) as fractions of the picture."""
    (root / split / "images" / f"{name}.jpg").write_bytes(jpeg)
    lines = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in boxes]
    (root / split / "labels" / f"{name}.txt").write_text("\n".join(lines))


def crop_around_swimmer(width, height, swimmers, vessels, rng):
    """Pick a square with a swimmer in it and no boat. Returns (x, y, size, boxes) or None.

    People on boats are not labelled in this dataset, so a boat in the picture would teach
    the model to ignore people.
    """
    for _ in range(12):
        bx, by, bw, bh = rng.choice(swimmers)
        size = int(min(width, height, max(320, max(bw, bh) * rng.uniform(10, 34))))
        x = int(min(max(0, bx + bw / 2 - rng.uniform(0.15, 0.85) * size), width - size))
        y = int(min(max(0, by + bh / 2 - rng.uniform(0.15, 0.85) * size), height - size))
        if any(vx < x + size and vx + vw > x and vy < y + size and vy + vh > y
               for vx, vy, vw, vh in vessels):
            continue
        boxes = []
        for sx, sy, sw, sh in swimmers:
            x1, y1 = max(sx, x), max(sy, y)
            x2, y2 = min(sx + sw, x + size), min(sy + sh, y + size)
            if x2 - x1 > 0.4 * sw and y2 - y1 > 0.4 * sh:
                boxes.append((((x1 + x2) / 2 - x) / size, ((y1 + y2) / 2 - y) / size,
                              (x2 - x1) / size, (y2 - y1) / size))
        if boxes:
            return x, y, size, boxes
    return None


def drone_pictures(root, train, valid):
    jobs = []
    for split, shards, wanted, crops in (
            ("train", ["train/shard_000", "train/shard_001", "train/shard_002"], train, 2),
            ("valid", ["val/shard_000"], valid, 1)):
        rows = []
        for shard in shards:
            for line in fetch(f"{DRONE}{shard}/metadata.jsonl").decode().splitlines():
                row = json.loads(line)
                if "swimmer" in row["objects"]["category"]:
                    rows.append((shard, row))
        for shard, row in random.sample(rows, min(wanted, len(rows))):
            jobs.append((split, shard, row, crops))

    def one(job):
        split, shard, row, crops = job
        picture = cv2.imdecode(np.frombuffer(fetch(f"{DRONE}{shard}/{row['file_name']}"), np.uint8), 1)
        height, width = picture.shape[:2]
        labelled = list(zip(row["objects"]["bbox"], row["objects"]["category"]))
        swimmers = [b for b, c in labelled if c == "swimmer"]
        vessels = [b for b, c in labelled if c in ("boat", "jetski")]
        rng, made = random.Random(row["file_name"]), 0
        for i in range(crops):
            crop = crop_around_swimmer(width, height, swimmers, vessels, rng)
            if crop:
                x, y, size, boxes = crop
                how = cv2.INTER_AREA if size > 640 else cv2.INTER_LINEAR
                small = cv2.resize(picture[y:y + size, x:x + size], (640, 640), interpolation=how)
                jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                save(root, split, f"sds_{split}_{Path(row['file_name']).stem}_{i}", jpeg, boxes)
                made += 1
        return made

    with ThreadPoolExecutor(24) as pool:
        print("Drone pictures:", sum(pool.map(one, jobs)))


def coco_pictures(root, water, general):
    archive = root / "coco_annotations.zip"
    if not archive.exists():
        archive.write_bytes(fetch(COCO + "annotations/annotations_trainval2017.zip"))
    jobs = []
    with zipfile.ZipFile(archive) as files:
        for folder, split, n_water, n_general in (("train2017", "train", water, general),
                                                  ("val2017", "valid", 10**6, 0)):
            data = json.loads(files.read(f"annotations/instances_{folder}.json"))
            person = next(c["id"] for c in data["categories"] if c["name"] == "person")
            info = {i["id"]: i for i in data["images"]}
            people, crowds = collections.defaultdict(list), set()
            for a in data["annotations"]:
                if a["category_id"] == person:
                    crowds.add(a["image_id"]) if a["iscrowd"] else people[a["image_id"]].append(a["bbox"])
            words = collections.defaultdict(str)
            for a in json.loads(files.read(f"annotations/captions_{folder}.json"))["annotations"]:
                words[a["image_id"]] += " " + a["caption"].lower()
            wet, dry = [], []
            for i in people:
                if i not in crowds:
                    (wet if any(w in words[i] for w in WATER_WORDS) else dry).append(i)
            for i in random.sample(wet, min(n_water, len(wet))) + random.sample(dry, min(n_general, len(dry))):
                jobs.append((split, folder, info[i], people[i]))

    def one(job):
        split, folder, image, boxes = job
        w, h = image["width"], image["height"]
        save(root, split, f"coco_{image['id']}", fetch(f"{COCO}{folder}/{image['file_name']}"),
             [((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h) for x, y, bw, bh in boxes])

    with ThreadPoolExecutor(32) as pool:
        print("COCO pictures:", len(list(pool.map(one, jobs))))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--drone", type=int, default=1500, help="drone pictures, two crops each")
    parser.add_argument("--water", type=int, default=1700, help="COCO photos in or near water")
    parser.add_argument("--general", type=int, default=1000, help="other COCO photos of people")
    args = parser.parse_args()
    random.seed(0)
    for split in ("train", "valid"):
        for kind in ("images", "labels"):
            (args.root / split / kind).mkdir(parents=True, exist_ok=True)
    drone_pictures(args.root, args.drone, 350)
    coco_pictures(args.root, args.water, args.general)


if __name__ == "__main__":
    main()
