"""Re-split a Roboflow YOLO dataset so one video never sits in both halves.

Neighbouring video frames are almost identical. If some go to training and others to
validation, the model is tested on pictures it has nearly seen, and the score comes out
too high. This keeps all frames from one video together.

    python resplit.py dataset/
"""

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path


def source_of(filename):
    """video40-1-_mp4-100_jpg.rf.abc.jpg -> video40-1-"""
    name = re.sub(r"\.rf\.[^.]+\.\w+$", "", filename)
    name = re.sub(r"_(jpe?g|png|webp)$", "", name, flags=re.I)
    return re.sub(r"_(mp4|mov|avi|mkv|webm|gif)-\d+$", "", name, flags=re.I)


def resplit(root, valid_share=0.2, seed=0):
    root = Path(root)
    groups = defaultdict(list)
    for split in ("train", "valid", "test"):
        for image in sorted((root / split / "images").glob("*")):
            groups[source_of(image.name)].append((split, image))
    total = sum(map(len, groups.values()))
    if not total:
        raise SystemExit(f"No images under {root}")
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    valid = 0
    for name in names:
        target = "valid" if valid < total * valid_share else "train"
        for split, image in groups[name]:
            valid += target == "valid"
            if split == target:
                continue
            label = root / split / "labels" / f"{image.stem}.txt"
            for source, kind in ((image, "images"), (label, "labels")):
                if source.exists():
                    folder = root / target / kind
                    folder.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(source), str(folder / source.name))
    for cache in root.glob("*/labels.cache"):
        cache.unlink()
    return {"videos_or_photos": len(names), "train": total - valid, "valid": valid}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root")
    print(resplit(parser.parse_args().root))
