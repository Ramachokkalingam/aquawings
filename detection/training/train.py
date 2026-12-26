"""Train the person finder on the pictures from prepare_data.py.

    python train.py dataset --epochs 3           a computer without a graphics card
    python train.py dataset --epochs 40 --full   with a graphics card, slower but better
"""

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("root", type=Path)
parser.add_argument("--base", default="yolo26s.pt")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--full", action="store_true", help="train every layer, not only the later ones")
parser.add_argument("--batch", type=int, default=16)
args = parser.parse_args()

model = YOLO(args.base)
# Keep the original 80 labels. "person" is number 0, so what the model already knows about
# people carries over instead of being learned again.
config = args.root / "data.yaml"
config.write_text(yaml.safe_dump({"path": str(args.root.resolve()), "train": "train/images",
                                  "val": "valid/images", "names": dict(model.names)}))
model.train(data=str(config), epochs=args.epochs, imgsz=640, batch=args.batch,
            freeze=None if args.full else 10, optimizer="AdamW", lr0=0.0005, lrf=0.05,
            warmup_epochs=0.3, warmup_bias_lr=0.0005, close_mosaic=max(1, args.epochs // 8),
            hsv_h=0.05, hsv_s=0.7, hsv_v=0.5, degrees=10, scale=0.5, seed=0, name="water", exist_ok=True)
