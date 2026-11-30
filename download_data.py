import argparse

from torchvision.datasets import OxfordIIITPet

p = argparse.ArgumentParser()
p.add_argument("--root", default="data")
args = p.parse_args()

for split in ("trainval", "test"):
    OxfordIIITPet(args.root, split=split, target_types="segmentation", download=True)
print(f"done: {args.root}/oxford-iiit-pet")
