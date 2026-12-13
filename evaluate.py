import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import Config
from data import PetsSegmentation, pets_dir, read_split, train_val_split
from model import build_model
from runlog import append_ledger
from utils import CLASS_NAMES, count_macs, count_params, get_device

LATENCY_THREADS = 4


class IoUCounter:
    def __init__(self, num_classes):
        self.inter = np.zeros(num_classes)
        self.union = np.zeros(num_classes)
        self.correct = 0
        self.total = 0

    def update(self, pred, target):
        for c in range(len(self.inter)):
            p, t = pred == c, target == c
            self.inter[c] += (p & t).sum().item()
            self.union[c] += (p | t).sum().item()
        self.correct += (pred == target).sum().item()
        self.total += target.numel()

    def compute(self):
        iou = self.inter / np.maximum(self.union, 1)
        out = {"miou": float(iou.mean()), "pixel_acc": self.correct / max(self.total, 1)}
        out.update({f"iou_{n}": float(v) for n, v in zip(CLASS_NAMES, iou)})
        return out


class NativeResolutionSet(Dataset):
    def __init__(self, cfg, names):
        self.inner = PetsSegmentation(cfg.data_root, names, cfg.image_size, train=False)
        self.root = pets_dir(cfg.data_root)
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        image, _ = self.inner[index]
        trimap = Image.open(os.path.join(self.root, "annotations", "trimaps", f"{self.names[index]}.png"))
        return image, torch.from_numpy(np.array(trimap, dtype=np.int64)) - 1


@torch.no_grad()
def cpu_latency_ms(model, image_size, threads=LATENCY_THREADS, repeats=30):
    model = model.cpu().eval()
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    x = torch.randn(1, 3, image_size, image_size)
    for _ in range(5):
        model(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - t0)
    torch.set_num_threads(previous)
    return 1000 * float(np.median(times))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--data-root", default=None)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = Config(**ckpt["config"])
    if args.data_root:
        cfg.data_root = args.data_root

    if args.split == "test":
        names = read_split(cfg.data_root, "test")
    else:
        _, names = train_val_split(read_split(cfg.data_root, "trainval"), cfg.val_every)

    device = get_device(args.device)
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    loader = DataLoader(NativeResolutionSet(cfg, names), batch_size=1, num_workers=cfg.num_workers)
    metric = IoUCounter(cfg.num_classes)
    with torch.no_grad():
        for image, target in loader:
            logits = model(image.to(device))
            logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
            # BUG 2
            metric.update(logits.argmax(dim=1).cpu(), target)
    res = metric.compute()

    params = count_params(model)
    macs = count_macs(model, (3, cfg.image_size, cfg.image_size))
    latency = cpu_latency_ms(model, cfg.image_size)

    append_ledger("evaluate", checkpoint=args.checkpoint, split=args.split, miou=round(res["miou"], 4))
    print(f"split={args.split}  images={len(names)}  checkpoint_epoch={ckpt.get('epoch')}")
    print(f"mIoU={res['miou']:.4f}  pet={res['iou_pet']:.4f}  background={res['iou_background']:.4f}  "
          f"border={res['iou_border']:.4f}  pixel_acc={res['pixel_acc']:.4f}")
    print(f"params={params / 1e6:.3f}M  MACs={macs / 1e9:.3f}G @ {cfg.image_size}px  "
          f"CPU latency={latency:.1f} ms ({LATENCY_THREADS} threads)")


if __name__ == "__main__":
    main()
