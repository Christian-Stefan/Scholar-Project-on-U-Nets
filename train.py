import argparse
import time
from dataclasses import asdict

import torch
from torch import nn

from config import get_config
from data import build_loaders
from model import build_model
from runlog import RunLogger, append_ledger
from utils import SegmentationMetric, count_macs, count_params, get_device, peak_memory_mb, seed_everything
import copy

performance_bug_2:bool = True
functional_bug_2:bool = False
performance_bug_3:bool = True
performance_bug_8:bool = True
performance_bug_10:bool = True

# Performance Bug - 10
@(torch.no_grad() if not performance_bug_10 else (lambda f: f))
def validate(model, loader, criterion, device, num_classes):
    model.eval()
    metric = SegmentationMetric(num_classes)
    total_loss, n = 0.0, 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        total_loss += criterion(logits, masks).item() * images.size(0)
        n += images.size(0)
         # Functional BUG 2 -->vvv<--
        if functional_bug_2:
            metric.update(logits, masks)
        else:
            metric.update(logits.argmax(dim=1), masks)
    results = metric.compute()
    results["loss"] = total_loss / n
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--student-id", default="unknown")
    args = p.parse_args()

    cfg = get_config(args.set)
    seed_everything(cfg.seed)
    device = get_device(args.device)
    out_dir = args.out or f"runs/{time.strftime('%Y%m%d-%H%M%S')}"
    append_ledger("train_start", out=out_dir, student_id=args.student_id)

    train_loader, val_loader = build_loaders(cfg)
    model = build_model(cfg).to(device)
    n_params = count_params(model)
    print(f"Image size {cfg.image_size, cfg.image_size}")
    macs = count_macs(model, (3, cfg.image_size, cfg.image_size))
    print(f"device={device}  params={n_params / 1e6:.3f}M  MACs={macs / 1e9:.3f}G  "
          f"train={len(train_loader.dataset)}  val={len(val_loader.dataset)}")

    logger = RunLogger(out_dir, {
        "student_id": args.student_id,
        "device": str(device),
        "threads": torch.get_num_threads(),
        "params": n_params,
        "macs": macs,
        "config": asdict(cfg),
    })

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_miou, best_state, best_epoch = -1.0, None, -1
    # Performance BUG 8
    if performance_bug_8:
        model.train()
    for epoch in range(cfg.epochs):
        if performance_bug_8 is False:
            model.train()
        t0 = time.time()
        running_loss, seen = 0.0, 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            loss = criterion(model(images), masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # Performance BUG 3 -> This step is meant to unfold EPOCH-wise and only after train&validation passess occured;
            if performance_bug_3:
                scheduler.step()
            running_loss += loss.item() * images.size(0)
            seen += images.size(0)
        lr = optimizer.param_groups[0]["lr"]
        train_time = time.time() - t0

        t1 = time.time()
        val = validate(model, val_loader, criterion, device, cfg.num_classes)
        val_time = time.time() - t1

        if val["miou"] > best_miou:
            best_miou, best_epoch = val["miou"], epoch
            # Performance BUG 2 -> overwrites of best model parameter happens at memory address level due to lazy saving
            if performance_bug_2:
                best_state = model.state_dict()
            else:
                best_state = copy.deepcopy(model.state_dict())

        if performance_bug_3 is False:
            scheduler.step()

        train_loss = running_loss / seen
        logger.log({
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_miou": val["miou"],
            "val_iou_pet": val["iou_pet"],
            "val_iou_background": val["iou_background"],
            "val_iou_border": val["iou_border"],
            "train_time_s": train_time,
            "val_time_s": val_time,
            "peak_mem_mb": peak_memory_mb(),
        })
        print(f"epoch {epoch:3d} | lr {lr:.2e} | train loss {train_loss:.4f} | val loss {val['loss']:.4f} | "
              f"mIoU {val['miou']:.4f} (pet {val['iou_pet']:.3f} bg {val['iou_background']:.3f} "
              f"border {val['iou_border']:.3f}) | {train_time:.0f}s + {val_time:.0f}s")

    torch.save({"config": asdict(cfg), "model_state": best_state, "epoch": best_epoch}, f"{out_dir}/best.pt")
    append_ledger("train_end", out=out_dir, epochs=cfg.epochs, best_val_miou=round(best_miou, 4), best_epoch=best_epoch)
    print(f"best val mIoU {best_miou:.4f} at epoch {best_epoch}; checkpoint saved to {out_dir}/best.pt")


if __name__ == "__main__":
    main()