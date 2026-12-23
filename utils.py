import random
import sys

import numpy as np
import torch
from torch import nn

torch.backends.nnpack.set_flags(False)

CLASS_NAMES = ("pet", "background", "border")

performance_bug_2:bool = True

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Performance BUG 9
    # torch.set_num_threads(1)


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SegmentationMetric:
    def __init__(self, num_classes):
        self.k = num_classes
        self.confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def update(self, pred, target):
        idx = self.k * target.reshape(-1).cpu() + pred.reshape(-1).cpu()
        self.confusion += torch.bincount(idx, minlength=self.k**2).reshape(self.k, self.k)

    def compute(self):
        cm = self.confusion.double()
        inter = cm.diag()# Development Bug 2 -vvv- 
        if performance_bug_2:
            union = cm.sum(0) + cm.sum(1)
        else:
            union = cm.sum(0) + cm.sum(1) - inter 
        iou = inter / union.clamp(min=1)
        out = {"miou": iou.mean().item(), "pixel_acc": (inter.sum() / cm.sum().clamp(min=1)).item()}
        for name, value in zip(CLASS_NAMES, iou.tolist()):
            out[f"iou_{name}"] = value
        return out


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_macs(model, input_size):
    macs = 0
    def hook(module, inputs, output):
        nonlocal macs
        if isinstance(module, nn.Linear):
            macs += output.numel() // output.shape[0] * module.in_features
            return
        kernel = module.weight.shape[2] * module.weight.shape[3]
        if isinstance(module, nn.ConvTranspose2d):
            macs += inputs[0].numel() // inputs[0].shape[0] * kernel * module.out_channels // module.groups
        else:
            macs += output.numel() // output.shape[0] * module.in_channels // module.groups * kernel

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear))]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_size, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return int(macs)


def peak_memory_mb():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 1024**2
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024**2 if sys.platform == "darwin" else peak / 1024
