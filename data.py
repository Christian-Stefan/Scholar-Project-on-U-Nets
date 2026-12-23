import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Boolean flags enabling bug reproduction when set to true 
bug_4:bool = True
bug_5:bool = True
bug_6:bool = True
bug_7:bool = True

def pets_dir(root):
    return os.path.join(root, "oxford-iiit-pet")


def read_split(root, split):
    with open(os.path.join(pets_dir(root), "annotations", f"{split}.txt")) as f:
        return [line.split()[0] for line in f if line.strip() and not line.startswith("#")]


def train_val_split(names, val_every):
    val = names[::val_every]
    train = [name for i, name in enumerate(names) if i % val_every != 0]
    return train, val


def mask_to_tensor(mask):
    mask = torch.from_numpy(np.array(mask, dtype=np.int64)) - 1
    # Performance BUG 4 
    if bug_4:
        mask[mask == 2] = 1
    else: pass
    return mask


class PetsSegmentation(Dataset):
    def __init__(self, root, names, image_size, train):
        self.root = pets_dir(root)
        self.names = names
        self.size = image_size
        self.train = train
        self.jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        img = Image.open(os.path.join(self.root, "images", f"{name}.jpg")).convert("RGB")
        trimap = Image.open(os.path.join(self.root, "annotations", "trimaps", f"{name}.png"))
        mask = Image.fromarray(np.array(trimap, dtype=np.uint8))
        return self.transform(img, mask)

    def transform(self, img, mask):
        s = self.size
        if self.train:
            i, j, h, w = T.RandomResizedCrop.get_params(img, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3))
            img = TF.resized_crop(img, i, j, h, w, [s, s], interpolation=InterpolationMode.BILINEAR, antialias=True)
            # Performance BUG 6
            if bug_6:
                mask = TF.resized_crop(mask, i, j, h, w, [s, s])
            else:
                mask = TF.resized_crop(mask, i, j, h, w, [s, s], interpolation=InterpolationMode.NEAREST_EXACT, antialias=True)
            # Performance BUG 5
            if bug_5:
                if random.random() < 0.5:
                   img = TF.hflip(img)
                if random.random() < 0.5:
                    mask = TF.hflip(mask) 
            else:
                if random.random() < 0.5:
                    img = TF.hflip(img)
                    mask = TF.hflip(mask)
            img = self.jitter(img)
        else:
            img = TF.resize(img, [s, s], interpolation=InterpolationMode.BILINEAR, antialias=True)
            # Performance BUG 6
            if bug_6:
                mask = TF.resize(mask, [s, s])
            else: 
                mask = TF.resize(mask, [s, s], interpolation=InterpolationMode.NEAREST_EXACT, antialias=True)
        img = TF.normalize(TF.to_tensor(img), MEAN, STD)
        return img, mask_to_tensor(mask)


def build_loaders(cfg):
    train_names, val_names = train_val_split(read_split(cfg.data_root, "trainval"), cfg.val_every)
    train_set = PetsSegmentation(cfg.data_root, train_names, cfg.image_size, train=True)
    val_set = PetsSegmentation(cfg.data_root, val_names, cfg.image_size, train=False)
    workers = cfg.num_workers
                                                       # Performance BUG 7 - vvv - 
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle= bug_7 is False, drop_last=True,
                              num_workers=workers, persistent_workers=workers > 0)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=workers, persistent_workers=workers > 0)
    return train_loader, val_loader
