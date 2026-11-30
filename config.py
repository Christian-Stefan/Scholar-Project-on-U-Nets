from dataclasses import dataclass, fields

@dataclass
class Config:
    data_root: str = "data"
    image_size: int = 64
    val_every: int = 10
    num_classes: int = 3
    num_workers: int = 2
    base_width: int = 8
    depth: int = 3
    dropout: float = 0.1
    epochs: int = 10
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0


def get_config(overrides=()):
    cfg = Config()
    names = {f.name for f in fields(Config)}
    for pair in overrides:
        key, value = pair.split("=", 1)
        if key not in names:
            raise KeyError(f"unknown config key '{key}'")
        setattr(cfg, key, type(getattr(cfg, key))(value))
    return cfg
