"""Train EuroSATNet (model.py) with the final recipe and save the checkpoint.

    python train.py [DATA_DIR]

Recipe chosen on the validation set: mirrored-pad random crop, flips, rotations,
colour jitter, MixUp/CutMix, label smoothing, weight EMA, AdamW with weight decay 0.05.
"""
import json
import os
import random
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic GPU maths

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from model import EuroSATNet

SEED, IMG_SIZE, BATCH_SIZE, EPOCHS, LR = 42, 64, 64, 40, 3e-3
DATA_DIR = "/kaggle/input/datasets/apollo2506/eurosat-dataset"
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]


def find_image_root(start):
    for root, dirs, _ in os.walk(start):
        if set(CLASSES) <= set(dirs) and any(
                f.lower().endswith(".jpg") for f in os.listdir(os.path.join(root, CLASSES[0]))):
            return root
    raise SystemExit(f"EuroSAT RGB not found. Expected {os.path.abspath(start)}/<ClassName>/*.jpg")


def build_split(root, seed=SEED):
    """Stratified 80/10/10 lists of (relative_path, label)."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for label, name in enumerate(CLASSES):
        files = sorted(f for f in os.listdir(os.path.join(root, name)) if f.lower().endswith(".jpg"))
        items = [(f"{name}/{files[i]}", label) for i in rng.permutation(len(files))]
        a, b = round(0.8 * len(items)), round(0.9 * len(items))
        train += items[:a]
        val += items[a:b]
        test += items[b:]
    return train, val, test


def load_images(items, root):
    """Decode once into memory: (N, 64, 64, 3) uint8."""
    images = []
    for path, _ in items:
        with Image.open(os.path.join(root, path)) as im:
            images.append(np.array(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)))
    return np.stack(images)


def augment(img):
    """Random shift (crop from the mirrored border), flips, rotation, colour jitter."""
    top, left = np.random.randint(img.shape[0] - IMG_SIZE + 1, size=2)
    img = img[top:top + IMG_SIZE, left:left + IMG_SIZE]
    if np.random.rand() < 0.5:
        img = img[:, ::-1]
    if np.random.rand() < 0.5:
        img = img[::-1]
    img = np.rot90(img, np.random.randint(4)).astype(np.float32)
    contrast, brightness = np.random.uniform(0.9, 1.1, size=2)
    m = img.mean()
    return np.clip(((img - m) * contrast + m) * brightness, 0, 255)


class EuroSATDataset(torch.utils.data.Dataset):
    def __init__(self, images, items, mean, std, train=False):
        # The mirrored border lets the crop shift the image without rescaling it.
        self.images = np.pad(images, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect") if train else images
        self.labels = [label for _, label in items]
        self.mean, self.std = np.float32(mean), np.float32(std)
        self.train = train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = augment(self.images[i]) if self.train else self.images[i]
        img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))), self.labels[i]


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def mix_batch(x, y):
    """MixUp or CutMix on half of the batches."""
    if np.random.rand() >= 0.5:
        return x, y, y, 1.0
    order = torch.randperm(len(x), device=x.device)
    if np.random.rand() < 0.5:
        lam = float(np.random.beta(0.2, 0.2))
        return lam * x + (1 - lam) * x[order], y, y[order], lam
    lam = np.random.beta(1.0, 1.0)
    h, w = x.shape[2:]
    ch, cw = int(h * np.sqrt(1 - lam)), int(w * np.sqrt(1 - lam))
    top, left = np.random.randint(h - ch + 1), np.random.randint(w - cw + 1)
    mixed = x.clone()
    mixed[:, :, top:top + ch, left:left + cw] = x[order, :, top:top + ch, left:left + cw]
    return mixed, y, y[order], 1 - ch * cw / (h * w)


@torch.no_grad()
def accuracy(net, loader, device):
    net.eval()
    loss, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = net(x)
        loss += cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        seen += len(y)
    return loss / seen, correct / seen


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = find_image_root(sys.argv[1] if len(sys.argv) > 1 else DATA_DIR)
    splits = build_split(root)
    with open("split.json", "w") as f:
        json.dump(dict(seed=SEED, train=splits[0], val=splits[1], test=splits[2]), f)

    images = [load_images(items, root) for items in splits]
    pixels = images[0].reshape(-1, 3)
    mean = (pixels.mean(0, dtype=np.float64) / 255).tolist()
    std = (pixels.std(0, dtype=np.float64) / 255).tolist()

    train_ds, val_ds, test_ds = (EuroSATDataset(im, it, mean, std, train=i == 0)
                                 for i, (im, it) in enumerate(zip(images, splits)))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                              num_workers=2, worker_init_fn=seed_worker, persistent_workers=True,
                              generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_ds, batch_size=256)
    test_loader = DataLoader(test_ds, batch_size=256)

    model = EuroSATNet(len(CLASSES)).to(device)
    ema = EuroSATNet(len(CLASSES)).to(device)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history, best_val, best_state, step = [], -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, correct, seen = 0.0, 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            y_a, y_b, lam = y, y, 1.0
            if epoch <= int(0.85 * EPOCHS):
                x, y_a, y_b, lam = mix_batch(x, y)
            out = model(x)
            loss = (lam * cross_entropy(out, y_a, label_smoothing=0.05)
                    + (1 - lam) * cross_entropy(out, y_b, label_smoothing=0.05))
            model.zero_grad()
            loss.backward()
            optimizer.step()

            step += 1
            decay = min(0.999, (1 + step) / (10 + step))
            current = model.state_dict()
            with torch.no_grad():
                for key, value in ema.state_dict().items():
                    value.lerp_(current[key], 1 - decay)

            pred = out.argmax(1)
            loss_sum += loss.item() * len(y)
            correct += lam * (pred == y_a).sum().item() + (1 - lam) * (pred == y_b).sum().item()
            seen += len(y)
        scheduler.step()

        val_loss, val_acc = accuracy(ema, val_loader, device)
        history.append(dict(epoch=epoch, train_loss=loss_sum / seen, train_acc=correct / seen,
                            val_loss=val_loss, val_acc=val_acc))
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
        print(f"epoch {epoch:3d}/{EPOCHS}  train acc {correct / seen:.4f}  val acc {val_acc:.4f}")

    ema.load_state_dict(best_state)
    test_acc = accuracy(ema, test_loader, device)[1]
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"state_dict": best_state, "classes": CLASSES, "mean": mean, "std": std,
                "input_size": IMG_SIZE, "width": [32, 64, 128, 128], "dropout": 0.3,
                "test_acc": float(test_acc), "history": history}, "checkpoints/eurosat_cnn.pt")
    print(f"best val accuracy: {best_val:.4f}\ntest accuracy:     {test_acc:.4f}")


if __name__ == "__main__":
    main()
