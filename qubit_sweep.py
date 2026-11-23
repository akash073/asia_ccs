"""
Qubit-count selection for a hybrid CNN + variational quantum circuit.

For every dataset, qubit count n and seed, this trains:
  - "quantum"   : SimpleCNN features -> Linear(128, n) -> n-qubit circuit -> Linear(n, C)
  - "classical" : SimpleCNN features -> Linear(128, n) -> classical n-unit layer -> Linear(n, C)
  - "reference" : your original SimpleCNN (once per seed, no n)

The best qubit count is chosen on the VALIDATION set (mean over seeds).
Test accuracy is reported for every run but never used for selection.

Usage (defaults shown):
    DATASETS=MNIST,FashionMNIST,KMNIST,CIFAR10 QUBITS=2,4,6,8,10 SEEDS=42,43,44 \
    TRAIN_EPOCHS=10 python qubit_sweep.py

Quick smoke test:
    DATASETS=MNIST QUBITS=2,4 SEEDS=42 TRAIN_EPOCHS=1 TRAIN_MAX_SAMPLES=2000 python qubit_sweep.py
"""

import copy
import os
import time
from pathlib import Path

import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

# ============================================================
# CONFIGURATION
# ============================================================

def env_list(name, default, cast=str):
    return [cast(x.strip()) for x in os.getenv(name, default).split(",") if x.strip()]

DATASETS = env_list("DATASETS", "MNIST,FashionMNIST,KMNIST,CIFAR10")
QUBITS = env_list("QUBITS", "2,4,6,8,10", int)
SEEDS = env_list("SEEDS", "42,43,44", int)
EPOCHS = int(os.getenv("TRAIN_EPOCHS", "10"))
BATCH_SIZE = int(os.getenv("TRAIN_BATCH_SIZE", "128"))
LR = float(os.getenv("TRAIN_LR", "0.001"))
N_LAYERS = int(os.getenv("N_Q_LAYERS", "4"))
TRAIN_MAX_SAMPLES = int(os.getenv("TRAIN_MAX_SAMPLES", "0"))  # 0 = full training set
VAL_FRACTION = 0.10
SPLIT_SEED = 42  # fixed: every model and seed sees the same train/val split
DATA_ROOT = Path(os.getenv("DATA_ROOT", "./data"))
OUT_DIR = Path(os.getenv("OUT_DIR", "./qubit_sweep"))
DEVICE = torch.device("cpu")

DATASET_CONFIGS = {
    "MNIST": {"cls": datasets.MNIST, "mean": (0.1307,), "std": (0.3081,),
              "channels": 1, "image_size": 28, "num_classes": 10},
    "FashionMNIST": {"cls": datasets.FashionMNIST, "mean": (0.2860,), "std": (0.3530,),
                     "channels": 1, "image_size": 28, "num_classes": 10},
    "KMNIST": {"cls": datasets.KMNIST, "mean": (0.1918,), "std": (0.3483,),
               "channels": 1, "image_size": 28, "num_classes": 10},
    "CIFAR10": {"cls": datasets.CIFAR10, "mean": (0.4914, 0.4822, 0.4465),
                "std": (0.2470, 0.2435, 0.2616),
                "channels": 3, "image_size": 32, "num_classes": 10},
}

# ============================================================
# MODELS
# ============================================================

class CNNFeatures(nn.Module):
    """Your SimpleCNN up to fc1 (outputs 128 features)."""
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.adapt_pool = nn.AdaptiveAvgPool2d((5, 5))
        self.fc1 = nn.Linear(64 * 5 * 5, 128)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(self.adapt_pool(x), 1)
        return F.relu(self.fc1(x))


def make_quantum_layer(n_qubits, n_layers):
    """Same circuit as your quantum scripts: RY+RZ encoding, Rot layers, CNOT ring.
    Batched via parameter broadcasting, so a whole batch is simulated at once."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        for q in range(n_qubits):
            qml.RY(inputs[..., q], wires=q)
            qml.RZ(inputs[..., q], wires=q)
        for layer in range(n_layers):
            for q in range(n_qubits):
                qml.Rot(weights[layer, q, 0], weights[layer, q, 1], weights[layer, q, 2], wires=q)
            if n_qubits > 1:
                for q in range(n_qubits):
                    qml.CNOT(wires=[q, (q + 1) % n_qubits])
        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    return qml.qnn.TorchLayer(
        circuit,
        {"weights": (n_layers, n_qubits, 3)},
        init_method=lambda t: nn.init.normal_(t, std=0.01),
    )


class HybridCNN(nn.Module):
    def __init__(self, in_channels, num_classes, n, head):
        super().__init__()
        self.head_type = head
        self.features = CNNFeatures(in_channels)
        self.to_n = nn.Linear(128, n)
        if head == "quantum":
            self.middle = make_quantum_layer(n, N_LAYERS)          # 12n parameters
        elif head == "classical":
            self.middle = nn.Sequential(nn.Linear(n, n), nn.Tanh())  # n^2 + n parameters
        else:
            raise ValueError(head)
        self.classifier = nn.Linear(n, num_classes)

    def forward(self, x):
        z = self.to_n(self.features(x))
        if self.head_type == "quantum":
            z = self.middle(torch.tanh(z) * torch.pi).float()      # outputs in [-1, 1]
        else:
            z = self.middle(torch.tanh(z))                         # outputs in [-1, 1]
        return self.classifier(z)


class ReferenceCNN(nn.Module):
    """Your original SimpleCNN."""
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.features = CNNFeatures(in_channels)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.fc2(self.features(x))


def head_params(model):
    if isinstance(model, ReferenceCNN):
        return sum(p.numel() for p in model.fc2.parameters())
    return sum(p.numel() for m in (model.to_n, model.middle, model.classifier)
               for p in m.parameters())

# ============================================================
# DATA
# ============================================================

def make_loaders(name):
    cfg = DATASET_CONFIGS[name]
    tf = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(cfg["mean"], cfg["std"]),
    ])
    full = cfg["cls"](root=str(DATA_ROOT), train=True, download=True, transform=tf)
    test = cfg["cls"](root=str(DATA_ROOT), train=False, download=True, transform=tf)
    if 0 < TRAIN_MAX_SAMPLES < len(full):
        idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(SPLIT_SEED))
        full = Subset(full, idx[:TRAIN_MAX_SAMPLES].tolist())
    n_val = max(1, int(VAL_FRACTION * len(full)))
    train, val = random_split(full, [len(full) - n_val, n_val],
                              generator=torch.Generator().manual_seed(SPLIT_SEED))
    return train, val, test


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred += model(x.to(DEVICE)).argmax(1).tolist()
        y_true += y.tolist()
    acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return acc, f1

# ============================================================
# TRAINING
# ============================================================

def train_one(model, train_set, val_set, seed):
    torch.manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_set, batch_size=256)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best_acc, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x.to(DEVICE)), y.to(DEVICE))
            loss.backward()
            opt.step()
        val_acc, _ = evaluate(model, val_loader)
        print(f"    epoch {epoch}/{EPOCHS}  val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_state, best_epoch = val_acc, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    return best_acc, best_epoch

# ============================================================
# MAIN
# ============================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "checkpoints").mkdir(exist_ok=True)
    results_path = OUT_DIR / "sweep_results.csv"
    done = set()
    if results_path.exists():
        prev = pd.read_csv(results_path)
        done = set(zip(prev.dataset, prev.head, prev.n_qubits, prev.seed))

    for name in DATASETS:
        if name not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset {name}; choose from {list(DATASET_CONFIGS)}")
        cfg = DATASET_CONFIGS[name]
        train_set, val_set, test_set = make_loaders(name)
        test_loader = DataLoader(test_set, batch_size=256)
        print(f"\n=== {name}: train={len(train_set)} val={len(val_set)} test={len(test_set)} ===")

        runs = [("reference", 0, s) for s in SEEDS]
        runs += [(h, n, s) for n in QUBITS for h in ("quantum", "classical") for s in SEEDS]

        for head, n, seed in runs:
            if (name, head, n, seed) in done:
                continue
            torch.manual_seed(seed)
            if head == "reference":
                model = ReferenceCNN(cfg["channels"], cfg["num_classes"])
            else:
                model = HybridCNN(cfg["channels"], cfg["num_classes"], n, head)
            model.to(DEVICE)
            print(f"\n[{name}] head={head} n={n} seed={seed}")
            t0 = time.perf_counter()
            val_acc, best_epoch = train_one(model, train_set, val_set, seed)
            train_time = time.perf_counter() - t0
            test_acc, test_f1 = evaluate(model, test_loader)
            torch.save(model.state_dict(),
                       OUT_DIR / "checkpoints" / f"{name.lower()}_{head}_q{n}_s{seed}.pth")
            row = {
                "dataset": name, "head": head, "n_qubits": n, "seed": seed,
                "n_layers": N_LAYERS if head == "quantum" else None,
                "params_total": sum(p.numel() for p in model.parameters()),
                "params_head": head_params(model),
                "best_epoch": best_epoch, "val_acc": val_acc,
                "test_acc": test_acc, "test_f1_weighted": test_f1,
                "train_time_sec": round(train_time, 1), "epochs": EPOCHS,
            }
            pd.DataFrame([row]).to_csv(results_path, mode="a",
                                       header=not results_path.exists(), index=False)
            print(f"  -> val={val_acc:.4f} test={test_acc:.4f} ({train_time:.0f}s)")

    summarize(results_path)


def summarize(results_path):
    df = pd.read_csv(results_path)
    summary = (df.groupby(["dataset", "head", "n_qubits"])
                 .agg(val_mean=("val_acc", "mean"), val_std=("val_acc", "std"),
                      test_mean=("test_acc", "mean"), test_std=("test_acc", "std"),
                      params_head=("params_head", "first"), runs=("seed", "count"))
                 .reset_index())
    summary.to_csv(results_path.with_name("sweep_summary.csv"), index=False)

    print("\n" + "=" * 72 + "\nQUBIT SELECTION (validation set only)\n" + "=" * 72)
    picks = []
    for (ds, head), g in summary[summary.head != "reference"].groupby(["dataset", "head"]):
        best = g.loc[g.val_mean.idxmax()]
        # Parsimonious pick: smallest n within one std of the best validation mean.
        threshold = best.val_mean - (best.val_std if pd.notna(best.val_std) else 0.0)
        smallest = g[g.val_mean >= threshold].sort_values("n_qubits").iloc[0]
        picks.append({"dataset": ds, "head": head,
                      "best_n": int(best.n_qubits), "best_val": best.val_mean,
                      "parsimonious_n": int(smallest.n_qubits),
                      "test_at_parsimonious_n": smallest.test_mean,
                      "test_std": smallest.test_std})
    picks = pd.DataFrame(picks)
    picks.to_csv(results_path.with_name("qubit_selection.csv"), index=False)
    print(picks.to_string(index=False))

    ref = summary[summary.head == "reference"][["dataset", "test_mean", "test_std"]]
    if not ref.empty:
        print("\nReference SimpleCNN (test):")
        print(ref.to_string(index=False))


if __name__ == "__main__":
    main()
