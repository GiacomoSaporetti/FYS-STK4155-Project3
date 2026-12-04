import copy, random, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import json, os

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score, roc_curve

from evaluation import save_fig


# CNN class made with Pytorch 
class Net(nn.Module):
    def __init__(self, conv_layers: list[dict], fc_layers: list[int],
                 in_shape=(1, 28, 28), n_classes=10):
        super().__init__()
        self.n_classes = n_classes
        self.criterion = nn.CrossEntropyLoss()
        layers, c = [], in_shape[0]

        # Convolutional section of the network

        # 'conv_layers' should be a list of dicts in the form {"out": 8, "k": 5, "pool": 2, "stride": 1, "pad": 0, ...}
        for cfg in conv_layers:
            layers += [nn.Conv2d(c, cfg["out"], cfg["k"],
                                 stride=cfg.get("stride", 1),
                                 padding=cfg.get("pad", 0)),
                       nn.ReLU()]

            if cfg.get("pool"):
                layers.append(nn.MaxPool2d(cfg["pool"]))

            # Update last layer output channel size
            c = cfg["out"]

        self.features = nn.Sequential(*layers)

        with torch.no_grad():
            # Get the number of elements that are going to be the input to the first fully connected layer
            n = self.features(torch.zeros(1, *in_shape)).numel()

        # Fully connected section of the network

        head, d = [nn.Flatten()], n

        # 'fc_layers' should be a list in the form [layer1_nodes, layer2_nodes, ...]
        for h in fc_layers:
            head += [nn.Linear(d, h), nn.ReLU()]
            d = h
        head.append(nn.Linear(d, n_classes))  # no ReLU/softmax on the logits
        self.head = nn.Sequential(*head)

    # Returns raw logits
    def forward(self, x):
        return self.head(self.features(x))

    # y: class indices, torch.long, shape [N] (NOT one-hot)
    def loss(self, x, y):
        return self.criterion(self(x), y)

    # Predicted class indices, or one-hot encoded if requested
    def predict(self, x, one_hot=False):
        with torch.no_grad():
            self.eval()
            pred = self(x).argmax(dim=1)
            return F.one_hot(pred, self.n_classes) if one_hot else pred

    # Learned filters of the first convolutional layer, and the feature maps they produce (after ReLU)
    # on some images of a dataset. data: dataset (e.g. test), idx: indices of the images,
    # names: class names. Two figures: the filters (red = positive weights, blue = negative) and the feature maps
    def show_filters(self, data, idx, names, fname="cnn"):
        self.eval()
        W = self.features[0].weight.detach().cpu().numpy()[:, 0]   # [n_filters, k, k] (one input channel)
        n, v = len(W), np.abs(W).max()

        # Figure 1: the filters (white = 0)
        cols = 8
        rows = int(np.ceil(n / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(cols, 1.1 * rows), squeeze=False)
        for ax in axs.ravel():
            ax.axis("off")
        for ax, w in zip(axs.ravel(), W):
            ax.imshow(w, cmap="bwr", vmin=-v, vmax=v)
        save_fig(f"{fname}_filters")

        # Figure 2: for each image, the original (left) and the output of the first convolution + ReLU
        # for each filter a bright pixel means that the filter found its pattern there
        images = torch.stack([data[i][0] for i in idx]).to(next(self.parameters()).device)
        with torch.no_grad():
            maps = self.features[:2](images).cpu().numpy()          # [n_images, n_filters, H, W]
        fig, axs = plt.subplots(len(idx), n + 1, figsize=(0.75 * (n + 1), 1.0 * len(idx)), squeeze=False)
        for ax in axs.ravel():
            ax.axis("off")
        for r, i in enumerate(idx):
            axs[r, 0].imshow(images[r, 0].cpu().numpy(), cmap="gray")
            axs[r, 0].set_title(names[data[i][1]], fontsize=7)
            for c in range(n):
                axs[r, c + 1].imshow(maps[r, c], cmap="gray")
        save_fig(f"{fname}_maps")


def set_seed(seed=0):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# Class for training and validation of each CNN
class CNN:
    def __init__(self, conv_layers, fc_layers, learning_rate=1e-3, optimizer="adam", weight_decay=0.0, max_epochs=100, patience=5, seed=0):
        set_seed(seed)  # before building Net, so the init is reproducible
        self.max_epochs, self.patience = max_epochs, patience
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = Net(conv_layers, fc_layers).to(self.device)
        opts = {"adam": optim.Adam, "sgd": optim.SGD, "adamw": optim.AdamW}
        self.opt = opts[optimizer](self.net.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self.train_time = None  # seconds, set by fit()


    def fit(self, train_loader, val_loader):
        history, best, best_state, bad = [], float("inf"), None, 0
        t0 = time.time()
        
        for epoch in range(self.max_epochs):
            self.net.train()
            total = 0.0
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                self.opt.zero_grad()
                loss = self.net.loss(x, y)
                loss.backward()
                self.opt.step()
                total += loss.item() * len(x)
            val_loss, val_acc = self.evaluate(val_loader)

            # Update history
            history.append({"epoch": epoch,
                            "train_loss": total / len(train_loader.dataset),
                            "val_loss": val_loss, "val_acc": val_acc})

            # Early stop in case of increasing validation loss
            if val_loss < best:
                best, bad = val_loss, 0
                # Save best model
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break

        # Restore best model (in case of early stop)
        self.net.load_state_dict(best_state)  
        self.train_time = time.time() - t0
        return history


    def evaluate(self, loader):
        with torch.no_grad():
            self.net.eval()
            loss = correct = 0
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.net(x)
                loss += self.net.criterion(logits, y).item() * len(x)
                correct += (logits.argmax(1) == y).sum().item()
            n = len(loader.dataset)
        return loss / n, correct / n


    # Softmax probabilities [N, n_classes] and true labels [N], in loader order
    # (use a loader with shuffle=False if the order has to match the dataset)
    def predict_probability(self, loader):
        self.net.eval()
        P, Y = [], []
        with torch.no_grad():
            for x, y in loader:
                P.append(torch.softmax(self.net(x.to(self.device)), 1).cpu())
                Y.append(y)
        return torch.cat(P).numpy(), torch.cat(Y).numpy()

    def show_filters(self):
        self.net.show_filters()


# Train one configuration: cfg = {"arch": name in archs, "lr": ..., "wd": ...}
# Returns (row of metrics, trained CNN), the signature expected by tuning.grid_search
# Fresh loaders every run: the shuffle generator is re-seeded, so runs are comparable
def run_cnn(cfg, archs, train_set, val_set, max_epochs, patience, seed=0, batch_size=128):
    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=g)
    va = DataLoader(val_set, batch_size=512)
    m = CNN(**archs[cfg["arch"]], learning_rate=cfg["lr"], weight_decay=cfg["wd"], max_epochs=max_epochs, patience=patience, seed=seed)
    hist = m.fit(tr, va)
    best = min(hist, key=lambda h: h["val_loss"])
    row = {**cfg, "val_acc": best["val_acc"], "val_loss": best["val_loss"],
           "best_epoch": best["epoch"], "epochs_run": len(hist),
           "n_params": m.n_params, "time_s": m.train_time}
    return row, m


# Returns a callback (row, model) that stores the weights together with their config
def save_cnn(path):
    def _save(row, m):
        row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}  # numpy -> python
        torch.save({"row": row, "state": m.net.state_dict()}, path)
    return _save


# Rebuild a Net from a checkpoint written by save_cnn 
def load_net(path, archs):
    ck = torch.load(path)
    row = ck.get("row", ck.get("cfg"))
    net = Net(**archs[row["arch"]])
    net.load_state_dict(ck["state"])
    return net



# For the final models
# Train the same configuration with different seeds, and stores (validation accuracy, test probabilities, n_params, train time)
# in data/<tag>_seed<s>.npz together with the identity of the run (cfg, arch, epochs, patience). 
# If the file exists and the identity is unchanged nothing is retrained. 
# Returns one dict per seed: the input of evaluation.final_report.
# tag: name of the method ("cnn", "ffnn"), used in the names of the files
# run_fn: function that trains one configuration (run_cnn, ffnn.run_ffnn); patience is not used by the FFNN
def seed_results(tag, cfg, archs, train_set, val_set, test_set, seeds, max_epochs, patience=None, run_fn=run_cnn, cache_dir="data"):
    os.makedirs(cache_dir, exist_ok=True)
    val_loader = DataLoader(val_set, batch_size=512)
    test_loader = DataLoader(test_set, batch_size=512)   # shuffle=False: same order as the dataset
    key = json.dumps({"cfg": cfg, "arch": archs[cfg["arch"]], "epochs": max_epochs, "patience": patience},
                     sort_keys=True, default=str)
    results = []
    for s in seeds:
        path = f"{cache_dir}/{tag}_seed{s}.npz"
        if os.path.exists(path):
            with np.load(path) as z:
                if str(z["key"]) == key:
                    results.append({k: z[k].item() if z[k].ndim == 0 else z[k]
                                    for k in ("val_acc", "P", "Y", "n_params", "train_time")})
                    print(f"[{tag}] seed {s}: loaded from {path}")
                    continue
            print(f"[{tag}] seed {s}: {path} is from a different configuration, retraining")
        _, m = run_fn(cfg, archs, train_set, val_set, max_epochs, patience, seed=s)
        val_acc = m.evaluate(val_loader)[1]
        P, Y = m.predict_probability(test_loader)               # test set: only here, once per seed
        np.savez(path, key=key, val_acc=val_acc, P=P, Y=Y, n_params=m.n_params, train_time=m.train_time)
        results.append({"val_acc": float(val_acc), "P": P, "Y": Y,
                        "n_params": int(m.n_params), "train_time": float(m.train_time)})
        print(f"[{tag}] seed {s}: trained, val acc {val_acc:.4f}")
    return results

