# Gradient Boosting method Implementation
import os
import time 

import matplotlib.pyplot as plt 
import numpy as np 
from sklearn.metrics import log_loss
from torch.utils.data import DataLoader
from xgboost import XGBClassifier 

from dataset import as_arrays
from evaluation import save_fig


# dataloader for dataset 
def _arrays(data):
    return as_arrays(data.dataset if isinstance(data, DataLoader) else data )

# Best boosting round if early stopping was used 
def best_round(net):
    try:
        return int(net.best_iteration)
    except AttributeError:
        attr = net.get_booster().attr("best_iteration")
        return int(attr) if attr is not None else None

# count Nodes
def count_nodes(net, n_classes=10):
    dump = net.get_booster().get_dump()
    best = best_round(net)
    if best is not None:
        dump = dump[: (best + 1) * n_classes]
    return sum(len(t.splitlines()) for t in dump)

# XGBoost classifier: 

class GB: 
    def __init__(self, max_depth, learning_rate=0.1, colsample=0.3, reg_lambda=1.0, subsample=0.8, max_rounds=500, patience=20, n_classes=10, seed=0):
        self.n_classes = n_classes
        self.net = XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            max_bin = 64,
            max_depth=max_depth,
            learning_rate=learning_rate,
            colsample_bynode=colsample,
            reg_lambda=reg_lambda,
            subsample=subsample,
            n_estimators=max_rounds,
            early_stopping_rounds=patience,
            random_state=seed,
            n_jobs=-1,
        )
        self.n_params = None    # total split + leaf nodes in the active trees
        self.best_round = None  # best boosting round
        self.train_time = None  # in seconds

    # def _active_trees_df(self):
    #     df = self.net.get_booster().trees_to_dataframe()
    #     best = best_round(self.net)
    #     if best is not None:
    #         df = df[df["Tree"] < (best + 1) * self.n_classes]
    #     return df

    # Train for max rounds, and can early stop on validation log-loss 
    def fit(self, train_set, val_set, eval_train=False):
        X, y = _arrays(train_set)
        Xv, yv = _arrays(val_set)
        eval_set = [(X, y), (Xv, yv)] if eval_train else [(Xv, yv)]
        t0 = time.time()
        self.net.fit(X, y, eval_set=eval_set, verbose=False)
        self.train_time = time.time() - t0
        self.best_round = best_round(self.net)
        self.n_params = count_nodes(self.net, self.n_classes)

    # Softmax probabilities 
    def predict_probability(self, data):
        X, y = _arrays(data)
        if self.best_round is not None:
            P = self.net.predict_proba(X, iteration_range=(0, self.best_round + 1))
        else:
            P = self.net.predict_proba(X)
        return P.astype(np.float32), y

    def evaluate(self, data):
        P, y = self.predict_probability(data)
        loss = float(log_loss(y, P, labels=np.arange(self.n_classes)))
        acc = float((P.argmax(1) == y).mean())
        return loss, acc

    def show_learning_curve(self, fname="gb"):
        history = getattr(self, "history", None)
        if history is None:
            try:
                history = self.net.evals_result()
            except Exception as e:
                raise ValueError("No training history found; call fit() before show_learning_curve().") from e

        keys = list(history.keys())
        plt.figure(figsize=(6, 4))
        if len(keys) == 2:
            tr_loss = history[keys[0]]["mlogloss"]
            va_loss = history[keys[1]]["mlogloss"]
            rounds = np.arange(1, len(va_loss) + 1)
            plt.plot(rounds, tr_loss, label="train")
            plt.plot(rounds, va_loss, label="validation")
        else:
            va_loss = history[keys[0]]["mlogloss"]
            rounds = np.arange(1, len(va_loss) + 1)
            plt.plot(rounds, va_loss, label="validation")

        if self.best_round is not None:
            best_r = self.best_round + 1
            plt.axvline(best_r, color="gray", linestyle="--",
                        label=f"best round = {best_r} ({best_r * self.n_classes} trees)")
        plt.xlabel("boosting rounds (×10 trees)")
        plt.ylabel("multiclass log-loss")
        plt.title("Gradient Boosting: log-loss vs. number of trees")
        plt.legend()
        save_fig(f"{fname}_rounds")

    def show_importance(self, names, fname="gb", mode="total_gain"):
        df = self.net.get_booster().trees_to_dataframe()
        if self.best_round is not None:
            df = df[df["Tree"] < (self.best_round + 1) * self.n_classes]
        splits = df[df["Feature"] != "Leaf"].copy()
        splits["pixel"] = splits["Feature"].str[1:].astype(int)
        splits["cls"] = splits["Tree"] % self.n_classes
        agg = "sum" if mode == "total_gain" else "mean" 

        # Figure 1: overall pixel importance across all 10 classes
        overall = np.zeros(784, dtype=np.float32)
        by_pix = splits.groupby("pixel")["Gain"].agg(agg)
        overall[by_pix.index.values] = by_pix.values
        plt.figure(figsize=(5, 4.5))
        plt.imshow(overall.reshape(28, 28), cmap="inferno")
        plt.colorbar(label=f"pixel importance ({mode})")
        plt.title("Gradient Boosting pixel importance (all classes)")
        plt.axis("off")
        save_fig(f"{fname}_importance")

        # Figure 2: per-class pixel importance (10 panels)
        fig, axs = plt.subplots(2, 5, figsize=(11, 4.6))
        for k, ax in enumerate(axs.ravel()):
            imp = np.zeros(784, dtype=np.float32)
            sub = splits[splits["cls"] == k].groupby("pixel")["Gain"].agg(agg)
            imp[sub.index.values] = sub.values
            ax.imshow(imp.reshape(28, 28), cmap="inferno")
            ax.set_title(names[k], fontsize=9)
            ax.axis("off")
        plt.tight_layout()
        save_fig(f"{fname}_class_importance")

    # Train & returns row of matrices & trained GB 
def run_gb(cfg, archs, train_set, val_set, max_epochs, patience=None, seed=0, eval_train= False):
    m = GB(**archs[cfg["arch"]], learning_rate=cfg["lr"], colsample=cfg["colsample"],
           reg_lambda=cfg.get("reg_lambda", 1.0), max_rounds=max_epochs,
           patience=patience, seed=seed)
    m.fit(train_set, val_set, eval_train=eval_train)
    val_loss, val_acc = m.evaluate(val_set)
    n_trees = (m.best_round + 1) * m.n_classes if m.best_round is not None else max_epochs * m.n_classes
    row = {**cfg, "val_acc": val_acc, "val_loss": val_loss,
           "best_round": m.best_round, "n_trees": n_trees,
           "n_params": m.n_params, "time_s": m.train_time}
    return row, m

# saves best XGBoost model 
def save_gb(path):
    def _save(row, m):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        m.net.save_model(path)
    return _save


def load_gb(path, n_classes=10):
    m = GB(max_depth=1, n_classes=n_classes)
    m.net.load_model(path)
    m.best_round = best_round(m.net)
    m.n_params = count_nodes(m.net, n_classes)
    return m


    

    

            
