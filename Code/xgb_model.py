"""XGBoost con la stessa interfaccia di CNN/FFNN (evaluate, predict_probability, n_params, train_time)."""
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from sklearn.metrics import log_loss
from torch.utils.data import DataLoader

from dataset import as_arrays
from evaluation import save_fig



DEVICE = "cpu"   # we force cpu for a fair comparison against CNN and FFNN
ARCHS_XGB = {"xgb": {}}   


class XGBNet:
    def __init__(self, depth=6, lr=0.1, reg_lambda=1.0, colsample=0.5,
                 max_rounds=300, patience=5, seed=0, n_jobs=-1):
        self.clf = xgb.XGBClassifier(
            n_estimators=max_rounds, max_depth=int(depth), learning_rate=float(lr),
            reg_lambda=float(reg_lambda), colsample_bytree=colsample,
            tree_method="hist", device=DEVICE, objective="multi:softprob",
            eval_metric="mlogloss", early_stopping_rounds=patience,
            random_state=seed, n_jobs=n_jobs)
        self.train_time = None
        self.n_params = None

    # Setup data
    def _arrays(data):
        return as_arrays(data.dataset if isinstance(data, DataLoader) else data)

    def fit(self, train, val):
        Xt, yt = self._arrays(train)
        Xv, yv = self._arrays(val)
        t0 = time.time()
        self.clf.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)   # early stopping sulla validation fissa
        self.train_time = time.time() - t0
        self.best_round = self.clf.best_iteration + 1
        self.n_params = int(len(self.clf.get_booster()[:self.best_round].trees_to_dataframe()))
        return self

    # same as CNN: (P [N, K], Y [N]) in the dataset order
    def predict_probability(self, data):
        X, y = self._arrays(data)
        return self.clf.predict_proba(X, iteration_range=(0, self.best_round)), y

    # same as CNN: (loss, accuracy)
    def evaluate(self, data):
        P, y = self.predict_probability(data)
        return float(log_loss(y, P, labels=np.arange(P.shape[1]))), float((P.argmax(1) == y).mean())

    def pixel_importance(self):
        return self.clf.get_booster().get_score(importance_type="gain")  


# Structured as 'run_cnn': (cfg, archs, train, val, max_epochs, patience, seed) -> (row, model)
# cfg = {"depth": ..., "lr": ..., "reg_lambda": ...}
def run_xgb(cfg, archs, train_set, val_set, max_epochs=300, patience=5, seed=0):
    m = XGBNet(depth=cfg["depth"], lr=cfg["lr"], reg_lambda=cfg.get("reg_lambda", 1.0),
               colsample=cfg.get("colsample", 0.5),
               max_rounds=max_epochs, patience=patience, seed=seed).fit(train_set, val_set)
    val_loss, val_acc = m.evaluate(val_set)
    row = {**cfg, "val_acc": val_acc, "val_loss": val_loss, "best_round": m.best_round,
           "n_params": m.n_params, "time_s": m.train_time}
    return row, m


# Gain of each pixel.
def plot_pixel_importance(model, tag="xgb"):
    imp = np.zeros(784)
    for k, v in model.pixel_importance().items():
        imp[int(k[1:])] = v
    imp /= imp.sum()
    plt.figure(figsize=(5, 4.5))
    plt.imshow(imp.reshape(28, 28), cmap="viridis")
    plt.colorbar(label="relative gain"); plt.axis("off")
    plt.title(f"Pixel importance ({tag})")
    save_fig(f"{tag}_pixel_importance")
    return imp.reshape(28, 28)