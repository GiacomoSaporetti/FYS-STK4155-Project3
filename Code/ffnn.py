import time

from torch.utils.data import DataLoader

from dataset import as_arrays
from scratch_classifier import ScratchClassifier


# A DataLoader (as in cnn.py) or a dataset / Subset -> flattened pixels [N, 784] and labels [N]
def _arrays(data):
    return as_arrays(data.dataset if isinstance(data, DataLoader) else data)


# Our own ScratchClassifier (Project 2) with the interface of cnn.CNN: evaluate, predict_probability -> (P, Y),
# n_params, train_time. So grid_search, seed_results and the final report work unchanged.
class FFNN:
    def __init__(self, hidden_layers, activation, learning_rate, l2, epochs, patience=None, seed=0):
        self.net = ScratchClassifier(hidden_layers, activation, seed=seed)
        self.n_params = sum(W.size + b.size for W, b in zip(self.net.weights, self.net.biases))
        self.learning_rate, self.l2, self.epochs, self.patience = learning_rate, l2, epochs, patience
        self.train_time = None  # seconds, set by fit()

    # Trains for at most `epochs` epochs, with early stopping on the validation loss: the best epoch is the model
    def fit(self, train_set, val_set):
        X, y = _arrays(train_set)
        Xv, yv = _arrays(val_set)
        t0 = time.time()
        self.net.fit(X, y, Xv, yv, optimizer="adam", learning_rate=self.learning_rate, epochs=self.epochs, batch_size=128, l2=self.l2, patience=self.patience, verbose=False)
        self.train_time = time.time() - t0

    # Softmax probabilities [N, 10] and true labels [N], in the order of the dataset
    def predict_probability(self, data):
        X, y = _arrays(data)
        return self.net.predict_probability(X), y

    def evaluate(self, data):
        P, y = self.predict_probability(data)
        return self.net.cross_entropy(P, y), self.net.accuracy(P, y)


# Train one configuration: cfg = {"arch": name in archs, "lr": ..., "l2": ...}
# Returns (row of metrics, trained FFNN), the signature expected by tuning.grid_search.
# Same arguments as cnn.run_cnn
def run_ffnn(cfg, archs, train_set, val_set, max_epochs, patience=None, seed=0):
    m = FFNN(**archs[cfg["arch"]], learning_rate=cfg["lr"], l2=cfg["l2"], epochs=max_epochs, patience=patience, seed=seed)
    m.fit(train_set, val_set)
    val_loss, val_acc = m.evaluate(val_set)
    row = {**cfg, "val_acc": val_acc, "val_loss": val_loss, "n_params": m.n_params, "time_s": m.train_time}
    return row, m