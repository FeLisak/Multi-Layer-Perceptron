import numpy as np
from .activations import relu, softmax
from .losses import cross_entropy


class MLP:

    def __init__(self, layer_sizes, seed=42):
        self.layer_sizes = layer_sizes
        self.n_layers = len(layer_sizes) - 1
        self.params = {}
        self.cache = {}

        rng = np.random.default_rng(seed)
        for l in range(1, len(layer_sizes)):
            fan_in = layer_sizes[l - 1]
            # He initialization: keeps gradient variance stable across layers with ReLU
            self.params[f"W{l}"] = rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, layer_sizes[l]))
            self.params[f"b{l}"] = np.zeros((1, layer_sizes[l]))

    def forward(self, X):
        self.cache["a0"] = X
        a = X
        for l in range(1, self.n_layers + 1):
            z = a @ self.params[f"W{l}"] + self.params[f"b{l}"]
            self.cache[f"z{l}"] = z
            a = softmax(z) if l == self.n_layers else relu(z)
            self.cache[f"a{l}"] = a
        return a

    def compute_loss(self, y_hat, y):
        return cross_entropy(y_hat, y)

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X, y_labels):
        return float(np.mean(self.predict(X) == y_labels))
