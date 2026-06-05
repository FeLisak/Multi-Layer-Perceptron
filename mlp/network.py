import numpy as np
from .activations import relu, relu_grad, softmax
from .losses import cross_entropy, cross_entropy_softmax_grad


class MLP:

    def __init__(self, layer_sizes, seed=42):
        self.layer_sizes = layer_sizes
        self.n_layers = len(layer_sizes) - 1
        self.params = {}
        self.cache = {}

        rng = np.random.default_rng(seed)
        for l in range(1, len(layer_sizes)):
            fan_in = layer_sizes[l - 1]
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

    def backward(self, y):
        grads = {}
        delta = cross_entropy_softmax_grad(self.cache[f"a{self.n_layers}"], y)

        for l in range(self.n_layers, 0, -1):
            a_prev = self.cache[f"a{l - 1}"]
            W = self.params[f"W{l}"]

            # sum over batch — not normalized by N yet
            grads[f"W{l}"] = a_prev.T @ delta
            grads[f"b{l}"] = np.sum(delta, axis=0, keepdims=True)

            if l > 1:
                delta = (delta @ W.T) * relu_grad(self.cache[f"z{l - 1}"])

        return grads

    def compute_loss(self, y_hat, y):
        return cross_entropy(y_hat, y)

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X, y_labels):
        return float(np.mean(self.predict(X) == y_labels))
