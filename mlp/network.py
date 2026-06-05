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
        N = y.shape[0]
        grads = {}
        delta = cross_entropy_softmax_grad(self.cache[f"a{self.n_layers}"], y)

        for l in range(self.n_layers, 0, -1):
            a_prev = self.cache[f"a{l - 1}"]
            W = self.params[f"W{l}"]

            grads[f"W{l}"] = a_prev.T @ delta / N
            grads[f"b{l}"] = np.sum(delta, axis=0, keepdims=True) / N

            if l > 1:
                delta = (delta @ W.T) * relu_grad(self.cache[f"z{l - 1}"])

        return grads

    def compute_loss(self, y_hat, y):
        return cross_entropy(y_hat, y)

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X, y_labels):
        return float(np.mean(self.predict(X) == y_labels))


def gradient_check(model, X_sample, y_sample, eps=1e-5, param_key="W1", max_checks=25):
    model.forward(X_sample)
    grads_analytical = model.backward(y_sample)

    param = model.params[param_key]
    grad_ana = grads_analytical[param_key]
    diffs = []

    for count, idx in enumerate(np.ndindex(*param.shape)):
        if count >= max_checks:
            break

        original = param[idx]

        param[idx] = original + eps
        loss_plus = model.compute_loss(model.forward(X_sample), y_sample)

        param[idx] = original - eps
        loss_minus = model.compute_loss(model.forward(X_sample), y_sample)

        param[idx] = original

        grad_num = (loss_plus - loss_minus) / (2 * eps)
        rel_diff = abs(grad_num - grad_ana[idx]) / (abs(grad_num) + abs(grad_ana[idx]) + 1e-12)
        diffs.append(rel_diff)

    return float(np.max(diffs))
