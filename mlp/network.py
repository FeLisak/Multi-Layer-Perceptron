import numpy as np
from .activations import relu, relu_grad, softmax
from .losses import cross_entropy, cross_entropy_softmax_grad


# MLP com número arbitrário de camadas, implementado com NumPy puro
class MLP:

    # layer_sizes: ex. [784, 256, 128, 10] → entrada, 2 camadas ocultas, saída
    def __init__(self, layer_sizes, seed=42):
        self.layer_sizes = layer_sizes
        self.n_layers = len(layer_sizes) - 1
        self.params = {}
        self.cache = {}

        rng = np.random.default_rng(seed)
        for l in range(1, len(layer_sizes)):
            fan_in = layer_sizes[l - 1]
            # inicialização He: W ~ N(0, 2/fan_in), quebra simetria e mantém variância estável
            self.params[f"W{l}"] = rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, layer_sizes[l]))
            self.params[f"b{l}"] = np.zeros((1, layer_sizes[l]))

    # forward: z^[l] = a^[l-1] @ W^[l] + b^[l];  a^[l] = ReLU(z) ou softmax(z) na saída
    def forward(self, X):
        self.cache["a0"] = X
        a = X

        for l in range(1, self.n_layers + 1):
            z = a @ self.params[f"W{l}"] + self.params[f"b{l}"]
            self.cache[f"z{l}"] = z
            a = softmax(z) if l == self.n_layers else relu(z)
            self.cache[f"a{l}"] = a

        return a  # y_hat: probabilidades (N, C)

    # backward: propaga o erro de trás para frente pela regra da cadeia
    def backward(self, y):
        N = y.shape[0]
        grads = {}

        # delta da saída: gradiente combinado softmax + cross-entropy = ŷ − y
        delta = cross_entropy_softmax_grad(self.cache[f"a{self.n_layers}"], y)

        for l in range(self.n_layers, 0, -1):
            a_prev = self.cache[f"a{l - 1}"]
            W = self.params[f"W{l}"]

            grads[f"W{l}"] = a_prev.T @ delta / N        # dL/dW = (1/N) a^T δ
            grads[f"b{l}"] = np.sum(delta, axis=0, keepdims=True) / N

            if l > 1:
                # propaga delta para a camada anterior, mascarando neurônios inativos da ReLU
                delta = (delta @ W.T) * relu_grad(self.cache[f"z{l - 1}"])

        return grads

    def compute_loss(self, y_hat, y):
        return cross_entropy(y_hat, y)

    # retorna o índice da classe com maior probabilidade
    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X, y_labels):
        return float(np.mean(self.predict(X) == y_labels))

    # treina por mini-batches, embaralhando os dados a cada época
    def fit(self, X_train, y_train, X_val, y_val, optimizer,
            epochs=20, batch_size=64, verbose=True):
        N = X_train.shape[0]
        history = {"train_loss": [], "val_loss": [], "val_acc": []}

        for epoch in range(1, epochs + 1):
            idx = np.random.permutation(N)
            X_shuf, y_shuf = X_train[idx], y_train[idx]

            epoch_losses = []
            for start in range(0, N, batch_size):
                X_b = X_shuf[start: start + batch_size]
                y_b = y_shuf[start: start + batch_size]
                y_hat = self.forward(X_b)
                epoch_losses.append(self.compute_loss(y_hat, y_b))
                self.params = optimizer.update(self.params, self.backward(y_b))

            train_loss = float(np.mean(epoch_losses))

            y_hat_val = self.forward(X_val)
            y_val_oh = np.eye(self.layer_sizes[-1])[y_val]  # converte para one-hot só para a loss
            val_loss = self.compute_loss(y_hat_val, y_val_oh)
            val_acc = float(np.mean(np.argmax(y_hat_val, axis=1) == y_val))

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if verbose:
                print(f"Época {epoch:3d}/{epochs} | train_loss={train_loss:.4f} | "
                      f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

        return history


# gradient check: compara gradiente analítico com diferença centrada (f(θ+ε) − f(θ−ε)) / 2ε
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

        param[idx] = original  # restaura o valor original

        grad_num = (loss_plus - loss_minus) / (2 * eps)
        rel_diff = abs(grad_num - grad_ana[idx]) / (abs(grad_num) + abs(grad_ana[idx]) + 1e-12)
        diffs.append(rel_diff)

    return float(np.max(diffs))
