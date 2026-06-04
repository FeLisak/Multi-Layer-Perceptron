import numpy as np


# y_hat: (N, C) probabilidades da softmax; y: (N, C) labels one-hot
def cross_entropy(y_hat, y):
    N = y.shape[0]
    eps = 1e-15  # evita log(0) → -inf
    return -np.sum(y * np.log(np.clip(y_hat, eps, 1.0))) / N


# gradiente combinado softmax + cross-entropy: dL/dz_k = ŷ_k - y_k
# essa simplificação elimina o jacobiano C×C da softmax (detalhes no README)
def cross_entropy_softmax_grad(y_hat, y):
    return y_hat - y
