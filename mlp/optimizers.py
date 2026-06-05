import numpy as np


# SGD: θ ← θ − lr · ∇L  (atualização igual para todos os parâmetros)
class SGD:
    def __init__(self, lr=0.1):
        self.lr = lr

    def update(self, params, grads):
        for key in params:
            params[key] -= self.lr * grads[key]
        return params


# Adam: ajusta lr por parâmetro usando médias móveis de 1ª e 2ª ordem dos gradientes
class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0   # passo atual (usado na correção de bias)
        self.m = {}  # primeiro momento: média móvel dos gradientes
        self.v = {}  # segundo momento: média móvel dos gradientes²

    def update(self, params, grads):
        self.t += 1
        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])

            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key] ** 2

            # correção de bias: m e v começam em zero e são subestimados nos primeiros passos
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)

            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return params
