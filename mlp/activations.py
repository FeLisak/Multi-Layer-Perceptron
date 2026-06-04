import numpy as np


def relu(z):
    return np.maximum(0, z)


def relu_grad(z):
    # Derivada de ReLU: 1 onde z > 0, 0 caso contrário
    return (z > 0).astype(np.float64)


def softmax(z):
    # Subtrai o máximo por linha para estabilidade numérica
    # sem isso, np.exp de valores grandes causa overflow para NaN
    z_stable = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_stable)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)
