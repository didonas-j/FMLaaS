"""
Neural Network model definitions for Federated Learning.
Uses pure NumPy for lightweight simulation without heavy ML frameworks.
"""
import numpy as np
from typing import List, Dict, Tuple


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)


class NeuralNetwork:
    """
    Multi-layer perceptron with configurable architecture.
    Used as the global model in the federated learning system.
    """

    def __init__(self, layer_sizes: List[int], learning_rate: float = 0.01, task: str = "classification"):
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.task = task
        self.weights = []
        self.biases = []
        self._initialize_weights()

    def _initialize_weights(self):
        """He initialization for better gradient flow."""
        self.weights = []
        self.biases = []
        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]
            w = np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)
            b = np.zeros((1, fan_out))
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, List]:
        """Forward pass through the network."""
        activations = [X]
        current = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = current @ w + b
            if i < len(self.weights) - 1:
                current = relu(z)
            else:
                if self.task == "classification":
                    current = softmax(z)
                else:
                    current = z
            activations.append(current)
        return current, activations

    def backward(self, X: np.ndarray, y: np.ndarray, activations: List) -> Tuple[List, List]:
        """Backpropagation to compute gradients."""
        m = X.shape[0]
        grads_w = [np.zeros_like(w) for w in self.weights]
        grads_b = [np.zeros_like(b) for b in self.biases]

        output = activations[-1]
        if self.task == "classification":
            delta = output - y
        else:
            delta = output - y.reshape(-1, 1)

        for i in reversed(range(len(self.weights))):
            grads_w[i] = activations[i].T @ delta / m
            grads_b[i] = delta.mean(axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.weights[i].T) * relu_derivative(activations[i])

        return grads_w, grads_b

    def train_step(self, X: np.ndarray, y: np.ndarray) -> float:
        """Single training step; returns loss."""
        output, activations = self.forward(X)
        grads_w, grads_b = self.backward(X, y, activations)

        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * grads_w[i]
            self.biases[i] -= self.learning_rate * grads_b[i]

        if self.task == "classification":
            loss = -np.mean(y * np.log(output + 1e-8))
        else:
            loss = np.mean((output.flatten() - y) ** 2)
        return float(loss)

    def predict(self, X: np.ndarray) -> np.ndarray:
        output, _ = self.forward(X)
        if self.task == "classification":
            return np.argmax(output, axis=1)
        return output.flatten()

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """Evaluate model; returns accuracy and loss."""
        output, _ = self.forward(X)
        if self.task == "classification":
            preds = np.argmax(output, axis=1)
            true_labels = np.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true
            accuracy = float(np.mean(preds == true_labels))
            loss = float(-np.mean(y_true * np.log(output + 1e-8)))
            return {"accuracy": accuracy, "loss": loss}
        else:
            mse = float(np.mean((output.flatten() - y_true) ** 2))
            return {"mse": mse, "loss": mse}

    def get_weights(self) -> Dict:
        """Serialize model weights."""
        return {
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "layer_sizes": self.layer_sizes,
            "task": self.task,
        }

    def set_weights(self, weight_dict: Dict):
        """Deserialize and load model weights."""
        self.weights = [np.array(w) for w in weight_dict["weights"]]
        self.biases = [np.array(b) for b in weight_dict["biases"]]

    def count_parameters(self) -> int:
        total = sum(w.size + b.size for w, b in zip(self.weights, self.biases))
        return total
