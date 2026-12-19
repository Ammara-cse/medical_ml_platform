import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

class ScratchPerceptron:
    """Lab 10: Single-Layer Perceptron built from scratch using NumPy."""
    def __init__(self, lr: float = 0.01, epochs: int = 100):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        y_target = np.where(y <= 0, -1, 1)

        for _ in range(self.epochs):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_pred = 1 if linear_output >= 0 else -1
                if y_target[idx] != y_pred:
                    update = self.lr * y_target[idx]
                    self.weights += update * x_i
                    self.bias += update

    def predict(self, X: np.ndarray) -> np.ndarray:
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output >= 0, 1, 0)


class DeepLearningEngine:
    """Lab 11: 3-Layer Neural Network (Multi-Layer Perceptron)."""
    def __init__(self, input_dim: int = None):
        self.model = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation='relu',
            solver='adam',
            max_iter=200,
            random_state=42
        )

    def train_and_evaluate(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, epochs: int = 20):
        self.model.fit(X_train, y_train)
        accuracy = self.model.score(X_test, y_test)
        loss_curve = self.model.loss_curve_
        return {
            "test_accuracy": round(accuracy, 4),
            "test_loss": round(loss_curve[-1], 4),
            "history": {"loss": loss_curve}
        }


class EnsembleEngine:
    """Lab 13: Bagging (Random Forest) vs Boosting (Gradient Boosting) with Feature Importance."""
    @staticmethod
    def compare_ensembles(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, feature_names: list):
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        rf_acc = accuracy_score(y_test, rf.predict(X_test))

        gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
        gb.fit(X_train, y_train)
        gb_acc = accuracy_score(y_test, gb.predict(X_test))

        rf_importance = dict(zip(feature_names, [round(v, 4) for v in rf.feature_importances_]))
        gb_importance = dict(zip(feature_names, [round(v, 4) for v in gb.feature_importances_]))

        return {
            "random_forest": {"accuracy": round(rf_acc, 4), "feature_importance": dict(sorted(rf_importance.items(), key=lambda x: x[1], reverse=True)[:5])},
            "xgboost": {"accuracy": round(gb_acc, 4), "feature_importance": dict(sorted(gb_importance.items(), key=lambda x: x[1], reverse=True)[:5])}
        }