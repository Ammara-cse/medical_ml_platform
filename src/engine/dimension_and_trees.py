import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score

class TreeAndKNNEngine:
    @staticmethod
    def train_decision_tree(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, max_depth: int = None):
        clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        clf.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        test_acc = accuracy_score(y_test, clf.predict(X_test))
        return {
            'model': clf,
            'train_accuracy': round(train_acc, 4),
            'test_accuracy': round(test_acc, 4),
            'is_overfitting': bool(train_acc - test_acc > 0.15)
        }

    @staticmethod
    def evaluate_knn_sweep(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, k_range: list = [1, 3, 5, 7, 11, 15]):
        results = {}
        for k in k_range:
            knn = KNeighborsClassifier(n_neighbors=k)
            knn.fit(X_train, y_train)
            acc = accuracy_score(y_test, knn.predict(X_test))
            results[f'k={k}'] = round(acc, 4)
        return results

class DimensionalityEngine:
    def __init__(self, n_components: int = 2):
        self.n_components = n_components
        
    def transform_pca(self, X: np.ndarray) -> np.ndarray:
        pca = PCA(n_components=self.n_components, random_state=42)
        return pca.fit_transform(X)

    def transform_tsne(self, X: np.ndarray) -> np.ndarray:
        tsne = TSNE(n_components=self.n_components, random_state=42, perplexity=30)
        return tsne.fit_transform(X)

    def compare_accuracy_delta(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
        clf_full = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
        acc_full = accuracy_score(y_test, clf_full.predict(X_test))
        pca = PCA(n_components=self.n_components, random_state=42)
        X_tr_pca = pca.fit_transform(X_train)
        X_te_pca = pca.transform(X_test)
        clf_pca = KNeighborsClassifier(n_neighbors=5).fit(X_tr_pca, y_train)
        acc_pca = accuracy_score(y_test, clf_pca.predict(X_te_pca))
        return {
            'full_feature_accuracy': round(acc_full, 4),
            'pca_feature_accuracy': round(acc_pca, 4),
            'accuracy_loss': round(acc_full - acc_pca, 4),
            'explained_variance_ratio': [round(val, 4) for val in pca.explained_variance_ratio_]
        }
