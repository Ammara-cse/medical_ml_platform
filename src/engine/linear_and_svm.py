import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score

class LinearAndProbabilisticEngine:
    @staticmethod
    def train_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
        gnb = GaussianNB()
        gnb.fit(X_train, y_train)
        preds = gnb.predict(X_test)
        acc = accuracy_score(y_test, preds)
        return {'model': gnb, 'accuracy': round(acc, 4)}

    @staticmethod
    def train_logistic_regression(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
        log_reg = LogisticRegression(max_iter=1000, random_state=42)
        log_reg.fit(X_train, y_train)
        y_probs = log_reg.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_probs)
        fpr, tpr, thresholds = roc_curve(y_test, y_probs)
        return {
            'model': log_reg,
            'auc_score': round(auc, 4),
            'roc_data': {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'thresholds': thresholds.tolist()}
        }

    @staticmethod
    def train_svm_suite(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, C: float = 1.0, gamma: str = 'scale'):
        kernels = ['linear', 'rbf', 'poly']
        results = {}
        for kernel in kernels:
            svm = SVC(kernel=kernel, C=C, gamma=gamma, probability=True, random_state=42)
            svm.fit(X_train, y_train)
            acc = accuracy_score(y_test, svm.predict(X_test))
            results[kernel] = {'accuracy': round(acc, 4), 'n_support_vectors': len(svm.support_)}
        return results
