import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.loader import MedicalDataLoader
from src.engine.dimension_and_trees import TreeAndKNNEngine, DimensionalityEngine
from src.engine.linear_and_svm import LinearAndProbabilisticEngine

loader = MedicalDataLoader()
data = loader.load_cancer_dataset(noise_features=5)

tree_res = TreeAndKNNEngine.train_decision_tree(
    data['X_train'], data['y_train'], data['X_test'], data['y_test'], max_depth=3
)
print('Tree Model Result:', tree_res)

pca_res = DimensionalityEngine(n_components=2).compare_accuracy_delta(
    data['X_train'], data['y_train'], data['X_test'], data['y_test']
)
print('PCA Delta Result:', pca_res)

svm_res = LinearAndProbabilisticEngine.train_svm_suite(
    data['X_train'], data['y_train'], data['X_test'], data['y_test'], C=1.0
)
print('SVM Kernels Result:', svm_res)
