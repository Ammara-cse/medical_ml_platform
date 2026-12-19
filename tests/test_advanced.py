import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.loader import MedicalDataLoader
from src.engine.neural_and_ensembles import ScratchPerceptron, DeepLearningEngine, EnsembleEngine
from src.utils.pac_calculator import PACBoundsCalculator
from sklearn.metrics import accuracy_score

loader = MedicalDataLoader()
data = loader.load_cancer_dataset()

# 1. Scratch Perceptron
sp = ScratchPerceptron(epochs=200)
sp.fit(data["X_train"], data["y_train"])
sp_acc = accuracy_score(data["y_test"], sp.predict(data["X_test"]))
print(f"Scratch Perceptron Accuracy: {round(sp_acc, 4)}")

# 2. Keras DNN
dnn = DeepLearningEngine(input_dim=data["X_train"].shape[1])
dnn_res = dnn.train_and_evaluate(data["X_train"], data["y_train"], data["X_test"], data["y_test"], epochs=15)
print(f"Keras 3-Layer DNN Result: {dnn_res['test_accuracy']}")

# 3. Ensembles & Feature Importances
ensemble_res = EnsembleEngine.compare_ensembles(data["X_train"], data["y_train"], data["X_test"], data["y_test"], data["feature_names"])
print("Ensemble Results:", ensemble_res)

# 4. PAC Sample Complexity Calculation
pac_sample_size = PACBoundsCalculator.compute_vc_sample_complexity(vc_dim=data["X_train"].shape[1] + 1)
print(f"Theoretical Sample Size Needed for PAC Guarantee: {pac_sample_size} samples")
