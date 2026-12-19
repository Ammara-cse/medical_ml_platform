import numpy as np

class PACBoundsCalculator:
    """Lab 12: Computes PAC Learning sample complexity and VC-dimension theoretical bounds."""
    
    @staticmethod
    def compute_sample_complexity(epsilon: float = 0.05, delta: float = 0.05, hypothesis_space_size: int = 10000) -> int:
        """
        PAC Model Bound: N >= (1 / epsilon) * (ln(|H|) + ln(1 / delta))
        """
        N = (1.0 / epsilon) * (np.log(hypothesis_space_size) + np.log(1.0 / delta))
        return int(np.ceil(N))

    @staticmethod
    def compute_vc_sample_complexity(vc_dim: int, epsilon: float = 0.05, delta: float = 0.05) -> int:
        """
        VC Dimension Bound for continuous space linear classifiers:
        N >= (1 / epsilon) * (8 * VC * ln(13 / epsilon) + 4 * ln(2 / delta))
        """
        bound = (1.0 / epsilon) * (8 * vc_dim * np.log(13.0 / epsilon) + 4 * np.log(2.0 / delta))
        return int(np.ceil(bound))
