import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from scipy.cluster.hierarchy import linkage

class ClusteringEngine:
    """Labs 14 & 15: K-Means, GMM, Agglomerative Clustering & Dendrogram Data."""
    
    @staticmethod
    def evaluate_kmeans(X: np.ndarray, max_k: int = 6):
        wcss = []
        silhouette_scores = []
        k_range = list(range(2, max_k + 1))
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            wcss.append(round(kmeans.inertia_, 2))
            silhouette_scores.append(round(silhouette_score(X, kmeans.labels_), 4))
            
        return {
            "k_values": k_range,
            "wcss": wcss,
            "silhouette_scores": silhouette_scores
        }

    @staticmethod
    def fit_gmm_and_hierarchical(X: np.ndarray, n_clusters: int = 2):
        gmm = GaussianMixture(n_components=n_clusters, random_state=42)
        gmm_labels = gmm.fit_predict(X)
        
        agg = AgglomerativeClustering(n_clusters=n_clusters)
        agg_labels = agg.fit_predict(X)
        
        linkage_matrix = linkage(X[:50], method='ward')
        
        return {
            "gmm_labels": gmm_labels,
            "agg_labels": agg_labels,
            "linkage_matrix": linkage_matrix
        }


class RecommenderEngine:
    """Lab 6: Collaborative Filtering for Treatment Matching."""
    
    @staticmethod
    def recommend_treatments(ratings_matrix: pd.DataFrame, target_user_id: int, top_n: int = 3):
        """Recommends top-N treatment plans using Cosine Similarity."""
        user_sim = cosine_similarity(ratings_matrix.fillna(0))
        user_sim_df = pd.DataFrame(user_sim, index=ratings_matrix.index, columns=ratings_matrix.index)
        
        sim_scores = user_sim_df[target_user_id].drop(target_user_id)
        similar_user = sim_scores.idxmax()
        
        user_ratings = ratings_matrix.loc[target_user_id]
        similar_user_ratings = ratings_matrix.loc[similar_user]
        
        unrated_items = user_ratings[user_ratings.isna()].index
        recommendations = similar_user_ratings[unrated_items].sort_values(ascending=False).head(top_n)
        
        return {
            "most_similar_patient": int(similar_user),
            "recommendations": recommendations.to_dict()
        }