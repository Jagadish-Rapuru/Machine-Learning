import numpy as np
from scipy.spatial import distance

def initialize_centers(X, K):
    
    indices = np.random.choice(X.shape[0], K, replace=False)
    centers = X[indices]
    return centers

def K_Means(X, K, mu=None, max_iterations=1000):
    if len(X.shape) == 1:
        X = X.reshape(-1, 1)  
    
    if mu is None or len(mu) != K:
        mu = initialize_centers(X, K)
    else:
        K = len(mu)
    
    mu_updated = np.zeros_like(mu)
    iterations = 0
    
    while iterations < max_iterations:
        clusters = [[] for _ in range(K)]
        for x in X:
            distances = [distance.euclidean(x, center) for center in mu]
            cluster_idx = np.argmin(distances)
            clusters[cluster_idx].append(x)
        
        mu_updated = np.array([np.mean(cluster, axis=0) if cluster else mu[i] for i, cluster in enumerate(clusters)])
        
        mu = np.copy(mu_updated)
        iterations += 1
    
    return mu_updated

def K_Means_better(X, K, mu=None):
    if len(X.shape) == 1:
        X = X.reshape(-1, 1)  
    
    best_mu = K_Means(X, K, mu)
    return best_mu
