import numpy as np
import matplotlib.pyplot as plt


def compute_covariance_matrix(Z):
    
    COV = np.dot(Z.T, Z) / (Z.shape[0] - 1)
    
    return COV


def find_pcs(cov):
    L, PCS = np.linalg.eig(cov)
    
    idx = np.argsort(L)[::-1]
    
    L = L[idx]
    PCS = PCS[:, idx]
    
    return PCS, L


def project_data(Z, PCS, L):
    Z_star = np.dot(Z, PCS[:,0:1]) 
    return Z_star



def show_plot(Z, Z_star):
    
    cov_matrix = compute_covariance_matrix(Z)

    PCS, _ = find_pcs(cov_matrix)

    fig, ax = plt.subplots()

    ax.scatter(Z[:, 0], Z[:, 1], color='blue', label='Original Data')

    Z_projected = Z_star * PCS[:,0].reshape(1, -1)

    for i in range(len(Z)):
        ax.annotate('', xy=(Z_projected[i, 0], Z_projected[i, 1]), xytext=(Z[i, 0], Z[i, 1]),
                    arrowprops=dict(arrowstyle="->", linestyle="dotted", color='green'))

    ax.scatter(Z_projected[:, 0], Z_projected[:, 1], color='red', label='Projected Data')

    ax.set_title('PCA Projection')
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')

    ax.legend()

    plt.show()









