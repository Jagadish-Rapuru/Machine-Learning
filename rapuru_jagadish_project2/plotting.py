import numpy as np
import nearest_neighbors as nn
import clustering as kmeans
import perceptron as percept
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt

def load_data(file_data):
    data = np.genfromtxt(file_data, skip_header=1, delimiter=',')
    X = []
    Y = []
    for row in data:
        temp = [float(x) for x in row]
        temp.pop(-1)
        X.append(temp)
        Y.append(int(row[-1]))
    X = np.array(X)
    Y = np.array(Y)
    return X,Y

X,Y = load_data("nearest_neighbors_2.csv")
acc = nn.KNN_test(X,Y,X,Y,5)
print("KNN:", acc)

X = np.genfromtxt("clustering_2.csv", skip_header=1, delimiter=',')
mu = np.array([[1],[5]])
print(mu)
mu = kmeans.K_Means(X,3,mu)
print("KMeans:", mu)

# Plotting cluster centers using matplotlib
plt.scatter(X[:, 0], X[:, 1], c='b', label='Data Points')
plt.scatter(mu[:, 0], mu[:, 1], c='r', marker='X', s=200, label='Cluster Centers')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.legend()

plt.title('KMeans Clustering with Cluster Centers')
plt.show()

X,Y = load_data("perceptron_2.csv")
W,b = percept.perceptron_train(X,Y)
# Plot the decision boundary
if W[1] != 0:
    slope = -W[0] / W[1]
    intercept = -b / W[1]
    # Generating points for the decision boundary line
    x_vals = np.linspace(np.min(X[:, 0]), np.max(X[:, 0]), 100)
    y_vals = slope * x_vals + intercept
    # Plotting the data points
    plt.scatter(X[:, 0], X[:, 1], c=Y)
    # Plotting the decision boundary line
    plt.plot(x_vals, y_vals, 'k-', label='Decision Boundary')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    plt.title('Perceptron Decision Boundary')
    plt.show()
else:
    print("Cannot plot the decision boundary because W[1] is zero.")



