import numpy as np
from scipy.spatial import distance


def KNN_test(X_train, Y_train, X_test, Y_test, k):
    correct_predictions = 0
    for i in range(len(X_test)):
        dist = []
        for x in X_train:
            dist.append(np.linalg.norm(X_test[i] - x))
        nearest_neighbors_indices = []
        for index in np.argsort(dist)[:k]:
            nearest_neighbors_indices.append(index)
        sum_predictions = 0
        for index in nearest_neighbors_indices:
            sum_predictions += Y_train[index]
        predicted_label = 1 if sum_predictions > 0 else -1
        if predicted_label == Y_test[i]:
            correct_predictions += 1
    accuracy = correct_predictions / len(Y_test)
    return accuracy


def choose_K(X_train, Y_train, X_val, Y_val):
    k_values = []
    for k in range(1, 10, 2):
        accuracy = KNN_test(X_train, Y_train, X_val, Y_val, k)
        k_values.append(accuracy)
    best_k_index = 0
    best_accuracy = k_values[0]
    for i in range(1, len(k_values)):
        if k_values[i] > best_accuracy:
            best_k_index = i
            best_accuracy = k_values[i]
    best_k = best_k_index * 2 + 1
    return best_k
