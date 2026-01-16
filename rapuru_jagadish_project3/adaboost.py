import numpy as np
from sklearn.tree import DecisionTreeClassifier

def adaboost_train(X, Y, max_iter):
    X_array = np.array(X)
    Y_array = np.array(Y)

    m, n = len(X_array), len(X_array[0])
    weights = np.full(m, 1/m) 

    weak_classifiers = []  
    alphas = []  

    for _ in range(max_iter):
        
        X_new = []
        Y_new = []
        for i in range(m):
            num_duplicates = int(weights[i] * m)
            X_new.extend([X_array[i]] * num_duplicates)
            Y_new.extend([Y_array[i]] * num_duplicates)
        X_new = np.array(X_new)
        Y_new = np.array(Y_new)

        tree = DecisionTreeClassifier(max_depth=1)
        tree.fit(X_new, Y_new)

        predictions = tree.predict(X_array)

        error = np.sum(weights * (predictions != Y_array)) / np.sum(weights)

        if error == 0:
            error = 1e-10

        alpha = 0.5 * np.log((1 - error) / error)

        weights *= np.exp(-alpha * Y_array * predictions)
        weights /= np.sum(weights)  

        weak_classifiers.append(tree)
        alphas.append(alpha)

    return weak_classifiers, alphas


def adaboost_test(X, Y, f, alpha):
    X_array = np.array(X)
    Y_array = np.array(Y)

    m = len(X_array)
    n = len(f)
    predictions = np.zeros(m)

    for i in range(n):
        tree = f[i]
        a = alpha[i]
        tree_predictions = tree.predict(X_array)
        tree_predictions_int = [int(val) for val in tree_predictions]
        
        for j in range(m):
            predictions[j] += a * tree_predictions_int[j]

    correct_predictions = 0
    
    for k in range(m):
        if np.sign(predictions[k]) == Y_array[k]:
            correct_predictions += 1

    accuracy = correct_predictions / m
    return accuracy
