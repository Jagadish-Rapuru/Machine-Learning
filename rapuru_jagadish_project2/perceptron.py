import numpy as np

def perceptron_train(X, Y, epochs=50, learning_rate=1.0):
    
    w = np.zeros(X.shape[1])
    b = 0.0
    
    for epoch in range(epochs):
        predictions = np.dot(X, w) + b
              
        for i in range(len(Y)):
            if Y[i] * predictions[i] <= 0:
                errors = True
                w += learning_rate * Y[i] * X[i]
                b += learning_rate * Y[i]
            else:
                errors = False
               
        if not errors:
            break
    
    return w, b

def perceptron_test(X_test, Y_test, w, b):
   
    predictions = np.dot(X_test, w) + b
    
    y_pred = np.where(predictions > 0, 1, -1)
    
    accuracy = np.mean(y_pred == Y_test)
    
    return accuracy
