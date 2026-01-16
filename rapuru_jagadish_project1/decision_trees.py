import numpy as np

# Define the nodes of a binary tree 
class Node:
    def __init__(self, feature=None, threshold=None, label=None, value=None):
        self.feature = feature 
        self.threshold = threshold 
        self.label = label 
        self.value = value 
        self.left = None 
        self.right = None 


# Calculate Entropy
def entropy(y):
    cls = np.unique(y) 
    entropy = 0 
    for c in cls: 
        p = np.mean(y == c)
        if p > 0: 
            entropy -= p * np.log2(p) #Formula of the entropy 
    return entropy


# Node Splitting
def best_split(X, y):
    m, n = X.shape 
    best_feature = None 
    best_threshold = None 
    min_entropy = np.inf 


    for f in range(n): 
        thresholds = np.unique(X[:, f]) 
        for t in thresholds: 
            y_left = y[X[:, f] <= t] 
            y_right = y[X[:, f] > t] 
            p_left = len(y_left) / m 
            p_right = len(y_right) / m 
            entropy_left = entropy(y_left) if p_left > 0 else 0 
            entropy_right = entropy(y_right) if p_right > 0 else 0 
            entropy_split = p_left * entropy_left + p_right * entropy_right 


            if entropy_split < min_entropy: 
                best_feature = f 
                best_threshold = t 
                min_entropy = entropy_split 


    return best_feature, best_threshold, min_entropy



# Building a decision tree
# Updated build_decision_tree function
def build_decision_tree(X, y, max_depth):
    m, n = X.shape
    
    # Check if there are no labels (empty sequence)
    if len(y) == 0:
        return None  # Return None to indicate an empty tree
    
    if max_depth == 0 or len(np.unique(y)) == 1:
       
        label = np.bincount(y).argmax() if len(y) > 0 else None
        return Node(label=label)
    else:
        feature, threshold, _ = best_split(X, y)
        X_left = X[X[:, feature] <= threshold]
        y_left = y[X[:, feature] <= threshold]
        X_right = X[X[:, feature] > threshold]
        y_right = y[X[:, feature] > threshold]
        node = Node(feature=feature, threshold=threshold)
        node.left = build_decision_tree(X_left, y_left, max_depth - 1)
        node.right = build_decision_tree(X_right, y_right, max_depth - 1)
        return node

        
# Predicting new label 
def predict(x, node):
    try:
        if node.label is not None:
            return node.label
        else:
            feature = node.feature
            threshold = node.threshold
            if x[feature] <= threshold:
                return predict(x, node.left)
            else:
                return predict(x, node.right)
    except Exception as e:
        print(f"An exception occurred: {e}")
        return None  
 
               
#Implementing the DT_train_binary function

def DT_train_binary(X, y, max_depth):
    
    if max_depth == -1:
        max_depth = None
    
    decision_tree = build_decision_tree(X = X, y = y, max_depth = max_depth)
    
    return decision_tree


#implementing DT_test function

def DT_test_binary(X, Y, DT):
    
    Y_prediction = []

    for x in X:
       
        predicted_label = predict(x, DT)
        Y_prediction.append(predicted_label)

    # Accuracy Calculation
    acc = (np.array(Y_prediction) == Y).mean()

    return acc


# Implementing DT_make_prediction
def DT_make_prediction(X, DT):
    for x in X:
        predicted_label = predict(x, DT)
    return predicted_label


# Implementing DT_train_real function 
def DT_train_real(X, y, max_depth):
    decision_tree = build_decision_tree(X, y, max_depth)
    return decision_tree


# Implementing DT_test_real function 
def DT_test_real(X, y, DT):
    Y_pred_real = []
    for x in X:
        prediction_label = predict(x, DT)
        Y_pred_real.append(prediction_label)

    acc = (np.array(Y_pred_real) == y).mean()

    return acc


#Implementing RF_build_random_forest
def RF_build_random_forest(X, Y, max_depth, num_of_trees):
    
    forest = []  
    
    # Random subset (10% total data)
    random_subset_size = int(0.1 * len(Y))
    
    for _ in range(num_of_trees):
        indices = np.random.choice(len(Y), size= random_subset_size, replace=True)
        X_subset = X[indices]
        Y_subset = Y[indices]
        
        tree = build_decision_tree(X_subset, Y_subset, max_depth)
        
        forest.append(tree)
    
    return forest


# Implementing the RF_test_random_forest
def RF_test_random_forest(X, Y, RF):
    num_of_samples = len(Y)
    num_of_trees = len(RF)
    predictions = np.zeros((num_of_samples, num_of_trees), dtype=int)  
    
    for i, tree in enumerate(RF):
        for j in range(num_of_samples):
            sample = X[j]
            prediction = predict(sample, tree)
            
            # Check if prediction is not None before assigning
            if prediction is not None:
                predictions[j, i] = prediction  
    
    # Filter out rows where all predictions are 0
    valid_rows = np.any(predictions != 0, axis=1)
    predictions = predictions[valid_rows, :]
    Y = Y[valid_rows]
    
    final_predictions = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=1, arr=predictions)
    
    accuracy = np.mean(final_predictions == Y)
    
    for i in range(num_of_trees):
        print(f"DT {i} : {np.mean(predictions[:, i] == Y):.5f}")
    
    return accuracy



