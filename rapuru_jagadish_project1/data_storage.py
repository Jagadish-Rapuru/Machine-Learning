# Implementing build_nparray function 
import numpy as np

def build_nparray(data):
   
    data = data[1:]

    feature_data = np.array([row[:-1] for row in data], dtype=float)

    labels = [int(row[-1]) for row in data]
    
    label_data = np.array(labels, dtype=int)

    return feature_data, label_data


# Implementing the build_list function

def build_list(data):

    feature_data = []

    label_data = []
   
    for row in data[1:]:
      
        if len(row) > 0:
          
            featurevector = [float(element) for element in row[:-1]] 

            feature_data.append(featurevector)

            label = int(row[-1])

            label_data.append(label)

    return feature_data, label_data


# Implementing the build_list function

def build_dict(data):
    
    header = data[0]

    feature_data = []

    for row in data[1:]:
        
        feature_dict = {}
    
        for i in range(len(header)-1):
            feature_name = header[i]
            feature_value = float(row[i])
            feature_dict[feature_name] = feature_value
        
        feature_data.append(feature_dict)

    label_data = {}

    for i, row in enumerate(data[1:]):
      
      label_data[i] = int(row[-1])

    return feature_data, label_data

