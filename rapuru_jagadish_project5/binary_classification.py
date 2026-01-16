import numpy as np
import matplotlib.pyplot as plt
import sys
import cvxopt
from cvxopt import solvers, matrix

def generate_training_data_binary(num):
  if num == 1:
    data = np.zeros((10,3))
    for i in range(5):
      data[i] = [i-5, 0, 1]
      data[i+5] = [i+1, 0, -1]
    
  elif num == 2:
    data = np.zeros((10,3))
    for i in range(5):
      data[i] = [0, i-5, 1]
      data[i+5] = [0, i+1, -1]

  elif num == 3:
    data = np.zeros((10,3))
    data[0] = [3, 2, 1]
    data[1] = [6, 2, 1]
    data[2] = [3, 6, 1]
    data[3] = [4, 4, 1]
    data[4] = [5, 4, 1]
    data[5] = [-1, -2, -1]
    data[6] = [-2, -4, -1]
    data[7] = [-3, -3, -1]
    data[8] = [-4, -2, -1]
    data[9] = [-4, -4, -1]
  elif num == 4:
    data = np.zeros((10,3))
    data[0] = [-1, 1, 1]
    data[1] = [-2, 2, 1]
    data[2] = [-3, 5, 1]
    data[3] = [-3, -1, 1]
    data[4] = [-2, 1, 1]
    data[5] = [3, -6, -1]
    data[6] = [0, -2, -1]
    data[7] = [-1, -7, -1]
    data[8] = [1, -10, -1]
    data[9] = [0, -8, -1]

  else:
    print("Incorrect num", num, "provided to generate_training_data_binary.")
    sys.exit()

  return data


def plot_training_data_binary(data):
  for item in data:
    if item[-1] == 1:
      plt.plot(item[0], item[1], 'b+')
    else:
      plt.plot(item[0], item[1], 'ro')
  m = max(data.max(), abs(data.min()))+1
  plt.axis([-m, m, -m, m])
  plt.show()


def find_support_vectors(alpha,c):

    epsilon = 0.001
    supp_vect_index = []

    for index, val in enumerate(alpha):
        if val > epsilon and val <= c:
            supp_vect_index.append(index)

    return supp_vect_index


def distance_point_to_hyperplane(pt, w, b):

  y = np.abs(np.dot(pt, w) + b)
  norm = np.sqrt(w[0]*w[0]+w[1]*w[1])
  dist = y/norm
  return dist


def compute_margin(data, w, b):
  
  margin = []
  m, n = data.shape
  for i in range(m):
    pt_i = data[i, :]
    dist_i = distance_point_to_hyperplane(pt_i, w, b)
    margin.append(dist_i)
  return margin


def svm_train_brute(training_data):
  m, n = training_data.shape
  data_X = np.asarray(training_data[:,:2]).astype(float)
  data_Label = training_data[:m,n-1].tolist()
  n = n-1
  X = data_X
  Y = data_Label
  c = 1
  
  Y = np.asarray(Y).reshape((m,1))
  P = np.dot(X, X.T) * np.dot(Y, Y.T)
  P = matrix(P)
  q = -np.ones(shape=(m,1))
  q = matrix(q)
  G = np.concatenate((-np.identity(m), np.identity(m)))
  G = matrix(G)
  h = np.concatenate((np.zeros(shape=(m,1)), c*np.ones(shape=(m,1))))
  h = matrix(h)

  A = Y.T
  A = matrix(A,tc="d")
  b = np.array([0])
  b = matrix(b,tc="d")
  solve_alpha = solvers.qp(P, q, G, h, A, b)['x']
  w = np.dot((Y * X).T,np.array(solve_alpha))
  
  support_index = find_support_vectors(solve_alpha, c)

  X_SP_Index = X[support_index]
 
  Y_SP_Index = Y[support_index]
  
  w0 = np.mean(Y_SP_Index - np.dot(X_SP_Index, w))

  X_supp_vector = data_X[support_index]
  y_supp_vector = np.array(data_Label)[support_index]

  return w, w0, support_index



def svm_test_brute(w,b,x):
  y = []
  computed_y = np.dot(x, w) + b
  if computed_y>0:
    y.append(1)
  else:
    y.append(-1)
  return y

num1 = 3
data = generate_training_data_binary(num1)

training_data = data
[w, b, S] = svm_train_brute(training_data)

data_X = np.asarray(training_data[:,:2]).astype(float)
margin = compute_margin(data_X, w, b)

x = [2.5, -1]
y = svm_test_brute(w,b,x)

print(y)


def plot_training_data_and_decision_boundary(data, w, b, support_vectors):
   
    for item in data:
        plt.plot(item[0], item[1], 'b+' if item[-1] == 1 else 'ro')

    
    x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
    y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50), np.linspace(y_min, y_max, 50))

    
    Z = np.dot(np.c_[xx.ravel(), yy.ravel()], w) + b
    Z = Z.reshape(xx.shape)
    plt.contour(xx, yy, Z, levels=[0], colors='k', linestyles='dashed')

    
    plt.scatter(data[support_vectors, 0], data[support_vectors, 1], s=100, 
                facecolors='none', edgecolors='k')

    
    for sv in support_vectors:
        sv_point = data[sv, :2].flatten()  
       
        projection = sv_point - ((np.dot(sv_point, w.flatten()) + b) / np.linalg.norm(w)**2) * w.flatten()
        
        plt.arrow(sv_point[0], sv_point[1], projection[0] - sv_point[0], projection[1] - sv_point[1],
                  head_width=0.2, head_length=0.3, fc='k', ec='k', length_includes_head=True)

   
    plt.axis([x_min, x_max, y_min, y_max])
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("SVM Decision Boundary, Margins, and Support Vectors")
    plt.show()

w, b, support_vectors = svm_train_brute(training_data)
plot_training_data_and_decision_boundary(data, w, b, support_vectors)