import numpy as np
import matplotlib.pyplot as plt
import sys
import cvxopt
from cvxopt import solvers, matrix


def generate_training_data_multi(num):
  if num == 1:
    data = np.zeros((20,3))
    for i in range(5):
      data[i] = [i-5, 0, 1]
      data[i+5] = [i+1, 0, 2]
      data[i+10] = [0, i-5, 3]
      data[i+15] = [0, i+1, 4]
    Y = 4

  elif num == 2:
    data = np.zeros((15,3))
    data[0] = [-5, -5, 1]
    data[1] = [-3, -2, 1]
    data[2] = [-5, -3, 1]
    data[3] = [-5, -4, 1]
    data[4] = [-2, -9, 1]
    data[5] = [0, 6, 2]
    data[6] = [-1, 3, 2]
    data[7] = [-2, 1, 2]
    data[8] = [1, 7, 2]
    data[9] = [1, 5, 2]
    data[10] = [6, 3, 3]
    data[11] = [9, 2, 3]
    data[12] = [10, 4, 3]
    data[13] = [8, 1, 3]
    data[14] = [9, 0, 3]
    Y = 3

  else:
    print("Incorrect num", num, "provided to generate_training_data_binary.")
    sys.exit()

  return [data, Y]



def plot_training_data_multi(data):
  colors = ['b', 'r', 'g', 'm']
  shapes = ['+', 'o', '*', '.']

  for item in data:
    plt.plot(item[0], item[1], colors[int(item[2])-1] + shapes[int(item[2])-1])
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



def svm_train_multiclass(data):
  X = data[:, :2]
  y = data[:, 2]
  X1 = np.vstack((X[:5,:], X[5:10,:], X[10:,:]))
  X2 = np.vstack((X[5:10,:], X[:5,:], X[10:,:]))
  X3 = np.vstack((X[10:,:], X[:5,:], X[5:10,:]))
  y_mod = np.vstack((np.full((5,1), -1), np.ones((10,1))))

  training_data1 = np.hstack((X1, y_mod))
  w1, w10, support_index1 = svm_train_brute(training_data1)

  training_data2 = np.hstack((X2, y_mod))
  w2, w20, support_index2 = svm_train_brute(training_data2)

  training_data3 = np.hstack((X3, y_mod))
  w3, w30, support_index3 = svm_train_brute(training_data3)

  w = np.hstack((w1, w2, w3))
  b = np.hstack((w10, w20, w30))

  return w, b


def svm_test_multiclass(W,B,x):
  y = []
  computed_y = np.dot(x, W) + B
  if (computed_y[0]<0) and (computed_y[1]>0) and (computed_y[2]>0):
    y.append(1)
  elif (computed_y[0]>0) and (computed_y[1]<0) and (computed_y[2]>0):
    y.append(2)
  elif (computed_y[0]>0) and (computed_y[1]>0) and (computed_y[2]<0):
    y.append(3)  
  return y


num1 = 2
data = generate_training_data_multi(num1)
plot_training_data_multi(data[0])

def plot_decision_boundaries_multi(data, W, B):
    x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
    y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    colors = ['b', 'r', 'g', 'm']
    shapes = ['+', 'o', '*', '.']

    # Plot data points
    for item in data:
        plt.plot(item[0], item[1], colors[int(item[2]) - 1] + shapes[int(item[2]) - 1])

    # Define darker colors for decision boundaries
    boundary_colors = ['darkcyan', 'darkmagenta', 'darkorange']

    # Plot decision boundaries
    for i in range(W.shape[1]):
        Z = np.dot(np.c_[xx.ravel(), yy.ravel()], W[:, i]) + B[i]
        Z = Z.reshape(xx.shape)
        plt.contour(xx, yy, Z, levels=[0], alpha=0.5, linestyles='dotted', colors=boundary_colors[i % len(boundary_colors)])

    plt.axis([x_min, x_max, y_min, y_max])
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("SVM Multi-Class Decision Boundaries")
    plt.show()




training_data = data[0]
[W, B] = svm_train_multiclass(training_data)
plot_decision_boundaries_multi(data[0], W, B)


x = [-6, -4]
y = svm_test_multiclass(W,B,x)

print(y)




