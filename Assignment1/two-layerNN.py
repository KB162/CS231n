#Neural Network - two layer 
#input layer 
#hidden layer 
#output layer 

import numpy as np

X = np.array([[1,2] , [2,3] , [3,4]])
Y = np.array([0,1,1])

#initialise the weights and biases 
np.random.seed(42)

#two layers of weight and biases as two layers are req 
W1 = np.random.randn(2,3) * 0.01
b1 = np.zeros((1,3))

W2= np.random.randn(3,2) * 0.01
b2= np.zeros((1,2))

lr = 0.01

#forward propagation - hidden layer

z1 = np.dot(X,W1)+b1
a1 = np.maximum(0 , z1) #ReLu for nonlinarity 

#output layer 
z2 = np.dot(a1,W2) + b2

#softmax -
exp_scores = np.exp(z2 - np.max(z2,axis=1 , keepdims=True))
probs = exp_scores / np.sum(exp_scores ,axis=1,keepdims = True)

prediction = np.argmax(probs , axis=1)

print("probablities")
print(probs)

print("predictions")
print(prediction)

