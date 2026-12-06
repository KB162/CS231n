#question2 - implement softmax classsifier 
import numpy as np

scores = np.array([2.0 , 1.0 , 3.0 , 0.1 , 0.4])

#exponential values calculated 

exp_scores = np.exp(scores)

#calculate probabalities 
probablities = exp_scores / np.sum(exp_scores)

print("probablities: " , probablities)

prediction = np.argmax(probablities)
print("predicted class" , prediction)
