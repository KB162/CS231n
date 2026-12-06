import numpy as np

X = np.array([[1,2] , [2,3] , [3,3] ,[6,7] , [7,8]]) #for the given points
Y = np.array([0,0,0,1,1]) #the corressponding lables 

test = [2,2] #for the test data 

k=3 #knearest neighbour

distances = [] #to store the distances 

for i in range(len(X)): #for the no. of points available
    d = np.sqrt(np.sum((X[i] - test) ** 2)) #calculate the distance 
    distances.append((d,Y[i])) #append distance and the lable 


distances.sort() #sort the distances 
 
nearest = distances[:k] #all the 3 nearest neighbours 

#get their lables 
labels = [item[1] for item in nearest]

prediction = max(set(labels),key=labels.count) #the max y lable value is the prediction 

print("predicted class" , prediction)


