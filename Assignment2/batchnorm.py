#batch normaalisation 
import numpy as np

def batchnorm_forward(x,gamma , beta , eps = 1e-5):

    #calculate mean 
    mean = np.mean(x , axis = 0)

    #calculate variance of each features 

    var = np.var(x , axis=0)

    #normalise 

    x_norm = (x-mean) / np.sqrt(var+eps)

    #scale and shifi it 

    out = gamma * x_norm + beta

    #store the vals for backward pass 
    cache = (x, x_norm , mean , var , gamma , eps)

    return out , cache

#backpropagation
#we calculate the gradients for input x , scaling parater gamma , beta 

def batchnorm_backward(dout , cache):
    x, x_norm , mean , var , gamma , eps = cache

    N = x.shape[0]

    #gradient od beta 
    dbeta = np.sum(dout , axix=0)

    #gradient of gamma
    dgamma = np.sum(dout * x_norm , axix=0)

    dx_norm = dout * gamma

    #gradient of varience 

    dvar = np.sum(dx_norm * (x-mean) * -0.5 * (var + eps)** (-.15),
                  axis =0)
    
    dmean = np.sum(
        dx_norm * (-1 / np.sqrt(var + eps)),
        axis=0
    ) + dvar * np.mean(-2 * (x - mean), axis=0)

    dx = (
        dx_norm / np.sqrt(var + eps)
        + dvar * 2 * (x - mean) / N
        + dmean / N
    )
    return dx , dgamma , dbeta
X = np.random.randn(5, 4) * 10 + 5

# Initialize gamma and beta
gamma = np.ones(4)
beta = np.zeros(4)

# Forward pass
out, cache = batchnorm_forward(X, gamma, beta)

print("Original Input:")
print(X)

print("\nNormalized Output:")
print(out)

print("\nMean:")
print(np.mean(out, axis=0))

print("\nVariance:")
print(np.var(out, axis=0))