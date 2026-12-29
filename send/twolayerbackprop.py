import numpy as np 

class Network:
    def __init__(self, input_size, hidden_size, output_size, seed = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.1, (hidden_size, input_size))
        self.W2 = rng.normal(0, 0.1, (output_size, hidden_size))
    
    def forward(self, x):
        self.x = x
        self.z1 = self.W1 @ x
        self.h = np.maximum(0, self.z1)
        self.z2 = self.W2 @ self.h 
        self.p = np.exp(self.z2) / np.sum(np.exp(self.z2))
        return self.p 
    
    def loss(self, y):
        return -y @ np.log(self.p)

    def backward(self, y):
        dldz2 = self.p - y
        self.dldW2 = np.outer(dldz2, self.h)
        # np.outer produces every element of a by every element of b producing a matrix
        dldh = self.W2.T @ dldz2
        mask = (self.z1 > 0)
        dldz1 = mask * (np.transpose(self.W2) * (self.p - y))
        self.dldW1 = np.outer(dldz1, self.x)



