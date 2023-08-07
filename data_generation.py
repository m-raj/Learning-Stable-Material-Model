import numpy as np

T = 1
N = 10 # Number of samples
NT = 10 # Number of time steps
strain = np.random.uniform(0, 1, (N, NT-1))
strain = np.concatenate((np.zeros((N, 1)), strain, np.ones(N, 1)), axis=1)
print(strain)


