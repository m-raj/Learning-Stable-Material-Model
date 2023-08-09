
import numpy as np
import matplotlib.pyplot as plt
import torch 
import data_generation as dg
from neural_net_model import WModel, DModel
torch.set_default_dtype(torch.float64)

# File to write progress
print('Execution started')
T = 1 # Final time
nsp = 11 # Number of nodes to samples strain path
N = 50  # Number of nodes for interpolation
M = 1 # Number of strain paths

time, strain = dg.generate_strain(T, nsp, N, M)
stress = torch.tensor(dg.solve_for_stress(time, strain))

# Convert strain to a list of tensors 
strain = [torch.tensor(strain[:,i].reshape(-1,1), requires_grad=True) for i in range(N)]


# Initializing neural network model 
dmodel = DModel(M, N, 300)
wmodel = WModel(dmodel)

lr = torch.tensor(0.01) # learning rate
n_epochs = 50
stress_loss = torch.nn.MSELoss()

stress_optimizer = torch.optim.Adam(wmodel.parameters(), lr=lr)
for epoch in range(n_epochs):
    shat = wmodel(strain)
    stress_optimizer.zero_grad()
    stress_loss_value = stress_loss(shat, stress)
    stress_loss_value.backward(retain_graph=True)
    stress_optimizer.step()
    print('Epoch: {0}/{1}\t loss: {2}\t lr:{3}\n'.format(epoch, n_epochs, stress_loss_value, lr))

plt.figure(figsize=(5,5))
plt.plot(time, stress[0], 'o-', markersize=2, color='k', label='Truth')
plt.plot(time, shat.data.flatten(), 'o-', markersize=2, color='r', label='Prediction')
plt.legend()
plt.tight_layout()
plt.savefig('comparison.png')
