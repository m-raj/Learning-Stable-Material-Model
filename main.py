
import numpy as np
import matplotlib.pyplot as plt
import torch 
import torch.nn.functional as F
import data_generation as dg
from neural_net_model import DModel, WModel
torch.set_default_dtype(torch.float64)

exp = '4'
interactive = False

# File to write progress
T = 1 # Final time
nsp = 11 # Number of nodes to samples strain path
N = 50  # Number of nodes for interpolation
M = 15 # Number of strain paths

time, strain = dg.generate_strain(T, nsp, N, M, 10)
stress, internal_variable = torch.tensor(dg.solve_for_stress(time, strain))

# Convert strain to a list of tensors 
strain = [torch.tensor(strain[:,i].reshape(-1,1), requires_grad=True) for i in range(N)]

fig, ax = plt.subplots(ncols=1, nrows=4, sharex=True)
for i in range(0,M,5):
    ax[0].plot(time, torch.cat(strain, axis=1).data[i])
    ax[0].set_ylabel(r'$\varepsilon$')

    ax[1].plot(time, stress[i].data)
    ax[1].set_ylabel(r'$\sigma$')

    ax[2].plot(time, internal_variable[i].data)
    ax[2].set_ylabel(r'$\xi$')
    ax[3].plot(time[1:], np.diff(internal_variable[i].data)/(time[1] - time[0]))
    ax[3].plot(time, torch.cat(strain, axis=1).data[i]-2*internal_variable.data[i], '--')
ax[3].legend([r'$\dot{\xi}$', r'$\varepsilon - 2\xi$'], ncols=2)
plt.xlabel('time')
plt.tight_layout()
plt.savefig(exp+'_'+'sample_data.png')
if interactive:
    plt.show()

e = torch.linspace(-1, 1, 50)
xi = torch.linspace(-0.2, 0.2, 50)
E, XI = torch.meshgrid(e, xi)

W = 0.5*(E.reshape(-1, 1)-XI.reshape(-1, 1))**2 + 0.5*XI.reshape(-1, 1)**2
W = W.reshape(50, 50)
plt.figure(figsize=(6,5))
plt.contourf(e, xi, W, cmap='jet', levels=25)
plt.xlabel(r'$\varepsilon$')
plt.ylabel(r'$\xi$')
plt.title(r'$\mathcal{W}(\varepsilon, \xi)$')
plt.colorbar()

plt.plot(torch.cat(strain, axis=1).data.T, internal_variable.data.T, 'o')
plt.plot([0], [0], 'ro', markersize=5)
plt.tight_layout()
plt.savefig(exp+'_'+'true_potential.png')
if interactive:
    plt.show()


# Initializing neural network model 
dmodel = DModel(M, len(time), 100)
wmodel = WModel(dmodel)

W = wmodel.rnn_cell_potential(E.reshape(-1,1), XI.reshape(-1,1))
plt.figure(figsize=(5,4))
plt.contourf(E.data, XI.data, W.reshape(50, 50).data, cmap='jet', levels=35)
plt.xlabel(r'$\varepsilon$')
plt.ylabel(r'$\xi$')
plt.colorbar()
plt.title(r'$\mathcal{W}^{NN}(\varepsilon, \xi)$')
plt.tight_layout()
plt.savefig(exp+'_'+'initial_energy_potential_contour.png')
if interactive:
    plt.show()

lr = torch.tensor(0.1) # learning rate
n_epochs = 20
stress_loss = torch.nn.MSELoss()
loss = []
kinetic_loss = []

stress_optimizer = torch.optim.Adam(wmodel.parameters(), lr=lr)
stress_optimizer_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(stress_optimizer, factor=0.6, patience=5)
for epoch in range(n_epochs):
    shat = wmodel(strain)
    stress_optimizer.zero_grad()
    stress_loss_value = stress_loss(shat, stress) #+ kloss
    stress_loss_value.backward(retain_graph=True)
    stress_optimizer.step()
    clr = stress_optimizer.param_groups[0]['lr']# current learning rate
    print('Epoch: {0}/{1}\t loss: {2}\t lr:{3}'.format(epoch, n_epochs, stress_loss_value, clr))
    stress_optimizer_scheduler.step(stress_loss_value)
    loss.append(stress_loss_value)
    # kinetic_loss.append(kloss)
    # if not(epoch%50):

plt.figure(figsize=(9,4))
plt.title('Epoch : {0}/{1}'.format(epoch, n_epochs))
for i in range(M):
    plt.plot(time, stress[i], 'o-', markersize=2, color='k',)
    plt.plot(time, shat.data[i], 'o-', markersize=2, color='r')
plt.legend(['Truth', 'Prediction'], ncols=2)
plt.xlabel('time')
plt.ylabel('stress')
plt.tight_layout()
plt.savefig(exp+'_'+'comparison{}.png'.format(epoch))
if interactive:
    plt.show()


W = wmodel.rnn_cell_potential(E.reshape(-1,1), XI.reshape(-1,1))

plt.figure(figsize=(5,4))
plt.title(r'$\mathcal{W}^{NN}(\varepsilon, \xi)$')
plt.contourf(E.data, XI.data, W.reshape(50, 50).data, cmap='jet', levels=25)
plt.xlabel(r'$\varepsilon$')
plt.ylabel(r'$\xi$')
plt.colorbar()


plt.plot(torch.cat(strain, axis=1).data.T, internal_variable.data.T, 'o')
plt.plot([0], [0], 'ro', markersize=5)
plt.legend(bbox_to_anchor=(1,1), loc='lower left', facecolor='blue', framealpha=0.5)
plt.tight_layout()
plt.savefig(exp+'_'+'final_energy_potential_contour.png')
if interactive:
    plt.show()


fig, ax = plt.subplots(ncols=2,nrows=1, figsize=(6, 2.7))
ax[0].plot(list(map(lambda l: l.data, loss)))
ax[0].set_xlabel('Epoch')
ax[0].set_ylabel(r'L2 Error - $\sigma$')
ax[1].plot(wmodel.error_w)
ax[1].set_ylabel(r'L2 Error - $\mathcal{w}$')
ax[1].set_xlabel('Epoch')
plt.tight_layout()
plt.savefig(exp+'_'+'training_loss.png')
if interactive:
    plt.show()


e = torch.cat(strain).reshape(-1,1)
iv = internal_variable.reshape(-1,1)
iv.requires_grad = True
w = wmodel.rnn_cell_potential(e, iv)
torch.sum(w).backward()
e = e.reshape(M, N).data
df = iv.grad.reshape(M, N).data
iv = iv.reshape(M, N).data


plt.figure(figsize=(10,4))
for i in range(0,M,5):
    plt.plot(time, (e[i]-2*iv[i]), 'o-', markersize=5)
    plt.plot(time, -df[i], 'o--', markersize=3)
plt.legend([r'Truth($\varepsilon - 2\xi$)', r'-$\partial \mathcal{W}/\partial \xi$'])
plt.ylabel(r'$\dot{\xi}$')
plt.xlabel('time')
plt.tight_layout()
plt.savefig(exp+'_'+'internal_variable_comparison.png')
if interactive:
    plt.show()