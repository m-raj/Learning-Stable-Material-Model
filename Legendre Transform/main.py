import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import data_generation as dg
from neural_net_model import DModel, WModel
import plot_functions as pf

torch.set_default_dtype(torch.float64)

exp = "10"
interactive = True

# File to write progress
T = 1  # Final time
nsp = 11  # Number of nodes to samples strain path
N = 50  # Number of nodes for interpolation
M = 15  # Number of strain paths

time, strain = dg.generate_strain(T, nsp, N, M, 10)
stress, internal_variable = torch.tensor(dg.solve_for_stress(time, strain))

# Convert strain to a list of tensors
strain = [
    torch.tensor(strain[:, i].reshape(-1, 1), requires_grad=True) for i in range(N)
]

e = torch.linspace(-1, 1, 50)
xi = torch.linspace(-0.2, 0.2, 50)
E, XI = torch.meshgrid(e, xi)

pf.sample_data(
    time,
    torch.cat(strain, axis=1).data,
    stress.data,
    internal_variable.data,
    M,
    interactive,
    exp,
)
pf.true_energy_potential(
    E, XI, torch.cat(strain, axis=1).data, internal_variable.data, interactive, exp
)

# Initializing neural network model
dmodel = DModel(M, len(time), 100)
wmodel = WModel(dmodel)

pf.initial_energy_potential_contour(wmodel, E, XI, interactive, exp)

lr = torch.tensor(0.1)  # learning rate
n_epochs = 20
stress_loss = torch.nn.MSELoss()
loss = []
kinetic_loss = []

stress_optimizer = torch.optim.Adam(wmodel.parameters(), lr=lr)
stress_optimizer_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    stress_optimizer, factor=0.6, patience=5
)
for epoch in range(n_epochs):
    shat = wmodel(strain)
    stress_optimizer.zero_grad()
    stress_loss_value = stress_loss(shat, stress)  # + kloss
    stress_loss_value.backward(retain_graph=True)
    stress_optimizer.step()
    clr = stress_optimizer.param_groups[0]["lr"]  # current learning rate
    print(
        "Epoch: {0}/{1}\t loss: {2}\t lr:{3}".format(
            epoch, n_epochs, stress_loss_value, clr
        )
    )
    stress_optimizer_scheduler.step(stress_loss_value)
    loss.append(stress_loss_value)
    # kinetic_loss.append(kloss)
    # if not(epoch%50):

pf.comparison_plot(time, stress.data, shat.data, M, epoch, n_epochs, interactive, exp)
pf.energy_potential_and_error_contour(
    wmodel,
    E,
    XI,
    torch.cat(strain, axis=1).data,
    internal_variable.data,
    interactive,
    exp,
)
pf.error_plots(list(map(lambda l: l.data, loss)), wmodel.error_w, interactive, exp)
pf.driving_force_comparison(
    time, torch.cat(strain), internal_variable, wmodel, M, N, interactive, exp
)
