import numpy as np, tqdm
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import data_generation as dg
import plot_functions as pf
from neural_net_model_adjoint import DModel, WModel

torch.set_num_threads(100)
torch.set_default_dtype(torch.float64)

exp = "12"
interactive = False

# File to write progress
T = 1  # Final time
nsp = 11  # Number of nodes to samples strain path
N = 50  # Number of nodes for interpolation
M = 100  # Number of strain paths

time, strain = dg.generate_strain(T, nsp, N, M, 11)
stress, internal_variable = map(
    lambda l: torch.tensor(l), dg.solve_for_stress(time, strain)
)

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


torch.manual_seed(12)
# Initializing neural network model

wmodel = WModel(len(time), 1e-10, 0.6, method="newton")
dmodel = DModel(M, len(time), nodes=6, factor=2.0, dfactor=10)
pf.initial_energy_potential_contour(wmodel, E, XI, interactive, exp)
pf.plot_kinetic_potential(dmodel, exp=exp, interactive=interactive, initial=True)


optimizer = torch.optim.Adam(
    list(wmodel.parameters()) + list(dmodel.parameters()), lr=0.02
)
optimizer_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, factor=0.9, patience=5
)
stress_loss = torch.nn.MSELoss()
loss = []


n_epochs = 20
for epoch in range(n_epochs):
    shat = wmodel(strain, dmodel, False)
    wmodel.solve_adjoint_problem(shat, stress, dmodel)
    wmodel.adjoint_backprop(shat, stress)
    dmodel.adjoint_backprop(wmodel.lam)  # Learning D
    with torch.no_grad():
        stress_loss_value = stress_loss(shat, stress)
    loss.append(stress_loss_value)
    optimizer.step()
    clr = optimizer.param_groups[0]["lr"]  # current learning rate
    print(
        "Epoch: {0}/{1}\t loss: {2}\t lr:{3}".format(
            epoch, n_epochs, stress_loss_value, clr
        )
    )
    optimizer.zero_grad()
    optimizer_scheduler.step(stress_loss_value)


shat = wmodel(strain, dmodel)
step = 10
pf.comparison_plot(
    time, stress.data, shat.data, M, n_epochs, n_epochs, interactive, exp, step
)
pf.energy_potential_and_error_contour(
    wmodel,
    E,
    XI,
    torch.cat(strain, axis=1).data,
    internal_variable.data,
    interactive,
    exp,
)
pf.plot_kinetic_potential(dmodel, exp=exp, interactive=interactive)
pf.error_plots(list(map(lambda l: l.data, loss)), wmodel.error_w, interactive, exp)
pf.driving_force_comparison(
    time,
    torch.cat(strain, axis=1),
    internal_variable,
    wmodel,
    M,
    N,
    interactive,
    exp,
    step,
)
pf.driving_force_comparison(
    time,
    torch.cat(strain, axis=1),
    internal_variable,
    wmodel,
    M,
    N,
    interactive,
    exp,
    step,
    True,
)
