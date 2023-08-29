import matplotlib.pyplot as plt
import numpy as np
import torch


def sample_data(time, strain, stress, internal_variable, M, interactive, exp):
    fig, ax = plt.subplots(ncols=1, nrows=4, sharex=True)
    for i in range(0, M, 5):
        ax[0].plot(time, strain[i])
        ax[0].set_ylabel(r"$\varepsilon$")

        ax[1].plot(time, stress[i])
        ax[1].set_ylabel(r"$\sigma$")

        ax[2].plot(time, internal_variable[i])
        ax[2].set_ylabel(r"$\xi$")
        ax[3].plot(time[1:], np.diff(internal_variable[i]) / (time[1] - time[0]))
        ax[3].plot(time, strain[i] - 2 * internal_variable[i], "--")
    ax[3].legend([r"$\dot{\xi}$", r"$\varepsilon - 2\xi$"], ncols=2)
    plt.xlabel("time")
    plt.tight_layout()
    plt.savefig(exp + "_" + "sample_data.png")
    if interactive:
        plt.show()


def true_energy_potential(E, XI, strain, internal_variable, interactive, exp):
    Wtrue = 0.5 * (E - XI) ** 2 + 0.5 * XI**2
    plt.figure(figsize=(6, 5))
    plt.contourf(E, XI, Wtrue, cmap="RdGy", levels=25)
    plt.xlabel(r"$\varepsilon$")
    plt.ylabel(r"$\xi$")
    plt.title(r"$\mathcal{W}(\varepsilon, \xi)$")
    plt.colorbar()

    plt.plot(
        strain.T, internal_variable.data.T, "o", markersize=1, color="w", alpha=0.2
    )
    k = XI.max()
    inclination = np.tan(np.arctan(2.0) / 2)
    plt.plot([-k, k], [-inclination * k, inclination * k], "w--", linewidth=2)
    plt.plot([0], [0], "ro", markersize=5)
    plt.tight_layout()
    plt.savefig(exp + "_" + "true_potential.png")
    if interactive:
        plt.show()


def comparison_plot(time, stress, shat, M, epoch, n_epochs, interactive, exp, samples):
    plt.figure(figsize=(9, 4))
    plt.title("Epoch : {0}/{1}".format(epoch, n_epochs))
    step = M // samples
    for i in range(0, M, step):
        plt.plot(
            time,
            stress[i],
            "o-",
            markersize=2,
            color="k",
        )
        plt.plot(time, shat[i], "o-", markersize=2, color="r")
    plt.legend(["Truth", "Prediction"], ncols=2)
    plt.xlabel("time")
    plt.ylabel("stress")
    plt.tight_layout()
    plt.savefig(exp + "_" + "comparison{}.png".format(epoch))
    if interactive:
        plt.show()


def initial_energy_potential_contour(wmodel, E, XI, interactive, exp, inclination):
    with torch.no_grad():
        W = wmodel.rnn_cell_potential(E.reshape(-1, 1), XI.reshape(-1, 1))
        const = wmodel.rnn_cell_potential(torch.tensor([[0.0]]), torch.tensor([[0.0]]))
        W = W - const
    k = XI.max().data
    plt.figure(figsize=(5, 4))
    plt.plot([-k, k], [-inclination * k, inclination * k], "w--", linewidth=2)
    plt.contourf(E.data, XI.data, W.reshape(50, 50).data, cmap="RdGy", levels=35)
    plt.xlabel(r"$\varepsilon$")
    plt.ylabel(r"$\xi$")
    plt.colorbar()
    plt.title(r"$\mathcal{W}^{NNC}(\varepsilon, \xi)$")
    plt.tight_layout()
    plt.savefig(exp + "_" + "initial_energy_potential_contour.png")
    if interactive:
        plt.show()


def energy_potential_and_error_contour(
    wmodel, E, XI, strain, internal_variable, interactive, exp, inc1, inc2
):
    with torch.no_grad():
        W = wmodel.rnn_cell_potential(E.reshape(-1, 1), XI.reshape(-1, 1))
        const = wmodel.rnn_cell_potential(torch.tensor([[0.0]]), torch.tensor([[0.0]]))
        W = W - const
    Wtrue = 0.5 * (E - XI) ** 2 + 0.5 * XI**2

    plt.figure(figsize=(5, 4))
    plt.title(r"$\mathcal{W}^{NNC}(\varepsilon, \xi)$")
    plt.contourf(E.data, XI.data, W.reshape(50, 50).data, cmap="RdGy", levels=25)
    plt.xlabel(r"$\varepsilon$")
    plt.ylabel(r"$\xi$")
    plt.colorbar()

    k = XI.max().data
    plt.plot([-k, k], [-inc1 * k, inc1 * k], "k--", linewidth=2, label="Truth")
    plt.plot([-k, k], [inc1 * k, -inc1 * k], "b--", linewidth=2, label="Expected")

    plt.plot(strain.T, internal_variable.T, "o", markersize=1, color="w", alpha=0.2)
    plt.plot([0], [0], "ro", markersize=5)
    plt.legend(
        bbox_to_anchor=(1, 1), loc="lower left", facecolor="blue", framealpha=0.5
    )
    plt.tight_layout()
    plt.savefig(exp + "_" + "energy_potential_contour.png")
    if interactive:
        plt.show()

    plt.figure(figsize=(6, 5))
    plt.contourf(
        E.data, XI.data, W.data.reshape(50, 50) - Wtrue, cmap="RdGy", levels=50
    )
    plt.colorbar()
    plt.title(r"$\mathcal{W}-\mathcal{W}^{NNC}$")

    plt.plot(strain.T, internal_variable.T, "o", markersize=1, color="w", alpha=0.2)
    plt.plot([0], [0], "ro", markersize=5)
    plt.legend(
        bbox_to_anchor=(1, 1), loc="lower left", facecolor="blue", framealpha=0.5
    )
    plt.xlabel(r"$\varepsilon$")
    plt.ylabel(r"$\xi$")
    plt.tight_layout()
    plt.savefig(exp + "_" + "energy_error.png")
    if interactive:
        plt.show()


def error_plots(loss, error_w, interactive, exp):
    fig, ax = plt.subplots(ncols=2, nrows=1, figsize=(6, 2.7))
    ax[0].plot(loss)
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel(r"L2 Error - $\sigma$")
    ax[1].plot(error_w)
    ax[1].set_ylabel(r"L2 Error - $\mathcal{w}$")
    ax[1].set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(exp + "_" + "training_loss.png")
    if interactive:
        plt.show()


def driving_force_comparison(
    time,
    df_true,
    dfw,
    dfd,
    M,
    interactive,
    exp,
    samples,
    postprocess=False,
    xidot2=None,
    xidot3=None,
):
    c = ["b", "g", "r", "c", "m", "y"]
    step = M // samples
    for i in range(0, M, step):
        plt.figure(figsize=(10, 4))
        plt.plot(time, df_true[i], "o-", markersize=3, c="r")
        if postprocess:
            plt.plot(
                time,
                (dfw[i] - dfw[i, 0])
                / (dfw[i, 1] - dfw[i, 0])
                * (df_true[i, 1] - df_true[i, 0]),
                "o--",
                markersize=3,
                c="g",
            )
            plt.plot(
                time[1:],
                (dfd[i] - dfd[i, 0])
                / (dfd[i, 1] - dfd[i, 0])
                * (df_true[i, 1] - df_true[i, 0]),
                "o--",
                markersize=3,
                c="b",
            )
        else:
            plt.plot(time, dfw[i], "o--", markersize=3, c="g")
            plt.plot(time[1:], dfd[i], "o--", markersize=3, c="b")
        plt.plot([0, 1], [0, 0], "k-", linewidth=1)
        plt.legend(
            [
                r"Truth($\varepsilon - 2\xi$)",
                r"-$\partial \mathcal{W}^{NNC}/\partial \xi$",
                r"$\partial \mathcal{D}^{NNC}/\partial \xi$",
            ]
        )
        plt.ylabel(r"$\dot{\xi}$")
        plt.xlabel("time")
        plt.tight_layout()
        plt.savefig(
            exp + str(i) + "_" + str(postprocess) + "_internal_variable_comparison.png"
        )
    if interactive:
        plt.show()


def plot_kinetic_potential(
    dmodel, lims=(-2, 2), interactive=False, exp=None, initial=False
):
    xidot = torch.linspace(lims[0], lims[1], 100)
    d = dmodel(xidot.reshape(-1, 1))
    plt.figure(figsize=(4, 4))
    plt.plot(xidot.data.flatten(), d.data.flatten(), label="ML Model")
    plt.plot(xidot.data.flatten(), xidot.data.flatten() ** 2 / 2.0, label="Truth")
    plt.xlabel(r"$\dot{\xi}$")
    plt.ylabel(r"$D$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(exp + "_initial_" + str(int(initial)) + "initial_kinetic_potential.png")
    if interactive:
        plt.show()
