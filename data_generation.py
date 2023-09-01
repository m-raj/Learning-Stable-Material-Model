import numpy as np


def generate_strain(T, nsp, N, n_samples, seed):
    np.random.seed(seed)
    # Strain path sampling grid
    sp = np.linspace(0, T, nsp)  # sampling points

    # Interpolation grid
    time = np.linspace(0, T, N)  # interpolation grid
    sample_e = np.random.uniform(-1, 1, (n_samples, nsp - 2))
    sample_e = np.concatenate(
        (np.zeros((n_samples, 1)), sample_e, np.zeros((n_samples, 1))), axis=1
    )

    # Interpolation of strain on interpolation grid
    strain = np.vstack(
        [np.interp(time, sp, sample_e[i]) for i in range(sample_e.shape[0])]
    )

    return time, strain


def solve_for_stress(time, strain):
    stress = np.zeros_like(strain)
    internal_variable = np.zeros_like(strain)
    for i in range(stress.shape[1] - 1):
        dt = time[i + 1] - time[i]
        internal_variable[:, i + 1] = (
            internal_variable[:, i] + dt * strain[:, i + 1]
        ) / (1 + 2 * dt)
        stress[:, i + 1] = strain[:, i + 1] - internal_variable[:, i + 1]
    return stress, internal_variable
