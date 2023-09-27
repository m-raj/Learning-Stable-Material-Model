import numpy as np


def generate_strain(T, nsp, N, n_samples, seed):
    np.random.seed(seed)
    # Strain path sampling grid
    sp = np.linspace(0, T, nsp)  # sampling points

    # Interpolation grid
    time = np.linspace(0, T, N)  # interpolation grid
    sample_e = np.random.uniform(-1, 1, (n_samples, 3, nsp - 2))
    sample_e = np.concatenate(
        (np.zeros((n_samples, 3, 1)), sample_e, np.zeros((n_samples, 3, 1))), axis=-1
    )

    # Interpolation of strain on interpolation grid
    strain = np.stack(
        [
            np.vstack([np.interp(time, sp, sample_e[i, j]) for j in range(3)])
            for i in range(sample_e.shape[0])
        ],
        axis=0,
    )

    return time, strain


def generate_stress_2d(time, strain, E=1.0, nu=0.3):
    C = (
        E
        / ((1 + nu) * (1 - 2 * nu))
        * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, 1 - 2 * nu]])
    )
    dt = time[1] - time[0]
    D = np.linalg.inv(np.eye(3) + dt * C)
    stress = np.zeros_like(strain)
    internal_variable = np.zeros_like(strain)
    for i in range(stress.shape[-1] - 1):
        internal_variable[..., i + 1] = (
            internal_variable[..., i] + dt * strain[..., i + 1] @ C.T
        ) @ D.T
        stress[..., i + 1] = (strain[..., i + 1] - internal_variable[..., i + 1]) @ C.T

    return stress, internal_variable
