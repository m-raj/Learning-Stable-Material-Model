import numpy as np


def generate_strain(T, nsp, N, n_samples, seed):
    np.random.seed(seed)
    # Strain path sampling grid
    sp = np.linspace(0, T, nsp)  # sampling points

    # Interpolation grid
    time = np.linspace(0, T, N)  # interpolation grid
    sample_e = np.random.normal(0.0, 0.5, (n_samples, 3, nsp - 1))
    sample_e = np.concatenate((np.zeros((n_samples, 3, 1)), sample_e), axis=-1)

    # Interpolation of strain on interpolation grid
    strain = np.stack(
        [
            np.vstack([np.interp(time, sp, sample_e[i, j]) for j in range(3)])
            for i in range(sample_e.shape[0])
        ],
        axis=0,
    )

    return time, strain


def generate_strain_OU_process(T, N, M, seed, sigma=1, gamma=1):
    np.random.seed(seed)
    # Strain path sampling grid
    dt = T / (N - 1)
    strain = np.zeros((M, 3, N))
    time = np.linspace(0, T, N)
    sigma1 = sigma * np.sqrt((1.0 - 2 * gamma * dt) / (2 * gamma))
    sigma2 = sigma * np.sqrt(dt)
    strain[..., 0] = sigma1 * np.zeros((M, 3))
    for n in range(N - 1):
        strain[..., n + 1] = (1 - gamma * dt) * strain[
            ..., n
        ] + sigma2 * np.random.randn(M, 3)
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


def generate_stress_2d_general(time, strain, m, E=1.0, nu=0.3):
    C = (
        E
        / ((1 + nu) * (1 - 2 * nu))
        * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, 1 - 2 * nu]])
    )
    dt = time[1] - time[0]
    stress = np.zeros_like(strain)
    internal_variable = np.zeros_like(strain)
    for i in range(stress.shape[-1] - 1):
        vector = (strain[..., i + 1] - internal_variable[..., i]) @ C.T
        norm = np.linalg.norm(vector, axis=1, keepdims=True)
        increment = vector * norm ** (m - 1)
        internal_variable[..., i + 1] = internal_variable[..., i] + dt * increment
        stress[..., i + 1] = (strain[..., i + 1] - internal_variable[..., i + 1]) @ C.T
    return stress, internal_variable


def generate_stress_2d_nr(time, strain, E=1.0, nu=0.3):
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
        guess = internal_variable[..., i]
        error = 1.0
        while error > 1e-10:
            grad = (guess - internal_variable[..., i]) - dt * (
                strain[..., i + 1] - guess
            ) @ C.T
            guess = guess - grad @ D.T
            error = np.linalg.norm(grad)
        internal_variable[..., i + 1] = guess
        stress[..., i + 1] = (strain[..., i + 1] - internal_variable[..., i + 1]) @ C.T

    return stress, internal_variable


def generate_stress_2d_nr(time, strain, E=1.0, nu=0.3):
    C = (
        E
        / ((1 + nu) * (1 - 2 * nu))
        * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, 1 - 2 * nu]])
    )
    dt = time[1] - time[0]
    stress = np.zeros_like(strain)
    internal_variable = np.zeros_like(strain)
    for i in range(stress.shape[-1] - 1):
        stress[..., i + 1] = (strain[..., i + 1] - internal_variable[..., i + 1]) @ C.T

    return stress, internal_variable
