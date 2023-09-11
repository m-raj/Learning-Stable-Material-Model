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


def solve_for_stress_non_quadratic(time, strain):
    stress = np.zeros_like(strain)
    internal_variable = np.zeros_like(strain)
    for i in range(stress.shape[1] - 1):
        dt = time[i + 1] - time[i]
        discriminant_a = 1 + 8 * dt * strain[:, i] - 16 * dt * internal_variable[:, i]
        discriminant_b = 1 - 8 * dt * strain[:, i] + 16 * dt * internal_variable[:, i]
        b_a = 4 * dt * strain[:, i] + 1
        b_b = 4 * dt * strain[:, i] - 1
        c = 8 * dt
        sol_a1 = (b_a + np.sqrt(discriminant_a)) / c
        sol_a2 = (b_a - np.sqrt(discriminant_a)) / c
        sol_b1 = (b_b + np.sqrt(discriminant_b)) / c
        sol_b2 = (b_b - np.sqrt(discriminant_b)) / c
        df_a1 = strain[:, i] - 2 * sol_a1
        df_a2 = strain[:, i] - 2 * sol_a2
        df_b1 = strain[:, i] - 2 * sol_b1
        df_b2 = strain[:, i] - 2 * sol_b2

        conditon_1 = (df_a1 >= 0) & (sol_a1 >= internal_variable[:, i])
        conditon_2 = (df_a2 >= 0) & (sol_a2 >= internal_variable[:, i])
        conditon_3 = (df_b1 <= 0) & (sol_b1 <= internal_variable[:, i])
        conditon_4 = (df_b2 <= 0) & (sol_b2 <= internal_variable[:, i])
        internal_variable[:, i + 1] = (
            conditon_1 * sol_a1
            + conditon_2 * sol_a2
            + conditon_3 * sol_b1
            + conditon_4 * sol_b2
        )
        stress[:, i + 1] = strain[:, i + 1] - internal_variable[:, i + 1]
    return stress, internal_variable
