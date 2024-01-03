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


def generate_strain_OU_process(T, N, M, seed, sigma=1, gamma=1):
    np.random.seed(seed)
    # Strain path sampling grid
    dt = T / (N - 1)
    strain = np.zeros((M, N))
    time = np.linspace(0, T, N)
    sigma1 = sigma * np.sqrt((1.0 - 2 * gamma * dt) / (2 * gamma))
    sigma2 = sigma * np.sqrt(dt)
    strain[..., 0] = sigma1 * np.zeros((M))
    for n in range(N - 1):
        strain[..., n + 1] = (1 - gamma * dt) * strain[
            ..., n
        ] + sigma2 * np.random.randn(M)
    return time, strain


def solve_for_stress(time, strain):
    # Quadratic case, p=1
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
    # p = 2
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


def f(xi, xin, eps, dt, p):
    condition = xi >= xin
    diff = np.where(condition, xi - xin, -xi + xin)
    a = (diff / dt) ** (1 / p)
    b = eps - 2 * xi
    return np.where(condition, a - b, -a - b)


def f_prime(xi, xin, dt, p):
    condition = xi >= xin
    diff = np.where(condition, xi - xin, -xi + xin)
    return (1 / p) * (diff / dt) ** (1 / p - 1) / dt + 2


# def solve_for_stress_non_quadratic_newton(time, strain, p, tol=1e-6):
#     # Solve for stress using Newton's method optimization
#     # 1 < p < 2
#     internal_variable = np.zeros_like(strain)
#     for i in range(strain.shape[1] - 1):
#         guess = internal_variable[:, i] + 1e-4
#         error = 1.0
#         dt = time[i + 1] - time[i]
#         prev = 0
#         count = 1
#         while error > tol:
#             grad = f_prime(guess, internal_variable[:, i], dt, p)
#             value = f(guess, internal_variable[:, i], strain[:, i + 1], dt, p)
#             prev = guess
#             guess = guess - value / grad
#             error = np.abs(value).max()
#             count += 1
#             if count > 0:
#                 guess = (guess + prev) / 2
#                 count = 0
#             # print(error, grad)
#         internal_variable[:, i + 1] = guess

#     stress = strain - internal_variable
#     return stress, internal_variable


def solve_for_stress_legendre(time, strain, p):
    q = p / (p - 1)
    print(q - 1)
    stress = np.zeros_like(strain)
    internal_variable = np.zeros_like(strain)
    for i in range(len(time) - 1):
        derivative = strain[..., i + 1] - 2 * internal_variable[..., i]
        internal_variable[..., i + 1] = internal_variable[..., i] + np.abs(
            derivative
        ) ** (q - 1) * (time[i + 1] - time[i]) * np.sign(derivative)
        stress[..., i + 1] = strain[..., i + 1] - internal_variable[..., i + 1]
    return stress, internal_variable


# def solve_for_stress_infinity(time, strain):
#     stress = np.zeros_like(strain)
#     internal_variable = np.zeros_like(strain) * 0.5
#     for i in range(len(time) - 1):
#         candidate1 = (strain[..., i + 1] + 1) / 2
#         candidate2 = (strain[..., i + 1] - 1) / 2
#         update = np.where(
#             candidate1 >= internal_variable[..., i], candidate1, candidate2
#         )
#         internal_variable[..., i + 1] = update
#         stress[..., i + 1] = strain[..., i + 1] - internal_variable[..., i + 1]
#     return stress, internal_variable
