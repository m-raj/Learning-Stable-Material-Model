import torch
import torch.nn.functional as F
import tqdm


class ConvexModule1(torch.nn.Module):
    def __init__(self, xin, zin, out, beta):
        super(ConvexModule1, self).__init__()
        self.Wx = torch.nn.Parameter(torch.randn(xin, out))
        self.Wz = torch.nn.Parameter(torch.randn(zin, out))
        self.b = torch.nn.Parameter(torch.randn(out))
        self.weight_activation = torch.nn.Softplus(beta=beta)
        self.activation = torch.nn.Softplus(beta=beta)

    def forward(self, x, z):
        Wz = self.weight_activation(self.Wz)
        z = self.activation(torch.matmul(x, self.Wx) + torch.matmul(z, Wz) + self.b)
        return z


class ConvexModule2(torch.nn.Module):
    def __init__(self, xin, zin, out, beta):
        super(ConvexModule2, self).__init__()
        self.Wx = torch.nn.Parameter(torch.randn(xin, out))
        self.Wz = torch.nn.Parameter(torch.randn(zin, out))
        self.b = torch.nn.Parameter(torch.randn(out))
        self.c = torch.nn.Parameter(torch.randn(out))
        self.activation = torch.nn.Softplus(beta=beta)

    def forward(self, x, z):
        z1 = self.activation(
            torch.matmul(x, self.Wx) + torch.matmul(z, self.Wz) + self.b
        )
        Wz_neg = torch.where(self.Wz >= 0, torch.zeros_like(self.Wz), -self.Wz)
        z = z1 + torch.matmul(z, Wz_neg) + self.c
        return z


class WModel(torch.nn.Module):
    def __init__(self, dt, tol, lr_factor, method):
        super(WModel, self).__init__()
        self.tol = tol
        self.dt = dt
        self.lr = self.dt * lr_factor
        self.method = method

        factor = 3.0
        self.wx1 = torch.nn.Parameter(factor * torch.randn(2, 20))
        self.b1 = torch.nn.Parameter(factor * torch.randn(20))

        self.wx2 = torch.nn.Parameter(factor * torch.randn(2, 20))
        self.wz2 = torch.nn.Parameter(factor * torch.randn(20, 20))
        self.b2 = torch.nn.Parameter(factor * torch.randn(20))

        self.wx3 = torch.nn.Parameter(factor * torch.randn(2, 1))
        self.wz3 = torch.nn.Parameter(factor * torch.randn(20, 1))
        self.b3 = torch.nn.Parameter(factor * torch.randn(1))

        self.initialize_partial_gradients()

        self.plot_nodes()
        self.error_w = []

        self.kinetic_loss = torch.nn.MSELoss()

    def plot_nodes(self, N=50):
        e = torch.linspace(-1, 1, N)
        xi = torch.linspace(-1, 1, N)
        self.E, self.XI = torch.meshgrid(e, xi)
        self.E = self.E.reshape(-1, 1)
        self.XI = self.XI.reshape(-1, 1)

    def compute_potential_error(self):
        w_pred = self.rnn_cell_potential(self.E, self.XI)
        w_truth = 0.5 * torch.square(self.E - self.XI) ** 2 + 0.5 * torch.square(
            self.XI
        )
        const = self.rnn_cell_potential(torch.tensor([[0.0]]), torch.tensor([[0.0]]))
        w_pred = w_pred - const
        error = torch.linalg.norm(w_pred - w_truth) / (
            torch.sqrt(torch.tensor(self.E.shape[0]))
        )
        return error

    def forward(self, e, dmodel, forward):
        N = len(e)
        shat = []
        # if not (dmodel.xi[0].shape[0] == e[0].shape[0]):
        dmodel.initialize_partial_gradients(e[0].shape[0])
        self.initialize_partial_gradients()

        with torch.no_grad():
            self.error_w.append(self.compute_potential_error().detach().numpy())

        for n in tqdm.tqdm(range(N)):
            shatn, dfW = self.rnn_cell_stress_df(e[n], dmodel.xi[n], n)
            shat.append(shatn)
            if n == 0:
                _ = dmodel.driving_force(torch.zeros_like(dmodel.xi[0]), n)
            if n < N - 1:
                if forward:
                    with torch.no_grad():
                        # Forward Euler
                        dmodel.xi[n + 1] = dmodel.xi[n] + self.dt * dfW

                else:
                    # # Backward Euler
                    # guess = dmodel.xi[n].detach()
                    # mean_grad = 1.0
                    # while mean_grad>self.tol:
                    #     dfguess = self.rnn_cell_stress_df(e[n+1], guess, n, just_df=True)
                    #     with torch.no_grad():
                    #         grad = (guess - dmodel.xi[n]) - dmodel.dt*dfguess/dmodel.alpha
                    #         guess = (guess - self.lr*grad).detach()
                    #         mean_grad = abs(grad).mean()
                    # dmodel.xi.append(guess)

                    # Backward Euler in general setting
                    self.grads = []
                    error = 1.0

                    # Initial guess for time step in kinetic equation
                    with torch.no_grad():
                        if n == 0:
                            guess_xi_dot = torch.zeros_like(dmodel.xi[n])
                        else:
                            guess_xi_dot = (dmodel.xi[n] - dmodel.xi[n - 1]) / dmodel.dt
                        guess = (dmodel.xi[n] + dmodel.dt * guess_xi_dot).detach()

                    # Different methods of sloving the kinetic equation
                    if self.method == "sgd":
                        guess.requires_grad = True
                        temp_optimizer = torch.optim.SGD([guess], lr=self.lr)
                        error = 1.0
                        while error > self.tol:
                            objective = (
                                self.rnn_cell_potential(e[n + 1], guess)
                                + dmodel.dt * dmodel((guess - dmodel.xi[n]) / dmodel.dt)
                            ).sum()
                            guess.grad = torch.autograd.grad(objective, guess)[0]
                            temp_optimizer.step()
                            self.grads.append(error)
                            error = torch.abs(guess.grad).max()
                            temp_optimizer.zero_grad()

                    elif self.method == "newton":
                        count = 0
                        while error > self.tol and count < 20:
                            guess.requires_grad = True
                            objective = self.rnn_cell_potential(
                                e[n], guess
                            ) + dmodel.dt * dmodel((guess - dmodel.xi[n]) / dmodel.dt)
                            grad = torch.autograd.grad(
                                objective,
                                guess,
                                retain_graph=True,
                                create_graph=True,
                                grad_outputs=torch.ones_like(objective),
                            )[0]
                            double_grad = torch.autograd.grad(
                                grad, guess, grad_outputs=torch.ones_like(grad)
                            )[0]
                            guess = (guess - grad / double_grad).detach()
                            error = torch.abs(grad).max()
                            self.grads.append(error)
                            count += 1

                    elif self.method == "manual":
                        while error > self.tol:
                            guess.requires_grad = True
                            objective = self.rnn_cell_potential(
                                e[n + 1], guess
                            ) + dmodel.dt * dmodel((guess - dmodel.xi[n]) / dmodel.dt)
                            grad = torch.autograd.grad(
                                objective,
                                guess,
                                retain_graph=False,
                                create_graph=False,
                                grad_outputs=torch.ones_like(objective),
                            )[0]
                            guess = (guess - self.lr * grad).detach()
                            error = torch.abs(grad).max()
                            self.grads.append(error)
                    dmodel.xi[n + 1] = guess
                    _ = dmodel.driving_force(guess_xi_dot.detach(), n + 1)
                    # break

        M = e[0].shape[0]
        dmodel.D_partial_xidot2dt = (
            torch.diff(
                torch.cat(list(dmodel.D_partial_xidot2.values()), axis=1),
                dim=-1,
                prepend=torch.zeros(M, 1),
            )
            / self.dt
        )

        return torch.cat(shat, axis=1)

    def solve_adjoint_problem(self, shat, stress, dmodel):
        self.lam = torch.zeros_like(stress)
        N = stress.shape[1]
        # for i in range(N - 1):
        #     n = N - i - 2
        #     self.lam[:, [n]] = (
        #         self.lam[:, [n + 1]]*dmodel.alpha
        #         - 2 * dmodel.dt * (shat[:, [n]] - stress[:, [n]]) * self.w_partial_epsxi[n]
        #     ) / (dmodel.alpha + dmodel.dt * self.w_partial_xixi[n])

        for i in range(N - 1):
            n = N - i - 2
            self.lam[:, [n]] = (
                self.lam[:, [n + 1]] * dmodel.D_partial_xidot2[n]
                - 2
                * dmodel.dt
                * (shat[:, [n]] - stress[:, [n]])
                * self.w_partial_epsxi[n]
            ) / (
                dmodel.D_partial_xidot2[n]
                + dmodel.dt
                * (self.w_partial_xixi[n] - dmodel.D_partial_xidot2dt[:, [n + 1]])
            )

    def initialize_partial_gradients(self):
        self.w_partial_epsxi = {}
        self.w_partial_xixi = {}

        self.w_partial_epstheta = []
        self.w_partial_xitheta = []
        for param in self.parameters():
            self.w_partial_epstheta.append({})
            self.w_partial_xitheta.append({})

    def adjoint_backprop(self, shat, stress):
        for i, param in enumerate(self.parameters()):
            w_partial_epstheta = torch.stack(
                list(self.w_partial_epstheta[i].values()), axis=-1
            )
            w_partial_xitheta = torch.stack(
                list(self.w_partial_xitheta[i].values()), axis=-1
            )

            dim_diff = w_partial_epstheta.dim() - self.lam.dim()
            if dim_diff == 1:
                w_partial_epstheta = torch.permute(w_partial_epstheta, (1, 0, -1))
                w_partial_xitheta = torch.permute(w_partial_xitheta, (1, 0, -1))
            elif dim_diff == 2:
                w_partial_epstheta = torch.permute(w_partial_epstheta, (1, 2, 0, -1))
                w_partial_xitheta = torch.permute(w_partial_xitheta, (1, 2, 0, -1))

            # print(w_partial_epstheta.shape, shat.shape, stress.shape)
            grad = (
                torch.mean(
                    torch.sum(
                        2 * (shat - stress) * w_partial_epstheta
                        + self.lam * w_partial_xitheta,
                        axis=[-1],
                    ),
                    axis=[-1],
                )
                * self.dt
            )

            param.grad = grad

    def rnn_cell_potential(self, en, xin):
        x = torch.cat((en, xin), 1)
        z1 = torch.matmul(x, self.wx1) + self.b1
        z1 = torch.square(torch.log(1.0 + torch.exp(z1))) / 100

        w2 = torch.log(1 + torch.exp(self.wz2))
        z2 = torch.matmul(z1, w2) + torch.matmul(x, self.wx2) + self.b2
        z2 = torch.square(torch.log(1.0 + torch.exp(z2))) / 100

        w3 = torch.log(1 + torch.exp(self.wz3))
        z3 = torch.matmul(z2, w3) + torch.matmul(x, self.wx3) + self.b3
        w = torch.square(torch.log(1.0 + torch.exp(z3))) / 100

        return w

    def rnn_cell_stress_df(self, en, xin, n, just_df=False):
        xin.requires_grad = True
        w = self.rnn_cell_potential(en, xin)
        d = torch.autograd.grad(
            w,
            xin,
            retain_graph=True,
            create_graph=True,
            grad_outputs=torch.ones_like(w),
        )[0]

        if not (just_df):
            s = torch.autograd.grad(
                w,
                en,
                retain_graph=True,
                create_graph=True,
                grad_outputs=torch.ones_like(w),
            )[0]

            for i, param in enumerate(self.parameters()):
                grad_outputs = grad_outputs = torch.permute(
                    F.one_hot(torch.arange(s.shape[0]).view(s.shape)), (-1, 0, 1)
                )
                # print(i, len(self.w_partial_epstheta))
                self.w_partial_epstheta[i][n] = torch.autograd.grad(
                    s,
                    param,
                    retain_graph=True,
                    create_graph=False,
                    grad_outputs=grad_outputs,
                    allow_unused=True,
                    is_grads_batched=True,
                )[0]

                if self.w_partial_epstheta[i][n] is None:
                    shape = [en, param.shape[0], param.shape[1]]
                    self.w_partial_epstheta[i][n] = torch.zeros_like(shape)

                grad_outputs = grad_outputs = torch.permute(
                    F.one_hot(torch.arange(d.shape[0]).view(d.shape)), (-1, 0, 1)
                )

                self.w_partial_xitheta[i][n] = torch.autograd.grad(
                    d,
                    param,
                    retain_graph=True,
                    create_graph=False,
                    grad_outputs=grad_outputs,
                    is_grads_batched=True,
                    allow_unused=True,
                )[0]

            self.w_partial_xixi[n] = torch.autograd.grad(
                d,
                xin,
                retain_graph=True,
                create_graph=False,
                grad_outputs=torch.ones_like(d),
            )[0]

            self.w_partial_epsxi[n] = torch.autograd.grad(
                d,
                en,
                retain_graph=True,
                create_graph=False,
                grad_outputs=torch.ones_like(d),
            )[0]
        if just_df:
            return -d
        return s, -d


class DModel(torch.nn.Module):
    def __init__(self, dt, M, layers, dense=True):
        super(DModel, self).__init__()
        self.dt = dt
        self.dense = dense

        if dense:
            super(DModel, self).__init__()
            # Weights for the first layer
            self.W1 = torch.nn.Parameter(torch.randn(layers[0], layers[1]))
            self.b1 = torch.nn.Parameter(torch.randn(layers[1]))

            # Weights for the last layer
            self.W2 = torch.nn.Parameter(torch.randn(layers[-2], layers[-1]))
            self.b2 = torch.nn.Parameter(torch.randn(layers[-1]))
            self.W3 = torch.nn.Parameter(torch.randn(layers[0], layers[-1]))

            # Modules of the mid layers
            self.convex_modules = []
            for i in range(1, len(layers) - 2):
                self.convex_modules.append(
                    ConvexModule1(layers[0], layers[i], layers[i + 1], beta=1)
                )

        else:
            self.alpha1 = torch.nn.Parameter(torch.tensor(2.0, requires_grad=True))
            self.alpha2 = torch.nn.Parameter(torch.tensor(0.5, requires_grad=True))
        # self.alpha3 = torch.nn.Parameter(torch.tensor([[1.5]], requires_grad=True))
        # self.alpha4 = `torch.nn.Parameter(torch.tensor(1.5, requires_grad=True))
        self.initialize_partial_gradients(M)

    def forward(self, xidot):
        if self.dense:
            z = F.softplus(torch.matmul(xidot, self.W1) + self.b1)
            for i in range(len(self.convex_modules)):
                z = self.convex_modules[i](xidot, z)
            z = (
                torch.matmul(z, F.softplus(self.W2))
                + torch.matmul(xidot, self.W3)
                + self.b2
            )
            return z
        else:
            return (
                self.alpha1 * torch.square(xidot) / 2.0 + self.alpha2 * xidot
            )  # + self.alpha3

    def initialize_partial_gradients(self, M):
        self.xi = {0: torch.zeros(M, 1)}
        self.D_partial_xidot2 = {}
        self.D_partial_xidottheta = []
        for param in self.parameters():
            self.D_partial_xidottheta.append({})

    def driving_force(self, xidot, n, just_df=False):
        xidot.requires_grad = True
        # self.alpha.requires_grad = True
        D = self(xidot)
        d = torch.autograd.grad(
            D,
            xidot,
            retain_graph=True,
            create_graph=True,
            grad_outputs=torch.ones_like(D),
        )[0]

        if just_df:
            return d

        self.D_partial_xidot2[n] = torch.autograd.grad(
            d,
            xidot,
            retain_graph=True,
            create_graph=False,
            grad_outputs=torch.ones_like(d),
        )[0]

        for i, param in enumerate(self.parameters()):
            grad_outputs = grad_outputs = torch.permute(
                F.one_hot(torch.arange(d.shape[0]).view(d.shape)), (-1, 0, 1)
            )

            self.D_partial_xidottheta[i][n] = torch.autograd.grad(
                d,
                param,
                retain_graph=True,
                create_graph=False,
                grad_outputs=grad_outputs,
                allow_unused=True,
                is_grads_batched=True,
            )[0]

            if self.D_partial_xidottheta[i][n] is None:
                shape = [xidot.shape[0]] + list(param.shape)
                self.D_partial_xidottheta[i][n] = torch.zeros(shape)

        return d

    def adjoint_backprop(self, lam):
        # xi = torch.cat(self.xi, axis=-1)

        # xidot = torch.diff(xi, dim=-1, prepend=torch.zeros(M, 1))/self.dt
        # grad = torch.sum(self.D_partial_xidottheta*lam)*self.dt
        # print(grad)
        for i, param in enumerate(self.parameters()):
            D_partial_xidottheta = torch.stack(
                list(self.D_partial_xidottheta[i].values()), axis=-1
            )
            # print(i,D_partial_xidottheta.shape, param.shape, lam.shape)
            dim_diff = D_partial_xidottheta.dim() - lam.dim()
            if dim_diff == 1:
                D_partial_xidottheta = torch.permute(D_partial_xidottheta, (1, 0, -1))
            elif dim_diff == 2:
                D_partial_xidottheta = torch.permute(
                    D_partial_xidottheta, (1, 2, 0, -1)
                )
            # print(D_partial_xidottheta.shape)
            grad = (
                torch.mean(
                    torch.sum(
                        D_partial_xidottheta * lam,
                        axis=[-1],
                    ),
                    axis=[-1],
                )
                * self.dt
            )
            # print(
            # grad.shape,
            # )
            param.grad = grad

    def internal_variable(self):
        return torch.cat(list(self.xi.values()), axis=-1)

    def grad_at_zero(self):
        x = torch.tensor([[0.0]], requires_grad=True)
        grad = torch.autograd.grad(self(x), x, create_graph=True)[0]
        return grad
