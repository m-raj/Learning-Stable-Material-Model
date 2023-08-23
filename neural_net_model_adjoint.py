import torch
import torch.nn.functional as F


# Learning both D and W. W is arbitrarily parameterized but D has single parameter.
class DModel(torch.nn.Module):
    def __init__(self, M, N):
        super(DModel, self).__init__()
        self.dt = 1.0 / (N - 1)
        self.alpha = torch.nn.Parameter(torch.tensor(1.5, requires_grad=True))
        self.xi = [torch.zeros(M, 1, requires_grad=True) for i in range(N)]

    def forward(self, xidot):
        return self.alpha * torch.square(xidot) / 2.0

    def adjoint_backprop(self, lam):
        xi = torch.cat(self.xi, axis=-1)
        xidot = torch.diff(xi, dim=-1, prepend=torch.zeros(M, 1)) / self.dt
        grad = torch.sum(xidot * lam) * self.dt
        self.alpha.grad = grad


class WModel(torch.nn.Module):
    def __init__(self, N):
        super(WModel, self).__init__()
        self.tol = 1e-11
        self.dt = 1.0 / (N - 1)
        self.lr = self.dt * 50.0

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

    def forward(self, e, dmodel, forward=True):
        N = len(e)
        shat = []

        with torch.no_grad():
            self.error_w.append(self.compute_potential_error().detach().numpy())

        for n in range(N):
            shatn, dfW = self.rnn_cell_stress_df(e[n], dmodel.xi[n], n)
            shat.append(shatn)
            if n < N - 1:
                if forward:
                    with torch.no_grad():
                        # Forward Euler
                        dmodel.xi[n + 1] = dmodel.xi[n] + self.dt * dfW

                else:
                    # Backward Euler
                    guess = dmodel.xi[n].detach()
                    mean_grad = 1.0
                    while mean_grad > self.tol:
                        dfguess = self.rnn_cell_stress_df(
                            e[n + 1], guess, n, just_df=True
                        )
                        with torch.no_grad():
                            grad = (
                                guess - dmodel.xi[n]
                            ) - dmodel.dt * dfguess / dmodel.alpha
                            guess = (guess - self.lr * grad).detach()
                            mean_grad = abs(grad).mean()
                    dmodel.xi[n + 1] = guess
                # break

        return torch.cat(shat, axis=1)

    def solve_adjoint_problem(self, shat, stress, dmodel):
        self.lam = torch.zeros_like(stress)
        N = stress.shape[1]
        for i in range(N - 1):
            n = N - i - 2
            self.lam[:, [n]] = (
                self.lam[:, [n + 1]] * dmodel.alpha
                - 2
                * dmodel.dt
                * (shat[:, [n]] - stress[:, [n]])
                * self.w_partial_epsxi[n]
            ) / (dmodel.alpha + dmodel.dt * self.w_partial_xixi[n])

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

            grad = (
                torch.sum(
                    2 * (shat - stress) * w_partial_epstheta
                    + self.lam * w_partial_xitheta,
                    axis=[-2, -1],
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
        # print(xin.requires_grad)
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
                    self.w_partial_epstheta[i][n] = torch.zeros_like(param)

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

                # if self.w_partial_epsxi[i][n] is None:
                #     self.w_partial_epsxi[i][n] = torch.zeros_like(param)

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
