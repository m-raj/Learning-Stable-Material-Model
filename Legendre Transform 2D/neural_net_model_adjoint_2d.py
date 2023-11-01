import torch
import torch.nn.functional as F
import tqdm


class ConvexModule1(torch.nn.Module):
    def __init__(
        self, xin, zin, out, beta, initialization=torch.nn.init.xavier_normal_
    ):
        super(ConvexModule1, self).__init__()
        Wx = torch.randn(xin, out)
        initialization(Wx, gain=0.1)
        self.Wx = torch.nn.Parameter(Wx)

        Wz = torch.randn(zin, out)
        initialization(Wz, gain=0.1)
        self.Wz = torch.nn.Parameter(Wz)

        self.b = torch.nn.Parameter(torch.randn(out))
        self.weight_activation = torch.nn.Softplus(beta=beta)
        self.activation = torch.nn.Softplus(beta=beta)

    def forward(self, x, z):
        Wz = self.weight_activation(self.Wz)
        z = self.activation(torch.matmul(x, self.Wx) + torch.matmul(z, Wz) + self.b)
        return z


class ConvexModule2(torch.nn.Module):
    def __init__(
        self, xin, zin, out, beta, initialization=torch.nn.init.xavier_normal_
    ):
        super(ConvexModule2, self).__init__()
        self.Wx = torch.nn.Parameter(initialization(torch.empty(xin, out)))
        self.Wz = torch.nn.Parameter(initialization(torch.empty(zin, out)))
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
    def __init__(self, dt, tol, lr_factor, method, layers):
        super(WModel, self).__init__()
        self.tol = tol
        self.dt = dt
        self.lr = self.dt * lr_factor
        self.method = method

        # self.param = torch.nn.Parameter(torch.tensor(1.0))
        W1 = torch.empty(layers[0], layers[1])
        torch.nn.init.xavier_normal_(W1)
        self.W1 = torch.nn.Parameter(W1)
        self.b1 = torch.nn.Parameter(torch.zeros(layers[1]))

        # Weights for the last layer
        W2 = torch.empty(layers[-2], layers[-1])
        torch.nn.init.xavier_normal_(W2)
        self.W2 = torch.nn.Parameter(W2)
        self.b2 = torch.nn.Parameter(torch.randn(layers[-1]))

        W3 = torch.empty(layers[0], layers[-1])
        torch.nn.init.xavier_normal_(W3)
        self.W3 = torch.nn.Parameter(W3)

        W4 = torch.empty(layers[0], layers[-1])
        torch.nn.init.xavier_normal_(W4)
        self.W4 = torch.nn.Parameter(W4)

        # Modules of the mid layers
        self.convex_modules = []
        for i in range(1, len(layers) - 2):
            self.convex_modules.append(
                ConvexModule2(layers[0], layers[i], layers[i + 1], beta=1)
            )

        self.initialize_partial_gradients()

        # self.plot_nodes()
        self.error_w = []

    def rnn_cell_potential(self, en, xin):
        x = en - xin
        # return ((x @ (self.C + self.param)) * x).sum(1)
        z = F.softplus(torch.matmul(x, self.W1) + self.b1)
        for i in range(len(self.convex_modules)):
            z = self.convex_modules[i](x, z)
        w = (
            torch.matmul(z, F.softplus(self.W2))
            + torch.matmul(en, self.W3)
            + torch.matmul(xin, self.W4)
            + self.b2
        )
        return w.squeeze()

    def forward(self, e, dmodel):
        N, shat = len(e), []
        dmodel.initialize_partial_gradients(e[0].shape[0])
        self.initialize_partial_gradients()

        for n in tqdm.tqdm(range(N)):
            shatn, _ = self.rnn_cell_stress_df(e[n], dmodel.xi[n], n)
            shat.append(shatn)
            if n == 0:
                _ = dmodel.driving_force(torch.zeros_like(dmodel.xi[0]), n)
            if n < N - 1:
                # Backward Euler in general setting
                # Initial guess for time step in kinetic equation
                with torch.no_grad():
                    if n == 0:
                        guess_xi_dot = torch.zeros_like(dmodel.xi[n])
                    else:
                        guess_xi_dot = (dmodel.xi[n] - dmodel.xi[n - 1]) / dmodel.dt
                    guess = (dmodel.xi[n] + dmodel.dt * guess_xi_dot).detach()

                self.grads, error, count = [], 1.0, 0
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
                dmodel.xi[n + 1] = guess
                _ = dmodel.driving_force(guess_xi_dot.detach(), n + 1)

        dmodel.D_partial_xidot2dt = (
            torch.diff(
                torch.stack(list(dmodel.D_partial_xidot2.values()), axis=-1), dim=-1
            )
            / self.dt
        )
        return torch.stack(shat, axis=-1)

    def solve_adjoint_problem(self, shat, stress, dmodel):
        self.lam = torch.zeros_like(stress)
        N = stress.shape[-1]
        for i in range(N - 1):
            n = N - i - 2
            P = (
                dmodel.dt
                * (
                    self.w_partial_epsxi[n]
                    @ torch.unsqueeze(2 * (shat[..., n] - stress[..., n]), -1)
                )
                + dmodel.D_partial_xidot2[n] @ self.lam[..., [n + 1]]
            )
            Q = (
                dmodel.dt * (dmodel.D_partial_xidot2dt[..., n] - self.w_partial_xixi[n])
                - dmodel.D_partial_xidot2[n]
            )
            self.lam[..., n] = torch.linalg.solve(Q, -P.squeeze())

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
            A = 2 * (shat - stress)
            B = torch.stack(list(self.w_partial_epstheta[i].values()), axis=-1)
            C = self.lam
            D = torch.stack(list(self.w_partial_xitheta[i].values()), axis=-1)

            tensordot = lambda x, y: torch.tensordot(x, y, dims=([0], [0]))
            E = torch.vmap(torch.vmap(tensordot, in_dims=-1))(A, B)
            F = torch.vmap(torch.vmap(tensordot, in_dims=-1))(C, D)
            I = E + F
            grad = torch.sum(I, 1).mean(0) * self.dt
            param.grad = grad

    def rnn_cell_stress_df(self, en, xin, n, just_df=False):
        xin.requires_grad = True
        w = self.rnn_cell_potential(en, xin)

        def get_vjp(v):
            return torch.autograd.grad(
                w,
                xin,
                retain_graph=True,
                create_graph=True,
                grad_outputs=v,
            )[0].sum(0)

        shape, numel = w.shape, torch.numel(w)
        grad_outputs = F.one_hot(torch.arange(numel)).reshape(shape * 2)
        d = torch.vmap(get_vjp)(grad_outputs)

        if not (just_df):

            def get_vjp(v):
                return torch.autograd.grad(
                    w,
                    en,
                    retain_graph=True,
                    create_graph=True,
                    grad_outputs=v,
                )[0].sum(0)

            shape, numel = w.shape, torch.numel(w)
            grad_outputs = F.one_hot(torch.arange(numel)).reshape(shape * 2)
            s = torch.vmap(get_vjp)(grad_outputs)

            for i, param in enumerate(self.parameters()):

                def get_vjp(v):
                    grad = torch.autograd.grad(
                        s,
                        param,
                        retain_graph=True,
                        create_graph=False,
                        grad_outputs=v,
                        allow_unused=True,
                    )[0]
                    if grad is None:
                        grad = torch.zeros_like(param)
                    return grad

                shape, numel = s.shape, torch.numel(s)
                grad_outputs = F.one_hot(torch.arange(numel)).reshape(shape * 2)
                self.w_partial_epstheta[i][n] = torch.vmap(torch.vmap(get_vjp))(
                    grad_outputs
                )

                if self.w_partial_epstheta[i][n] is None:
                    shape = [en, param.shape[0], param.shape[1]]
                    self.w_partial_epstheta[i][n] = torch.zeros_like(shape)

                def get_vjp(v):
                    grad = torch.autograd.grad(
                        d,
                        param,
                        retain_graph=True,
                        create_graph=False,
                        grad_outputs=v,
                        allow_unused=True,
                    )[0]
                    if grad is None:
                        grad = torch.zeros_like(param)
                    return grad

                shape, numel = d.shape, torch.numel(d)
                grad_outputs = F.one_hot(torch.arange(numel)).reshape(shape * 2)
                self.w_partial_xitheta[i][n] = torch.vmap(torch.vmap(get_vjp))(
                    grad_outputs
                )

            def get_vjp(v):
                grad = torch.autograd.grad(
                    d,
                    xin,
                    retain_graph=True,
                    create_graph=False,
                    grad_outputs=v,
                    allow_unused=True,
                )[0].sum(0)
                if grad is None:
                    grad = torch.zeros_like(xin).sum(0)
                return grad

            shape, numel = d.shape, torch.numel(d)
            grad_outputs = F.one_hot(torch.arange(numel)).reshape(shape * 2)
            self.w_partial_xixi[n] = torch.vmap(torch.vmap(get_vjp))(grad_outputs)

            def get_vjp(v):
                return torch.autograd.grad(
                    d,
                    en,
                    retain_graph=True,
                    create_graph=False,
                    grad_outputs=v,
                    allow_unused=True,
                )[0].sum(0)

            shape, numel = d.shape, torch.numel(d)
            grad_outputs = F.one_hot(torch.arange(numel)).reshape(shape * 2)
            self.w_partial_epsxi[n] = torch.vmap(torch.vmap(get_vjp))(grad_outputs)
        if just_df:
            return -d
        return s, -d


class DModel(torch.nn.Module):
    def __init__(self, dt, M, layers):
        super(DModel, self).__init__()
        self.dt = dt
        # Weights for the first layer
        W1 = torch.empty(layers[0], layers[1])
        torch.nn.init.xavier_normal_(W1)
        self.W1 = torch.nn.Parameter(W1)
        self.b1 = torch.nn.Parameter(torch.randn(layers[1]))

        # Weights for the last layer
        W2 = torch.empty(layers[-2], layers[-1])
        torch.nn.init.xavier_normal_(W2)
        self.W2 = torch.nn.Parameter(W2)
        self.b2 = torch.nn.Parameter(torch.randn(layers[-1]))
        W3 = torch.empty(layers[0], layers[-1])
        torch.nn.init.xavier_normal_(W3)
        self.W3 = torch.nn.Parameter(W3)

        # Modules of the mid layers
        self.convex_modules = []
        for i in range(1, len(layers) - 2):
            self.convex_modules.append(
                ConvexModule2(layers[0], layers[i], layers[i + 1], beta=1)
            )

        self.initialize_partial_gradients(M)

    def forward(self, xidot):
        z = F.softplus(torch.matmul(xidot, self.W1) + self.b1)
        for i in range(len(self.convex_modules)):
            z = self.convex_modules[i](xidot, z)
        z = (
            torch.matmul(z, F.softplus(self.W2))
            + torch.matmul(xidot, self.W3)
            + self.b2
        )
        return z.squeeze()

    def initialize_partial_gradients(self, M):
        self.xi = {0: torch.zeros(M, 3)}
        self.D_partial_xidot2 = {}
        self.D_partial_xidottheta = []
        for param in self.parameters():
            self.D_partial_xidottheta.append({})

    def driving_force(self, xidot, n, just_df=False):
        xidot.requires_grad = True
        D = self(xidot)

        shape, numel = D.shape, torch.numel(D)
        grad_outputs = F.one_hot(torch.arange(numel)).reshape(shape * 2)

        def get_vjp(v):
            grad = torch.autograd.grad(
                D,
                xidot,
                retain_graph=True,
                create_graph=True,
                grad_outputs=v,
            )[0].sum(axis=0)
            if grad is None:
                grad = torch.zeros_like(xidot).sum(0)
            return grad

        d = torch.vmap(get_vjp)(grad_outputs)

        if just_df:
            return d

        shape, numel = d.shape, torch.numel(d)
        grad_outputs = F.one_hot(torch.arange(numel)).reshape(shape * 2)

        def get_vjp(v):
            grad = torch.autograd.grad(
                d,
                xidot,
                retain_graph=True,
                create_graph=False,
                grad_outputs=v,
            )[0].sum(axis=0)
            if grad is None:
                grad = torch.zeros_like(xidot).sum(0)
            return grad

        self.D_partial_xidot2[n] = torch.vmap(torch.vmap(get_vjp))(grad_outputs)

        for i, param in enumerate(self.parameters()):
            shape, numel = d.shape, torch.numel(d)
            grad_outputs = F.one_hot(torch.arange(numel)).reshape(shape * 2)

            def get_vjp(v):
                grad = torch.autograd.grad(
                    d,
                    param,
                    retain_graph=True,
                    create_graph=False,
                    grad_outputs=v,
                    allow_unused=True,
                )[0]
                if grad is None:
                    grad = torch.zeros_like(param)
                return grad

            self.D_partial_xidottheta[i][n] = torch.vmap(torch.vmap(get_vjp))(
                grad_outputs
            )

            if self.D_partial_xidottheta[i][n] is None:
                shape = [xidot.shape[0]] + list(param.shape)
                self.D_partial_xidottheta[i][n] = torch.zeros(shape)

        return d

    def adjoint_backprop(self, lam):
        for i, param in enumerate(self.parameters()):
            A = torch.stack(list(self.D_partial_xidottheta[i].values()), -1)
            tensordot = lambda x, y: torch.tensordot(x, y, dims=([0], [0]))
            grad = (
                torch.vmap(torch.vmap(tensordot, in_dims=-1))(A, lam)
                .sum(axis=1)
                .mean(axis=0)
                * self.dt
            )
            param.grad = grad

    def internal_variable(self):
        return torch.stack(list(self.xi.values()), axis=-1)

    def grad_at_zero(self):
        x = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
        grad = torch.autograd.grad(self(x), x, create_graph=True)[0].square().mean()
        return grad
