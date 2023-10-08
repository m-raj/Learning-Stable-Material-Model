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
            return z.squeeze()
        else:
            return self.alpha1 * torch.square(xidot) / 2.0 + self.alpha2 * xidot

    def initialize_partial_gradients(self, M):
        self.xi = {0: torch.zeros(M, 3)}
        self.D_partial_xidot2 = {}
        self.D_partial_xidottheta = []
        for param in self.parameters():
            self.D_partial_xidottheta.append({})

    def driving_force(self, xidot, n, just_df=False):
        xidot.requires_grad = True
        # self.alpha.requires_grad = True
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
