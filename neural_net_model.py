import torch 

class DModel(torch.nn.Module):
    def __init__(self, M, N, K=10, initial_lr = 0.5, dt = 0.4):
        super(DModel, self).__init__()
        self.K = K
        self.initial_lr = initial_lr
        self.dt = 1.0/(N-1)

        self.xi = [torch.zeros(M, 1, requires_grad=True) for i in range(N)]
        self.dxi = [torch.zeros(M, 1, requires_grad=False) for i in range(N)]

        self.optimizer = torch.optim.Adam(self.dxi, lr=0.1)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.9)

    def forward(self, en, xidot):
        return torch.square(xidot)/2.0
    
    def driving_force(self, en, xidot):
        D = self(en, xidot)
        d = torch.autograd.grad(D, xidot, retain_graph=True, create_graph=True, grad_outputs=torch.ones_like(D))[0]
        return d

class WModel(torch.nn.Module):
    def __init__(self, dmodel):
        super(WModel, self).__init__()
        factor = 3
        self.wx1 = torch.nn.Parameter(factor*torch.randn(2, 20))
        self.b1 = torch.nn.Parameter(factor*torch.randn(20))


        self.wx2 = torch.nn.Parameter(factor*torch.randn(2, 20))
        self.wz2 = torch.nn.Parameter(factor*torch.randn(20, 20))
        self.b2 = torch.nn.Parameter(factor*torch.randn(20))


        self.wx3 = torch.nn.Parameter(factor*torch.randn(2, 1))
        self.wz3 = torch.nn.Parameter(factor*torch.randn(20, 1))
        self.b3 = torch.nn.Parameter(factor*torch.randn(1))

        self.dmodel = dmodel 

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
        w_truth = 0.5*torch.square(self.E - self.XI)**2 + 0.5*torch.square(self.XI)
        const = self.rnn_cell_potential(torch.tensor([[0.0]]), torch.tensor([[0.0]]))
        w_pred= w_pred- const
        error = torch.linalg.norm(w_pred-w_truth)/(torch.sqrt(torch.tensor(self.E.shape[0])))
        return error

    def forward(self, e):
        N = len(e)
        shat = []
        dfw = []
        dfd = []
        with torch.no_grad():
            self.error_w.append(self.compute_potential_error().detach().numpy())
        for n in range(N):
            shatn, dfW = self.rnn_cell_stress_df(e[n], self.dmodel.xi[n])
            shat.append(shatn)
            if n<N-1:
                # The following code has to be moved to the DModel class. Check out multiple class inheritence. 
                self.dmodel.dxi[n].requires_grad = False
                # self.dmodel.optimizer.param_groups[0]['lr'] = self.dmodel.initial_lr
                # self.dmodel.xi[n+1] = (self.dmodel.xi[n] + self.dmodel.dt*e[n+1])/(1+2*self.dmodel.dt) 
                self.dmodel.xi[n+1] = self.dmodel.xi[n] + self.dmodel.dt*dfW  
                # xidot = (self.dmodel.xi[n+1]-self.dmodel.xi[n])/self.dmodel.dt
                # dfD = self.dmodel.driving_force(e[n], xidot)
                # dfw.append(dfW)
                # dfd.append(dfD)
        # kinetic_loss = self.kinetic_loss(torch.cat(dfw, axis=1), torch.cat(dfd, axis=1))
        return torch.cat(shat, axis=1)#, kinetic_loss
            
            
    def rnn_cell_potential(self, en, xin):
        # print(en.shape, xin.shape)
        x = torch.cat((en, xin), 1)
        z1 = torch.matmul(x, self.wx1) + self.b1
        z1 = torch.square(torch.log(1.0 + torch.exp(z1)))/100

        w2 = torch.log(1 + torch.exp(self.wz2))
        z2 = torch.matmul(z1, w2) + torch.matmul(x, self.wx2) + self.b2
        z2 = torch.square(torch.log(1.0 + torch.exp(z2)))/100

        w3 = torch.log(1 + torch.exp(self.wz3))
        z3 = torch.matmul(z2, w3) + torch.matmul(x, self.wx3) + self.b3
        w = torch.square(torch.log(1.0 + torch.exp(z3)))/100
        return w
    
    def rnn_cell_stress_df(self, en, xin):
        w = self.rnn_cell_potential(en, xin)
        s = torch.autograd.grad(w, en, retain_graph=True, create_graph=True, grad_outputs=torch.ones_like(w))[0]
        d = - torch.autograd.grad(w, xin, retain_graph=True, create_graph=True, grad_outputs=torch.ones_like(w))[0]
        return s, d

