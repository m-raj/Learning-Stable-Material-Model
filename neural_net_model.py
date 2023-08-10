import torch 

class DModel(torch.nn.Module):
    def __init__(self, M, N, K=10, initial_lr = 0.5, dt = 0.4):
        super(DModel, self).__init__()
        self.K = K
        self.initial_lr = initial_lr
        self.dt = 0.01

        self.xi = [torch.zeros(M, 1, requires_grad=False) for i in range(N)]
        self.dxi = [torch.zeros(M, 1, requires_grad=False) for i in range(N)]

        self.optimizer = torch.optim.Adam(self.dxi, lr=0.1)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.9)

    def forward(self, dxi_dot):
        return torch.square(dxi_dot)/2.0

class WModel(torch.nn.Module):
    def __init__(self, dmodel):
        super(WModel, self).__init__()
        self.wx1 = torch.nn.Parameter(torch.randn(2, 20))
        self.b1 = torch.nn.Parameter(torch.randn(20))


        self.wx2 = torch.nn.Parameter(torch.randn(2, 20))
        self.wz2 = torch.nn.Parameter(torch.randn(20, 20))
        self.b2 = torch.nn.Parameter(torch.randn(20))


        self.wx3 = torch.nn.Parameter(torch.randn(2, 1))
        self.wz3 = torch.nn.Parameter(torch.randn(20, 1))
        self.b3 = torch.nn.Parameter(torch.randn(1))

        self.dmodel = dmodel 
        self.dt = 0.01
        

    def forward(self, e):
        N = len(e)
        shat = []
        for n in range(N):
            shatn = self.rnn_cell_stress(e[n], self.dmodel.xi[n])
            shat.append(shatn)
            if n<N-1:
                # The following code has to be moved to the DModel class. Check out multiple class inheritence. 
                k = 0
                self.dmodel.dxi[n+1].requires_grad = True
                self.dmodel.dxi[n].requires_grad = False
                self.dmodel.optimizer.param_groups[0]['lr'] = self.dmodel.initial_lr
                while k < self.dmodel.K:
                    self.dmodel.optimizer.zero_grad()
                    w = self.rnn_cell_potential(e[n+1], self.dmodel.xi[n] + self.dmodel.dxi[n+1]) 
                    loss = torch.sum(w) + torch.sum(self.dt*self.dmodel(self.dmodel.dxi[n+1]/self.dt))
                    loss.backward(retain_graph=True)
                    self.dmodel.optimizer.step()
                    k+=1
                    self.dmodel.scheduler.step()
                self.dmodel.xi[n+1] = self.dmodel.xi[n] + self.dmodel.dxi[n+1]
                #######
            
        return torch.cat(shat, axis=1)
            
            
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
    
    def rnn_cell_stress(self, en, xin):
        s = self.rnn_cell_potential(en, xin)
        s = torch.autograd.grad(s, en, retain_graph=True, create_graph=True, grad_outputs=torch.ones_like(s))[0]
        return s
