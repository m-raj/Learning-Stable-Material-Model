import numpy as np
import matplotlib.pyplot as plt
import torch 
torch.set_default_dtype(torch.float64)

T = 1
SN = 11 # Points for sampling
nt = np.linspace(0, 1, SN) # points for sampling
dt = 0.02 # time step
t = np.arange(0, T, dt) # time points
n_samples = 1 # Number of samples

sample_e = np.random.uniform(-1, 1, (n_samples, SN-2))
sample_e = np.concatenate((np.zeros((n_samples, 1)), sample_e, np.zeros((n_samples, 1))), axis=1)
strain = np.vstack([np.interp(t, nt, sample_e[i]) for i in range(sample_e.shape[0])])
e = [torch.tensor(strain[:,i].reshape(-1,1), requires_grad=True) for i in range(strain.shape[1])]


stress = np.zeros_like(strain)
internal_variable = np.zeros_like(strain)
for i in range(stress.shape[1]-1):
    internal_variable[:, i+1] = (internal_variable[:, i] + dt*strain[:,i])/(1+2*dt)
    stress[:, i+1] = strain[:,i+1] - internal_variable[:, i+1]
stress = torch.tensor(stress)


plt.figure(figsize=(5,5))
plt.plot(t, strain[0], 'o-', markersize=1, color='k', label='strain')
plt.plot(t, stress[0], 'o-', markersize=1, color='k', label='stress')
plt.tight_layout()
plt.savefig('sample_stress_strain.png')


class WModel(torch.nn.Module):
    def __init__(self, dmodel):
        super(WModel, self).__init__()
        self.w1 = torch.nn.Parameter(torch.randn(2, 10))
        self.b1 = torch.nn.Parameter(torch.randn(10))
        self.w2 = torch.nn.Parameter(torch.randn(10, 10))
        self.b2 = torch.nn.Parameter(torch.randn(10))
        self.w3 = torch.nn.Parameter(torch.randn(10, 1))
        self.w4 = torch.nn.Parameter(torch.randn(2, 1))
        self.b3 = torch.nn.Parameter(torch.randn(1))

        self.dmodel = dmodel 

    def forward(self, e):
        N = len(e)
        shat = [torch.tensor([[0]])]
        for n in range(N-1):
            shat.append(self.rnn_cell(e[n], self.dmodel.xi[n]))
            loss_a = torch.sum(self.rnn_cell(e[n+1], self.dmodel.xi[n] + self.dmodel.dxi[n+1])) 
            self.dmodel.step(loss_a, n)
        return torch.cat(shat, axis=1)
            
            
    def rnn_cell(self, en, xin):
        x = torch.cat((en, xin), 1)
        z1 = torch.matmul(x, self.w1) + self.b1
        w2 = torch.log(1 + torch.exp(self.w2))
        z2 = torch.matmul(z1, w2) + self.b2
        z2 = torch.square(torch.log(1 + torch.exp(z2)))
        w3 = torch.log(1 + torch.exp(self.w3))
        z3 = torch.matmul(z2, w3) + torch.matmul(x, self.w4) + self.b3
        z3 = torch.square(torch.log(1 + torch.exp(z3)))
        z3 = torch.autograd.grad(z3, en, retain_graph=True, create_graph=True, grad_outputs=torch.zeros_like(z3))[0]
        return z3


class DModel(torch.nn.Module):
    def __init__(self, M, N, K=300, initial_lr = 0.5, dt = 0.4):
        super(DModel, self).__init__()
        self.K = K
        self.xi = [torch.zeros(M, 1, requires_grad=True) for i in range(N)]
        self.dxi = [torch.zeros(M, 1, requires_grad=True) for i in range(N)]
        self.optimizer = torch.optim.Adam(self.dxi, lr=initial_lr)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
        self.initial_lr = initial_lr
        self.dt = 0.01
        
    def forward(self, dxi_dot):
        return torch.square(dxi_dot)/2.0

    def step(self, loss_a, n):
        self.optimizer.param_groups[0]['lr'] = self.initial_lr  
        k = 0   
        while k < self.K:
            self.optimizer.zero_grad()
            loss = loss_a + torch.sum(self.dt*self(self.dxi[n+1]/self.dt))
            loss.backward(retain_graph=True)
            self.optimizer.step()
            self.xi[n+1] = self.xi[n] + self.dxi[n+1]
            k+=1
            self.scheduler.step()
N = len(e)
M = len(e[0])
dmodel = DModel(M, N)
wmodel = WModel(dmodel)
alpha = torch.tensor(0.01)
stress_loss = torch.nn.MSELoss()

stress_optimizer = torch.optim.Adam(wmodel.parameters(), lr=0.005)
for epoch in range(1):
    shat = wmodel(e)
    stress_optimizer.zero_grad()
    stress_loss_value = stress_loss(shat, stress)
    stress_loss_value.backward()
    stress_optimizer.step()
    print(stress_loss_value)


