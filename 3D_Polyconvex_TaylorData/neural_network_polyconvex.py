import torch 
from torch.utils.data import Dataset
import wandb, os, glob

def vectomat(vec, device, dtype):
    Mat = torch.zeros(vec.shape[0], 3, 3, device=device, dtype=dtype)
    Mat[:,0,0] = vec[:,0] 
    Mat[:,0,1] = vec[:,1] 
    Mat[:,1,0] = vec[:,1] 
    Mat[:,0,2] = vec[:,2] 
    Mat[:,2,0] = vec[:,2] 
    Mat[:,1,1] = vec[:,3] 
    Mat[:,1,2] = vec[:,4] 
    Mat[:,2,1] = vec[:,4]
    Mat[:,2,2] = vec[:,5] 
    return Mat

def mattovec(Mat, device, dtype):
    vec = torch.zeros(Mat.shape[0], 6, device=device, dtype=dtype)
    vec[:,0] = Mat[:,0,0] 
    vec[:,1] = Mat[:,0,1] 
    vec[:,2] = Mat[:,0,2] 
    vec[:,3] = Mat[:,1,1] 
    vec[:,4] = Mat[:,1,2] 
    vec[:,5] = Mat[:,2,2] 
    return vec

class ReLUSquared(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.pow(torch.nn.functional.relu(x), 2.0)
    
class SoftReLUSquared(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.log(1 + torch.exp(torch.square(x)))
    
class WeightActivation(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.square(x)
    
class ConvexLayer(torch.nn.Module):
    def __init__(self, dimin, dimout, device, dtype, bias=True):
        super().__init__()
        k = 1.0/torch.sqrt(torch.tensor(dimin))
        self.weight = torch.nn.Parameter(torch.nn.init.uniform_(torch.empty(dimin, dimout, device=device, dtype=dtype), -k, k))
        if bias:
            self.bias = torch.nn.Parameter(torch.nn.init.uniform_(torch.empty(dimout, device=device, dtype=dtype), -k, k))
        else:
            self.bias = 0
        self.weight_activation = WeightActivation()

    def forward(self, x):
        weight = self.weight_activation(self.weight)
        return torch.matmul(x, weight) + self.bias
    
class InvertibleCurlFreeMap(torch.nn.Module):
    def __init__(self, dimin, dimhid, device, dtype, bias=True, invertible=False):
        '''This Module class parameterizes an invertible curl free map. The dimensionality
        of input and output spaces is 'dimin'. This is a single layer neural network.
        The number of hidden nodes is dimhid.'''
        super().__init__()
        k = 1.0 / torch.sqrt(torch.tensor(dimin))
        self.A = torch.nn.Parameter(
            torch.nn.init.uniform_(
                torch.empty(dimin, dimhid, device=device, dtype=dtype), -k, k
            )
        )
        if bias:
            self.bias = torch.nn.Parameter(
                torch.nn.init.uniform_(
                    torch.empty(dimhid, device=device, dtype=dtype), -k, k
                )
            )
        else:
            self.bias = 0

        self.P = torch.nn.Parameter(
            torch.nn.init.uniform_(
                torch.empty(dimhid, device=device, dtype=dtype), -k, k
            )
        )

        self.activation = torch.nn.Softplus()

        self.invertible = invertible

    def forward(self, x):
        l = self.activation(torch.matmul(x, self.A) + self.bias)
        if self.invertible:
            P = self.weight_activation(self.P)
            return torch.matmul(l * P, self.A.mT)
        return torch.matmul(l * self.P, self.A.mT)

    def weight_activation(self, x):
        return torch.abs(x)
    
class HydrostaticModel(torch.nn.Module):
    def __init__(self, nodes, dtype, device):
        super(HydrostaticModel, self).__init__()
        self.dtype = torch.float32 if dtype=='float32' else torch.float64
        self.device = device
        self.layers = InvertibleCurlFreeMap(1, nodes, invertible=True, device=self.device, dtype=self.dtype)

    # def initialize_layers(self, layers):
    #     module = torch.nn.ModuleList()
    #     for i in range(len(layers)-1):
    #         module.append(torch.nn.Linear(layers[i], layers[i+1], device=self.device, dtype=self.dtype))
    #         if i < len(layers)-2:
    #             module.append(torch.nn.Softplus())
    #     return module
    
    def forward(self, x):
        correction1 = self.G1(x)
        correction2 = self.G2(x)
        x = self.layers(x)
        return x + correction2 + correction1
    
    def G1(self, x, n=1, fac=0.8, det_min=0.4586):
        return - torch.pow(det_min/x*fac, n)
    
    def G2(self, eps, n=3, r0=3, beta=4.0):
        eps_tilde = torch.abs(eps/r0)
        alpha = r0/beta/n
        return alpha*beta*n*torch.abs(eps)**(n-2)*eps/(r0**n*(1 + torch.exp(-beta*(torch.pow(eps_tilde, n) - 1.0))))*eps


    
class ConstitutiveModel(torch.nn.Module):
    def __init__(self, wlayers, dlayers, niv, dt, dtype, device):
        super(ConstitutiveModel, self).__init__()
        self.dt = dt 
        self.dtype = torch.float32 if dtype=='float32' else torch.float64
        self.device = device
        self.niv = niv
        wlayers1 = wlayers
        self.wlayers1 = self.initialize_wlayers(wlayers1)
        self.dlayers = self.initialize_dlayers(dlayers)
        
    def initialize_wlayers(self, layers):
        # if potential == 'free_energy_potential' or potential == 'kinetic_potential':
        module = torch.nn.ModuleList()
        for i in range(len(layers)-2):
            module.append(torch.nn.Linear(layers[i], layers[i+1], device=self.device, dtype=self.dtype))
            module.append(ReLUSquared())
        module.append(ConvexLayer(layers[-2], layers[-1], device=self.device, dtype=self.dtype))
        return module
    
    def initialize_dlayers(self, layers):
        module = torch.nn.ModuleList()
        for i in range(len(layers)-2):
            module.append(torch.nn.Linear(layers[i], layers[i+1], device=self.device, dtype=self.dtype))
            module.append(ReLUSquared())
        module.append(ConvexLayer(layers[-2], layers[-1], device=self.device, dtype=self.dtype, bias=False))
        return module
    
    def compute_determinant(self, eps):
        E0 = torch.tensor([1, 0, 0, 0, 0, 0], dtype=self.dtype, device=self.device)
        E1 = torch.tensor([0, 1, 0, 0, 0, 0], dtype=self.dtype, device=self.device)
        E2 = torch.tensor([0, 0, 1, 0, 0, 0], dtype=self.dtype, device=self.device)
        E3 = torch.tensor([0, 0, 0, 1, 0, 0], dtype=self.dtype, device=self.device)
        E4 = torch.tensor([0, 0, 0, 0, 1, 0], dtype=self.dtype, device=self.device)
        E5 = torch.tensor([0, 0, 0, 0, 0, 1], dtype=self.dtype, device=self.device)

        P = torch.stack((E0, E1, E2, E2, E4, E5), axis=0)
        Q = torch.stack((E3, E4, E1, E2, E4, E1), axis=0)
        R = torch.stack((E5, E2, E4, -E3, -E0, -E1), axis=0)

        det = ((eps@P.T) * (eps@Q.T) * (eps@R.T)).sum(-1, keepdim=True)
        return det 
    
    def compute_minor_det(self, F):
        E0 = torch.tensor([1.0, 0, 0, 0, 0, 0], dtype=self.dtype, device=self.device)
        E1 = torch.tensor([0, 1.0, 0, 0, 0, 0], dtype=self.dtype, device=self.device)
        E2 = torch.tensor([0, 0, 1.0, 0, 0, 0], dtype=self.dtype, device=self.device)
        E3 = torch.tensor([0, 0, 0, 1.0, 0, 0], dtype=self.dtype, device=self.device)
        E4 = torch.tensor([0, 0, 0, 0, 1.0, 0], dtype=self.dtype, device=self.device)
        E5 = torch.tensor([0, 0, 0, 0, 0, 1.0], dtype=self.dtype, device=self.device)

        A = torch.stack((E3, -E1, E1, E0, -E0, E0), axis=0)
        B = torch.stack((E5, E5, E4, E5, E4, E3), axis=0)

        C = torch.stack((E4, -E2, E2, E2, -E1, E1), axis=0)
        D = torch.stack((E4, E4, E3, E2, E2, E1), axis=0)

        adj = (F@A.T) * (F@B.T) - (F@C.T) * (F@D.T)

        A1 = torch.stack((E0, E1, E2, E2, E4, E5), axis=0)
        B1 = torch.stack((E3, E4, E1, E2, E4, E1), axis=0)
        C1 = torch.stack((E5, E2, E4, -E3, -E0, -E1), axis=0)

        det = ((F@A1.T) * (F@B1.T) * (F@C1.T)).sum(-1, keepdim=True)

        return adj, det

    def free_energy_potential(self, eps, adj, det, xi):
        eye =  torch.tensor([[1, 0, 0, 1, 0, 1]], dtype=self.dtype, device=self.device)
        eye_adj, eye_det = self.compute_minor_det(eye)
        x = torch.cat((eps-eye, adj-eye_adj, det-eye_det, xi), axis=-1)
        for layer in self.wlayers1:
            x = layer(x)
        return x 

    def stress_cell(self, eps, xi):
 
        adj, det = self.compute_minor_det(eps)
        eps = eps.detach()
        adj = adj.detach()
        det = det.detach()
        eps.requires_grad = True
        adj.requires_grad = True
        det.requires_grad = True
        x = self.free_energy_potential(eps, adj, det, xi).sum()
        x1, x2, x3, df = torch.autograd.grad(x, [eps, adj, det, xi], retain_graph=False, create_graph=False, materialize_grads=True)

        c1, c2, c3 = self.G2(torch.cat((eps, adj, det), axis=1)).split([6, 6, 1], dim=1)

        x1 = x1 + c1
        x2 = x2 + c2
        x3 = x3 + c3
        eps_inv = adj/det
        Eps_inv = vectomat(eps_inv, self.device, self.dtype)
        X2 = vectomat(x2, device=self.device, dtype=self.dtype)
        weights = torch.tensor([[1, 2, 2, 1, 2, 1]], dtype=self.dtype, device=self.device)
        stress = x1 + (x3*det + (x2*eps_inv)@weights.mT)*eps_inv  - det*mattovec(torch.einsum('mip,mpq,mqj->mij', Eps_inv, X2, Eps_inv), dtype=self.dtype, device=self.device)
        return stress , df
    

    def dissipation_potential(self, d):
        Dstar = self.dlayers[0](d)
        for i in range(1, len(self.dlayers)):
            Dstar = self.dlayers[i](Dstar)
        return Dstar

    def internal_variable_increment(self, d):
        d.requires_grad_(True)
        Dstar = self.dissipation_potential(d).sum()
        df = torch.autograd.grad(Dstar, d, retain_graph=False, create_graph=False, materialize_grads=True)[0]
        df = df + self.dissipation_growth(d)
        return df

    def dissipation_growth(self, d, n=3, r0=2, beta=4.0):
        d_norm = torch.linalg.norm(g, dim=-1, keepdim=True)
        t = d_norm/r0
        alpha = r0/beta/n
        return alpha*beta*n*d_norm**(n-2)*d/(r0**n*(1 + torch.exp(-beta*(torch.pow(t, n) - 1.0))))
    
    def dissipation_at_zero(self):
        x = torch.zeros(1, self.niv, requires_grad=False, device=self.device, dtype=self.dtype)
        return self.dissipation_potential(x)
    
    def free_energy_at_eye(self):
        eps = torch.tensor([[1, 0, 0, 1, 0, 1]], dtype=self.dtype, device=self.device)
        xi = torch.zeros(1, self.niv, requires_grad=False, device=self.device, dtype=self.dtype) 
        return self.free_energy_potential(eps, xi) 

    def stress_at_eye(self):
        eps = torch.tensor([[1, 0, 0, 1, 0, 1]], dtype=self.dtype, device=self.device, requires_grad=True)
        xi = torch.zeros(1, self.niv, requires_grad=False, device=self.device, dtype=self.dtype) 
        w = self.free_energy_potential(eps, xi).sum()
        return torch.autograd.grad(w, eps, create_graph=False)[0]
    
    def initialize_internal_variable(self, batch_size, niv):
        self.iv = [torch.zeros(batch_size, niv, device=self.device, dtype=self.dtype, requires_grad=True)]
    
    def internal_variable(self):
        return torch.stack(self.iv, axis=1)
    
    def forward(self, eps):
        batch_size, time_steps = eps.shape[0], eps.shape[1]
        self.initialize_internal_variable(batch_size, self.niv)
        shat = [] # Predicted stress
        for i in range(time_steps):
            shatn, df = self.stress_cell(eps[:,i], self.iv[i])
            increment = self.internal_variable_increment(-df)
            if i<time_steps-1:
                self.iv.append(self.iv[i] + self.dt*increment)
            shat.append(shatn)
        return torch.stack(shat, axis=1)
    
    def G2(self, g, n=3, r0=2, beta=4.0):
        g_norm = torch.linalg.norm(g, dim=-1, keepdim=True)
        t = g_norm/r0
        alpha = r0/beta/n
        return alpha*beta*n*g_norm**(n-2)*g/(r0**n*(1 + torch.exp(-beta*(torch.pow(t, n) - 1.0))))


    def dissipation_grad_at_zero_norm(self):
        x = torch.zeros(1, self.niv, requires_grad=True, device=self.device, dtype=self.dtype)
        grad = torch.autograd.grad(self.dissipation_potential(x), x, retain_graph=False, create_graph=False)[0].square().mean()
        return grad 
    
    def potential_grad_at_zero_norm(self):
        eps = torch.zeros(1, 6, requires_grad=True, device=self.device, dtype=self.dtype)
        xi = torch.zeros(1, self.niv, requires_grad=True, device=self.device, dtype=self.dtype)
        grad = torch.autograd.grad(self.free_energy_cell(eps, xi), xi, retain_graph=False, create_graph=False)[0].square().mean()
        return grad 
    
class MaterialDataset(Dataset):
    def __init__(self, file, index, dtype, device):
        super(MaterialDataset, self).__init__()
        self.index = index
        self.device = device
        self.dtype = torch.float32 if dtype == 'float32' else torch.float64
        self.eps = torch.load(file[0])[self.index]
        self.stress = torch.load(file[1])[self.index]
        self.deteps = torch.load(file[2])[self.index]
        self.s1 = torch.load(file[3])[self.index]
        
    def assert_dtype_device(self, tensor):
        if not(tensor.dtype == self.dtype):
            if self.device:
                return tensor.to(self.dtype).to(self.device)
            else:
                return tensor.to(self.dtype)
        elif self.device:
            return tensor.to(self.device)
    

    def __len__(self):
        return len(self.index)
    

    def __getitem__(self, idx):
        eps, stress = self.eps[idx], self.stress[idx]
        eps, stress = map(self.assert_dtype_device, [eps, stress])
        deteps, s1 = map(self.assert_dtype_device, [self.deteps[idx], self.s1[idx]])
        eps.requires_grad = True
        return self.index[idx], eps, stress, deteps, s1/deteps
    
class LossFunction(torch.nn.Module):
    def __init__(self):
        super(LossFunction, self).__init__()
        
    def L2NormSquared(self, x):
        return torch.mean(torch.sum(torch.square(x), dim=2), dim=1)
    
    def L2RelativeErrorSquared(self, x, y, reduction='mean'):
        error = x - y
        rel_error = self.L2NormSquared(error)/self.L2NormSquared(x)
        if reduction == 'mean':
            return torch.mean(rel_error)
        elif not(reduction):
            return rel_error
        else:
            print('Not a valid reduction method: ' + reduction)
            
    def L2RelativeError(self, x, y, reduction=None):
        error = x - y
        rel_error = torch.sqrt(self.L2NormSquared(error)/self.L2NormSquared(x))
        if reduction == 'mean':
            return torch.mean(rel_error)
        elif not(reduction):
            return rel_error
        else:
            print('Not a valid reduction method: ' + reduction)
            
    def L2ErrorSquared(self, x, y, reduction=None):
        error = self.L2NormSquared(x - y)
        if not(reduction):
            return error
        elif reduction=='mean':
            return torch.mean(error)
        elif reduction=='sum':
            return torch.sum(error)
        
    def L2Error(self, x, y, reduction=None):
        error = torch.sqrt(self.L2NormSquared(x, y))
        if not(reduction):
            return error
        elif reduction=='mean':
            return torch.mean(error)
        elif reduction=='sum':
            return torch.sum(error)
        
    def forward(self, x, y):
        return self.L2ErrorSquared(x, y, reduction='mean')
    
    def L2WeightedRelativeError(self, x, y):
        error = x - y
        num = torch.mean(torch.square(error), dim=1)
        den = torch.mean(torch.square(x), dim=1)
        return torch.mean(torch.mean(num/(den+1.0e-6), dim=1), dim=0)
        
def train_step(models, eps_deteps, dev_hyd, optimizers, loss_function):
    nnmodel, hmodel = models
    optimizer1, optimizer2 = optimizers

    eps, deteps = eps_deteps
    dev, hyd = dev_hyd

    devshat = nnmodel(eps)
    devloss = loss_function.L2RelativeErrorSquared(dev, devshat)
    devloss.backward()
    torch.nn.utils.clip_grad_value_(nnmodel.parameters(), 1.0)
    optimizer1.step()
    optimizer1.zero_grad()

    hydshat = hmodel(deteps)
    hydloss = loss_function.L2ErrorSquared(hyd, hydshat, 'mean')
    hydloss.backward()
    optimizer2.step()
    optimizer2.zero_grad()

    with torch.no_grad():
        rel_error = loss_function.L2RelativeError(dev, devshat, reduction='mean')
        hrel_error = loss_function.L2RelativeError(hyd, hydshat, 'mean')
    return {
            'DevLossFunctionTrain': devloss.item(),
            'HydLossFunctionTrain': hydloss.item(),
            'DevL2RelativeErrorTrain': rel_error.item(),
            'HydL2RelativeErrorTrain': hrel_error.item(),
            'DevLearningRate': optimizer1.param_groups[0]['lr'],
            'HydLearningRate': optimizer2.param_groups[0]['lr'],
}

def validation_step(models, eps_deteps, dev_hyd, loss_function):
    nnmodel, hmodel = models

    eps, deteps = eps_deteps
    dev, hyd = dev_hyd
    devshat = nnmodel(eps)
    devloss = loss_function.L2RelativeErrorSquared(dev, devshat)

    hydshat = hmodel(deteps)
    hydloss = loss_function.L2ErrorSquared(hyd, hydshat, 'mean')

    rel_error = loss_function.L2RelativeError(dev, devshat, reduction='mean')
    hrel_error = loss_function.L2RelativeError(hyd, hydshat, 'mean')

    return {
            'DevLossFunctionVal': devloss.item(),
            'HydLossFunctionVal': hydloss.item(),
            'DevL2RelativeErrorVal': rel_error.item(),
            'HydL2RelativeErrorVal': hrel_error.item(),
            }


def predict(models, dataloader, count=0):
    hydshat = []
    hyd = []
    devshat = []
    eps = []
    deteps = []
    dev = []
    iv = []
    ids = []
    nnmodel, hmodel = models
    for i, (idx, epsi, devi, detepsi, hydi) in enumerate(dataloader):
        if i>count:
            break
        devshati = nnmodel(epsi)
        hydshati = hmodel(detepsi)
        ivi = nnmodel.internal_variable()

        devshat.append(devshati.cpu().detach())
        dev.append(devi.cpu().detach())

        hyd.append(hydi.cpu().detach())
        hydshat.append(hydshati.cpu().detach())
        eps.append(epsi.cpu().detach())
        deteps.append(detepsi.cpu().detach())
        iv.append(ivi.cpu().detach())
        ids.append(idx.cpu().detach())
        torch.cuda.empty_cache() 
        
    devshat, eps, deteps, dev, iv, ids, hydshat, hyd = map(lambda x: torch.cat(x, axis=0), [devshat, eps, deteps, dev, iv, ids, hydshat, hyd])
    return {'devshat': devshat, 'eps': eps, 'dev': dev, 'iv': iv, 'id': ids, 'hydshat':hydshat, 'hyd': hyd, 'deteps': deteps}


def save_model_and_prediction(epoch, scores, run, models, train_dataloader, val_dataloader=None, flags=[True, True]):
    hyd_score, dev_score = scores
    if not(os.path.isdir(run.name)):
        os.mkdir(run.name)
    if flags[1]:
        for file in glob.glob(run.name + f"/constituitive_model_*.pt"):
            os.remove(file)
        torch.save(models[0].state_dict(), run.name + f"/constituitive_model_epoch={epoch}_rel_error={dev_score}.pt")
    if flags[0]:
        for file in glob.glob(run.name + f"/hydrostatic_model_*.pt"):
            os.remove(file)
        torch.save(models[1].state_dict(), run.name + f"/hydrostatic_model_epoch={epoch}_rel_error={hyd_score}.pt")
    prediction = predict(models, train_dataloader)
    torch.save(prediction, run.name + '/train_prediction.pt')
    prediction = predict(models, val_dataloader)
    torch.save(prediction, run.name + '/val_prediction.pt')

def training_loop(models, train_dataloader, val_dataloader, optimizer, scheduler, loss_function, run):
    hyd_ref = float('inf')
    dev_ref = float('inf')
    flags = [True, True]
    lr_flag = True
    lr_flag2 = True
    for epoch in range(run.config['epochs']):
        if not(epoch%10):
            val_devloss = 0
            val_devrelerror = 0
            val_hydloss = 0
            val_hydrelerror = 0
            for i, (idx, eps, stress, deteps, s1) in enumerate(val_dataloader):
                val_log = validation_step(models, (eps, deteps), (stress, s1), loss_function)
                val_devloss += val_log['DevLossFunctionVal']
                val_devrelerror += val_log['DevL2RelativeErrorVal']
                val_hydloss += val_log['HydLossFunctionVal']
                val_hydrelerror += val_log['HydL2RelativeErrorVal']
            val_log = {
                    'DevLossFunctionVal':val_devloss/(i+1),
                    'DevL2RelativeErrorVal': val_devrelerror/(i+1),
                    'HydLossFunctionVal': val_hydloss/(i+1),
                    'HydL2RelativeErrorVal': val_hydrelerror/(i+1),
                    }
            if val_log['HydL2RelativeErrorVal'] < 0.06 and lr_flag:
                print('Updating learning rate')
                lr_flag = False
                for param_group in optimizer[1].param_groups:
                    param_group['lr'] = 0.002
            
            if val_log['HydL2RelativeErrorVal'] < 0.02 and lr_flag2:
                print('Updating learning rate')
                lr_flag2 = False
                for param_group in optimizer[1].param_groups:
                    param_group['lr'] = 0.0005
    
        for i, (_, eps, stress, deteps, s1) in enumerate(train_dataloader):
            train_log = train_step(models, (eps, deteps), (stress, s1), optimizer, loss_function)
            train_log.update(val_log)
            wandb.log(train_log)
        scheduler[0].step()
        scheduler[1].step()
        
            
        if not(epoch%5):
            if hyd_ref>val_log['HydL2RelativeErrorVal']:
                hyd_ref = val_log['HydL2RelativeErrorVal']
                flags[0] = True
            else:
                flags[0] = False
            if dev_ref>val_log['DevL2RelativeErrorVal']:
                dev_ref = val_log['DevL2RelativeErrorVal']
                flags[1] = True
            else:
                flags[1] = False
            if flags[0] or flags[1]:
                scores = (hyd_ref, dev_ref)
                save_model_and_prediction(epoch, scores, run, models, train_dataloader, val_dataloader, flags)

def intialize_wandb(
    project_id,
    run_id,
    config
):
    wandb.login()
    run = wandb.init(
        project=project_id,
        name=run_id,
        config=config
    )
    return run