import torch 
def vectomat(vec):
    Mat = torch.zeros(vec.shape[0], vec.shape[1], 3, 3)
    Mat[:,:,0,0] = vec[:,:,0] 
    Mat[:,:,0,1] = vec[:,:,1] 
    Mat[:,:,1,0] = vec[:,:,1] 
    Mat[:,:,0,2] = vec[:,:,2] 
    Mat[:,:,2,0] = vec[:,:,2] 
    Mat[:,:,1,1] = vec[:,:,3] 
    Mat[:,:,1,2] = vec[:,:,4] 
    Mat[:,:,2,1] = vec[:,:,4]
    Mat[:,:,2,2] = vec[:,:,5] 
    return Mat

def mattovec(Mat):
    vec = torch.zeros(Mat.shape[0], Mat.shape[1], 6)
    vec[:,:,0] = Mat[:,:,0,0] 
    vec[:,:,1] = Mat[:,:,0,1] 
    vec[:,:,2] = Mat[:,:,0,2] 
    vec[:,:,3] = Mat[:,:,1,1] 
    vec[:,:,4] = Mat[:,:,1,2] 
    vec[:,:,5] = Mat[:,:,2,2] 
    return vec

def compute_determinant(eps):
    E0 = torch.tensor([1, 0, 0, 0, 0, 0], dtype=torch.float32)
    E1 = torch.tensor([0, 1, 0, 0, 0, 0], dtype=torch.float32)
    E2 = torch.tensor([0, 0, 1, 0, 0, 0], dtype=torch.float32)
    E3 = torch.tensor([0, 0, 0, 1, 0, 0], dtype=torch.float32)
    E4 = torch.tensor([0, 0, 0, 0, 1, 0], dtype=torch.float32)
    E5 = torch.tensor([0, 0, 0, 0, 0, 1], dtype=torch.float32)

    P = torch.stack((E0, E1, E2, E2, E4, E5), axis=0)
    Q = torch.stack((E3, E4, E1, E2, E4, E1), axis=0)
    R = torch.stack((E5, E2, E4, -E3, -E0, -E1), axis=0)

    det = ((eps@P.T) * (eps@Q.T) * (eps@R.T)).sum(-1, keepdim=True)
    return det

def computePK(prediction, pred_q = True):
    hyd, detc, c, dev = prediction['hyd'], prediction['deteps'], prediction['eps'], prediction['dev']
    hyd_detc = hyd*detc
    C = vectomat(c)
    pk = mattovec(hyd_detc[:,:,:,None]*torch.linalg.inv(C)) + dev
    prediction.update({'pk':pk})

    if pred_q:
        hyd, dev = prediction['hydshat'], prediction['devshat']
        hyd_detc = hyd*detc
        pkhat = mattovec(hyd_detc[:,:,:,None]*torch.linalg.inv(C)) + dev
        prediction.update({'pkhat':pkhat})