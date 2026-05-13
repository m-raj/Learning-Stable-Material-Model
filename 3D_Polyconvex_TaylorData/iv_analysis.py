import torch, argparse, numpy as np
from sklearn.linear_model import LinearRegression
from neural_network_polyconvex import *

loss_function = LossFunction()

parser = argparse.ArgumentParser(description='postprocessing file')
parser.add_argument('--run_id1',
                    type=str,
                    help="Result Folder/Run id1")

parser.add_argument('--run_id2',
                    type=str,
                    help="Result Folder/Run id2")
args = parser.parse_args()

idx1 = torch.load(args.run_id1 + '/train_prediction.pt')['id'].numpy()
idx2 = torch.load(args.run_id2 + '/train_prediction.pt')['id'].numpy()

common_idx, comm_idx_ind1, comm_idx_ind2 = np.intersect1d(idx1, idx2, return_indices=True)


iv1 = torch.load(args.run_id1 + '/train_prediction.pt')['iv'][comm_idx_ind1]
iv2 = torch.load(args.run_id2 + '/train_prediction.pt')['iv'][comm_idx_ind2]

x = iv1.detach().numpy().reshape(-1, 6)
y = iv2.detach().numpy().reshape(-1, 6)

lin_reg = LinearRegression(fit_intercept=False)
lin_reg.fit(x, y)
y_pred = lin_reg.predict(x)

iv2_pred = y_pred.reshape(len(comm_idx_ind2), 201, 6)

iv_analysis_result_train = {'iv'+args.run_id1: iv1,
                      'iv'+args.run_id2: iv2, 
                      'iv_pred'+args.run_id1: iv2_pred}

print("Number of common index in train", len(comm_idx_ind1))
print(loss_function.L2RelativeError(iv2, iv2_pred, reduction='mean'))

common_val_idx, comm_idx_ind1, comm_idx_ind2 = np.intersect1d(idx1, idx2, return_indices=True)
idx1 = torch.load(args.run_id1 + '/val_prediction.pt')['id'].numpy()
idx2 = torch.load(args.run_id2 + '/val_prediction.pt')['id'].numpy()
common_idx, comm_idx_ind1, comm_idx_ind2 = np.intersect1d(idx1, idx2, return_indices=True)
iv1 = torch.load(args.run_id1 + '/val_prediction.pt')['iv'][comm_idx_ind1]
iv2 = torch.load(args.run_id2 + '/val_prediction.pt')['iv'][comm_idx_ind2]
x = iv1.detach().numpy().reshape(-1, 6)
y_pred = lin_reg.predict(x)
iv2_pred = y_pred.reshape(len(comm_idx_ind2), 201, 6)

iv_analysis_result_val = {'iv'+args.run_id1: iv1,
                      'iv'+args.run_id2: iv2, 
                      'iv_pred'+args.run_id1: iv2_pred}

print("number of common index val", len(comm_idx_ind1))
print(lin_reg.coef_)
print()
print(lin_reg.intercept_)
print(loss_function.L2RelativeError(iv2, iv2_pred, reduction='mean'))
torch.save(iv_analysis_result_train, args.run_id2 + '/iv_analysis_train.pt')
torch.save(iv_analysis_result_val, args.run_id2 + '/iv_analysis_val.pt')
