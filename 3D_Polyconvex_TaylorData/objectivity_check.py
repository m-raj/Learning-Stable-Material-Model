import torch, argparse, json
from torch.utils.data import DataLoader
from neural_network_polyconvex import *
import utilities as util
import scipy as sp

torch.set_printoptions(precision=8)

parser = argparse.ArgumentParser(description='postprocessing file')
parser.add_argument('--run_id',
                    type=str,
                    help="Result Folder/Run id")
args = parser.parse_args()
with open(args.run_id + '/config.txt', 'r') as f:
    args.__dict__ = json.load(f)

dataset_files=[args.data_folder+'/F_vec.pt',
                args.data_folder+'/P2.pt',
                args.data_folder+'/detF.pt',
                args.data_folder+'/P1.pt']

train_index = args.train_index
val_index = args.val_index

F_vec = torch.load(dataset_files[0])[train_index]
F_mat = util.vectomat(F_vec)

print(F_mat.shape)
print(F_vec.shape)
# train_data = MaterialDataset(dataset_files, train_index, args.dtype, args.device)
# val_data = MaterialDataset(dataset_files, val_index, args.dtype, args.device)

# train_dataloader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
# val_dataloader = DataLoader(val_data, batch_size=args.batch_size, shuffle=True)

# # Initializaiton of models
# nnmodel = ConstitutiveModel(
#     wlayers=[13+args.niv, args.wbreadth, 1],
#     dlayers=[args.niv, args.dbreadth, 1],
#     niv=args.niv,
#     dt = args.time_step,
#     dtype=args.dtype,
#     device=args.device,
#     )

# hmodel = HydrostaticModel(
#     args.hbreadth,
#     dtype=args.dtype,
#     device=args.device)

# nnmodel.load_state_dict(torch.load(args.run_id + '/constituitive_model.pt'))
# hmodel.load_state_dict(torch.load(args.run_id+'/hydrostatic_model.pt'))

# nnmodel.eval()
# hmodel.eval()
# train_prediction = predict((nnmodel, hmodel), train_dataloader, count=torch.inf)
# util.computePK(train_prediction)
# lossfunction = LossFunction()
# f = open(args.run_id + '/result.txt', 'w')


# print('hyd_train\t', lossfunction.L2RelativeError(train_prediction['hyd'], train_prediction['hydshat'], reduction='mean').item(), file=f)
# print('dev_train\t', lossfunction.L2RelativeError(train_prediction['dev'], train_prediction['devshat'], reduction='mean').item(), file=f)
# print('pk_train\t', lossfunction.L2RelativeError(train_prediction['pk'], train_prediction['pkhat'], reduction='mean').item(), file=f)


# val_prediction = predict((nnmodel, hmodel), val_dataloader, count=torch.inf)
# util.computePK(val_prediction)

# print()
# print('hyd_val\t', lossfunction.L2RelativeError(val_prediction['hyd'], val_prediction['hydshat'], reduction='mean').item(), file=f)
# print('dev_val\t', lossfunction.L2RelativeError(val_prediction['dev'], val_prediction['devshat'], reduction='mean').item(), file=f)
# print('pk_val\t', lossfunction.L2RelativeError(val_prediction['pk'], val_prediction['pkhat'], reduction='mean').item(), file=f)

# torch.save(train_prediction, args.run_id + '/train_prediction.pt')
# torch.save(val_prediction, args.run_id + '/val_prediction.pt')
# f.close()

# print('Done')