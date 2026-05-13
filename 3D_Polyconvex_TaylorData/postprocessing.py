import torch, argparse, json
from torch.utils.data import DataLoader
from neural_network_polyconvex import *
import utilities as util, glob

torch.set_printoptions(precision=8)

parser = argparse.ArgumentParser(description='postprocessing file')
parser.add_argument('--run_id',
                    type=str,
                    help="Result Folder/Run id")
args = parser.parse_args()
args.device = 'cuda'
with open(args.run_id + '/config.txt', 'r') as f:
    args.__dict__ = json.load(f)

dataset_files=[args.data_folder+'/F_vec.pt',
                args.data_folder+'/P2.pt',
                args.data_folder+'/detF.pt',
                args.data_folder+'/P1.pt']

train_index = args.train_index
val_index = args.val_index
train_data = MaterialDataset(dataset_files, train_index, args.dtype, args.device)
val_data = MaterialDataset(dataset_files, val_index, args.dtype, args.device)

train_dataloader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
val_dataloader = DataLoader(val_data, batch_size=args.batch_size, shuffle=True)

# Initializaiton of models
nnmodel = ConstitutiveModel(
    wlayers=[13+args.niv, args.wbreadth, 1],
    dlayers=[args.niv, args.dbreadth, 1],
    niv=args.niv,
    dt = args.time_step,
    dtype=args.dtype,
    device=args.device,
    )

hmodel = HydrostaticModel(
    args.hbreadth,
    dtype=args.dtype,
    device=args.device)

args.run_id
nnmodel_path = glob.glob(args.run_id + '/constituitive_model*pt')[-1]
hmodel_path = glob.glob(args.run_id+'/hydrostatic_model*.pt')[-1]
nnmodel.load_state_dict(torch.load(nnmodel_path, map_location=args.device))
hmodel.load_state_dict(torch.load(hmodel_path, map_location=args.device))

nnmodel.eval()
hmodel.eval()
for param in nnmodel.parameters():
    param.requires_grad_(False)
for param in hmodel.parameters():
    param.requires_grad_(False)

train_prediction = predict((nnmodel, hmodel), train_dataloader, count=torch.inf)
util.computePK(train_prediction)
lossfunction = LossFunction()

dump_data = {}

dump_data['hyd_train'] = lossfunction.L2RelativeError(train_prediction['hyd'], train_prediction['hydshat'], reduction=None).detach().cpu()
dump_data['dev_train'] = lossfunction.L2RelativeError(train_prediction['dev'], train_prediction['devshat'], reduction=None).detach().cpu()
dump_data['pk_train'] = lossfunction.L2RelativeError(train_prediction['pk'], train_prediction['pkhat'], reduction=None).detach().cpu()


val_prediction = predict((nnmodel, hmodel), val_dataloader, count=torch.inf)
util.computePK(val_prediction)

print()
dump_data['hyd_val'] = lossfunction.L2RelativeError(val_prediction['hyd'], val_prediction['hydshat'], reduction=None).detach().cpu()
dump_data['dev_val'] = lossfunction.L2RelativeError(val_prediction['dev'], val_prediction['devshat'], reduction=None).detach().cpu()
dump_data['pk_val'] = lossfunction.L2RelativeError(val_prediction['pk'], val_prediction['pkhat'], reduction=None).detach().cpu()

print(args.run_id)
torch.save(train_prediction, args.run_id + '/train_prediction.pt')
torch.save(val_prediction, args.run_id + '/val_prediction.pt')
torch.save(dump_data, args.run_id + '/results.pt')
print('Done')