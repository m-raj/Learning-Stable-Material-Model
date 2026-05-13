import torch, argparse, random, json
from torch.utils.data import DataLoader
from neural_network_polyconvex_fine_tune import *
import glob

parser = argparse.ArgumentParser(description='training viscoelastic model')

parser.add_argument('--project_id',
                    type=str,
                    help="The output path for saving.")

parser.add_argument('--run_id',
                    type=str,
                    help="The output path for saving.")

parser.add_argument('--data_folder',
                    default="Burigede_post_processed_data",
                    type=str,
                    help="Dataset Folder")

parser.add_argument('--time_step',
                    default=0.005,
                    type=float,
                    help="Device")

parser.add_argument('--ntrain',
                    default=100,
                    type=int,
                    help="The number of training data.")

parser.add_argument('--nval',
                    default=100,
                    type=int,
                    help="The number of validation data.")

parser.add_argument('--wbreadth',
                    default=15000,
                    type=int,
                    help="The breath of each layer.")

parser.add_argument('--dbreadth',
                    default=15000,
                    type=int,
                    help="The breath of each layer.")

parser.add_argument('--hbreadth',
                    default=200,
                    type=int,
                    help="The breath of each layer.")

parser.add_argument('--niv',
                    default=6,
                    type=int,
                    help="The number of internal variables.")

parser.add_argument('--epochs',
                    default=300,
                    type=int,
                    help="The number of epochs for training.")

parser.add_argument('--batch_size',
                    default=64,
                    type=int,
                    help="Batch size for training")

parser.add_argument('--start_learning_rate_hyd',
                    default=5e-3,
                    type=float,
                    help="The breath of each layer.")

parser.add_argument('--end_learning_rate_hyd',
                    default=1e-3,
                    type=float,
                    help="The breath of each layer.")

parser.add_argument('--start_learning_rate_dev',
                    default=5e-3,
                    type=float,
                    help="The breath of each layer.")

parser.add_argument('--end_learning_rate_dev',
                    default=1e-3,
                    type=float,
                    help="The breath of each layer.")

parser.add_argument('--device',
                    default="cuda:0",
                    type=str,
                    help="Device")

parser.add_argument('--dtype',
                    default="float32",
                    type=str,
                    help="Dtype")

parser.add_argument('--model_folder',
                    default=None,
                    type=str,
                    help="Dtype")



args = parser.parse_args()

index = [i for i in range(args.ntrain + args.nval)]
random.shuffle(index)
train_index =  index[:args.ntrain]
val_index = index[args.ntrain:args.ntrain + args.nval]

config = args.__dict__
if args.model_folder:
    with open(f"{args.model_folder}/config.txt", "r") as file:
        config_new = json.load(file)
    train_index = config_new['train_index']
    val_index = config_new['val_index']
    print('Read train and val indices')

config['train_index'] = train_index
config['val_index'] = val_index

if not(os.path.isdir(args.run_id)):
        os.mkdir(args.run_id)
with open(args.run_id+"/config.txt", "w") as f:
    json.dump(config, f, indent=2)
f.close()

run = intialize_wandb(
    project_id=args.project_id,
    run_id=args.run_id,
    config=config
)

# Dataset
dataset_files=[args.data_folder+'/F_vec.pt',
                args.data_folder+'/P2.pt',
                args.data_folder+'/detF.pt',
                args.data_folder+'/P1.pt']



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

# if args.model_folder:
#     nnmodel.load_state_dict(torch.load(glob.glob(f'{args.model_folder}/constituitive*pt')[-1]))
#     hmodel.load_state_dict(torch.load(glob.glob(f'{args.model_folder}/hydrostatic*pt')[-1]))
#     print('models loaded')


# Initialization of optimizer an loss function
optimizer1 = torch.optim.Adam(
    nnmodel.parameters(),
    lr=args.start_learning_rate_dev,
)
optimizer2 = torch.optim.Adam(
    hmodel.parameters(),
    lr=args.start_learning_rate_hyd,
)

optimizer_scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, args.epochs, args.end_learning_rate_dev)
optimizer_scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, args.epochs, args.end_learning_rate_hyd)

loss_function = LossFunction()
print('Number of model parameters dmodel:', len(list(nnmodel.parameters())))
print('Number of model parameters dmodel:', len(list(hmodel.parameters())))


training_loop([nnmodel, hmodel],
            train_dataloader,
            val_dataloader,
            [optimizer1, optimizer2],
            [optimizer_scheduler1, optimizer_scheduler2],
            loss_function,
            run)  
print('Run complete')