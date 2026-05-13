import torch
import matplotlib.pyplot as plt
from fig_settings import *
import numpy as np

pk_val_data = []
pk_train_data = []
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
# Load data
for i in range(1, 13):
    data = torch.load(f'IV{i}/results.pt')
    
    pk_val = data['pk_val']
    pk_train = data['pk_train']
    
    # Convert to numpy if tensors
    if hasattr(pk_val, "cpu"):
        pk_val = pk_val.cpu().numpy()
    if hasattr(pk_train, "cpu"):
        pk_train = pk_train.cpu().numpy()
    
    pk_val_data.append(pk_val*100)
    pk_train_data.append(pk_train*100)

# Positions for boxplots
x = np.arange(1, 13)
offset = 0.2

plt.figure(figsize=(12, 4))

# Plot boxplots with slight horizontal offsets
plt.boxplot(pk_train_data, positions=x - offset, widths=0.3, patch_artist=True,
            boxprops=dict(facecolor='skyblue'), medianprops=dict(color='blue'))

plt.boxplot(pk_val_data, positions=x + offset, widths=0.3, patch_artist=True,
            boxprops=dict(facecolor='lightcoral'), medianprops=dict(color='red'))

# Labels and styling
plt.xticks(x, [f'{i}' for i in x])
plt.xlabel('Number of Internal Variables')
plt.ylabel(r'Relative Error $(\%)$')

# Legend (manual since boxplot doesn't auto-label)
plt.yscale('log')
plt.axhline(y=2, color='k', alpha=0.5, linestyle='--', linewidth=2)
legend_elements = [
    Patch(facecolor='skyblue', label='Train'),
    Patch(facecolor='lightcoral', label='Test'),
    Line2D([0], [0], color='k', linestyle='--', linewidth=2, label='2% error', alpha=0.5)
]
plt.legend(handles=legend_elements)
plt.tight_layout()
plt.show()

dev_sizes = {
    # 250: 'Arch7',
    # 500: 'Arch6',
    1000: 'Arch5',
    2000: 'Arch4',
    4000: 'Arch3',
    8000: 'Arch2',
    # 10000: 'Arch1',
    15000: 'IV6'
}
hyd_sizes = {
    # 25: 'Arch7',
    # 50: 'Arch6',
    100: 'Arch5',
    200: 'Arch4',
    400: 'Arch3',
    800: 'Arch2',
    # 1000: 'Arch1',
    1500: 'IV6'
}
dev_error_val = {} 
dev_error_train = {}
hyd_error_val = {}
hyd_error_train = {}

for key, value in dev_sizes.items():
    data = torch.load(f'{dev_sizes[key]}/results.pt')
    dev_error_val[key] = data['dev_val'].mean()*100
    dev_error_train[key] = data['dev_train'].mean()*100
    hyd_error_val[key/10] = data['hyd_val'].mean()*100
    hyd_error_train[key/10] = data['hyd_train'].mean()*100

dev_error_train = dict(sorted(dev_error_train.items()))
dev_error_val = dict(sorted(dev_error_val.items()))
hyd_error_train = dict(sorted(hyd_error_train.items()))
hyd_error_val = dict(sorted(hyd_error_val.items()))


plt.figure(figsize=(4,4))
plt.plot(dev_error_train.keys(), dev_error_train.values(), 'o-', label='Train')
plt.plot(dev_error_val.keys(), dev_error_val.values(), 'o-', label='Test')
plt.xscale('log')
plt.legend()
plt.xlabel('Architecture Size')
plt.ylabel(r'Relative Error $(\%)$')
plt.show()

plt.figure(figsize=(4,4))
plt.plot(hyd_error_train.keys(), hyd_error_train.values(), 'o-', label='Train')
plt.plot(hyd_error_val.keys(), hyd_error_val.values(), 'o-', label='Test')
plt.xscale('log')
plt.legend()
plt.xlabel('Architecture Size')
plt.ylabel(r'Relative Error $(\%)$')
plt.show()

data_sizes = {3000: 'IV6',
             2500: 'Data1',
             2000: 'Data2',
             1500: 'Data3',
             1000: 'Data4',
             500: 'Data5',
             3500: 'Data6',
             4000: 'Data7'}
data_sizes = dict(sorted(data_sizes.items()))
error_val = {}
error_train = {}
for key in data_sizes.keys():
    data = torch.load(f'{data_sizes[key]}/results.pt')
    error_val[key] = data['pk_val'].mean()*100
    error_train[key] = data['pk_train'].mean()*100


plt.figure(figsize=(4,4))
plt.plot(error_train.keys(), error_train.values(), label='Train')
plt.plot(error_val.keys(), error_val.values(), label='Test')
# plt.xscale('log')
plt.legend()
plt.xlabel('Dataset Size')
plt.ylabel(r'Relative Error $(\%)$')
plt.show()


from neural_network_polyconvex import *
import json
from torch.utils.data import DataLoader
torch.cuda.empty_cache()
with open(f"OS_IV6/config.txt", "r") as file:
    config_new = json.load(file)
train_index = config_new['train_index']
val_index = config_new['val_index']
data_folder = '/central/groups/bhatta/mraj/Project/Burigede_post_processed_data'
dataset_files=[data_folder+'/F_vec.pt',
               data_folder+'/P2.pt',
                data_folder+'/detF.pt',
                data_folder+'/P1.pt']


nnmodel = ConstitutiveModel(
    wlayers=[13+6, 15000, 1],
    dlayers=[6, 15000, 1],
    niv=6,
    dt = 0.005,
    dtype=torch.float32,
    device='cuda',
    )

# train_data = MaterialDataset(dataset_files, train_index, torch.float32, 'cuda')
val_data = MaterialDataset(dataset_files, val_index, torch.float32, 'cuda')

# train_dataloader = DataLoader(train_data, batch_size=60, shuffle=False)
val_dataloader = DataLoader(val_data, batch_size=3001, shuffle=False) 

constituitive_models = glob.glob('OS_IV6/constituitive_model*pt')
hydrostatic_models = glob.glob('OS_IV6/hydrostatic_model_epoch*pt')

iv = {}
for path in constituitive_models:
    epoch = path.split('epoch=')[1].split('_')[0]
    iv[epoch] = []
    nnmodel.load_state_dict(torch.load(path))
    for param in nnmodel.parameters():
        param.requires_grad_(False)
    for i, (idx, epsi, devi, detepsi, hydi) in enumerate(val_dataloader):
        devshati = nnmodel(epsi)
        # hydshati = hmodel(detepsi)
        ivi = nnmodel.internal_variable()
        iv[epoch].append(ivi.detach().cpu())
    break

print(iv['0'][0].shape)
