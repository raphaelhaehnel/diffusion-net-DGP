import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "../../src/"))  # add the path to the DiffusionNet src
import diffusion_net
from rna_mesh_dataset import RNAMeshDataset 


# === Options

# Parse a few args
parser = argparse.ArgumentParser()
parser.add_argument("--evaluate", action="store_true", help="evaluate using the pretrained model")
parser.add_argument("--input_features", type=str, help="what features to use as input ('xyz' or 'hks') default: hks", default = 'xyz')
parser.add_argument("--no_dropout", action="store_true", help="disable dropout in the MLPs (with dropout, the xyz model collapses to ~31% in eval mode)")
parser.add_argument("--visualize", action="store_true", help="show test set predictions in polyscope after the final evaluation")
args = parser.parse_args()


# system things
device = torch.device('cuda:0')
dtype = torch.float32

# problem/dataset things
n_class = 260

# model 
input_features = args.input_features # one of ['xyz', 'hks']
k_eig = 128

# training settings
train = not args.evaluate
n_epoch = 200
lr = 1e-3
decay_every = 50
decay_rate = 0.5
augment_random_rotate = (input_features == 'xyz')
use_dropout = not args.no_dropout
variant = None if use_dropout else "nodrop"
model_tag = input_features if use_dropout else input_features + "_nodrop"



# Important paths
base_path = os.path.dirname(__file__)
op_cache_dir = os.path.join(base_path, "data", "op_cache")
pretrain_path = os.path.join(base_path, "pretrained_models/rna_mesh_seg_{}_4x128.pth".format(model_tag))
model_save_path = os.path.join(base_path, "data/saved_models/rna_mesh_seg_{}_4x128.pth".format(model_tag))
dataset_path = os.path.join(base_path, "data/RNA-Surface-Segmentation-Dataset")


# === Load datasets

# Load the test dataset
test_dataset = RNAMeshDataset(dataset_path, train=False, k_eig=k_eig, use_cache=True, op_cache_dir=op_cache_dir)
test_loader = DataLoader(test_dataset, batch_size=None)

# Load the train dataset
if train:
    train_dataset = RNAMeshDataset(dataset_path, train=True, k_eig=k_eig, use_cache=True, op_cache_dir=op_cache_dir)
    train_loader = DataLoader(train_dataset, batch_size=None, shuffle=True)



# === Create the model

C_in={'xyz':3, 'hks':16}[input_features] # dimension of input features

model = diffusion_net.layers.DiffusionNet(C_in=C_in,
                                          C_out=n_class,
                                          C_width=128, 
                                          N_block=4, 
                                          last_activation=lambda x : torch.nn.functional.log_softmax(x,dim=-1),
                                          outputs_at='vertices', 
                                          dropout=use_dropout)


model = model.to(device)

if not train:
    # load the pretrained model
    print("Loading pretrained model from: " + str(pretrain_path))
    model.load_state_dict(torch.load(pretrain_path))


# === Optimize
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

def train_epoch(epoch):

    # Implement lr decay
    if epoch > 0 and epoch % decay_every == 0:
        global lr 
        lr *= decay_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr 


    # Set model to 'train' mode
    model.train()
    optimizer.zero_grad()
    
    correct = 0
    total_num = 0
    for data in tqdm(train_loader):

        verts, faces, frames, mass, L, evals, evecs, gradX, gradY, labels = data

        # Move to device
        verts = verts.to(device)
        faces = faces.to(device)
        frames = frames.to(device)
        mass = mass.to(device)
        L = L.to(device)
        evals = evals.to(device)
        evecs = evecs.to(device)
        gradX = gradX.to(device)
        gradY = gradY.to(device)
        labels = labels.to(device)
        
        # Randomly rotate positions
        if augment_random_rotate:
            verts = diffusion_net.utils.random_rotate_points(verts)

        # Construct features
        if input_features == 'xyz':
            features = verts
        elif input_features == 'hks':
            features = diffusion_net.geometry.compute_hks_autoscale(evals, evecs, 16)

        # Apply the model
        preds = model(features, mass, L=L, evals=evals, evecs=evecs, gradX=gradX, gradY=gradY)

        # Evaluate loss
        loss = torch.nn.functional.nll_loss(preds, labels)
        loss.backward()
        
        # track accuracy
        pred_labels = torch.max(preds, dim=1).indices
        this_correct = pred_labels.eq(labels).sum().item()
        this_num = labels.shape[0]
        correct += this_correct
        total_num += this_num

        # Step the optimizer
        optimizer.step()
        optimizer.zero_grad()

    train_acc = correct / total_num
    return train_acc


# Do an evaluation pass on the test dataset
# If `collect` is a list, (verts, faces, pred_labels, labels) for each mesh are appended to it
def test(collect=None):
    
    model.eval()
    
    correct = 0
    total_num = 0
    with torch.no_grad():
    
        for data in tqdm(test_loader):

            verts, faces, frames, mass, L, evals, evecs, gradX, gradY, labels = data

            # Move to device
            verts = verts.to(device)
            faces = faces.to(device)
            frames = frames.to(device)
            mass = mass.to(device)
            L = L.to(device)
            evals = evals.to(device)
            evecs = evecs.to(device)
            gradX = gradX.to(device)
            gradY = gradY.to(device)
            labels = labels.to(device)
            
            # Construct features
            if input_features == 'xyz':
                features = verts
            elif input_features == 'hks':
                features = diffusion_net.geometry.compute_hks_autoscale(evals, evecs, 16)

            # Apply the model
            preds = model(features, mass, L=L, evals=evals, evecs=evecs, gradX=gradX, gradY=gradY)

            # track accuracy
            pred_labels = torch.max(preds, dim=1).indices
            this_correct = pred_labels.eq(labels).sum().item()
            this_num = labels.shape[0]
            correct += this_correct
            total_num += this_num

            if collect is not None:
                collect.append(tuple(diffusion_net.utils.toNP(t) for t in (verts, faces, pred_labels, labels)))

    test_acc = correct / total_num
    return test_acc 


epoch_log = diffusion_net.utils.EpochLog("rna_mesh_segmentation", input_features, variant)

if train:
    print("Training...")

    for epoch in range(n_epoch):
        train_acc = train_epoch(epoch)
        test_acc = test()
        epoch_log.write("Epoch {} - Train overall: {:06.3f}%  Test overall: {:06.3f}%".format(epoch, 100*train_acc, 100*test_acc))

    print(" ==> saving last model to " + model_save_path)
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save(model.state_dict(), model_save_path)


# Test
vis_results = [] if args.visualize else None
test_acc = test(collect=vis_results)
epoch_log.write("Overall test accuracy: {:06.3f}%".format(100*test_acc))


# Visualize predictions
if args.visualize:
    import polyscope as ps

    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("none")

    # lay the meshes out in a grid (positions are normalized to unit scale)
    n_per_row = 12
    spacing = 2.5

    for i, (verts, faces, pred_labels, labels) in enumerate(vis_results):
        offset = np.array([spacing * (i % n_per_row), -spacing * (i // n_per_row), 0.])
        acc = np.mean(pred_labels == labels)
        print("  test mesh {:03d}: accuracy {:06.3f}%".format(i, 100*acc))

        # labels are per-vertex; class 0 is the 'unlabeled' (-1) class from the dataset
        ps_mesh = ps.register_surface_mesh("mesh {:03d} ({:.1f}%)".format(i, 100*acc), verts + offset, faces)
        ps_mesh.add_scalar_quantity("prediction", pred_labels, defined_on='vertices', datatype='categorical', vminmax=(0, n_class-1), enabled=True)
        ps_mesh.add_scalar_quantity("ground truth", labels, defined_on='vertices', datatype='categorical', vminmax=(0, n_class-1))
        ps_mesh.add_scalar_quantity("error", (pred_labels != labels).astype(float), defined_on='vertices', cmap='reds', vminmax=(0, 1))

    ps.show()
