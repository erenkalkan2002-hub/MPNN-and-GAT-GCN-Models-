import math
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing, Set2Set  # Set2Set added


# =======================
# 1) SEED + DEVICE
# =======================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =======================
# 2) DATASET + TARGET SCALING
# =======================
dataset = QM9(root="data/QM9")
dataset = dataset[:12500]

TARGET_IDX = 11  # Heat capacity (as you set)
y_values = dataset.data.y[:, TARGET_IDX]

mean = y_values.mean()
std = y_values.std()

# Store ONLY the scaled target as shape [N, 1]
dataset.data.y = ((y_values - mean) / std).view(-1, 1)

n_total = len(dataset)
n_train, n_val = int(0.8 * n_total), int(0.1 * n_total)
n_test = n_total - n_train - n_val

train_dataset, val_dataset, test_dataset = random_split(
    dataset, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)


# =======================
# 3) EARLY STOPPING
# =======================
class EarlyStopping:
    def __init__(self, patience=15):
        self.patience = patience
        self.counter = 0
        self.best_mae = float('inf')
        self.early_stop = False

    def __call__(self, val_mae):
        if val_mae < self.best_mae:
            self.best_mae = val_mae
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


# =======================
# 4) MPNN LAYER (Residual + BN) - Unchanged
# =======================
class MPNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim):
        super().__init__(aggr="add")
        self.msg_mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim, node_dim),
            nn.BatchNorm1d(node_dim),
            nn.ReLU(),
            nn.Linear(node_dim, node_dim)
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(node_dim * 2, node_dim),
            nn.BatchNorm1d(node_dim),
            nn.ReLU()
        )

    def forward(self, x, edge_index, edge_attr):
        identity = x
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return out + identity

    def message(self, x_j, edge_attr):
        msg_input = torch.cat([x_j, edge_attr], dim=-1)
        return self.msg_mlp(msg_input)

    def update(self, aggr_out, x):
        update_input = torch.cat([x, aggr_out], dim=-1)
        return self.update_mlp(update_input)


# =======================
# 5) MPNN MODEL (Set2Set Integrated)
# =======================
class MPNN(nn.Module):
    def __init__(self, node_in_dim, edge_in_dim, hidden_dim=64, num_layers=3):
        super().__init__()
        self.node_embed = nn.Linear(node_in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [MPNNLayer(hidden_dim, edge_in_dim) for _ in range(num_layers)]
        )

        # Set2Set pooling summarises the graph with multiple processing steps
        self.pooling = Set2Set(hidden_dim, processing_steps=3)

        # Set2Set outputs (hidden_dim * 2)
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = F.relu(self.node_embed(x))
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)

        mol_repr = self.pooling(x, batch)
        return self.output_mlp(mol_repr).view(-1)


# =======================
# 6) EVALUATION FUNCTION (MAE + RMSE in original scale)
# =======================
@torch.no_grad()
def eval_model(model, loader, mean, std):
    model.eval()
    total_abs_error, total_sq_error = 0.0, 0.0

    for batch in loader:
        batch = batch.to(device)
        pred_scaled = model(batch)  # scaled prediction
        true_scaled = batch.y.view(-1)

        # Unscale
        true_y = true_scaled * std + mean
        pred_y = pred_scaled * std + mean

        diff = pred_y - true_y
        total_abs_error += diff.abs().sum().item()
        total_sq_error  += (diff ** 2).sum().item()

    num_samples = len(loader.dataset)
    mae = total_abs_error / num_samples
    rmse = math.sqrt(total_sq_error / num_samples)
    return mae, rmse


# =======================
# 7) EXPORT VALIDATION PREDICTIONS TO EXCEL
# =======================
@torch.no_grad()
def export_val_predictions_to_excel(model, loader, mean, std, out_path="val_predictions.xlsx"):
    model.eval()
    actual_list = []
    pred_list = []

    for batch in loader:
        batch = batch.to(device)
        pred_scaled = model(batch)
        true_scaled = batch.y.view(-1)

        # Unscale
        true_y = (true_scaled * std + mean).detach().cpu().numpy()
        pred_y = (pred_scaled * std + mean).detach().cpu().numpy()

        actual_list.append(true_y)
        pred_list.append(pred_y)

    actual_all = np.concatenate(actual_list, axis=0)
    pred_all = np.concatenate(pred_list, axis=0)

    df = pd.DataFrame({
        "actual": actual_all,
        "predicted": pred_all
    })
    df.to_excel(out_path, index=False)
    print(f"\nSaved validation predictions to: {out_path}")


# =======================
# 8) MAIN LOOP
# =======================
def main():
    node_in_dim = dataset.num_node_features
    edge_in_dim = dataset[0].edge_attr.size(-1)

    model = MPNN(node_in_dim, edge_in_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7
    )
    early_stopper = EarlyStopping(patience=15)
    criterion = nn.MSELoss()

    best_mae = float("inf")
    best_path = "best_mpnn_set2set_model.pth"

    mean_d = mean.to(device)
    std_d = std.to(device)

    print(f"{'Epoch':<6} | {'Val MAE':<8} | {'Val RMSE':<8} | {'LR':<10}")
    print("-" * 50)

    for epoch in range(1, 201):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y.view(-1))
            loss.backward()
            optimizer.step()

        val_mae, val_rmse = eval_model(model, val_loader, mean_d, std_d)
        scheduler.step(val_mae)

        if early_stopper(val_mae):
            best_mae = val_mae
            torch.save(model.state_dict(), best_path)

        print(f"{epoch:03d}    | {val_mae:.4f}   | {val_rmse:.4f}   | {optimizer.param_groups[0]['lr']:.6f}")

        if early_stopper.early_stop:
            print("\n!!! EARLY STOPPING")
            break

    print(f"\nTraining Completed. Best Val MAE: {best_mae:.4f}")


    model.load_state_dict(torch.load(best_path, map_location=device))


    export_val_predictions_to_excel(model, val_loader, mean_d, std_d, out_path="val_predictions.xlsx")

    test_mae, test_rmse = eval_model(model, test_loader, mean_d, std_d)
    print(f"\nTest MAE: {test_mae:.4f} | Test RMSE: {test_rmse:.4f}")
if __name__ == "__main__":
    main()