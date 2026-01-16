import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv
import torch_geometric.transforms as T
import numpy as np
import random

# =======================
# HYPERPARAMETERS
# =======================
DATASET_NAME = "Cora"
HIDDEN_DIM   = 128
NUM_LAYERS   = 3
DP_RATE      = 0.1
TRAIN_RATIO  = 140 / 2708
VAL_RATIO    = 0.2
LR           = 0.01
WEIGHT_DECAY = 5e-4
NUM_EPOCHS   = 300
HEADS        = 4
SEED         = 42

# =======================
# SEEDING
# =======================
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# =======================
# DATASET
# =======================
dataset = Planetoid(root="./data", name=DATASET_NAME, transform=T.NormalizeFeatures())
data = dataset[0]

num_nodes   = data.num_nodes
num_feats   = dataset.num_node_features
num_classes = dataset.num_classes

# =======================
# CUSTOM TRAIN/VAL/TEST SPLIT
# =======================
indices = np.random.permutation(num_nodes)

train_end = int(TRAIN_RATIO * num_nodes)
val_end   = int((TRAIN_RATIO + VAL_RATIO) * num_nodes)

train_idx = torch.from_numpy(indices[:train_end])
val_idx   = torch.from_numpy(indices[train_end:val_end])
test_idx  = torch.from_numpy(indices[val_end:])

train_mask = torch.zeros(num_nodes, dtype=torch.bool)
val_mask   = torch.zeros(num_nodes, dtype=torch.bool)
test_mask  = torch.zeros(num_nodes, dtype=torch.bool)

train_mask[train_idx] = True
val_mask[val_idx]     = True
test_mask[test_idx]   = True

data.train_mask = train_mask
data.val_mask   = val_mask
data.test_mask  = test_mask

# =======================
# MODEL: GAT
# =======================
class GAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers, dp_rate, heads):
        super().__init__()
        self.num_layers = num_layers
        self.dp_rate = dp_rate

        convs = []

        if num_layers == 1:
            convs.append(GATConv(in_dim, out_dim, heads=1, concat=False, dropout=dp_rate))
        else:
            # input layer
            convs.append(GATConv(in_dim, hidden_dim, heads=heads, concat=False, dropout=dp_rate))
            # hidden layers
            for _ in range(num_layers - 2):
                convs.append(GATConv(hidden_dim, hidden_dim, heads=heads, concat=False, dropout=dp_rate))
            # output layer (single head, no concat)
            convs.append(GATConv(hidden_dim, out_dim, heads=1, concat=False, dropout=dp_rate))

        self.convs = nn.ModuleList(convs)
        self.act = nn.LeakyReLU()

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = self.act(x)
                x = F.dropout(x, p=self.dp_rate, training=self.training)
        return x  # logits

# =======================
# TRAIN / EVAL FUNCTIONS
# =======================
def train(model, data, optimizer, criterion):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()

@torch.no_grad()
def evaluate(model, data, mask):
    model.eval()
    out = model(data.x, data.edge_index)
    preds = out.argmax(dim=1)
    correct = (preds[mask] == data.y[mask]).sum().item()
    total = mask.sum().item()
    return correct / total if total > 0 else 0.0

# =======================
# DEVICE
# =======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GAT(num_feats, HIDDEN_DIM, num_classes, NUM_LAYERS, DP_RATE, HEADS).to(device)
data = data.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
criterion = nn.CrossEntropyLoss()

# =======================
# TRAINING LOOP
# =======================
for epoch in range(1, NUM_EPOCHS + 1):
    loss = train(model, data, optimizer, criterion)
    train_acc = evaluate(model, data, data.train_mask)
    val_acc   = evaluate(model, data, data.val_mask)

    if epoch % 20 == 0 or epoch == 1:
        print(
            f"Epoch: {epoch:03d} | Loss: {loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}"
        )

# =======================
# FINAL ACCURACIES
# =======================
train_acc = evaluate(model, data, data.train_mask)
val_acc   = evaluate(model, data, data.val_mask)
test_acc  = evaluate(model, data, data.test_mask)

print("\nFinal Results (GAT on Cora):")
print(f"Train Accuracy: {train_acc:.4f}")
print(f"Val   Accuracy: {val_acc:.4f}")
print(f"Test  Accuracy: {test_acc:.4f}")
