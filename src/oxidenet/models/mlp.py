
import torch.nn as nn
import torch.optim as optim

from oxidenet.game import POLICY_SIZE, NUM_PLANES

class MLP(nn.Module):

    def __init__(self, hidden=1024, depth=2, dropout=0.1):
        super(MLP, self).__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        in_f = NUM_PLANES * 8 * 8

        for _ in range(depth):
            layers += [nn.Linear(in_f, hidden), nn.ReLU(), nn.Dropout(dropout)]
            in_f = hidden
        
        layers.append(nn.Linear(in_f, POLICY_SIZE))  # raw logits
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def getOptimizer(self):
        return optim.AdamW(self.parameters(), lr=1e-3)
