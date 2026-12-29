import torch
import torch.nn as nn

class ValueHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 1)
    
    def forward(x):
        values = self.linear(x)
        return values.squeeze(-1)

# now when using this
valhead = ValueHead(hidden_size = 768)
hidden_states = torch.randn(100, 100, 768)
values = valhead(hidden_states)
print(values.shape)
