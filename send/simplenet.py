import torch, torch.nn, torch.optim

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1, 10)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(10, 1)
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = SimpleNet()
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr = 0.01)
num_epochs = 100
for epoch in range(num_epochs):
    y_pred = model(x)
    loss = criterion(y, y_pred)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    # if we want to manually do sgd, look at the snippet below
    # with torch.no_grad():          # Update without tracking gradients
    #     for param in model.parameters():
    #         param -= lr * param.grad

w1, b1, w2, b2 = model.parameters()

