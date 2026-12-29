import torch, torch.nn, torch.optim
x = torch.unsqueeze(torch.linspace(-10, 10, 100), dim = 1)
y = 2*x + 1 + 0.2  *torch.randn(x.size())
model = nn.Linear(in_features = 1, out_features = 1) #wx + b, in this example x has only 1 feature but if it had 2 you could have 
# in features as 2
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr = 0.01)
num_epochs = 100

for epoch in range(num_epochs):
    y_pred = model(x)
    loss = criterion(y_pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
w_trained, b_trained = model.parameters() # if we did bias = False in model = nn.Linear then we'd have only w
