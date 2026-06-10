import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import Pix2PixDataset
from model import Generator, Discriminator

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

dataset = Pix2PixDataset("train")
print("Dataset loaded:", len(dataset))

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True
)

G = Generator().to(device)
D = Discriminator().to(device)

criterion = nn.BCELoss()

g_optimizer = torch.optim.Adam(
    G.parameters(),
    lr=0.0002
)

d_optimizer = torch.optim.Adam(
    D.parameters(),
    lr=0.0002
)

epochs = 5

for epoch in range(epochs):

    for x,y in loader:

        x = x.to(device)
        y = y.to(device)

        fake = G(x)

        real_pred = D(x,y)
        fake_pred = D(x,fake.detach())

        real_loss = criterion(
            real_pred,
            torch.ones_like(real_pred)
        )

        fake_loss = criterion(
            fake_pred,
            torch.zeros_like(fake_pred)
        )

        d_loss = (real_loss+fake_loss)/2

        d_optimizer.zero_grad()
        d_loss.backward()
        d_optimizer.step()

        fake_pred = D(x,fake)

        g_loss = criterion(
            fake_pred,
            torch.ones_like(fake_pred)
        )

        g_optimizer.zero_grad()
        g_loss.backward()
        g_optimizer.step()

    print(
        f"Epoch {epoch+1}/{epochs}"
        f" D:{d_loss.item():.4f}"
        f" G:{g_loss.item():.4f}"
    )

torch.save(
    G.state_dict(),
    "generator.pth"
)

print("Training Complete")