import os
import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from model import Generator

device = torch.device("cpu")

G = Generator().to(device)

G.load_state_dict(
    torch.load(
        "generator.pth",
        map_location=device
    )
)

G.eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

os.makedirs("outputs", exist_ok=True)

files = sorted(os.listdir("train"))

for i, file in enumerate(files):

    img = Image.open(
        os.path.join("train", file)
    ).convert("RGB")

    w, h = img.size

    input_img = img.crop(
        (0, 0, w // 2, h)
    )

    x = transform(input_img)
    x = x.unsqueeze(0)

    with torch.no_grad():
        output = G(x)

    output = (output + 1) / 2

    save_image(
        output,
        f"outputs/output_{i+1}.png"
    )

print("All images generated successfully!")