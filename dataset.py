import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class Pix2PixDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir

        self.images = [
            f for f in os.listdir(root_dir)
            if f.endswith((".jpg", ".png", ".jpeg"))
        ]

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,0.5,0.5),
                                 (0.5,0.5,0.5))
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img_path = os.path.join(
            self.root_dir,
            self.images[idx]
        )

        image = Image.open(img_path).convert("RGB")

        w, h = image.size

        input_img = image.crop((0,0,w//2,h))
        target_img = image.crop((w//2,0,w,h))

        return (
            self.transform(input_img),
            self.transform(target_img)
        )