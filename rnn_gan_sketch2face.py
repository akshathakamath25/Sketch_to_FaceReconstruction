import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, utils, models
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image

class SketchFaceDataset(Dataset):
    def __init__(self, sketch_dir, face_dir, transform_sketch, transform_face):
        self.sketch_dir = sketch_dir
        self.face_dir = face_dir
        self.sketch_imgs = os.listdir(sketch_dir)
        self.transform_sketch = transform_sketch
        self.transform_face = transform_face

    def __len__(self):
        return len(self.sketch_imgs)

    def __getitem__(self, idx):
        sketch_path = os.path.join(self.sketch_dir, self.sketch_imgs[idx])
        face_path = os.path.join(self.face_dir, self.sketch_imgs[idx].replace("_B", "_A"))

        sketch = Image.open(sketch_path).convert("L")
        face = Image.open(face_path).convert("RGB")

        sketch = self.transform_sketch(sketch)
        face = self.transform_face(face)

        return sketch, face

class RNN_Generator(nn.Module):
    def __init__(self):
        super(RNN_Generator, self).__init__()
        self.encoder = nn.Conv2d(1, 64, 3, padding=1)
        self.lstm = nn.LSTM(64, 128, batch_first=True, bidirectional=True)

        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        B, C, H, W = x.size()
        feat = self.encoder(x)

        seq = feat.permute(0, 2, 3, 1).reshape(B * H, W, 64)
        lstm_out, _ = self.lstm(seq)

        lstm_out = lstm_out.reshape(B, H, W, 256).permute(0, 3, 1, 2)
        return self.decoder(lstm_out)

class PatchDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 1, 4, 1, 1)
        )

    def forward(self, sketch, face):
        x = torch.cat([sketch, face], dim=1)
        return self.net(x)

class PerceptualLoss(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES).features[:16].to(device)
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1).to(device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1).to(device)

    def forward(self, x, y):
        x = (x + 1) / 2
        y = (y + 1) / 2

        x = nn.functional.interpolate(x, size=(224,224), mode="bilinear", align_corners=False)
        y = nn.functional.interpolate(y, size=(224,224), mode="bilinear", align_corners=False)

        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std

        fx = self.vgg(x)
        fy = self.vgg(y)

        return nn.functional.mse_loss(fx, fy)

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform_sketch = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5],[0.5])
    ])

    transform_face = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3,[0.5]*3)
    ])

    dataset = SketchFaceDataset("sketch_images", "face_images",
                                transform_sketch, transform_face)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    G = RNN_Generator().to(device)
    D = PatchDiscriminator().to(device)
    perceptual = PerceptualLoss(device).to(device)

    bce_logits = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()

    g_opt = optim.Adam(G.parameters(), lr=0.0002, betas=(0.5,0.999))
    d_opt = optim.Adam(D.parameters(), lr=0.0001, betas=(0.5,0.999))  # D smaller LR

    os.makedirs("output/train", exist_ok=True)
    os.makedirs("output/val", exist_ok=True)

    print("🚀 Training Started...")

    for epoch in range(50):
        G.train()

        for i, (sketch, face) in enumerate(train_loader):
            sketch, face = sketch.to(device), face.to(device)

            fake = G(sketch).detach()

            d_real = D(sketch, face)
            d_fake = D(sketch, fake)

            real_label = torch.ones_like(d_real)
            fake_label = torch.zeros_like(d_fake)

            d_loss = 0.5 * (bce_logits(d_real, real_label) +
                            bce_logits(d_fake, fake_label))

            d_opt.zero_grad()
            d_loss.backward()
            d_opt.step()
            fake = G(sketch)
            pred = D(sketch, fake)

            g_adv = bce_logits(pred, torch.ones_like(pred))
            g_l1 = 10 * l1(fake, face)
            g_perc = 1.0 * perceptual(fake, face)

            g_loss = g_adv + g_l1 + g_perc

            g_opt.zero_grad()
            g_loss.backward()
            g_opt.step()

            if i % 10 == 0:
                print(f"[Epoch {epoch+1}] Batch {i} | D = {d_loss.item():.4f} | G = {g_loss.item():.4f}")

        G.eval()
        with torch.no_grad():
            for j, (sketch, face) in enumerate(val_loader):
                fake = G(sketch.to(device))
                utils.save_image((fake[0]+1)/2, f"output/val/epoch_{epoch+1}.png")
                break

        utils.save_image((fake[0]+1)/2, f"output/train/epoch_{epoch+1}.png")

    torch.save(G.state_dict(), "rnn_gan_generator.pth")
    print("✅ Training Complete!")

def inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    G = RNN_Generator().to(device)
    G.load_state_dict(torch.load("rnn_gan_generator.pth", map_location=device))
    G.eval()

    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5],[0.5])
    ])

    os.makedirs("test_output", exist_ok=True)

    for img_name in os.listdir("sketch_images_test"):
        img = Image.open(os.path.join("sketch_images_test", img_name)).convert("L")
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            fake = G(img_tensor)

        utils.save_image((fake[0]+1)/2, f"test_output/{img_name}")

    print("🎉 Inference Done!")
if __name__ == "__main__":
    train()
    inference()
