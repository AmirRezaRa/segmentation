import torch
import torchvision.transforms as transform
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import torch.nn as nn
from models.deeplab_model import DeepLapModel
# dataset class

class RoadDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images = sorted([os.path.join(images_dir, image) for image in os.listdir(images_dir)])
        self.masks = sorted([os.path.join(masks_dir, mask) for mask in os.listdir(masks_dir)])
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
        image = Image.open(self.images[index]).convert('RGB')
        mask = Image.open(self.masks[index]).convert('L')
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
        
        # image = transform.TOTensor()(image)
        # mask = transform.TOTensor()(mask)
        mask = (mask > 0.5).float()
        
        return image, mask


images_dir = 'D:/main_project_vi/segmentation/datasets/train/img'
masks_dir = 'D:/main_project_vi/segmentation/datasets/train/label'
batch_size = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)
train_transform = transform.Compose([
    transform.Resize((256,256)),
    transform.RandomHorizontalFlip(p=0.5),
    transform.ColorJitter(brightness=0.2, contrast=0.2),
    transform.ToTensor(),
])

train_dataset= RoadDataset(images_dir, masks_dir, transform = train_transform)
train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle=True)

model = DeepLapModel().to(DEVICE)

loss_fun= nn.BCEWithLogitsLoss()
dice_loss = lambda pred, target: 1 - (2*(pred*target).sum() + 1)/(pred.sum()+target.sum()+1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

EPOCHS = 50
losses_list = []
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    for img, msk in train_loader:
        img, msk = img.to(DEVICE), msk.to(DEVICE)
        
        optimizer.zero_grad()
        output = model(img).to(DEVICE)
        loss = loss_fun(output, msk) + dice_loss(nn.Sigmoid()(output), msk)
        loss.backward()
        
        optimizer.step()
        epoch_loss+= loss.item()

    print(f"epoch: {epoch}/{EPOCHS}, loss: {loss.item():.2f}")
    losses_list.append(epoch_loss)
    

torch.save(model.state_dict(), 'best_model.pth')



