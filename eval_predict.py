import torch
from torch.utils.data import DataLoader
from segmentation_road import RoadDataset
from models.deeplab_model import DeepLapModel
import torchvision.transforms as transform
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.cuda.is_available())
model = DeepLapModel(num_classes=1).to(DEVICE)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

images_dir_eval = 'D:/main_project_vi/segmentation/datasets/val/img'
masks_dir_eval = 'D:/main_project_vi/segmentation/datasets/val/label'
dataset_val = RoadDataset(images_dir_eval, masks_dir_eval)
val_loader = DataLoader(dataset_val, batch_size=1, shuffle=False)


def iou(pred, target):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + 1e-6) / (union + 1e-6)


ious = []
with torch.no_grad():
    for imgs, masks in val_loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        outputs = model(imgs)
        outputs = torch.sigmoid(outputs.squeeze(1))
        ious.append(iou(outputs, masks))

print(f"Mean IoU: {sum(ious)/len(ious):.4f}")


#prediction

test_img = 'D:/main_project_vi/segmentation/datasets/test/img'
img = Image.open(test_img).convert("RGB")
input_tensor = transform.ToTensor()(img).unsqueeze(0)

with torch.no_grad():
    output = torch.sigmoid(model(input_tensor))[0,0]
    mask = (output > 0.5).numpy()