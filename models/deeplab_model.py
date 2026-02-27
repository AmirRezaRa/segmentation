import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights


class DeepLapModel(nn.Module):
    def __init__(self, num_classes=1, pretrained=True):
        super(DeepLapModel, self).__init__()
        self.weights = DeepLabV3_ResNet50_Weights.DEFAULT
        self.model = deeplabv3_resnet50(weights=self.weights)
        self.model.classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    
    def forward(self, x):
        return self.model(x)['out']




