"""Architectures expérimentales indépendantes de l'application et de son checkpoint."""
import torch
from torch import nn
from torchvision.models import (mobilenet_v3_small, MobileNet_V3_Small_Weights,
    resnet18, ResNet18_Weights, shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights)

ARCHITECTURES = ('mobilenet_v3_small', 'resnet18', 'shufflenet_v2_x1_0')

class FrozenClassifier(nn.Module):
    def __init__(self, features, classifier):
        super().__init__()
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = classifier
        self.features.requires_grad_(False)
        self.features.eval()

    def encode(self, images):
        return self.pool(self.features(images)).flatten(1)

    def forward(self, images):
        return self.classifier(self.encode(images))

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()
        return self


def build_comparison_model(architecture, pretrained=True):
    if architecture == 'mobilenet_v3_small':
        network = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        network.classifier[-1] = nn.Linear(network.classifier[-1].in_features,2)
        return FrozenClassifier(network.features,network.classifier)
    if architecture == 'resnet18':
        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    elif architecture == 'shufflenet_v2_x1_0':
        network = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None)
    else:
        raise ValueError('Architecture inconnue')
    return FrozenClassifier(nn.Sequential(*list(network.children())[:-1]),nn.Linear(network.fc.in_features,2))


def load_comparison_checkpoint(path):
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint.get('task') != 'additional_binary_comparison' or checkpoint.get('class_names') != ['Chat','Chien']:
        raise ValueError('Checkpoint de comparaison incompatible')
    model = build_comparison_model(checkpoint['architecture'],pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    return model.eval(), checkpoint
