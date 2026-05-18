import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class DINOv2FeatureExtractor(nn.Module):
    def __init__(self, num_classes=10):
        super(DINOv2FeatureExtractor, self).__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        self.num_features = 384 # Embedding dim for ViT-S
        self.classifier = nn.Linear(self.num_features, num_classes)

    def forward(self, x):
        # DINOv2 returns a single vector for the whole image
        features = self.backbone(x)
        return features


class ResNet18FeatureExtractor(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNet18FeatureExtractor, self).__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for param in self.resnet.parameters():
            param.requires_grad = False
        self.num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()

    def forward(self, x):
        return self.resnet(x)


class LinearClassifier(nn.Module):
    def __init__(self, input_dim=512, num_classes=10):
        super(LinearClassifier, self).__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


class GCELoss(nn.Module):
    def __init__(self, q=0.7):
        super(GCELoss, self).__init__()
        self.q = q

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        target_probs = torch.gather(probs, 1, targets.unsqueeze(1))
        loss = (1 - (target_probs + 1e-8)**self.q) / self.q
        return loss.mean()


class SoftBootstrappingLoss(nn.Module):
    def __init__(self, beta=0.8):
        super(SoftBootstrappingLoss, self).__init__()
        self.beta = beta

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        num_classes = logits.size(1)
        labels_onehot = F.one_hot(targets, num_classes).float()

        # Soft target blends the noisy label with the model's current prediction
        soft_target = self.beta * labels_onehot + (1 - self.beta) * probs
        loss = -torch.sum(soft_target * F.log_softmax(logits, dim=1), dim=1)
        return loss.mean()
