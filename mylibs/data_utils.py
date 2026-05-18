import torch
import torchvision
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from tqdm import tqdm


class NoisyCIFAR10(Dataset):
    # Custom wrapper for CIFAR-10 to inject synthetic label noise.
    def __init__(self, root, train=True, transform=None, noise_type='none', noise_rate=0.0):
        self.cifar10 = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
        self.transform = transform
        self.noise_type = noise_type
        self.noise_rate = noise_rate
        
        self.data = self.cifar10.data
        self.true_labels = np.array(self.cifar10.targets)
        self.noisy_labels = self.true_labels.copy()
        
        if noise_type != 'none' and noise_rate > 0:
            self._apply_noise()

    def _apply_noise(self):
        n_samples = len(self.noisy_labels)
        n_classes = 10
        
        if self.noise_type == 'symmetric':
            # Flip labels to a random other class with probability noise_rate
            indices = np.random.choice(n_samples, int(n_samples * self.noise_rate), replace=False)
            for i in indices:
                choices = [c for c in range(n_classes) if c != self.true_labels[i]]
                self.noisy_labels[i] = np.random.choice(choices)
                    
        elif self.noise_type == 'asymmetric':
            # Targeted confusion between similar classes (e.g., Cat <-> Dog)
            mapping = {9: 1, 2: 0, 3: 5, 5: 3, 4: 7}
            for i in range(n_samples):
                current = self.true_labels[i]
                if current in mapping and np.random.random() < self.noise_rate:
                    self.noisy_labels[i] = mapping[current]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img = self.data[index]
        label = self.noisy_labels[index]
        true_label = self.true_labels[index]
        
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
            
        return img, label, true_label


def precompute_features(model, loader, device):
    model.eval()
    all_feats = []
    all_noisy = []
    all_true = []
    
    print("Pre-computing features...")
    with torch.no_grad():
        for imgs, noisy, true in tqdm(loader):
            imgs = imgs.to(device)
            feats = model(imgs).cpu()
            all_feats.append(feats)
            all_noisy.append(noisy)
            all_true.append(true)
            
    return torch.cat(all_feats), torch.cat(all_noisy), torch.cat(all_true)


class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
