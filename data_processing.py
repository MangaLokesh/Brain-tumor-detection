import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

# -----------------------------
# TRAIN TRANSFORMS (STRONGER AUGMENTATION)
# -----------------------------
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),  # better than Resize
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------------
# TEST TRANSFORMS (STRICT)
# -----------------------------
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------------
# LOAD DATASETS
# -----------------------------
train_dataset = ImageFolder(
    root="D:/Brain_Tumor_Detection_project/dataset/Training",
    transform=train_transform
)

test_dataset = ImageFolder(
    root="D:/Brain_Tumor_Detection_project/dataset/Testing",
    transform=test_transform
)

# -----------------------------
# DATALOADERS
# -----------------------------
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0,
    pin_memory=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0,
    pin_memory=False
)