import torch
import torch.nn as nn
import numpy as np
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
from sklearn.metrics import confusion_matrix, classification_report
from data_processing import test_loader

def main():
    
    classes = test_loader.dataset.classes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT)

    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(1280, 4)
    )

    model.load_state_dict(torch.load("brain_tumor_model.pth", map_location=device))
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    from sklearn.metrics import confusion_matrix, classification_report
    import numpy as np

    cm = confusion_matrix(all_labels, all_preds)
  
    print("\nConfusion Matrix:")
    print(cm)

    total = np.sum(cm)

    for i, cls in enumerate(classes):
        TP = cm[i][i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = total - (TP + FP + FN)

        print(f"\nClass: {cls}")
        print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")

    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=classes))


if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.freeze_support()
    main()