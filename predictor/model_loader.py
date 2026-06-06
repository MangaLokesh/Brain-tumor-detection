import torch
from torchvision.models import efficientnet_v2_s

_model = None

def get_model():
    global _model
    if _model is None:
        _model = efficientnet_v2_s(weights=None)

        # 🔥 MUST match training
        _model.classifier[1] = torch.nn.Linear(
            _model.classifier[1].in_features, 4
        )

        state_dict = torch.load("brain_tumor_model.pth", map_location="cpu")
        _model.load_state_dict(state_dict)

        _model.eval()
        print("✅ Model loaded")

    return _model