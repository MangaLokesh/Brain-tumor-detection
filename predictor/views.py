from django.shortcuts import render
from PIL import Image
import torch
from django.http import JsonResponse
import torch.nn.functional as F
from django.views.decorators.csrf import csrf_exempt

from .model_loader import get_model
from .utils import preprocess_image

# 🔥 MUST match training order exactly
classes = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

model = get_model()

def home(request):
    return render(request, "index.html")


@csrf_exempt
def predict(request):
    if request.method == "POST" and request.FILES.get("image"):
        try:
            img_file = request.FILES["image"]
            image = Image.open(img_file).convert("RGB")

            img = preprocess_image(image)

            with torch.no_grad():
                outputs = model(img)
                probs = F.softmax(outputs, dim=1)
                conf, predicted = torch.max(probs, 1)

            confidence = float(conf.item())
            prediction = classes[predicted.item()]

            # 🔥 DO NOT block — just warn
            note = "High confidence"
            if confidence < 0.5:
                note = "⚠️ Low confidence prediction"

            print("Prediction:", prediction)
            print("Confidence:", confidence)
            print("All probs:", probs.tolist())

            return JsonResponse({
                "prediction": prediction,
                "confidence": confidence,
                "all_probs": probs.tolist(),
                "note": note
            })

        except Exception as e:
            return JsonResponse({"error": str(e)})

    return JsonResponse({"error": "Invalid request"})