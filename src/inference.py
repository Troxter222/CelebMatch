import os
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from models import CelbNet

def predict(image_path: str, model_path: str, data_dir: str) -> tuple[str, float]:
    classes = sorted([
        d for d in os.listdir(data_dir) 
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith('.')
    ])

    device = torch.device("cpu")

    try:
        model = CelbNet(num_classes=len(classes))
    except TypeError:
        model = CelbNet()

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    img = Image.open(image_path).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img_tensor = transform(img)
    img_tensor = img_tensor.unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        conf, class_idx = torch.max(probs, dim=1)

    predicted_actor = classes[class_idx.item()]

    if predicted_actor.startswith("pins_"):
        predicted_actor = predicted_actor.replace("pins_", "", 1)
        
    confidence = conf.item() * 100

    return predicted_actor, confidence

if __name__ == "__main__":
    image_to_test = "test_images/test4.jpg"
    model_weights = "best_model.pth"
    data_directory = "./data"
    
    if os.path.exists(image_to_test):
        actor, confidence = predict(image_to_test, model_weights, data_directory)
        print(f"Result: You look like {actor} | confidence: {confidence:.2f}%")
    else:
        print(f"File '{image_to_test}' not found!")
