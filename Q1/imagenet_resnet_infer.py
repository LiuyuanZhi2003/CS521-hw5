import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import json
import os
from explanation_methods import explain_image, save_summary

model = models.resnet18(pretrained=True)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

with open("imagenet_class_index.json") as f:
    class_idx = json.load(f)
idx2label = [class_idx[str(k)][1] for k in range(len(class_idx))]
idx2synset = [class_idx[str(k)][0] for k in range(len(class_idx))]
id2label = {v[0]: v[1] for v in class_idx.values()}

imagenet_path = './imagenet_samples'
image_paths = sorted(os.listdir(imagenet_path))
results = []

for i, img_path in enumerate(image_paths):
    img_dir = os.path.join(imagenet_path, img_path)
    if os.path.isdir(img_dir):
        files = sorted(f for f in os.listdir(img_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png')))
        if not files:
            continue
        my_img = os.path.join(img_dir, files[2] if len(files) >= 3 else files[0])
    elif img_path.lower().endswith(('.jpg', '.jpeg', '.png')):
        my_img = img_dir
    else:
        continue
    input_image = Image.open(my_img).convert('RGB')
    input_tensor = preprocess(input_image)
    input_batch = input_tensor.unsqueeze(0)

    if torch.cuda.is_available():
        input_batch = input_batch.to('cuda')
        model.to('cuda')

    with torch.no_grad():
        output = model(input_batch)
    _, predicted_idx = torch.max(output, 1)
    predicted_idx = predicted_idx.item()
    predicted_synset = idx2synset[predicted_idx]
    predicted_label = idx2label[predicted_idx]

    print(f"Predicted label: {predicted_synset} ({predicted_label})")
    results.append(explain_image(model, input_tensor, predicted_idx,
                                 img_path, i))

save_summary(results)
