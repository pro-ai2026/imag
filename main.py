from fastapi import FastAPI, File, UploadFile, HTTPException
import io
import uvicorn
import requests
from PIL import Image
import torch, torch.nn as nn
from torchvision import transforms, datasets




transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 64, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),
    nn.Linear(64 * 16 * 16, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)
model.load_state_dict(torch.load('model.pth', map_location=device))
model.eval()

classes = ['Australian_terrier', 'Border_terrier', 'English_foxhound', 'Old_English_sheepdog', 'Rhodesian_ridgeback', 'Samoyed', 'Shih-Tzu', 'beagle', 'dingo', 'golden_retriever']


app = FastAPI()
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        det = await file.read()
        if not det:
            raise HTTPException(status_code=400, detail="No image")
        mg = Image.open(io.BytesIO(det)).convert('RGB')
        t = transform(mg).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(t)
            p = pred.argmax(dim=1).item()
        return {
            'A': classes[p]
         }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8000)