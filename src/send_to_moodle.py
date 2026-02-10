"""
send_to_moodle.py

Script de prueba simple para capturar la cámara, clasificar emociones con el modelo entrenado
y enviar los resultados a Moodle. A diferencia de realtime_gui.py, este archivo es más directo
y se utiliza principalmente para validar la comunicación con Moodle.
"""
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import cv2
import requests
import time
import os

# -------CONFIGURACIÓN -------
MOODLE_URL = "http://localhost:8080/webservice/rest/server.php"
TOKEN = "3df8d36bfd8eb755fc110e4ca1c6ff1b"  
FUNCTION = "local_emotions_send_post_emotion"
USER_ID = 2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ['Aburrido', 'Concentrado', 'Confundido', 'Frustrado']
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "checkpoints", "best_model.pth")
# -------

# Cargar modelo
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
state = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state)
model.to(DEVICE)
model.eval()

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

print("Enviando emociones en tiempo real a Moodle (presiona Q para salir)...")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(tensor)
            pred = torch.argmax(outputs, 1).item()
            emotion = CLASSES[pred]
            confidence = torch.softmax(outputs, dim=1)[0][pred].item()

        print(f"➡️ {emotion} ({confidence:.2f})")

        # Enviar a Moodle
        payload = {
            "userid": USER_ID,
            "emotion": emotion,
            "confidence": confidence
        }

        response = requests.post(
            MOODLE_URL,
            params={"wstoken": TOKEN, "wsfunction": FUNCTION, "moodlewsrestformat": "json"},
            data=payload
        )

        print("Enviado:", response.status_code, response.text)
        time.sleep(7)  

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Finalizado por el usuario.")
finally:
    cap.release()
    cv2.destroyAllWindows()
