"""
realtime_gui.py

Script para realizar detección de emociones en tiempo real usando la cámara del computador.
El modelo se carga una sola vez y cada frame capturado se clasifica. El resultado se muestra
en pantalla y opcionalmente se envía a Moodle a través de una petición REST.

Es útil para pruebas rápidas del modelo sin depender del plugin de Moodle.
"""
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import cv2
import requests
import time

# ===================== CONFIGURACION =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ['Aburrido', 'Concentrado', 'Confundido', 'Frustrado']

MOODLE_URL = "http://localhost:8080/webservice/rest/server.php"
MOODLE_TOKEN = "3df8d36bfd8eb755fc110e4ca1c6ff1b"
FUNCTION = "local_emotions_send_post_emotion"
USER_ID = 2  # Usuario administrador o estudiante de prueba

MODEL_PATH = "checkpoints/best_model.pth"   # <-- Optimizado
# ==========================================================


def send_to_moodle(emotion, confidence):
    """Envía la emoción detectada al servidor Moodle."""
    data = {
        "userid": USER_ID,
        "emotion": emotion,
        "confidence": confidence
    }
    params = {
        "wstoken": MOODLE_TOKEN,
        "moodlewsrestformat": "json",
        "wsfunction": FUNCTION
    }

    try:
        response = requests.post(MOODLE_URL, params=params, data=data, timeout=5)
        if response.status_code == 200:
            print(f"Enviado a Moodle: {emotion} ({confidence:.2f})")
        else:
            print(f"Error {response.status_code}: {response.text}")
    except Exception as e:
        print("Error al enviar a Moodle:", e)


def load_model():
    """Carga siempre el modelo optimizado."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    print("Modelo 'Optimizado' cargado correctamente.")
    return model


def run_realtime(model):
    """Abre la cámara, detecta emociones y envía resultados."""
    transform = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No se pudo abrir la cámara.")
        return

    print("Cámara iniciada. Presiona 'Q' para salir.")
    last_sent_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(tensor)
            pred = torch.argmax(outputs, 1).item()
            label = CLASSES[pred]
            confidence = torch.nn.functional.softmax(outputs, dim=1)[0][pred].item()

        # Mostrar etiqueta en la ventana
        cv2.putText(frame, f"{label} ({confidence:.2f})", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)

        cv2.imshow("Detección de emociones", frame)

        # Enviar a Moodle cada 3 segundos
        if time.time() - last_sent_time > 3:
            send_to_moodle(label, confidence)
            last_sent_time = time.time()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Cerrando cámara...")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Cámara cerrada correctamente.")


def main():
    model = load_model()
    run_realtime(model)


if __name__ == "__main__":
    main()