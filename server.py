from flask import Flask, jsonify, render_template
import cv2
import threading
import datetime
from ultralytics import YOLO
from flask import Response
# EMAIL
import smtplib
from email.mime.text import MIMEText

app = Flask(__name__)

# ==============================
# CONFIG
# ==============================

camera_url = "http://10.103.188.228:8080/video"   # apna IP Webcam

EMAIL = "yourgmail@gmail.com"
APP_PASSWORD = "your_app_password"

alert_status = {"alert": "No Alert"}
alert_history = []

# AI model
model = YOLO("yolov8n.pt")

# ==============================
# EMAIL FUNCTION
# ==============================

def send_email(msg):

    try:
        message = MIMEText(msg)
        message["Subject"] = "🚨 TRINETRA ALERT"
        message["From"] = EMAIL
        message["To"] = EMAIL

        server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
        server.login(EMAIL, APP_PASSWORD)
        server.sendmail(EMAIL, EMAIL, message.as_string())
        server.quit()

        print("✅ Email sent")

    except Exception as e:
        print("❌ Email error:", e)


# ==============================
# AI DETECTION
# ==============================

def detect():

    global alert_status
    global alert_history

    cap = cv2.VideoCapture(camera_url)

    if not cap.isOpened():
        print("Camera not opening")
        return

    while True:

        ret, frame = cap.read()
        if not ret:
            continue

        results = model(frame)

        person_detected = False

        for r in results:
            for box in r.boxes:

                cls = int(box.cls[0])

                if model.names[cls] == "person":
                    person_detected = True

        if person_detected:

            alert_status["alert"] = "🚨 PERSON DETECTED"

            event = {
                "time": str(datetime.datetime.now()),
                "event": "Person detected"
            }

            alert_history.append(event)

            send_email("🚨 TRINETRA ALERT: Person detected")

        else:
            alert_status["alert"] = "✅ SAFE"
def generate_frames():

    cap = cv2.VideoCapture(camera_url)

    while True:

        success, frame = cap.read()

        if not success:
            continue

        else:
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
# ==============================
# ROUTES
# ==============================
@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')
@app.route("/")
def dashboard():
    return render_template("dashboard.html")

@app.route("/alert")
def alert():
    return jsonify(alert_status)

@app.route("/history")
def history():
    return jsonify(alert_history)


# ==============================
# RUN
# ==============================

if __name__ == "__main__":

    threading.Thread(target=detect).start()

    app.run(host="0.0.0.0", port=5050)