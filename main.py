import os
import random
import time
import tkinter as tk

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk

BG = "#101827"
PANEL = "#1E293B"


STATE_MESSAGES = {
    "waiting": ("WAIT FOR CHALLENGE", 0.7, (255, 255, 0)),
    "challenge": ("PLEASE BLINK NOW!", 0.8, (0, 255, 255)),
    "success": ("LIVE + VERIFIED", 0.8, (0, 255, 0)),
    "failed": ("ACCESS DENIED", 0.8, (0, 0, 255)),
}


def make_label(parent, text=None, size=9, bold=False, fg="white",
               bg=PANEL, **options):
    """Create a Label with the app's common styling."""
    return tk.Label(
        parent,
        text=text,
        font=("Arial", size, "bold" if bold else "normal"),
        bg=bg,
        fg=fg,
        **options
    )


class LivenessDetectionApp:

    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]

    EAR_THRESHOLD = 0.22
    BLINK_CONSEC_FRAMES = 2
    CHALLENGE_WINDOW = 4

    MODEL_PATH = "trainer.yml"
    FACE_THRESHOLD = 70
    REGISTRATION_TARGET = 30

    def __init__(self, root):

        self.root = root
        root.title("Eye Blink & Face Verification System")
        root.geometry("1100x720")
        root.configure(bg=BG)
        root.resizable(False, False)

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        
        self.test_state = "idle"
        self.blink_count = 0
        self.closed_frames = 0
        self.blink_started_during_challenge = False
        self.ear_value = 0.0
        self.challenge_time = 0
        self.challenge_deadline = 0


        self.model_trained = False
        self.face_verified = False
        self.registering = False
        self.registered_samples = []
        self.last_sample_time = 0

        self.cap = cv2.VideoCapture(0)

        self.create_interface()
        self.load_model()

        if not self.cap.isOpened():
            self.status_text.set("CAMERA ERROR")
            self.instruction_text.set("Unable to open camera.")
            self.set_buttons("disabled")

        elif not self.model_trained:
            self.status_text.set("NOT REGISTERED")
            self.instruction_text.set("Register your face before starting.")

        root.protocol("WM_DELETE_WINDOW", self.close_app)

        self.update_frame()



    def create_interface(self):

        make_label(
            self.root, "EYE BLINK & FACE VERIFICATION",
            size=21, bold=True, bg=BG
        ).pack(pady=(20, 5))

        make_label(
            self.root, "Biometric Authentication System",
            size=11, fg="#94A3B8", bg=BG
        ).pack(pady=(0, 20))

        main_frame = tk.Frame(self.root, bg=BG)
        main_frame.pack(padx=25, fill="both", expand=True)

        
        camera_frame = tk.Frame(main_frame, bg=PANEL, padx=12, pady=12)
        camera_frame.pack(side="left", fill="both", expand=True, padx=(0, 15))

        make_label(
            camera_frame, "LIVE CAMERA", size=13, bold=True
        ).pack(pady=(0, 10))

        self.video_label = tk.Label(camera_frame, bg="#0B1120")
        self.video_label.pack()

        
        info = tk.Frame(main_frame, bg=PANEL, width=270, padx=15, pady=15)
        info.pack(side="right", fill="y")
        info.pack_propagate(False)

        make_label(
            info, "SYSTEM INFORMATION", size=13, bold=True
        ).pack(pady=(5, 18))

        info_items = [
            ("status_text", "Final Status", "NOT TESTED"),
            ("blink_text", "Blink Count", "0"),
            ("ear_text", "EAR Value", "0.00"),
            ("face_text", "Face Verification", "NOT VERIFIED"),
            ("timer_text", "Challenge Timer", "--"),
            ("registration_text", "Registration", "Not Registered"),
        ]

        for attr, title, default in info_items:
            variable = tk.StringVar(value=default)
            setattr(self, attr, variable)

            make_label(info, title, fg="#94A3B8").pack(pady=(3, 1))
            make_label(
                info, textvariable=variable, size=13, bold=True
            ).pack(pady=(0, 6))

        
        make_label(
            info, "INSTRUCTIONS", size=11, bold=True
        ).pack(pady=(12, 8))

        self.instruction_text = tk.StringVar(value="Register your face first.")

        make_label(
            info, textvariable=self.instruction_text, fg="#CBD5E1",
            wraplength=220, justify="center"
        ).pack(pady=(0, 12))

        
        buttons = [
            ("register_button", "REGISTER FACE", "#0D9488", self.start_registration),
            ("start_button", "START TEST", "#2563EB", self.start_test),
            ("reset_button", "RESET", "#475569", self.reset_test),
            ("exit_button", "EXIT", "#DC2626", self.close_app),
        ]

        for attr, text, color, command in buttons:
            button = tk.Button(
                info,
                text=text,
                font=("Arial", 10, "bold"),
                bg=color,
                fg="white",
                relief="flat",
                cursor="hand2",
                command=command
            )
            button.pack(fill="x", pady=5, ipady=7)
            setattr(self, attr, button)

        make_label(
            self.root, "Python | OpenCV | MediaPipe | LBPH | Tkinter",
            fg="#64748B", bg=BG
        ).pack(pady=10)

    def set_buttons(self, state):
        """Enable/disable the register and start buttons."""
        self.register_button.config(state=state)
        self.start_button.config(state=state)




    def detect_face(self, frame):

        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )

        if len(faces) == 0:
            return None, None

    
        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
        face_roi = cv2.resize(gray[y:y + h, x:x + w], (200, 200))

        return (x, y, w, h), face_roi


    def start_registration(self):

        if not self.cap.isOpened():
            return

        self.registering = True
        self.registered_samples = []
        self.last_sample_time = 0
        self.test_state = "idle"

        self.status_text.set("REGISTERING")
        self.registration_text.set(f"0 / {self.REGISTRATION_TARGET}")
        self.instruction_text.set(
            "Look directly at the camera. Keep your face visible."
        )
        self.set_buttons("disabled")

    def collect_sample(self, face_roi):

        now = time.time()

        if now - self.last_sample_time < 0.15:
            return

        self.registered_samples.append(face_roi.copy())
        self.last_sample_time = now

        count = len(self.registered_samples)
        self.registration_text.set(f"{count} / {self.REGISTRATION_TARGET}")

        if count >= self.REGISTRATION_TARGET:
            self.finish_registration()

    def finish_registration(self):

        labels = np.zeros(len(self.registered_samples), dtype=np.int32)

        self.recognizer.train(self.registered_samples, labels)
        self.recognizer.save(self.MODEL_PATH)

        self.model_trained = True
        self.registering = False

        self.status_text.set("REGISTERED")
        self.face_text.set("READY")
        self.registration_text.set("Completed")
        self.instruction_text.set(
            "Face registered successfully. You can start the test."
        )
        self.set_buttons("normal")

    def load_model(self):

        if not os.path.exists(self.MODEL_PATH):
            return

        try:
            self.recognizer.read(self.MODEL_PATH)
        except cv2.error:
            return

        self.model_trained = True
        self.registration_text.set("Registered")
        self.instruction_text.set("Registered face loaded. Start the test.")

    def verify_face(self, face_roi):

        try:
            label, confidence = self.recognizer.predict(face_roi)
        except cv2.error:
            return False

        return label == 0 and confidence <= self.FACE_THRESHOLD


    @staticmethod
    def calculate_ear(points):

        horizontal = np.linalg.norm(points[0] - points[3])

        if horizontal == 0:
            return 0.0

        vertical = (
            np.linalg.norm(points[1] - points[5])
            + np.linalg.norm(points[2] - points[4])
        )

        return vertical / (2.0 * horizontal)

    def process_eyes(self, frame, landmarks):

        height, width, _ = frame.shape

        def eye_points(indices):
            return [
                (int(landmarks.landmark[i].x * width),
                 int(landmarks.landmark[i].y * height))
                for i in indices
            ]

        left = eye_points(self.LEFT_EYE)
        right = eye_points(self.RIGHT_EYE)

        for point in left + right:
            cv2.circle(frame, point, 2, (0, 255, 0), -1)

        return (
            self.calculate_ear(np.array(left))
            + self.calculate_ear(np.array(right))
        ) / 2.0

    def reset_blink_tracking(self):
        self.closed_frames = 0
        self.blink_started_during_challenge = False

    def detect_blink(self):
        """Called only while the test is waiting/challenge and face is verified."""

        if self.ear_value < self.EAR_THRESHOLD:

            if self.closed_frames == 0:
                self.blink_started_during_challenge = (
                    self.test_state == "challenge"
                )

            self.closed_frames += 1

        else:

            if self.closed_frames >= self.BLINK_CONSEC_FRAMES:

                self.blink_count += 1

                if self.blink_started_during_challenge:
                    self.test_state = "success"
                    self.status_text.set("LIVE + VERIFIED")
                    self.instruction_text.set("Authentication successful!")

            self.reset_blink_tracking()

        self.blink_text.set(str(self.blink_count))


    def start_test(self):

        if not self.model_trained:
            self.status_text.set("NOT REGISTERED")
            self.instruction_text.set("Register a face before starting.")
            return

        self.test_state = "waiting"
        self.blink_count = 0
        self.reset_blink_tracking()

        self.challenge_time = time.time() + random.uniform(2, 5)
        self.challenge_deadline = self.challenge_time + self.CHALLENGE_WINDOW

        self.status_text.set("TESTING")
        self.blink_text.set("0")
        self.timer_text.set("WAITING")
        self.instruction_text.set("Wait for the random blink challenge.")

    def reset_test(self):

        self.test_state = "idle"
        self.blink_count = 0
        self.reset_blink_tracking()

        self.status_text.set(
            "REGISTERED" if self.model_trained else "NOT REGISTERED"
        )
        self.blink_text.set("0")
        self.timer_text.set("--")
        self.instruction_text.set("Press Start Test to begin.")

    def update_test_state(self):

        now = time.time()

        if self.test_state == "waiting":

            if now >= self.challenge_time:
                self.test_state = "challenge"
                self.reset_blink_tracking()
                self.instruction_text.set("PLEASE BLINK NOW!")

        elif self.test_state == "challenge":

            remaining = max(0, int(self.challenge_deadline - now))
            self.timer_text.set(f"{remaining}s")

            if now >= self.challenge_deadline:
                self.test_state = "failed"
                self.status_text.set("NOT LIVE")
                self.instruction_text.set("Challenge failed. Try again.")


    def process_face(self, frame):
        """Detect / register / verify the face and draw its box."""

        face_box, face_roi = self.detect_face(frame)
        self.face_verified = False

        if face_box is None:
            self.face_text.set("NO FACE")
            return

        if self.registering:
            self.collect_sample(face_roi)
        elif self.model_trained:
            self.face_verified = self.verify_face(face_roi)

        if self.registering:
            color, label = (255, 255, 0), "REGISTERING"
        elif self.face_verified:
            color, label = (0, 255, 0), "VERIFIED"
        else:
            color, label = (0, 165, 255), "UNKNOWN FACE"

        x, y, w, h = face_box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame, label, (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )

        self.face_text.set("VERIFIED" if self.face_verified else "NOT VERIFIED")

    def update_frame(self):

        if not self.cap.isOpened():
            return

        ret, frame = self.cap.read()

        if ret:

            frame = cv2.flip(frame, 1)

            self.process_face(frame)

            results = self.face_mesh.process(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            has_mesh = bool(results.multi_face_landmarks)

            self.ear_value = (
                self.process_eyes(frame, results.multi_face_landmarks[0])
                if has_mesh else 0.0
            )

            active = self.test_state in ("waiting", "challenge")

            if has_mesh and active and self.face_verified:
                self.detect_blink()
            elif not has_mesh or active:
                self.reset_blink_tracking()

            self.update_test_state()
            self.ear_text.set(f"{self.ear_value:.2f}")

            # Message on the camera image
            if self.test_state in STATE_MESSAGES:
                text, scale, color = STATE_MESSAGES[self.test_state]
                cv2.putText(
                    frame, text, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2
                )

            image = Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ).resize((700, 480))
            photo = ImageTk.PhotoImage(image=image)

            self.video_label.configure(image=photo)
            self.video_label.image = photo

        self.root.after(15, self.update_frame)

   
    def close_app(self):

        if self.cap.isOpened():
            self.cap.release()

        self.face_mesh.close()
        self.root.destroy()


if __name__ == "__main__":

    root = tk.Tk()
    app = LivenessDetectionApp(root)
    root.mainloop()
