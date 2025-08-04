import cv2
import mediapipe as mp
import tkinter as tk
import threading
import time
import math

# -------------------------------
# Global Variables and Settings
# -------------------------------
current_row = 0         # Current row index in the keyboard layout
current_col = 0         # Current column index in the keyboard layout
selected_text = ""      # The text accumulated from key selections
blink_event = False     # Flag set when a valid blink (selection) is detected
last_movement_time = 0  # Timestamp to enforce a cooldown between cursor moves
movement_cooldown = 0.5  # Minimum seconds between allowed moves
blink_duration_required = 0.4  # Seconds the eye must remain closed to register a selection ---Action taken(0.5)
blink_threshold = 0.2   # EAR threshold to consider the eye closed
eye_closed = False      # State flag for whether the eye is closed
blink_start_time = None # Time when the eye was first detected as closed

# -------------------------------
# Keyboard Layout (Real Keyboard)
# -------------------------------
keyboard_layout = [
    ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L", "Enter"],
    ["Z", "X", "C", "V", "B", "N", "M", "Bksp", "Clear"]
]

# -------------------------------
# Initialize MediaPipe Face Mesh
# -------------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,  # Enables iris tracking
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open the default webcam
cap = cv2.VideoCapture(0)

# -------------------------------
# Helper Functions
# -------------------------------
def euclidean_distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def eye_aspect_ratio(landmarks, frame_width, frame_height):
    """
    Computes the Eye Aspect Ratio (EAR) for the left eye using four landmarks:
      - p1: left corner (landmark 33)
      - p2: right corner (landmark 133)
      - p3: top center (landmark 159)
      - p4: bottom center (landmark 145)
    """
    p1 = (int(landmarks.landmark[33].x * frame_width), int(landmarks.landmark[33].y * frame_height))
    p2 = (int(landmarks.landmark[133].x * frame_width), int(landmarks.landmark[133].y * frame_height))
    p3 = (int(landmarks.landmark[159].x * frame_width), int(landmarks.landmark[159].y * frame_height))
    p4 = (int(landmarks.landmark[145].x * frame_width), int(landmarks.landmark[145].y * frame_height))
    
    hor_distance = euclidean_distance(p1, p2)
    ver_distance = euclidean_distance(p3, p4)
    if hor_distance == 0:
        return 0
    return ver_distance / hor_distance

# -------------------------------
# Video Processing Thread
# -------------------------------
def video_loop():
    global current_row, current_col, blink_event, last_movement_time, eye_closed, blink_start_time
    # Define thresholds for gaze movement (in pixels)
    gaze_threshold_x = 30  # Horizontal movement threshold
    gaze_threshold_y = 30  # Vertical movement threshold

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip the frame for a mirror view
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        results = face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # -------------------------------
                # Pupil (Iris) Tracking using left iris landmarks (indices 474-477)
                # -------------------------------
                left_iris_indices = [474, 475, 476, 477]
                iris_points = []
                for idx in left_iris_indices:
                    x = int(face_landmarks.landmark[idx].x * w)
                    y = int(face_landmarks.landmark[idx].y * h)
                    iris_points.append((x, y))
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                if iris_points:
                    iris_center_x = int(sum(pt[0] for pt in iris_points) / len(iris_points))
                    iris_center_y = int(sum(pt[1] for pt in iris_points) / len(iris_points))
                    cv2.circle(frame, (iris_center_x, iris_center_y), 4, (0, 0, 255), -1)

                    # Determine gaze direction based on difference from frame center
                    diff_x = iris_center_x - (w / 2)
                    diff_y = iris_center_y - (h / 2)
                    current_time = time.time()

                    if current_time - last_movement_time > movement_cooldown:
                        # Horizontal movement: left/right
                        if diff_x < -gaze_threshold_x:  # Gaze left
                            if current_col > 0:
                                current_col -= 1
                                last_movement_time = current_time
                        elif diff_x > gaze_threshold_x:  # Gaze right
                            if current_col < len(keyboard_layout[current_row]) - 1:
                                current_col += 1
                                last_movement_time = current_time

                        # Vertical movement: up/down
                        if diff_y < -gaze_threshold_y:  # Gaze up
                            if current_row > 0:
                                current_row -= 1
                                # Ensure current_col is within new row bounds
                                current_col = min(current_col, len(keyboard_layout[current_row]) - 1)
                                last_movement_time = current_time
                        elif diff_y > gaze_threshold_y:  # Gaze down
                            if current_row < len(keyboard_layout) - 1:
                                current_row += 1
                                current_col = min(current_col, len(keyboard_layout[current_row]) - 1)
                                last_movement_time = current_time

                # -------------------------------
                # Blink Detection using EAR
                # -------------------------------
                ear = eye_aspect_ratio(face_landmarks, w, h)
                cv2.putText(frame, f'EAR: {ear:.2f}', (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                # When EAR falls below the threshold, consider the eye closed
                if ear < blink_threshold:
                    if not eye_closed:
                        eye_closed = True
                        blink_start_time = time.time()
                else:
                    if eye_closed:
                        blink_duration = time.time() - blink_start_time
                        # If the eye was closed long enough, register a blink event (selection)
                        if blink_duration >= blink_duration_required:
                            blink_event = True
                        eye_closed = False

        cv2.imshow('Eye Tracking', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# -------------------------------
# Tkinter GUI for the Virtual Keyboard
# -------------------------------
def gui_loop():
    global current_row, current_col, selected_text, blink_event

    root = tk.Tk()
    root.title("Virtual Keyboard")

    # Text display board for showing selected text
    text_var = tk.StringVar()
    text_var.set(selected_text)
    text_label = tk.Label(root, textvariable=text_var, font=("Helvetica", 24), bg="white", width=40, height=2)
    text_label.pack(pady=10)

    # Frame to hold the keyboard layout grid
    key_frame = tk.Frame(root)
    key_frame.pack(pady=10)

    # Create label widgets for each key and store them in a 2D list
    key_labels = []
    for r, row_keys in enumerate(keyboard_layout):
        row_labels = []
        for c, key in enumerate(row_keys):
            label = tk.Label(key_frame, text=key, font=("Helvetica", 16), width=6, height=2, borderwidth=2, relief="solid")
            label.grid(row=r, column=c, padx=2, pady=2)
            row_labels.append(label)
        key_labels.append(row_labels)

    def update_gui():
        global blink_event, selected_text, current_row, current_col
        # Highlight the currently selected key
        for r, row_labels in enumerate(key_labels):
            for c, label in enumerate(row_labels):
                if r == current_row and c == current_col:
                    label.config(bg="yellow")
                else:
                    label.config(bg="white")

        # If a blink event is detected, process the selection
        if blink_event:
            key_selected = keyboard_layout[current_row][current_col]
            if key_selected == "Backspace":
                selected_text = selected_text[:-1]
            elif key_selected == "Clear":
                selected_text = ""
            elif key_selected == "Enter":
                selected_text += "\n"
            else:
                selected_text += key_selected
            text_var.set(selected_text)
            blink_event = False

        root.after(50, update_gui)

    update_gui()
    root.mainloop()

# -------------------------------
# Start Video Processing and GUI Threads
# -------------------------------
# Run the video loop in a separate thread
print("Gokul")
video_thread = threading.Thread(target=video_loop)
video_thread.daemon = True
video_thread.start()

# Run the GUI loop in the main thread
gui_loop()
