import cv2
import os
import pandas as pd
from datetime import datetime
from deepface import DeepFace

# -------------------------------------------------------------
# STEP 1: SET UP PATHS & DATABASE
# -------------------------------------------------------------
# The folder where you store student photos
path_to_folder = "known_faces"

# If the folder doesn't exist on your computer, Python will create it automatically
if not os.path.exists(path_to_folder):
    os.makedirs(path_to_folder)
    print(f"Created '{path_to_folder}' folder. Please add student photos inside it!")

csv_filename = "attendance.csv"

# If the attendance file doesn't exist yet, create it with column headers
if not os.path.exists(csv_filename):
    df = pd.DataFrame(columns=["Name", "Date", "Time", "Status"])
    df.to_csv(csv_filename, index=False)

# This set ensures we only mark a student present ONCE per session
already_marked = set()

# -------------------------------------------------------------
# STEP 2: START LIVE WEBCAM VIDEO CAPTURE
# -------------------------------------------------------------
# '0' tells OpenCV to launch your laptop's default built-in webcam
video_capture = cv2.VideoCapture(0)
print("Starting webcam window. Press the 'q' key on your keyboard to exit.")

while True:
    # Read a single live frame from the camera
    success, frame = video_capture.read()
    if not success:
        print("Error: Could not read frame from webcam.")
        break

    try:
        # DeepFace handles detection and matching simultaneously.
        # It scans the live frame against all images stored in 'known_faces'
        dfs = DeepFace.find(
            img_path=frame, 
            db_path=path_to_folder, 
            model_name="VGG-Face", 
            enforce_detection=False,
            detector_backend="opencv"
        )
        
        # If a face is found and it matches someone in your folder
        if len(dfs) > 0 and not dfs[0].empty:
            result_df = dfs[0]
            
            # Loop through all detected faces in the frame (handles multiple people)
            for index, row in result_df.iterrows():
                # Extract face box dimensions
                x = int(row['source_x'])
                y = int(row['source_y'])
                w = int(row['source_w'])
                h = int(row['source_h'])
                
                # Get the file path of the matched student
                matched_identity = row['identity']
                filename = os.path.basename(matched_identity)
                
                # Turn file name into a clean student name (e.g., 'souvik_baguli.jpg' -> 'Souvik Baguli')
                name_without_extension = os.path.splitext(filename)[0]
                name = name_without_extension.replace("_", " ").title()

                # -------------------------------------------------------------
                # STEP 3: LOG THE ATTENDANCE TO THE CSV FILE
                # -------------------------------------------------------------
                if name not in already_marked:
                    now = datetime.now()
                    current_date = now.strftime("%Y-%m-%d")
                    current_time = now.strftime("%H:%M:%S")

                    # Create a new record row
                    new_record = pd.DataFrame([[name, current_date, current_time, "Present"]], 
                                              columns=["Name", "Date", "Time", "Status"])
                    
                    # Append it seamlessly to the bottom of the CSV file
                    new_record.to_csv(csv_filename, mode='a', header=False, index=False)
                    
                    print(f"Success: Marked {name} Present at {current_time}")
                    already_marked.add(name)

                # -------------------------------------------------------------
                # STEP 4: DRAW VISUALS ON THE VIDEO FEED
                # -------------------------------------------------------------
                # Draw a green bounding box around the detected face
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Draw a small solid background banner below the face box for text
                cv2.rectangle(frame, (x, y + h - 25), (x + w, y + h), (0, 255, 0), cv2.FILLED)
                
                # Render the student's name inside the banner
                cv2.putText(frame, name, (x + 6, y + h - 6), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

    except Exception as e:
        # Pass silently if frames drop or if DeepFace is initializing background models
        pass

    # Show the active tracking window
    cv2.imshow('Multi-Face Attendance System (DeepFace Engine)', frame)

    # If you press 'q' on your keyboard, it will break the loop and shut down safely
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release control of the camera hardware and close the popup window
video_capture.release()
cv2.destroyAllWindows()
print("System terminated cleanly.")