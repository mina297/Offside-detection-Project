import os
import cv2
from flask import Flask, request, jsonify, render_template

# Initialize the Flask app
app = Flask(__name__)

# Uploaded videos are saved here (git-ignored)
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".h264"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Stage 1 - Image Acquisition: read basic properties of the input video
def get_video_info(video_path):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        return None

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Count frames by reading them, because some formats (e.g. raw .h264)
    # do not store a reliable frame count in their header
    frame_count = 0
    while capture.grab():
        frame_count += 1
    capture.release()

    if frame_count == 0 or fps <= 0:
        return None

    return {
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "duration_seconds": round(frame_count / fps, 2),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "video" not in request.files or request.files["video"].filename == "":
        return jsonify({"error": "No video file was uploaded."}), 400

    video_file = request.files["video"]
    extension = os.path.splitext(video_file.filename)[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type: {extension}"}), 400

    # Save the upload with a safe name (only the extension is kept from the user's file name)
    video_path = os.path.join(UPLOAD_FOLDER, "input_video" + extension)
    video_file.save(video_path)

    video_info = get_video_info(video_path)
    if video_info is None:
        return jsonify({"error": "The video could not be read."}), 400

    # The offside detection pipeline is not implemented yet.
    # Later stages (segmentation, detection, tracking, pass detection, offside rules)
    # will be added here as they are completed in Offside_Detection.ipynb.
    return jsonify({
        "video": video_info,
        "decision": "Not implemented yet",
    })


if __name__ == "__main__":
    app.run(debug=True, port=3000)
