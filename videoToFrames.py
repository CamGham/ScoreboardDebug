import os
import subprocess
from pathlib import Path

desktop_path = Path.home() / "Desktop"
downloads_path = Path.home() / "Downloads"
documents_path = Path.home() / "Documents"

# Path to your video
video_path = desktop_path / "6_11_4.MOV"

# Directory to save frames
output_dir = "frames_8_full"
os.makedirs(output_dir, exist_ok=True)

# Frame filename pattern
output_pattern = os.path.join(output_dir, "6_11_4_frame_%06d.jpg")


# FFmpeg command: extract frames at 2 fps
ffmpeg_cmd = [

    "ffmpeg",
    "-i", video_path,        # input video
    "-vf", "fps=5",          # 1 frames per second
    "-q:v", "2",             # quality (1=best, 31=worst)
    output_pattern
]

# Run the command
subprocess.run(ffmpeg_cmd, check=True)

print(f"Frames saved to {output_dir}")
