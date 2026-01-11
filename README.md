# Vehicle Counting System

This project implements a basic vehicle counting system using classical computer vision techniques in Python and OpenCV. It detects moving vehicles in a video stream, tracks them across frames, and counts them when they cross a predefined virtual line. The solution is designed to be lightweight, easy to understand, and suitable for real-time or recorded traffic video analysis.

## Features

- Real-time vehicle detection and tracking
- Bidirectional counting across a virtual line
- Speed-based filtering to ignore pedestrians
- Visual feedback with color-coded bounding boxes
- Live counter display

## Setup

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the System

```python
from vehicle_counter import Solution

counter = Solution()
total = counter.forward("video.mp4")
print(f"Total vehicles: {total}")
```

Press `ESC` to stop processing.

## Processing Pipeline

- **Video Preprocessing** - Resize frames to 800×450 pixels
- **Background Subtraction** - MOG2 algorithm separates moving vehicles from static background
- **Noise Reduction** - Morphological closing removes small gaps and noise
- **Object Detection** - Extract contours and filter by minimum area (1200 pixels)
- **Tracking** - Match detections across frames using centroid distance
- **Speed Filtering** - Ignore slow motion (< 2 pixels/frame) to exclude pedestrians
- **Counting** - Increment counter when vehicle crosses the yellow line with sufficient speed
- **Visualization** - Draw boxes (green=counted, red=tracking) and display count

## Key Parameters

```python
FRAME_W = 800              # Frame width
FRAME_H = 450              # Frame height
line_y = 185               # Counting line position
MIN_AREA = 1200            # Minimum detection area
MIN_SPEED_THRESHOLD = 2.0  # Minimum speed threshold
```

## Tuning Tips

- **Increase MIN_AREA** → Reduce false detections
- **Decrease MIN_AREA** → Detect smaller vehicles
- **Increase MIN_SPEED_THRESHOLD** → Filter slower objects
- **Adjust line_y** → Match camera angle

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Too many false counts | Increase MIN_AREA or MIN_SPEED_THRESHOLD |
| Missing vehicles | Decrease MIN_AREA or MIN_SPEED_THRESHOLD |
| Video won't open | Check file path and video format (use MP4/H.264) |

## Limitations

- Requires fixed camera angle
- Best with good lighting conditions
- May struggle with heavy traffic congestion
- May occasionally count fast-moving pedestrians

