import cv2
import numpy as np
import math


class Solution:
    def __init__(self):
        """
        Constructor:
        - sets frame size
        - initializes counters and trackers
        - creates background subtractor
        """

        # ---------- FRAME SIZE SETTINGS ----------
        self.FRAME_W = 800
        self.FRAME_H = 450

        # counting line slightly above the center
        self.line_y = (self.FRAME_H // 2) - 40

        # ---------- FILTER PARAMETERS ----------
        # ignore very small moving objects (noise)
        self.MIN_AREA = 1200

        # ignore very slow motion (mostly pedestrians)
        self.MIN_SPEED_THRESHOLD = 2.0

        # ---------- TRACKING VARIABLES ----------
        self.total_count = 0
        # stores active vehicles with id as key
        self.vehicles = {}     # {id: {'pos': (cx, cy), 'bbox': (), 'counted': bool}}
        self.next_id = 0

        # ---------- BACKGROUND SUBTRACTION ----------
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=50,
            detectShadows=True
        )

    def get_centroid(self, x, y, w, h):
        """
        Returns center point of a bounding box
        """
        return (int(x + w / 2), int(y + h / 2))

    def forward(self, video_path: str) -> int:
        """
        Main processing function

        Args:
            video_path (str): input video file path

        Returns:
            int: final vehicle count
        """

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Error: Could not open video")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # resize frame for consistent processing
            frame = cv2.resize(frame, (self.FRAME_W, self.FRAME_H))

            # ---------- BACKGROUND SUBTRACTION ----------
            mask = self.bg_subtractor.apply(frame)

            # remove shadows and low intensity pixels
            _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

            # fill small gaps inside detected objects
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

            # ---------- CONTOUR DETECTION ----------
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            detections = []
            for cnt in contours:
                # filter out small contours
                if cv2.contourArea(cnt) > self.MIN_AREA:
                    x, y, w, h = cv2.boundingRect(cnt)
                    detections.append((x, y, w, h))

            # ---------- SIMPLE OBJECT TRACKING ----------
            updated_vehicles = {}

            for (x, y, w, h) in detections:
                cx, cy = self.get_centroid(x, y, w, h)

                matched_id = None
                min_dist = 60

                # try to match current detection with existing vehicles
                for vid, data in self.vehicles.items():
                    px, py = data['pos']
                    dist = math.hypot(cx - px, cy - py)

                    if dist < min_dist:
                        min_dist = dist
                        matched_id = vid

                if matched_id is not None:
                    prev_data = self.vehicles[matched_id]
                    prev_cy = prev_data['pos'][1]

                    # vertical movement used as speed approximation
                    speed = abs(cy - prev_cy)
                    counted = prev_data['counted']

                    # check if vehicle crosses counting line
                    if not counted and speed > self.MIN_SPEED_THRESHOLD:
                        if (prev_cy <= self.line_y and cy >= self.line_y) or \
                           (prev_cy >= self.line_y and cy <= self.line_y):
                            self.total_count += 1
                            counted = True

                    updated_vehicles[matched_id] = {
                        'pos': (cx, cy),
                        'bbox': (x, y, w, h),
                        'counted': counted
                    }

                else:
                    # new vehicle detected
                    updated_vehicles[self.next_id] = {
                        'pos': (cx, cy),
                        'bbox': (x, y, w, h),
                        'counted': False
                    }
                    self.next_id += 1

            # update tracking dictionary
            self.vehicles = updated_vehicles

            # ---------- DRAWING ----------
            # draw counting line
            cv2.line(
                frame,
                (0, self.line_y),
                (self.FRAME_W, self.line_y),
                (0, 255, 255),
                2
            )

            # draw bounding boxes
            for data in self.vehicles.values():
                x, y, w, h = data['bbox']
                color = (0, 255, 0) if data['counted'] else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # display counter
            cv2.rectangle(frame, (0, 0), (260, 60), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"COUNT: {self.total_count}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2
            )

            cv2.imshow("Vehicle Counter", frame)

            if cv2.waitKey(30) & 0xFF == 27:
                break

        cap.release()
        cv2.destroyAllWindows()

        return self.total_count
