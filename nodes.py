import cv2
from typing import List, Dict, Any, Optional
from ultralytics import YOLO
from interfaces import PipelineNode, TrackingStrategy, Frame

# --- 1. Global Memory Stream Buffer for Codespaces ---
class StreamBuffer:
    latest_jpeg: Optional[bytes] = None

# --- 2. Tracking Strategies ---
class CentroidTrackingStrategy(TrackingStrategy):
    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        tracked = []
        for det in detections:
            simulated_id = int((det["box"][0] + det["box"][1]) % 100)
            tracked.append({"id": simulated_id, "box": det["box"], "class": det["class"]})
        return tracked

class OverlapTrackingStrategy(TrackingStrategy):
    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        tracked = []
        for det in detections:
            simulated_id = int((det["box"][2] * det["box"][3]) % 50) + 100
            tracked.append({"id": simulated_id, "box": det["box"], "class": det["class"]})
        return tracked

# --- 3. Pipeline Processing Nodes ---
class RealYOLOInferenceNode(PipelineNode):
    def __init__(self, confidence_threshold: float = 0.35):
        super().__init__()
        self.__threshold = confidence_threshold
        self.__model = YOLO("yolov8n.pt") # Fast 6MB nano model

    def process(self, frame: Frame) -> Frame:
        results = self.__model(frame.image, verbose=False)[0]
        frame.detections = []
        
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < self.__threshold:
                continue
                
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_name = results.names[int(box.cls[0])]
            
            if class_name in ["car", "truck", "bus", "person"]:
                display_name = "pedestrian" if class_name == "person" else "car"
                frame.detections.append({
                    "box": [x1, y1, x2, y2], "confidence": conf, "class": display_name
                })
        return frame

class ObjectTrackingNode(PipelineNode):
    def __init__(self, strategy: TrackingStrategy):
        super().__init__()
        self.strategy = strategy

    def set_strategy(self, strategy: TrackingStrategy):
        self.strategy = strategy

    def process(self, frame: Frame) -> Frame:
        frame.tracked_objects = self.strategy.update(frame.detections)
        return frame

class CodespaceStreamingNode(PipelineNode):
    """Draws overlays and compresses frames into a JPEG network byte stream."""
    def process(self, frame: Frame) -> Optional[Frame]:
        # Draw bounding boxes
        for obj in frame.tracked_objects:
            x1, y1, x2, y2 = obj["box"]
            label = f"{obj['class'].upper()} ID: {obj['id']}"
            cv2.rectangle(frame.image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame.image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
        cv2.putText(frame.image, f"Frame: {frame.frame_id}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Convert the processed raw image into JPEG format network bytes
        ret, jpeg_bytes = cv2.imencode('.jpg', frame.image)
        if ret:
            StreamBuffer.latest_jpeg = jpeg_bytes.tobytes()
            
        return frame