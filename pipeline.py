import cv2
import time
from interfaces import PipelineNode, Frame

class VideoAnalyticsPipeline:
    """Manages video capture states and handles the execution chain."""
    def __init__(self, source_path: str, entry_node: PipelineNode):
        self.__source_path = source_path  
        self.__entry_node = entry_node    
        self.__is_running = False

    def start(self):
        cap = cv2.VideoCapture(self.__source_path)
        if not cap.isOpened():
            raise IOError(f"Failed to access stream source: {self.__source_path}")

        self.__is_running = True
        frame_id = 0

        while self.__is_running:
            ret, raw_img = cap.read()
            if not ret:
                break

            frame_id += 1
            frame_packet = Frame(raw_img, frame_id)
            
            # Fire frame down the processing chain
            self.__entry_node.handle(frame_packet)
            
            # Artificial sleep pacing to mimic 24 FPS video consumption
            time.sleep(0.04)

        cap.release()

    def stop(self):
        self.__is_running = False