from abc import ABC, abstractmethod
import numpy as np
from typing import List, Dict, Any, Optional

class Frame:
    """Encapsulates a video frame image and its associated ML metadata."""
    def __init__(self, image: np.ndarray, frame_id: int):
        self.image = image                  
        self.frame_id = frame_id            
        self.detections: List[Dict[str, Any]] = []  
        self.tracked_objects: List[Dict[str, Any]] = [] 

class TrackingStrategy(ABC):
    """Abstract Strategy Pattern for swapping tracking algorithms."""
    @abstractmethod
    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        pass

class PipelineNode(ABC):
    """Abstract Base Class implementing the Chain of Responsibility."""
    def __init__(self):
        self._next_node: Optional['PipelineNode'] = None

    def set_next(self, node: 'PipelineNode') -> 'PipelineNode':
        self._next_node = node
        return node

    def handle(self, frame: Frame) -> Optional[Frame]:
        processed_frame = self.process(frame)
        if processed_frame is not None and self._next_node is not None:
            return self._next_node.handle(processed_frame)
        return processed_frame

    @abstractmethod
    def process(self, frame: Frame) -> Optional[Frame]:
        pass