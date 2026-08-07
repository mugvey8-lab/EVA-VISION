"""
Multi-object tracking for maintaining person identities across frames.
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import numpy as np
from .detector import Detection

logger = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    """Represents a tracked object (person) across frames."""
    
    track_id: int
    bbox: List[float]
    confidence: float
    appearance_embedding: Optional[List[float]] = None
    frame_count: int = 1
    first_seen: Optional[Any] = None  # timestamp
    last_seen: Optional[Any] = None  # timestamp
    history: List[List[float]] = field(default_factory=list)  # Bounding box history
    zone_history: List[int] = field(default_factory=list)  # Zone IDs
    
    def update(self, bbox: List[float], confidence: float, embedding: Optional[List[float]] = None):
        """Update the tracked object with new detection."""
        self.bbox = bbox
        self.confidence = confidence
        if embedding is not None:
            self.appearance_embedding = embedding
        self.frame_count += 1
        self.history.append(bbox)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "frame_count": self.frame_count,
            "first_seen": str(self.first_seen) if self.first_seen else None,
            "last_seen": str(self.last_seen) if self.last_seen else None,
        }


class MultiObjectTracker:
    """
    Multi-object tracker using ByteTrack or BoT-SORT algorithm.
    
    Maintains temporary track IDs for detected persons within a camera view.
    Handles track creation, update, and termination.
    """
    
    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
        track_buffer: int = 30,  # Frames to keep track after last detection
        frame_rate: float = 30.0
    ):
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.frame_rate = frame_rate
        
        self.tracks: Dict[int, TrackedObject] = {}
        self.next_track_id = 1
        self.frame_count = 0
        
        logger.info(f"Initialized MultiObjectTracker with thresh={track_thresh}, buffer={track_buffer}")
    
    def update(self, detections: List[Detection], timestamp: Any) -> List[TrackedObject]:
        """
        Update tracks with new detections.
        
        Args:
            detections: List of detections from current frame
            timestamp: Current frame timestamp
            
        Returns:
            List of active tracked objects
        """
        self.frame_count += 1
        
        # Separate high-confidence and low-confidence detections
        high_conf_detections = [d for d in detections if d.confidence >= self.track_thresh]
        low_conf_detections = [d for d in detections if d.confidence < self.track_thresh]
        
        # Get predicted locations from existing tracks (Kalman filter would be used here)
        predicted_tracks = self._predict_track_locations()
        
        # Associate detections with tracks
        matched_high, unmatched_tracks, unmatched_detections = self._associate(
            predicted_tracks, high_conf_detections
        )
        
        # Second association with low-confidence detections
        matched_low, unmatched_tracks, _ = self._associate(
            predicted_tracks, low_conf_detections, unmatched_tracks
        )
        
        # Update matched tracks
        for track_idx, det_idx in matched_high + matched_low:
            track_id = list(self.tracks.keys())[track_idx]
            detection = detections[det_idx]
            
            track = self.tracks[track_id]
            track.update(
                bbox=detection.bbox,
                confidence=detection.confidence,
            )
            track.last_seen = timestamp
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            detection = detections[det_idx]
            self._create_new_track(detection, timestamp)
        
        # Remove lost tracks
        self._remove_lost_tracks()
        
        # Return active tracks
        return list(self.tracks.values())
    
    def _predict_track_locations(self) -> List[np.ndarray]:
        """
        Predict next locations for all active tracks.
        
        In full implementation, this would use Kalman filter.
        """
        predictions = []
        for track in self.tracks.values():
            # Simple prediction: use last known position
            predictions.append(np.array(track.bbox))
        return predictions
    
    def _associate(
        self,
        predicted_tracks: List[np.ndarray],
        detections: List[Detection],
        available_tracks: Optional[List[int]] = None
    ):
        """
        Associate detections with tracks using IoU or other metrics.
        
        Returns:
            matched: List of (track_idx, detection_idx) pairs
            unmatched_tracks: List of track indices without matches
            unmatched_detections: List of detection indices without matches
        """
        if available_tracks is None:
            available_tracks = list(range(len(predicted_tracks)))
        
        if len(available_tracks) == 0 or len(detections) == 0:
            return [], available_tracks, list(range(len(detections)))
        
        # Build cost matrix (IoU distance)
        cost_matrix = self._compute_cost_matrix(
            [predicted_tracks[i] for i in available_tracks],
            detections
        )
        
        # Hungarian algorithm for optimal assignment
        matched = self._hungarian_algorithm(cost_matrix, self.match_thresh)
        
        # Find unmatched
        matched_track_idxs = set(m[0] for m in matched)
        matched_det_idxs = set(m[1] for m in matched)
        
        unmatched_tracks = [i for i in available_tracks if i not in matched_track_idxs]
        unmatched_detections = [i for i in range(len(detections)) if i not in matched_det_idxs]
        
        return matched, unmatched_tracks, unmatched_detections
    
    def _compute_cost_matrix(
        self,
        predicted_boxes: List[np.ndarray],
        detections: List[Detection]
    ) -> np.ndarray:
        """Compute IoU distance cost matrix between predictions and detections."""
        n_tracks = len(predicted_boxes)
        n_dets = len(detections)
        cost_matrix = np.zeros((n_tracks, n_dets))
        
        for i, pred_box in enumerate(predicted_boxes):
            for j, det in enumerate(detections):
                iou = self._compute_iou(pred_box, np.array(det.bbox))
                cost_matrix[i, j] = 1.0 - iou  # Convert to distance
        
        return cost_matrix
    
    def _compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute Intersection over Union between two boxes."""
        # Assuming boxes are [x1, y1, x2, y2]
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def _hungarian_algorithm(
        self,
        cost_matrix: np.ndarray,
        threshold: float
    ) -> List[tuple]:
        """
        Apply Hungarian algorithm to find optimal assignments.
        
        Returns list of (track_idx, detection_idx) pairs.
        """
        from scipy.optimize import linear_sum_assignment
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matched = []
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= threshold:
                matched.append((r, c))
        
        return matched
    
    def _create_new_track(self, detection: Detection, timestamp: Any):
        """Create a new track for an unmatched detection."""
        track_id = self.next_track_id
        self.next_track_id += 1
        
        track = TrackedObject(
            track_id=track_id,
            bbox=detection.bbox,
            confidence=detection.confidence,
            first_seen=timestamp,
            last_seen=timestamp
        )
        
        self.tracks[track_id] = track
        logger.debug(f"Created new track {track_id}")
    
    def _remove_lost_tracks(self):
        """Remove tracks that haven't been updated recently."""
        tracks_to_remove = []
        
        for track_id, track in self.tracks.items():
            # Check if track has been lost for too long
            if self.frame_count - track.frame_count > self.track_buffer:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            logger.debug(f"Removing lost track {track_id}")
            del self.tracks[track_id]
    
    def get_active_tracks(self) -> List[TrackedObject]:
        """Get all currently active tracks."""
        return list(self.tracks.values())
    
    def get_track_by_id(self, track_id: int) -> Optional[TrackedObject]:
        """Get a specific track by ID."""
        return self.tracks.get(track_id)
    
    def reset(self):
        """Reset the tracker (clear all tracks)."""
        self.tracks.clear()
        self.next_track_id = 1
        self.frame_count = 0
        logger.info("Tracker reset")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get tracker statistics."""
        return {
            "active_tracks": len(self.tracks),
            "total_frames": self.frame_count,
            "next_track_id": self.next_track_id
        }
