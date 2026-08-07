"""
Person Re-Identification for cross-camera identity association.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from .detector import Detection
from .tracker import TrackedObject

logger = logging.getLogger(__name__)


class PersonReID:
    """
    Person Re-Identification using appearance embeddings.
    
    Associates the same person across different cameras and tracking sessions.
    Uses visual appearance embeddings to determine identity matches.
    """
    
    def __init__(
        self,
        model_path: str = "fastreid",
        device: str = "cuda",
        confidence_threshold: float = 0.7,
        embedding_dim: int = 512
    ):
        self.model_path = model_path
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.embedding_dim = embedding_dim
        
        self.model = None
        self.is_initialized = False
        
        # Gallery of known embeddings (registered employees)
        self.employee_gallery: Dict[int, np.ndarray] = {}  # employee_id -> embedding
        
        logger.info(f"Initialized PersonReID with threshold={confidence_threshold}")
    
    def initialize(self):
        """Initialize the ReID model."""
        try:
            # TODO: Implement actual model loading
            # This would load FastReID or similar model
            self.is_initialized = True
            logger.info("PersonReID initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize PersonReID: {e}")
            raise
    
    def register_employee_embedding(
        self,
        employee_id: int,
        embedding: List[float]
    ):
        """
        Register an employee's appearance embedding.
        
        Args:
            employee_id: Employee database ID
            embedding: Appearance embedding vector
        """
        self.employee_gallery[employee_id] = np.array(embedding)
        logger.debug(f"Registered embedding for employee {employee_id}")
    
    def unregister_employee(self, employee_id: int):
        """Remove an employee from the gallery."""
        if employee_id in self.employee_gallery:
            del self.employee_gallery[employee_id]
            logger.debug(f"Unregistered employee {employee_id}")
    
    def extract_embedding(self, image_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract appearance embedding from a person image crop.
        
        Args:
            image_crop: Cropped image of detected person
            
        Returns:
            Normalized embedding vector or None if extraction fails
        """
        if not self.is_initialized:
            self.initialize()
        
        try:
            # TODO: Implement actual embedding extraction
            # Preprocess crop, run through ReID model, normalize output
            
            # Placeholder: return random normalized vector
            embedding = np.random.randn(self.embedding_dim)
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding
        except Exception as e:
            logger.error(f"Embedding extraction error: {e}")
            return None
    
    def match_to_gallery(
        self,
        query_embedding: np.ndarray,
        top_k: int = 1
    ) -> List[Tuple[int, float]]:
        """
        Match a query embedding against the employee gallery.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top matches to return
            
        Returns:
            List of (employee_id, confidence) tuples
        """
        if len(self.employee_gallery) == 0:
            return []
        
        # Compute cosine similarity with all gallery embeddings
        similarities = {}
        for emp_id, gallery_emb in self.employee_gallery.items():
            similarity = np.dot(query_embedding, gallery_emb)
            if similarity >= self.confidence_threshold:
                similarities[emp_id] = float(similarity)
        
        # Sort by similarity and return top-k
        sorted_matches = sorted(
            similarities.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        return sorted_matches
    
    def associate_track_to_employee(
        self,
        track: TrackedObject,
        frame: np.ndarray
    ) -> Optional[Tuple[int, float]]:
        """
        Associate a tracked person with an employee identity.
        
        Args:
            track: Tracked object with bounding box
            frame: Current video frame
            
        Returns:
            (employee_id, confidence) tuple or None if no match
        """
        # Extract person crop from frame using track bbox
        person_crop = self._extract_person_crop(frame, track.bbox)
        if person_crop is None:
            return None
        
        # Extract embedding
        embedding = self.extract_embedding(person_crop)
        if embedding is None:
            return None
        
        # Update track with embedding
        track.appearance_embedding = embedding.tolist()
        
        # Match against gallery
        matches = self.match_to_gallery(embedding, top_k=1)
        
        if matches and len(matches) > 0:
            emp_id, confidence = matches[0]
            logger.debug(f"Matched track {track.track_id} to employee {emp_id} (conf: {confidence:.3f})")
            return (emp_id, confidence)
        
        return None
    
    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0-1)
        """
        # Normalize embeddings
        emb1_norm = embedding1 / np.linalg.norm(embedding1)
        emb2_norm = embedding2 / np.linalg.norm(embedding2)
        
        # Compute cosine similarity
        similarity = np.dot(emb1_norm, emb2_norm)
        
        # Clamp to [0, 1] range
        return max(0.0, min(1.0, float(similarity)))
    
    def cross_camera_match(
        self,
        track_camera1: TrackedObject,
        track_camera2: TrackedObject
    ) -> Tuple[bool, float]:
        """
        Determine if two tracks from different cameras are the same person.
        
        Args:
            track_camera1: Track from first camera
            track_camera2: Track from second camera
            
        Returns:
            (is_same_person, confidence) tuple
        """
        emb1 = track_camera1.appearance_embedding
        emb2 = track_camera2.appearance_embedding
        
        if emb1 is None or emb2 is None:
            return (False, 0.0)
        
        similarity = self.compute_similarity(
            np.array(emb1),
            np.array(emb2)
        )
        
        is_same = similarity >= self.confidence_threshold
        
        logger.debug(
            f"Cross-camera match: track {track_camera1.track_id} vs "
            f"{track_camera2.track_id} -> same={is_same}, conf={similarity:.3f}"
        )
        
        return (is_same, similarity)
    
    def _extract_person_crop(
        self,
        frame: np.ndarray,
        bbox: List[float]
    ) -> Optional[np.ndarray]:
        """
        Extract person crop from frame using bounding box.
        
        Args:
            frame: Video frame
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Cropped person image or None
        """
        try:
            x1, y1, x2, y2 = map(int, bbox)
            
            # Validate coordinates
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))
            
            if x2 <= x1 or y2 <= y1:
                return None
            
            # Add margin for context
            margin_x = int((x2 - x1) * 0.1)
            margin_y = int((y2 - y1) * 0.1)
            
            x1 = max(0, x1 - margin_x)
            y1 = max(0, y1 - margin_y)
            x2 = min(w, x2 + margin_x)
            y2 = min(h, y2 + margin_y)
            
            crop = frame[y1:y2, x1:x2]
            
            # Resize to model input size
            crop_resized = cv2.resize(crop, (128, 256))  # Common ReID input size
            
            return crop_resized
        except Exception as e:
            logger.error(f"Error extracting person crop: {e}")
            return None
    
    def get_gallery_size(self) -> int:
        """Get number of registered employees in gallery."""
        return len(self.employee_gallery)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get ReID model information."""
        return {
            "model_path": self.model_path,
            "device": self.device,
            "embedding_dim": self.embedding_dim,
            "confidence_threshold": self.confidence_threshold,
            "gallery_size": len(self.employee_gallery),
            "is_initialized": self.is_initialized
        }


# Import cv2 at module level
try:
    import cv2
except ImportError:
    cv2 = None
    logger.warning("OpenCV not available. PersonReID will have limited functionality.")
