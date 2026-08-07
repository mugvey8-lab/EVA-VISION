"""
Main AI pipeline orchestrator that coordinates detection, tracking, ReID, and zone analysis.
"""
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
import numpy as np

from .detector import PersonDetector, Detection
from .tracker import MultiObjectTracker, TrackedObject
from .reid import PersonReID
from .zone_analyzer import ZoneAnalyzer, ZonePresence

logger = logging.getLogger(__name__)


class CameraStreamProcessor:
    """
    Processes video frames from a single camera stream.
    
    Coordinates the full AI pipeline:
    1. Frame preprocessing
    2. Person detection
    3. Multi-object tracking
    4. Re-identification (periodic)
    5. Zone analysis
    6. Event generation
    """
    
    def __init__(
        self,
        camera_id: int,
        detector: PersonDetector,
        tracker: MultiObjectTracker,
        reid: PersonReID,
        zone_analyzer: ZoneAnalyzer,
        fps: float = 30.0
    ):
        self.camera_id = camera_id
        self.detector = detector
        self.tracker = tracker
        self.reid = reid
        self.zone_analyzer = zone_analyzer
        self.fps = fps
        
        # Processing state
        self.frame_count = 0
        self.last_reid_frame = 0
        self.reid_interval = 60  # Run ReID every 60 frames
        self.is_running = False
        
        # Statistics
        self.stats = {
            "frames_processed": 0,
            "total_detections": 0,
            "active_tracks": 0,
            "events_generated": 0,
            "last_frame_time": None,
            "processing_latency_ms": 0.0
        }
        
        logger.info(f"Initialized CameraStreamProcessor for camera {camera_id}")
    
    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        Process a single video frame through the complete pipeline.
        
        Args:
            frame: Video frame (BGR numpy array)
            timestamp: Frame timestamp (defaults to current time)
            
        Returns:
            Processing results dictionary
        """
        if timestamp is None:
            timestamp = datetime.utcnow()
        
        start_time = datetime.now()
        self.frame_count += 1
        self.is_running = True
        
        results = {
            "camera_id": self.camera_id,
            "timestamp": timestamp,
            "frame_number": self.frame_count,
            "detections": [],
            "tracks": [],
            "zone_presences": [],
            "events": []
        }
        
        try:
            # Step 1: Person Detection
            detections = self.detector.detect(frame)
            results["detections"] = [d.to_dict() for d in detections]
            self.stats["total_detections"] += len(detections)
            
            # Step 2: Multi-Object Tracking
            tracks = self.tracker.update(detections, timestamp)
            results["tracks"] = [t.to_dict() for t in tracks]
            self.stats["active_tracks"] = len(tracks)
            
            # Step 3: Re-Identification (periodic)
            if self.frame_count - self.last_reid_frame >= self.reid_interval:
                self._run_reidentification(frame, tracks, timestamp)
                self.last_reid_frame = self.frame_count
            
            # Step 4: Zone Analysis
            zone_events = self._analyze_zones(tracks, timestamp)
            results["zone_presences"] = [p.to_dict() for p in zone_events["presences"]]
            results["events"].extend(zone_events["events"])
            
            # Update statistics
            self.stats["frames_processed"] += 1
            self.stats["events_generated"] += len(results["events"])
            
            end_time = datetime.now()
            latency = (end_time - start_time).total_seconds() * 1000
            self.stats["processing_latency_ms"] = latency
            self.stats["last_frame_time"] = timestamp
            
        except Exception as e:
            logger.error(f"Error processing frame for camera {self.camera_id}: {e}")
            results["error"] = str(e)
        
        return results
    
    def _run_reidentification(
        self,
        frame: np.ndarray,
        tracks: List[TrackedObject],
        timestamp: datetime
    ):
        """Run ReID on all active tracks."""
        for track in tracks:
            try:
                match_result = self.reid.associate_track_to_employee(track, frame)
                if match_result:
                    employee_id, confidence = match_result
                    logger.debug(
                        f"Camera {self.camera_id}: Track {track.track_id} "
                        f"identified as employee {employee_id} (conf: {confidence:.3f})"
                    )
            except Exception as e:
                logger.warning(f"ReID error for track {track.track_id}: {e}")
    
    def _analyze_zones(
        self,
        tracks: List[TrackedObject],
        timestamp: datetime
    ) -> Dict[str, Any]:
        """Analyze zone presence for all tracks."""
        presences = []
        events = []
        
        for track in tracks:
            # Get employee ID if available from track
            employee_id = getattr(track, 'matched_employee_id', None)
            
            # Check zone presence
            presence = self.zone_analyzer.check_zone_presence(
                camera_id=self.camera_id,
                bbox=track.bbox,
                track_id=track.track_id,
                employee_id=employee_id,
                timestamp=timestamp
            )
            
            if presence:
                presences.append(presence)
                
                # Generate zone entry/exit events
                event = self._generate_zone_event(presence, timestamp)
                if event:
                    events.append(event)
        
        return {"presences": presences, "events": events}
    
    def _generate_zone_event(
        self,
        presence: ZonePresence,
        timestamp: datetime
    ) -> Optional[Dict[str, Any]]:
        """Generate an event for zone entry/exit."""
        # Get zone type from zone analyzer
        zone_data = None
        if self.camera_id in self.zone_analyzer.zone_polygons:
            if presence.zone_id in self.zone_analyzer.zone_polygons[self.camera_id]:
                zone_data = self.zone_analyzer.zone_polygons[self.camera_id][presence.zone_id]
        
        zone_type = zone_data["type"] if zone_data else "general"
        
        # Generate event based on zone type and entry/exit
        event_type = None
        severity = "info"
        description = None
        
        if presence.entry_time == timestamp:
            # Entry event
            if zone_type == "restricted":
                event_type = "restricted_area_entry"
                severity = "warning"
                description = f"Track {presence.track_id} entered restricted zone {presence.zone_id}"
            elif zone_type == "danger":
                event_type = "danger_zone_entry"
                severity = "critical"
                description = f"Track {presence.track_id} entered danger zone {presence.zone_id}"
            elif zone_type == "entrance":
                event_type = "facility_entry"
                severity = "info"
                description = f"Track {presence.track_id} entered facility"
            else:
                event_type = "zone_entry"
                description = f"Track {presence.track_id} entered zone {presence.zone_id}"
        
        if event_type:
            return {
                "event_type": event_type,
                "severity": severity,
                "camera_id": self.camera_id,
                "zone_id": presence.zone_id,
                "track_id": presence.track_id,
                "employee_id": presence.employee_id,
                "timestamp": timestamp,
                "description": description,
                "confidence": 0.9  # Would come from detection/tracking
            }
        
        return None
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processor statistics."""
        return {
            "camera_id": self.camera_id,
            **self.stats,
            "tracker_stats": self.tracker.get_stats(),
            "zone_analyzer_stats": self.zone_analyzer.get_stats(),
            "reid_gallery_size": self.reid.get_gallery_size()
        }
    
    def reset(self):
        """Reset processor state."""
        self.tracker.reset()
        self.zone_analyzer.reset()
        self.frame_count = 0
        self.is_running = False
        logger.info(f"Reset CameraStreamProcessor for camera {self.camera_id}")


class AIPipeline:
    """
    Main AI pipeline manager for multiple camera streams.
    
    Manages multiple CameraStreamProcessors and provides
    centralized coordination and monitoring.
    """
    
    def __init__(self):
        self.processors: Dict[int, CameraStreamProcessor] = {}
        self.shared_detector = PersonDetector()
        self.shared_reid = PersonReID()
        
        logger.info("Initialized AIPipeline")
    
    def add_camera(
        self,
        camera_id: int,
        zones: List[Dict[str, Any]],
        fps: float = 30.0
    ):
        """
        Add a camera to the pipeline.
        
        Args:
            camera_id: Camera identifier
            zones: List of zone configurations
            fps: Camera frame rate
        """
        tracker = MultiObjectTracker()
        zone_analyzer = ZoneAnalyzer()
        
        # Register zones
        for zone in zones:
            zone_analyzer.register_zone(
                camera_id=camera_id,
                zone_id=zone["id"],
                polygon_points=zone["polygon_points"],
                zone_type=zone.get("zone_type", "general")
            )
        
        processor = CameraStreamProcessor(
            camera_id=camera_id,
            detector=self.shared_detector,
            tracker=tracker,
            reid=self.shared_reid,
            zone_analyzer=zone_analyzer,
            fps=fps
        )
        
        self.processors[camera_id] = processor
        logger.info(f"Added camera {camera_id} to pipeline with {len(zones)} zones")
    
    def remove_camera(self, camera_id: int):
        """Remove a camera from the pipeline."""
        if camera_id in self.processors:
            del self.processors[camera_id]
            logger.info(f"Removed camera {camera_id} from pipeline")
    
    def process_frame(
        self,
        camera_id: int,
        frame: np.ndarray,
        timestamp: Optional[datetime] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Process a frame from a specific camera.
        
        Args:
            camera_id: Camera identifier
            frame: Video frame
            timestamp: Frame timestamp
            
        Returns:
            Processing results or None if camera not found
        """
        if camera_id not in self.processors:
            logger.warning(f"No processor found for camera {camera_id}")
            return None
        
        processor = self.processors[camera_id]
        return processor.process_frame(frame, timestamp)
    
    def register_employee_embedding(
        self,
        employee_id: int,
        embedding: List[float]
    ):
        """Register an employee's appearance embedding."""
        self.shared_reid.register_employee_embedding(employee_id, embedding)
        logger.info(f"Registered embedding for employee {employee_id}")
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get overall pipeline statistics."""
        stats = {
            "total_cameras": len(self.processors),
            "cameras": {}
        }
        
        for camera_id, processor in self.processors.items():
            stats["cameras"][camera_id] = processor.get_stats()
        
        return stats
    
    def initialize_models(self):
        """Initialize shared AI models."""
        logger.info("Initializing AI models...")
        self.shared_detector.initialize()
        self.shared_reid.initialize()
        logger.info("AI models initialized")
    
    def shutdown(self):
        """Shutdown the pipeline gracefully."""
        logger.info("Shutting down AI pipeline...")
        for processor in self.processors.values():
            processor.reset()
        self.processors.clear()
        logger.info("AI pipeline shutdown complete")
