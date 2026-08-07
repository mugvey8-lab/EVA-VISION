"""
Zone analysis for detecting person presence in defined areas.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ZonePresence:
    """Represents a person's presence in a zone."""
    
    zone_id: int
    track_id: int
    employee_id: Optional[int] = None
    entry_time: Optional[Any] = None  # timestamp
    exit_time: Optional[Any] = None  # timestamp
    dwell_time_seconds: float = 0.0
    is_inside: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "track_id": self.track_id,
            "employee_id": self.employee_id,
            "entry_time": str(self.entry_time) if self.entry_time else None,
            "exit_time": str(self.exit_time) if self.exit_time else None,
            "dwell_time_seconds": self.dwell_time_seconds,
            "is_inside": self.is_inside
        }


class ZoneAnalyzer:
    """
    Zone analyzer for detecting person presence in defined zones.
    
    Determines which zone(s) a detected person is in based on bounding box
    position relative to zone polygons.
    """
    
    def __init__(self):
        # Cache of zone polygons: camera_id -> zone_id -> polygon points
        self.zone_polygons: Dict[int, Dict[int, List[List[float]]]] = {}
        
        # Current zone assignments: track_id -> zone_id
        self.current_assignments: Dict[int, int] = {}
        
        # Zone presence history: (track_id, zone_id) -> ZonePresence
        self.presence_history: Dict[Tuple[int, int], ZonePresence] = {}
        
        logger.info("Initialized ZoneAnalyzer")
    
    def register_zone(
        self,
        camera_id: int,
        zone_id: int,
        polygon_points: List[List[float]],
        zone_type: str = "general"
    ):
        """
        Register a zone polygon for a camera.
        
        Args:
            camera_id: Camera ID
            zone_id: Zone ID
            polygon_points: List of [x, y] coordinates normalized to 0-1
            zone_type: Type of zone (general, restricted, entrance, etc.)
        """
        if camera_id not in self.zone_polygons:
            self.zone_polygons[camera_id] = {}
        
        self.zone_polygons[camera_id][zone_id] = {
            "polygon": polygon_points,
            "type": zone_type
        }
        
        logger.debug(f"Registered zone {zone_id} for camera {camera_id}")
    
    def unregister_zone(self, camera_id: int, zone_id: int):
        """Remove a zone from the analyzer."""
        if camera_id in self.zone_polygons and zone_id in self.zone_polygons[camera_id]:
            del self.zone_polygons[camera_id][zone_id]
            logger.debug(f"Unregistered zone {zone_id} from camera {camera_id}")
    
    def check_zone_presence(
        self,
        camera_id: int,
        bbox: List[float],
        track_id: int,
        employee_id: Optional[int],
        timestamp: Any
    ) -> Optional[ZonePresence]:
        """
        Check which zone a detection is in and update presence tracking.
        
        Args:
            camera_id: Camera ID
            bbox: Bounding box [x1, y1, x2, y2]
            track_id: Track ID
            employee_id: Employee ID (if known)
            timestamp: Current timestamp
            
        Returns:
            ZonePresence object if in a zone, None otherwise
        """
        if camera_id not in self.zone_polygons:
            return None
        
        # Get center point of bounding box
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        center_point = (center_x, center_y)
        
        # Find which zone contains the point
        current_zone_id = None
        
        for zone_id, zone_data in self.zone_polygons[camera_id].items():
            polygon = zone_data["polygon"]
            if self._point_in_polygon(center_point, polygon):
                current_zone_id = zone_id
                break
        
        # Update presence tracking
        key = (track_id, current_zone_id) if current_zone_id else None
        
        # Handle exit from previous zone
        if track_id in self.current_assignments:
            prev_zone_id = self.current_assignments[track_id]
            if prev_zone_id != current_zone_id:
                # Person exited previous zone
                self._handle_zone_exit(track_id, prev_zone_id, timestamp)
        
        # Handle entry to new zone
        if current_zone_id is not None:
            if track_id not in self.current_assignments:
                # Person entered new zone
                self._handle_zone_entry(
                    track_id, current_zone_id, employee_id, timestamp
                )
            
            # Update current assignment
            self.current_assignments[track_id] = current_zone_id
            
            # Return current presence
            presence_key = (track_id, current_zone_id)
            if presence_key in self.presence_history:
                return self.presence_history[presence_key]
        
        return None
    
    def _handle_zone_entry(
        self,
        track_id: int,
        zone_id: int,
        employee_id: Optional[int],
        timestamp: Any
    ):
        """Handle a person entering a zone."""
        key = (track_id, zone_id)
        
        presence = ZonePresence(
            zone_id=zone_id,
            track_id=track_id,
            employee_id=employee_id,
            entry_time=timestamp,
            is_inside=True
        )
        
        self.presence_history[key] = presence
        self.current_assignments[track_id] = zone_id
        
        logger.debug(
            f"Track {track_id} entered zone {zone_id} at {timestamp}"
        )
    
    def _handle_zone_exit(
        self,
        track_id: int,
        zone_id: int,
        timestamp: Any
    ):
        """Handle a person exiting a zone."""
        key = (track_id, zone_id)
        
        if key in self.presence_history:
            presence = self.presence_history[key]
            presence.exit_time = timestamp
            presence.is_inside = False
            
            # Calculate dwell time
            if presence.entry_time:
                try:
                    delta = timestamp - presence.entry_time
                    presence.dwell_time_seconds = delta.total_seconds()
                except Exception:
                    presence.dwell_time_seconds = 0.0
            
            logger.debug(
                f"Track {track_id} exited zone {zone_id}, "
                f"dwell time: {presence.dwell_time_seconds:.1f}s"
            )
        
        # Remove from current assignments
        if track_id in self.current_assignments:
            del self.current_assignments[track_id]
    
    def _point_in_polygon(
        self,
        point: Tuple[float, float],
        polygon: List[List[float]]
    ) -> bool:
        """
        Check if a point is inside a polygon using ray casting algorithm.
        
        Args:
            point: (x, y) coordinates
            polygon: List of [x, y] vertices
            
        Returns:
            True if point is inside polygon
        """
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(n + 1):
            p2x, p2y = polygon[i % n]
            
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            
            p1x, p1y = p2x, p2y
        
        return inside
    
    def get_zone_occupancy(
        self,
        camera_id: int,
        zone_id: int
    ) -> Dict[str, Any]:
        """
        Get current occupancy information for a zone.
        
        Args:
            camera_id: Camera ID
            zone_id: Zone ID
            
        Returns:
            Occupancy information dictionary
        """
        current_tracks = []
        
        for (track_id, z_id), presence in self.presence_history.items():
            if z_id == zone_id and presence.is_inside:
                current_tracks.append({
                    "track_id": track_id,
                    "employee_id": presence.employee_id,
                    "entry_time": str(presence.entry_time) if presence.entry_time else None,
                    "dwell_time_seconds": presence.dwell_time_seconds
                })
        
        return {
            "zone_id": zone_id,
            "camera_id": camera_id,
            "occupancy_count": len(current_tracks),
            "current_tracks": current_tracks
        }
    
    def get_all_active_presences(self) -> List[ZonePresence]:
        """Get all currently active zone presences."""
        return [
            p for p in self.presence_history.values()
            if p.is_inside
        ]
    
    def clear_track(self, track_id: int):
        """Clear all zone presence data for a track (e.g., when track is lost)."""
        keys_to_remove = [key for key in self.presence_history if key[0] == track_id]
        
        for key in keys_to_remove:
            presence = self.presence_history[key]
            if presence.is_inside and presence.entry_time:
                # Mark as exited
                presence.exit_time = None  # Unknown exit time
                presence.is_inside = False
        
        if track_id in self.current_assignments:
            del self.current_assignments[track_id]
        
        logger.debug(f"Cleared track {track_id} from zone analyzer")
    
    def reset(self):
        """Reset all zone tracking data."""
        self.current_assignments.clear()
        self.presence_history.clear()
        logger.info("ZoneAnalyzer reset")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get zone analyzer statistics."""
        return {
            "registered_cameras": len(self.zone_polygons),
            "total_zones": sum(
                len(zones) for zones in self.zone_polygons.values()
            ),
            "active_presences": len([
                p for p in self.presence_history.values() if p.is_inside
            ]),
            "tracked_objects": len(self.current_assignments)
        }
