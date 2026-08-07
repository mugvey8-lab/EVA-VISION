"""
Database models for the AI Surveillance Platform.
"""
from sqlalchemy import Column, Integer, String, DateTime, Float, Boolean, ForeignKey, Text, JSON, UniqueConstraint, Index
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from ..core.database import Base


class User(Base):
    """System user model for authentication and authorization."""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    username = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255))
    is_active = Column(Boolean, default=True)
    is_superuser = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    roles = relationship("Role", secondary="user_roles", back_populates="users")
    events = relationship("Event", back_populates="created_by_user")
    alerts = relationship("Alert", back_populates="acknowledged_by_user")


class Role(Base):
    """User role model for RBAC."""
    __tablename__ = "roles"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(50), unique=True, nullable=False)
    description = Column(String(255))
    permissions = Column(JSON, default=list)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    users = relationship("User", secondary="user_roles", back_populates="roles")


class UserRole(Base):
    """Association table for user-role many-to-many relationship."""
    __tablename__ = "user_roles"
    
    user_id = Column(Integer, ForeignKey("users.id"), primary_key=True)
    role_id = Column(Integer, ForeignKey("roles.id"), primary_key=True)


class Camera(Base):
    """Camera model representing RTSP/IP camera sources."""
    __tablename__ = "cameras"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    rtsp_url = Column(String(511), nullable=False)
    location = Column(String(255))
    description = Column(Text)
    is_active = Column(Boolean, default=True)
    is_online = Column(Boolean, default=False)
    last_seen = Column(DateTime(timezone=True))
    fps = Column(Float, default=30.0)
    resolution_width = Column(Integer, default=1920)
    resolution_height = Column(Integer, default=1080)
    stream_type = Column(String(50), default="rtsp")  # rtsp, http, onvif
    credentials_encrypted = Column(Text)  # Encrypted username:password if needed
    metadata = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    zones = relationship("Zone", back_populates="camera", cascade="all, delete-orphan")
    events = relationship("Event", back_populates="camera")
    detections = relationship("Detection", back_populates="camera")
    
    __table_args__ = (
        Index('idx_camera_location', 'location'),
        Index('idx_camera_is_active', 'is_active'),
    )


class Zone(Base):
    """Zone model for defining areas of interest within camera views."""
    __tablename__ = "zones"
    
    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False)
    name = Column(String(100), nullable=False)
    zone_type = Column(String(50), default="general")  # general, restricted, entrance, exit, danger, break_area
    polygon_points = Column(JSON, nullable=False)  # Array of [x, y] coordinates normalized to 0-1
    color = Column(String(7), default="#FF0000")  # Hex color for visualization
    is_active = Column(Boolean, default=True)
    alert_on_entry = Column(Boolean, default=False)
    alert_on_exit = Column(Boolean, default=False)
    max_occupancy = Column(Integer, default=None)  # Optional maximum people allowed
    metadata = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    camera = relationship("Camera", back_populates="zones")
    events = relationship("Event", back_populates="zone")
    zone_occupancy_logs = relationship("ZoneOccupancyLog", back_populates="zone", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index('idx_zone_camera', 'camera_id'),
        Index('idx_zone_type', 'zone_type'),
        UniqueConstraint('camera_id', 'name', name='uq_zone_camera_name'),
    )


class Employee(Base):
    """Employee/Person model for persistent identity tracking."""
    __tablename__ = "employees"
    
    id = Column(Integer, primary_key=True, index=True)
    employee_id = Column(String(50), unique=True, index=True, nullable=False)  # External employee ID
    first_name = Column(String(100))
    last_name = Column(String(100))
    full_name = Column(String(255))
    email = Column(String(255))
    department = Column(String(100))
    position = Column(String(100))
    photo_url = Column(String(511))  # Reference photo for ReID
    face_embedding = Column(JSON)  # Face embedding vector if available
    appearance_embedding = Column(JSON)  # General appearance embedding for ReID
    is_active = Column(Boolean, default=True)
    authorized_zones = Column(JSON, default=list)  # List of zone IDs employee can access
    metadata = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    events = relationship("Event", back_populates="employee")
    attendance_records = relationship("AttendanceRecord", back_populates="employee", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index('idx_employee_department', 'department'),
        Index('idx_employee_is_active', 'is_active'),
    )


class Detection(Base):
    """Detection model for individual person detections in video frames."""
    __tablename__ = "detections"
    
    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False)
    track_id = Column(Integer, index=True)  # Temporary tracking ID within camera
    employee_id = Column(Integer, ForeignKey("employees.id"), index=True)  # Linked employee if identified
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    bounding_box = Column(JSON, nullable=False)  # [x1, y1, x2, y2] or [x, y, w, h]
    confidence = Column(Float, nullable=False)
    reid_confidence = Column(Float)  # Re-identification confidence if matched
    zone_id = Column(Integer, ForeignKey("zones.id"), index=True)  # Current zone
    appearance_embedding = Column(JSON)  # Appearance embedding for this detection
    frame_number = Column(Integer)
    metadata = Column(JSON, default=dict)
    
    # Relationships
    camera = relationship("Camera", back_populates="detections")
    employee = relationship("Employee", back_populates="detections")
    zone = relationship("Zone")
    
    __table_args__ = (
        Index('idx_detection_camera_timestamp', 'camera_id', 'timestamp'),
        Index('idx_detection_track', 'camera_id', 'track_id'),
    )


class Event(Base):
    """Event model for significant occurrences detected by the system."""
    __tablename__ = "events"
    
    id = Column(Integer, primary_key=True, index=True)
    event_type = Column(String(50), nullable=False, index=True)  # entry, exit, restricted_access, loitering, etc.
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False)
    zone_id = Column(Integer, ForeignKey("zones.id"), index=True)
    employee_id = Column(Integer, ForeignKey("employees.id"), index=True)
    track_id = Column(Integer)  # Tracking ID at time of event
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    duration_seconds = Column(Float)  # For events with duration (loitering, dwell time)
    confidence = Column(Float, nullable=False)
    severity = Column(String(20), default="info")  # info, warning, critical
    description = Column(Text)
    snapshot_url = Column(String(511))  # URL to snapshot image if saved
    video_clip_url = Column(String(511))  # URL to video clip if saved
    bounding_box = Column(JSON)  # Bounding box at event time
    metadata = Column(JSON, default=dict)
    created_by_user_id = Column(Integer, ForeignKey("users.id"))  # If manually created
    acknowledged = Column(Boolean, default=False)
    acknowledged_at = Column(DateTime(timezone=True))
    acknowledged_by_user_id = Column(Integer, ForeignKey("users.id"))
    
    # Relationships
    camera = relationship("Camera", back_populates="events")
    zone = relationship("Zone", back_populates="events")
    employee = relationship("Employee", back_populates="events")
    created_by_user = relationship("User", foreign_keys=[created_by_user_id], back_populates="events")
    acknowledged_by_user = relationship("User", foreign_keys=[acknowledged_by_user_id], back_populates="alerts")
    
    __table_args__ = (
        Index('idx_event_type_timestamp', 'event_type', 'timestamp'),
        Index('idx_event_employee_timestamp', 'employee_id', 'timestamp'),
        Index('idx_event_camera_timestamp', 'camera_id', 'timestamp'),
        Index('idx_event_severity', 'severity'),
    )


class Alert(Base):
    """Alert model for notifications generated from events."""
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, index=True)
    event_id = Column(Integer, ForeignKey("events.id"), nullable=False, index=True)
    alert_type = Column(String(50), nullable=False)
    title = Column(String(255), nullable=False)
    message = Column(Text, nullable=False)
    severity = Column(String(20), default="info", index=True)  # info, warning, critical
    status = Column(String(20), default="pending", index=True)  # pending, sent, failed, acknowledged
    channel = Column(String(50))  # email, webhook, sms, push
    recipient = Column(String(255))  # Email, phone, webhook URL
    retry_count = Column(Integer, default=0)
    last_retry_at = Column(DateTime(timezone=True))
    sent_at = Column(DateTime(timezone=True))
    acknowledged_at = Column(DateTime(timezone=True))
    acknowledged_by_user_id = Column(Integer, ForeignKey("users.id"))
    metadata = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    event = relationship("Event")
    acknowledged_by_user = relationship("User", back_populates="alerts")


class AttendanceRecord(Base):
    """Attendance record model for employee attendance tracking."""
    __tablename__ = "attendance_records"
    
    id = Column(Integer, primary_key=True, index=True)
    employee_id = Column(Integer, ForeignKey("employees.id"), nullable=False)
    date = Column(DateTime(timezone=True), nullable=False, index=True)
    first_seen = Column(DateTime(timezone=True))
    last_seen = Column(DateTime(timezone=True))
    total_duration_seconds = Column(Integer)
    zones_visited = Column(JSON, default=list)  # List of zone IDs visited
    cameras_detected = Column(JSON, default=list)  # List of camera IDs where detected
    status = Column(String(20), default="present")  # present, absent, partial
    metadata = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    employee = relationship("Employee", back_populates="attendance_records")
    
    __table_args__ = (
        UniqueConstraint('employee_id', 'date', name='uq_attendance_employee_date'),
        Index('idx_attendance_date', 'date'),
    )


class ZoneOccupancyLog(Base):
    """Time-series model for zone occupancy tracking (TimescaleDB hypertable)."""
    __tablename__ = "zone_occupancy_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    zone_id = Column(Integer, ForeignKey("zones.id"), nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False, index=True)
    occupancy_count = Column(Integer, default=0)
    person_ids = Column(JSON, default=list)  # List of employee IDs currently in zone
    
    # Relationships
    zone = relationship("Zone", back_populates="zone_occupancy_logs")
    
    __table_args__ = (
        Index('idx_occupancy_zone_timestamp', 'zone_id', 'timestamp'),
    )


class SystemHealth(Base):
    """System health metrics model."""
    __tablename__ = "system_health"
    
    id = Column(Integer, primary_key=True, index=True)
    service_name = Column(String(100), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    status = Column(String(20), default="healthy")  # healthy, degraded, unhealthy
    cpu_usage = Column(Float)
    memory_usage = Column(Float)
    gpu_usage = Column(Float)
    gpu_memory_usage = Column(Float)
    fps = Column(Float)
    latency_ms = Column(Float)
    active_cameras = Column(Integer)
    total_cameras = Column(Integer)
    error_count = Column(Integer, default=0)
    metadata = Column(JSON, default=dict)
    
    __table_args__ = (
        Index('idx_health_service_timestamp', 'service_name', 'timestamp'),
    )
