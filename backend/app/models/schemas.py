"""
Pydantic schemas for API request/response validation.
"""
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime


# ============== Authentication Schemas ==============

class Token(BaseModel):
    """JWT token response."""
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class TokenData(BaseModel):
    """Decoded token data."""
    user_id: Optional[int] = None
    username: Optional[str] = None


class UserLogin(BaseModel):
    """User login request."""
    username: str
    password: str


class UserCreate(BaseModel):
    """User creation request."""
    email: str
    username: str
    password: str
    full_name: Optional[str] = None


class UserResponse(BaseModel):
    """User response schema."""
    id: int
    email: str
    username: str
    full_name: Optional[str] = None
    is_active: bool
    is_superuser: bool
    created_at: datetime
    
    class Config:
        from_attributes = True


class RoleCreate(BaseModel):
    """Role creation request."""
    name: str
    description: Optional[str] = None
    permissions: List[str] = []


class RoleResponse(BaseModel):
    """Role response schema."""
    id: int
    name: str
    description: Optional[str] = None
    permissions: List[str]
    created_at: datetime
    
    class Config:
        from_attributes = True


# ============== Camera Schemas ==============

class CameraBase(BaseModel):
    """Base camera schema."""
    name: str
    rtsp_url: str
    location: Optional[str] = None
    description: Optional[str] = None
    is_active: bool = True
    fps: float = 30.0
    resolution_width: int = 1920
    resolution_height: int = 1080
    stream_type: str = "rtsp"
    metadata: Optional[Dict[str, Any]] = None


class CameraCreate(CameraBase):
    """Camera creation request."""
    pass


class CameraUpdate(BaseModel):
    """Camera update request."""
    name: Optional[str] = None
    rtsp_url: Optional[str] = None
    location: Optional[str] = None
    description: Optional[str] = None
    is_active: Optional[bool] = None
    fps: Optional[float] = None
    resolution_width: Optional[int] = None
    resolution_height: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None


class CameraResponse(CameraBase):
    """Camera response schema."""
    id: int
    is_online: bool
    last_seen: Optional[datetime] = None
    created_at: datetime
    updated_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True


class CameraHealthResponse(BaseModel):
    """Camera health status response."""
    camera_id: int
    camera_name: str
    is_online: bool
    last_seen: Optional[datetime]
    fps: float
    latency_ms: Optional[float]
    error_message: Optional[str] = None


# ============== Zone Schemas ==============

class ZoneBase(BaseModel):
    """Base zone schema."""
    name: str
    zone_type: str = "general"
    polygon_points: List[List[float]] = Field(..., description="Array of [x, y] coordinates normalized to 0-1")
    color: str = "#FF0000"
    is_active: bool = True
    alert_on_entry: bool = False
    alert_on_exit: bool = False
    max_occupancy: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None


class ZoneCreate(ZoneBase):
    """Zone creation request."""
    camera_id: int


class ZoneUpdate(BaseModel):
    """Zone update request."""
    name: Optional[str] = None
    zone_type: Optional[str] = None
    polygon_points: Optional[List[List[float]]] = None
    color: Optional[str] = None
    is_active: Optional[bool] = None
    alert_on_entry: Optional[bool] = None
    alert_on_exit: Optional[bool] = None
    max_occupancy: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None


class ZoneResponse(ZoneBase):
    """Zone response schema."""
    id: int
    camera_id: int
    created_at: datetime
    updated_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True


class ZoneOccupancyResponse(BaseModel):
    """Zone occupancy status response."""
    zone_id: int
    zone_name: str
    current_occupancy: int
    max_occupancy: Optional[int] = None
    person_ids: List[int] = []
    timestamp: datetime


# ============== Employee Schemas ==============

class EmployeeBase(BaseModel):
    """Base employee schema."""
    employee_id: str
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    full_name: Optional[str] = None
    email: Optional[str] = None
    department: Optional[str] = None
    position: Optional[str] = None
    photo_url: Optional[str] = None
    is_active: bool = True
    authorized_zones: Optional[List[int]] = None
    metadata: Optional[Dict[str, Any]] = None


class EmployeeCreate(EmployeeBase):
    """Employee creation request."""
    face_embedding: Optional[List[float]] = None
    appearance_embedding: Optional[List[float]] = None


class EmployeeUpdate(BaseModel):
    """Employee update request."""
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    full_name: Optional[str] = None
    email: Optional[str] = None
    department: Optional[str] = None
    position: Optional[str] = None
    photo_url: Optional[str] = None
    is_active: Optional[bool] = None
    authorized_zones: Optional[List[int]] = None
    metadata: Optional[Dict[str, Any]] = None


class EmployeeResponse(EmployeeBase):
    """Employee response schema."""
    id: int
    created_at: datetime
    updated_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True


class EmployeeTimelineEntry(BaseModel):
    """Single entry in employee timeline."""
    timestamp: datetime
    event_type: str
    camera_id: int
    camera_name: Optional[str] = None
    zone_id: Optional[int] = None
    zone_name: Optional[str] = None
    confidence: float
    description: str


class EmployeeTimelineResponse(BaseModel):
    """Employee timeline response."""
    employee_id: int
    employee_external_id: str
    employee_name: Optional[str] = None
    timeline: List[EmployeeTimelineEntry]
    start_time: datetime
    end_time: datetime


# ============== Event Schemas ==============

class EventBase(BaseModel):
    """Base event schema."""
    event_type: str
    severity: str = "info"
    description: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class EventCreate(EventBase):
    """Event creation request."""
    camera_id: int
    zone_id: Optional[int] = None
    employee_id: Optional[int] = None
    track_id: Optional[int] = None
    confidence: float
    duration_seconds: Optional[float] = None
    bounding_box: Optional[List[float]] = None


class EventUpdate(BaseModel):
    """Event update request (for acknowledgment)."""
    acknowledged: Optional[bool] = None


class EventResponse(EventBase):
    """Event response schema."""
    id: int
    camera_id: int
    zone_id: Optional[int] = None
    employee_id: Optional[int] = None
    track_id: Optional[int] = None
    timestamp: datetime
    duration_seconds: Optional[float] = None
    confidence: float
    severity: str
    snapshot_url: Optional[str] = None
    video_clip_url: Optional[str] = None
    bounding_box: Optional[List[float]] = None
    acknowledged: bool
    acknowledged_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True


class EventFilter(BaseModel):
    """Event filter parameters for search."""
    event_type: Optional[str] = None
    camera_id: Optional[int] = None
    zone_id: Optional[int] = None
    employee_id: Optional[int] = None
    severity: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    acknowledged: Optional[bool] = None
    limit: int = 100
    offset: int = 0


# ============== Alert Schemas ==============

class AlertBase(BaseModel):
    """Base alert schema."""
    alert_type: str
    title: str
    message: str
    severity: str = "info"
    channel: str
    recipient: str


class AlertResponse(AlertBase):
    """Alert response schema."""
    id: int
    event_id: int
    status: str
    retry_count: int
    sent_at: Optional[datetime] = None
    acknowledged_at: Optional[datetime] = None
    created_at: datetime
    
    class Config:
        from_attributes = True


class AlertUpdate(BaseModel):
    """Alert update request."""
    status: Optional[str] = None


# ============== Attendance Schemas ==============

class AttendanceRecordBase(BaseModel):
    """Base attendance record schema."""
    employee_id: int
    date: datetime
    status: str = "present"


class AttendanceRecordResponse(AttendanceRecordBase):
    """Attendance record response schema."""
    id: int
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    total_duration_seconds: Optional[int] = None
    zones_visited: List[int] = []
    cameras_detected: List[int] = []
    created_at: datetime
    
    class Config:
        from_attributes = True


class AttendanceSummary(BaseModel):
    """Attendance summary for a period."""
    employee_id: int
    employee_name: Optional[str] = None
    total_days: int
    present_days: int
    absent_days: int
    partial_days: int
    average_duration_hours: Optional[float] = None


# ============== System Health Schemas ==============

class SystemHealthResponse(BaseModel):
    """System health status response."""
    service_name: str
    status: str
    cpu_usage: Optional[float] = None
    memory_usage: Optional[float] = None
    gpu_usage: Optional[float] = None
    gpu_memory_usage: Optional[float] = None
    fps: Optional[float] = None
    latency_ms: Optional[float] = None
    active_cameras: int
    total_cameras: int
    error_count: int
    timestamp: datetime
    
    class Config:
        from_attributes = True


class DashboardHealthResponse(BaseModel):
    """Overall dashboard health response."""
    system_status: str  # healthy, degraded, unhealthy
    total_cameras: int
    online_cameras: int
    offline_cameras: int
    active_alerts: int
    events_today: int
    services: List[SystemHealthResponse]


# ============== Pagination ==============

class PaginatedResponse(BaseModel):
    """Generic paginated response wrapper."""
    items: List[Any]
    total: int
    page: int
    page_size: int
    total_pages: int
    
    class Config:
        arbitrary_types_allowed = True
