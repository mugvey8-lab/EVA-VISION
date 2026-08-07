# AI Surveillance & Employee Analytics Platform

A production-oriented AI-powered video surveillance and employee analytics platform for offices, factories, warehouses, and industrial environments.

## Core Purpose

This system connects to existing CCTV/IP cameras through RTSP without replacing the existing camera infrastructure. It continuously analyzes live video using AI to detect, track, identify, and analyze people across multiple cameras, building a continuous digital activity history for every person/employee observed.

## Architecture Overview

```
Existing RTSP/IP Cameras
        ↓
Video Stream Ingestion (GStreamer/DeepStream)
        ↓
AI Person Detection (YOLO + TensorRT)
        ↓
Multi-Object Tracking (ByteTrack/BoT-SORT)
        ↓
Person Re-Identification (FastReID)
        ↓
Cross-Camera Identity Association
        ↓
Zone / Movement / Activity Analysis
        ↓
Event Detection
        ↓
Database (PostgreSQL + TimescaleDB)
        ↓
Analytics Engine
        ↓
Live Dashboard + Reports + Alerts
```

## Project Structure

```
/workspace
├── backend/                 # FastAPI backend
│   ├── app/
│   │   ├── api/            # REST API endpoints
│   │   ├── core/           # Core configuration, security
│   │   ├── models/         # Pydantic models, DB models
│   │   ├── services/       # Business logic services
│   │   ├── db/             # Database connection, migrations
│   │   ├── ai_pipeline/    # AI inference pipeline
│   │   └── integrations/   # External integrations
│   └── tests/              # Backend tests
├── frontend/               # React/Next.js frontend
│   ├── src/
│   │   ├── components/     # React components
│   │   ├── pages/          # Next.js pages
│   │   ├── hooks/          # Custom React hooks
│   │   ├── services/       # API services
│   │   ├── store/          # State management
│   │   ├── types/          # TypeScript types
│   │   └── utils/          # Utility functions
│   └── public/             # Static assets
├── docker/                 # Docker configurations
├── configs/                # Configuration files
└── scripts/                # Deployment and utility scripts
```

## Core Features

### 1. Person Detection
Real-time person detection from multiple CCTV streams using YOLO-family models optimized with TensorRT.

### 2. Multi-Object Tracking
Maintains temporary tracking IDs for detected persons within each camera view.

### 3. Cross-Camera Re-Identification
Uses visual appearance embeddings to associate the same person across different cameras.

### 4. Person Identity Management
Maintains persistent employee/person identities separate from temporary tracker IDs.

### 5. Zone Analytics
Configurable zones (Entrance, Office, Production Area, Warehouse, Restricted Area, etc.) with entry/exit/dwell time tracking.

### 6. Movement & Path Tracking
Stores movement trajectories with timestamps for historical analysis.

### 7. Attendance Tracking
Generates attendance events from camera observations (entry time, exit time, presence duration).

### 8. Activity Analytics
Measurable activity metrics: time in zones, idle duration, movement duration, zone transitions.

### 9. Safety & Event Detection
Configurable safety events: restricted area access, PPE compliance, fall detection, loitering, crowd formation.

### 10. Real-Time Alerts
Instant notifications for important events with confidence scores.

### 11. Activity Timeline
Searchable historical timeline for every employee.

### 12. Historical Search
Query events by employee, date/time, camera, zone, event type, confidence, severity.

### 13. Live Dashboard
Multi-camera live view with detection boxes, tracking IDs, employee identities, zones, and system health.

## Technology Stack

| Component | Technology |
|-----------|------------|
| Frontend | React / Next.js |
| Backend | FastAPI (Python) |
| AI/Video | Python + NVIDIA DeepStream + GStreamer + TensorRT |
| Detection | YOLO-family models |
| Tracking | ByteTrack / BoT-SORT |
| ReID | FastReID |
| Database | PostgreSQL + TimescaleDB |
| Cache | Redis |
| Message Bus | Kafka (or lightweight event bus) |
| Object Storage | S3-compatible / MinIO |
| Deployment | Docker / Docker Compose |

## Design Principles

1. **Modular** - Every major component is replaceable
2. **Scalable** - From 1-12 cameras to 100+ cameras
3. **Real-Time** - Low latency, stable FPS
4. **GPU Efficient** - Batched inference, minimal redundant processing
5. **Privacy-First** - Store metadata, minimize raw video transmission
6. **Observability** - Health, performance, FPS, latency monitoring
7. **Fault Tolerant** - Camera failures don't crash the system
8. **Configurable** - No code changes for configuration updates
9. **Security** - Auth, RBAC, encryption, audit logs
10. **Human-in-the-Loop** - Confidence scores, configurable thresholds

## Quick Start

```bash
# Clone the repository
git clone <repository-url>
cd <project-directory>

# Start with Docker Compose
docker-compose up -d

# Access the dashboard
# http://localhost:3000
# API: http://localhost:8000
```

## License

[License information]
