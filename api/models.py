from datetime import datetime, timezone

from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, SmallInteger, String, Unicode
from sqlalchemy.orm import Mapped, mapped_column, relationship

from api.db import Base

PK = BigInteger().with_variant(Integer, "sqlite")


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def col(name, typ, **kw):
    return mapped_column(name, typ, **kw)


class User(Base):
    __tablename__ = "Users"
    id: Mapped[int] = col("UserId", Integer, primary_key=True)
    email: Mapped[str] = col("Email", Unicode(256), unique=True)
    full_name: Mapped[str] = col("FullName", Unicode(120))
    password_hash: Mapped[str] = col("PasswordHash", Unicode(255))
    role: Mapped[str] = col("UserRole", String(10))
    is_active: Mapped[bool] = col("IsActive", Boolean, default=True)
    created_at: Mapped[datetime] = col("CreatedAt", DateTime, default=now)
    last_login: Mapped[datetime | None] = col("LastLoginAt", DateTime)


class Device(Base):
    __tablename__ = "Devices"
    id: Mapped[int] = col("DeviceId", Integer, primary_key=True)
    user_id: Mapped[int] = col("UserId", ForeignKey("Users.UserId", ondelete="CASCADE"))
    push_token: Mapped[str] = col("PushToken", Unicode(450), unique=True)
    platform: Mapped[str] = col("Platform", String(10))
    created_at: Mapped[datetime] = col("CreatedAt", DateTime, default=now)


class Camera(Base):
    __tablename__ = "Cameras"
    id: Mapped[int] = col("CameraId", Integer, primary_key=True)
    name: Mapped[str] = col("Name", Unicode(80), unique=True)
    location: Mapped[str | None] = col("Location", Unicode(200))
    source_url: Mapped[str] = col("SourceUrl", Unicode(500))
    is_active: Mapped[bool] = col("IsActive", Boolean, default=True)
    last_seen: Mapped[datetime | None] = col("LastSeenAt", DateTime)


class Person(Base):
    __tablename__ = "RegisteredPersons"
    id: Mapped[int] = col("PersonId", Integer, primary_key=True)
    full_name: Mapped[str] = col("FullName", Unicode(120))
    access: Mapped[str] = col("Access", String(10), default="Allowed")
    face_vectors: Mapped[bytes | None] = col("FaceVectors", LargeBinary)
    face_count: Mapped[int] = col("FaceCount", SmallInteger, default=0)
    face_model: Mapped[str | None] = col("FaceModel", String(60))
    photo_path: Mapped[str | None] = col("FacePhotoPath", Unicode(400))
    notes: Mapped[str | None] = col("Notes", Unicode(500))
    consent_at: Mapped[datetime | None] = col("ConsentAt", DateTime)
    is_active: Mapped[bool] = col("IsActive", Boolean, default=True)
    created_at: Mapped[datetime] = col("CreatedAt", DateTime, default=now)
    created_by: Mapped[int | None] = col("CreatedBy", ForeignKey("Users.UserId"))
    deleted_at: Mapped[datetime | None] = col("DeletedAt", DateTime)


class Vehicle(Base):
    __tablename__ = "RegisteredVehicles"
    id: Mapped[int] = col("VehicleId", Integer, primary_key=True)
    plate: Mapped[str] = col("PlateNumber", String(20))
    vtype: Mapped[str | None] = col("VehicleType", String(15))
    owner: Mapped[str | None] = col("OwnerName", Unicode(120))
    access: Mapped[str] = col("Access", String(10), default="Allowed")
    notes: Mapped[str | None] = col("Notes", Unicode(500))
    is_active: Mapped[bool] = col("IsActive", Boolean, default=True)
    created_at: Mapped[datetime] = col("CreatedAt", DateTime, default=now)
    created_by: Mapped[int | None] = col("CreatedBy", ForeignKey("Users.UserId"))
    deleted_at: Mapped[datetime | None] = col("DeletedAt", DateTime)


class FaceDet(Base):
    __tablename__ = "FaceAnimalDetections"
    id: Mapped[int] = col("DetectionId", PK, primary_key=True)
    camera_id: Mapped[int] = col("CameraId", ForeignKey("Cameras.CameraId"))
    at: Mapped[datetime] = col("DetectedAt", DateTime, default=now)
    kind: Mapped[str] = col("Kind", String(6))
    person_id: Mapped[int | None] = col("PersonId", ForeignKey("RegisteredPersons.PersonId"))
    similarity: Mapped[float | None] = col("Similarity", Float)
    animal: Mapped[str | None] = col("AnimalType", String(30))
    conf: Mapped[float] = col("Confidence", Float)
    status: Mapped[str] = col("Status", String(12))
    snapshot: Mapped[str | None] = col("SnapshotPath", Unicode(400))
    person: Mapped["Person | None"] = relationship(lazy="joined")


class VehDet(Base):
    __tablename__ = "VehicleDetections"
    id: Mapped[int] = col("DetectionId", PK, primary_key=True)
    camera_id: Mapped[int] = col("CameraId", ForeignKey("Cameras.CameraId"))
    at: Mapped[datetime] = col("DetectedAt", DateTime, default=now)
    vtype: Mapped[str] = col("VehicleType", String(15))
    plate: Mapped[str | None] = col("PlateNumber", String(20))
    plate_conf: Mapped[float | None] = col("PlateConfidence", Float)
    conf: Mapped[float] = col("Confidence", Float)
    vehicle_id: Mapped[int | None] = col("VehicleId", ForeignKey("RegisteredVehicles.VehicleId"))
    status: Mapped[str] = col("Status", String(12))
    snapshot: Mapped[str | None] = col("SnapshotPath", Unicode(400))
    vehicle: Mapped["Vehicle | None"] = relationship(lazy="joined")


class Alert(Base):
    __tablename__ = "Alerts"
    id: Mapped[int] = col("AlertId", PK, primary_key=True)
    camera_id: Mapped[int] = col("CameraId", ForeignKey("Cameras.CameraId"))
    type: Mapped[str] = col("AlertType", String(25))
    message: Mapped[str | None] = col("Message", Unicode(300))
    face_id: Mapped[int | None] = col("FaceAnimalDetectionId", ForeignKey("FaceAnimalDetections.DetectionId", ondelete="SET NULL"))
    veh_id: Mapped[int | None] = col("VehicleDetectionId", ForeignKey("VehicleDetections.DetectionId", ondelete="SET NULL"))
    status: Mapped[str] = col("Status", String(15), default="New")
    created_at: Mapped[datetime] = col("CreatedAt", DateTime, default=now)
    acked_by: Mapped[int | None] = col("AckedBy", ForeignKey("Users.UserId"))
    acked_at: Mapped[datetime | None] = col("AckedAt", DateTime)
    face: Mapped["FaceDet | None"] = relationship(lazy="joined")
    veh: Mapped["VehDet | None"] = relationship(lazy="joined")


class Audit(Base):
    __tablename__ = "AuditLog"
    id: Mapped[int] = col("AuditId", PK, primary_key=True)
    user_id: Mapped[int | None] = col("UserId", Integer)
    action: Mapped[str] = col("Action", String(40))
    entity: Mapped[str] = col("Entity", String(40))
    entity_id: Mapped[str | None] = col("EntityId", String(40))
    details: Mapped[str | None] = col("Details", Unicode(500))
    at: Mapped[datetime] = col("At", DateTime, default=now)
