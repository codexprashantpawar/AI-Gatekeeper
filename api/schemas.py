from datetime import datetime
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer

Utc = Annotated[datetime, PlainSerializer(lambda d: d.isoformat() + "Z", return_type=str, when_used="json")]
Email = Annotated[str, Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=256)]
Role = Literal["Admin", "Operator", "Viewer"]
Access = Literal["Allowed", "Blocked"]
VType = Literal["car", "truck", "bus", "motorcycle", "bicycle", "three_wheeler", "unknown"]
T = TypeVar("T")


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page(BaseModel, Generic[T]):
    total: int
    items: list[T]


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    name: str


class UserIn(BaseModel):
    email: Email
    full_name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=8, max_length=128)
    role: Role = "Viewer"


class UserPatch(BaseModel):
    full_name: str | None = Field(None, min_length=1, max_length=120)
    password: str | None = Field(None, min_length=8, max_length=128)
    role: Role | None = None
    is_active: bool | None = None


class UserOut(ORM):
    id: int
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: Utc
    last_login: Utc | None


class DeviceIn(BaseModel):
    push_token: str = Field(min_length=10, max_length=450)
    platform: Literal["android", "ios", "web"]


class CameraIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    location: str | None = Field(None, max_length=200)
    source_url: str = Field(min_length=1, max_length=500)


class CameraPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=80)
    location: str | None = Field(None, max_length=200)
    source_url: str | None = Field(None, min_length=1, max_length=500)
    is_active: bool | None = None


class CameraOut(ORM):
    id: int
    name: str
    location: str | None
    source_url: str | None
    is_active: bool
    last_seen: Utc | None


class PersonIn(BaseModel):
    full_name: str = Field(min_length=1, max_length=120)
    access: Access = "Allowed"
    notes: str | None = Field(None, max_length=500)
    consent: bool = False


class PersonPatch(BaseModel):
    full_name: str | None = Field(None, min_length=1, max_length=120)
    access: Access | None = None
    notes: str | None = Field(None, max_length=500)
    consent: bool | None = None
    is_active: bool | None = None


class PersonOut(ORM):
    id: int
    full_name: str
    access: str
    face_count: int
    face_model: str | None
    photo_path: str | None
    notes: str | None
    consent_at: Utc | None
    is_active: bool
    created_at: Utc


class FacesIn(BaseModel):
    model: str = Field(min_length=1, max_length=60)
    count: int = Field(ge=1, le=10)
    vectors_b64: str


class VehicleIn(BaseModel):
    plate: str = Field(min_length=3, max_length=20)
    vtype: VType | None = None
    owner: str | None = Field(None, max_length=120)
    access: Access = "Allowed"
    notes: str | None = Field(None, max_length=500)


class VehiclePatch(BaseModel):
    plate: str | None = Field(None, min_length=3, max_length=20)
    vtype: VType | None = None
    owner: str | None = Field(None, max_length=120)
    access: Access | None = None
    notes: str | None = Field(None, max_length=500)
    is_active: bool | None = None


class VehicleOut(ORM):
    id: int
    plate: str
    vtype: str | None
    owner: str | None
    access: str
    notes: str | None
    is_active: bool
    created_at: Utc


class IngestFace(BaseModel):
    camera_id: int
    kind: Literal["Face", "Animal"]
    person_id: int | None = None
    similarity: float | None = Field(None, ge=-1, le=1)
    animal_type: str | None = Field(None, max_length=30)
    confidence: float = Field(ge=0, le=1)
    snapshot_path: str | None = Field(None, max_length=400)
    detected_at: datetime | None = None


class IngestVehicle(BaseModel):
    camera_id: int
    vtype: VType
    plate: str | None = Field(None, max_length=20)
    plate_conf: float | None = Field(None, ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    snapshot_path: str | None = Field(None, max_length=400)
    detected_at: datetime | None = None


class Ingested(BaseModel):
    detection_id: int
    status: str
    alert_id: int | None


class FaceDetOut(BaseModel):
    id: int
    camera_id: int
    at: Utc
    kind: str
    person_id: int | None
    person_name: str | None
    similarity: float | None
    animal: str | None
    conf: float
    status: str
    snapshot: str | None


class VehDetOut(BaseModel):
    id: int
    camera_id: int
    at: Utc
    vtype: str
    plate: str | None
    plate_conf: float | None
    conf: float
    vehicle_id: int | None
    owner: str | None
    status: str
    snapshot: str | None


class AlertOut(BaseModel):
    id: int
    camera_id: int
    type: str
    message: str | None
    status: str
    created_at: Utc
    acked_by: int | None
    acked_at: Utc | None
    face_id: int | None
    veh_id: int | None
    person_name: str | None
    plate: str | None
    snapshot: str | None
