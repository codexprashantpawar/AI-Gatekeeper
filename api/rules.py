import re


def norm_plate(p):
    return re.sub(r"[^A-Z0-9]", "", (p or "").upper()) or None


def face_verdict(kind, person):
    """-> (status, alert_type or None, message)"""
    if kind == "Animal":
        return "Unauthorized", "Animal", "Animal detected"
    if person is None or not person.is_active:
        return "Unauthorized", "UnauthorizedPerson", "Unknown person at the gate"
    if person.access == "Blocked":
        return "Unauthorized", "BlockedPerson", f"Blocked person: {person.full_name}"
    return "Authorized", None, None


def vehicle_verdict(plate, veh):
    if veh is None or not veh.is_active:
        return "Unauthorized", ("UnauthorizedVehicle" if plate else None), (f"Unregistered vehicle {plate}" if plate else None)
    if veh.access == "Blocked":
        return "Unauthorized", "BlockedVehicle", f"Blocked vehicle {plate}"
    return "Authorized", None, None
