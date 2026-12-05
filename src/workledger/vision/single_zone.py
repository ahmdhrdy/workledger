"""Debounced zone-arrival events. A single polygon does not measure travel direction."""

from uuid import uuid4

import cv2
import numpy as np


def observe_single(engine, camera, config, observations, at, polygons):
    events = []
    for observation in observations:
        key = (camera, str(observation["track_id"]))
        state = engine.single_states.setdefault(
            key, {"seen": -1e9, "inside": False, "candidate": None, "hits": 0, "since": at}
        )
        if at <= state["seen"]:
            continue
        if not observation.get("reliable"):
            engine.note(camera, key[1], "body_anchor_unreliable", at=at)
            continue
        point = observation.get(config["anchor"])
        if point is None and config["anchor"] == "adaptive":
            point = observation.get("torso")
        if point is None or len(point) != 2 or not np.isfinite(point).all():
            engine.note(camera, key[1], "selected_anchor_missing", at=at)
            continue
        region = next(
            (
                role
                for role, polygon in polygons.items()
                if cv2.pointPolygonTest(polygon, tuple(point), False) >= 0
            ),
            None,
        )
        inside = region is not None
        if at - state["seen"] > 2.5:
            state["candidate"], state["hits"] = None, 0
        if state["candidate"] != inside:
            state.update(candidate=inside, hits=1, since=at)
        else:
            state["hits"] += 1
        state["seen"] = at
        employee = observation.get("employee_id")
        state["employee"] = employee
        engine.note(
            camera,
            key[1],
            "zone_presence" if inside else "outside_zones",
            at=at,
            point=point,
            zone=region,
            verification=engine.verification_reason(observation, at),
        )
        instant = inside and engine.verified(observation, at)
        if not instant and (
            state["hits"] < config["inertia"]
            or at - state["since"] + 1e-6 < config["stable_ms"] / 1000
        ):
            continue
        if inside == state["inside"]:
            continue
        state["inside"] = inside
        if not inside:
            continue  # Leaving re-arms; it is not automatically an EXIT event.
        duplicate = employee and any(
            k != key
            and k[0] == camera
            and v.get("inside")
            and v.get("employee") == employee
            and 0 <= at - v["seen"] <= 2.5
            for k, v in engine.single_states.items()
        )
        cooldown = (camera, employee or key[1], "single")
        if duplicate or at - engine.cooldowns.get(cooldown, -1e9) < config["cooldown_ms"] / 1000:
            engine.note(camera, key[1], "same_visit_or_cooldown", at=at, point=point, zone=region)
            continue
        rule = config.get("single_direction", "camera")
        kind = (
            rule
            if rule in {"entry", "exit"}
            else "exit"
            if config.get("camera_role") == "exit"
            else "entry"
        )
        status = (
            "review"
            if not observation.get("identity_reliable", True)
            else "confirmed"
            if engine.verified(observation, at)
            else "pending"
        )
        event = {
            "id": str(uuid4()),
            "zone_id": config["id"],
            "zone_version": config["version"],
            "camera_id": camera,
            "company_id": config["company_id"],
            "site_id": config["site_id"],
            "track_id": key[1],
            "employee_id": employee,
            "kind": kind,
            "occurred_at": state["since"],
            "timestamp_precision": "observed",
            "status": status,
            "deadline": at + config["verification_wait_ms"] / 1000,
            "anchor": config["anchor"],
            "reason": engine.verification_reason(observation, at),
            "confidence": observation.get("confidence"),
            "door_name": config["name"],
            "trigger_mode": "single",
            "direction_rule": rule,
        }
        events.append(event)
        if status == "pending":
            engine.pending[event["id"]] = event
        engine.cooldowns[cooldown] = at
        engine.note(
            camera,
            key[1],
            status + "_zone_arrival",
            at=at,
            point=point,
            zone=region,
            verification=event["reason"],
        )
    engine.single_states = {
        key: state for key, state in engine.single_states.items() if at - state["seen"] <= 30
    }
    engine.cooldowns = {key: value for key, value in engine.cooldowns.items() if at - value < 60}
    return events
