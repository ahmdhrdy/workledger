"""Best-effort camera clock sync; attendance always uses host UTC timestamps."""

import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from urllib.request import (
    HTTPDigestAuthHandler,
    HTTPPasswordMgrWithDefaultRealm,
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)

from .onvif import hostname, soap, validate_host


def _utc_from_onvif(root):
    value = next(
        (node for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "UTCDateTime"), None
    )
    if value is None:
        raise ValueError("No UTC clock readback")
    parts = {node.tag.rsplit("}", 1)[-1]: node.text for node in value.iter()}
    return datetime(
        *(int(parts[key]) for key in ("Year", "Month", "Day", "Hour", "Minute", "Second")),
        tzinfo=UTC,
    )


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _isapi(config, method, body=None):
    host = validate_host(config["host"])
    port = int(config.get("http_port", config.get("onvif_port", 80)))
    if not 1 <= port <= 65535:
        raise ValueError("Invalid camera HTTP port")
    url = f"http://{hostname(host)}:{port}/ISAPI/System/time"
    credentials = HTTPPasswordMgrWithDefaultRealm()
    credentials.add_password(None, url, config.get("username", ""), config.get("password", ""))
    opener = build_opener(ProxyHandler({}), HTTPDigestAuthHandler(credentials), NoRedirect())
    request = Request(url, data=body, method=method, headers={"Content-Type": "application/xml"})
    with opener.open(request, timeout=3) as response:
        data = response.read(1_000_001)
    if len(data) > 1_000_000 or b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError("Invalid camera clock response")
    root = ET.fromstring(data)
    codes = [node.text for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "statusCode"]
    if codes and codes[0] != "1":
        raise ValueError("Camera rejected clock update")
    return root


def sync_clock(config, moment=None):
    now = (moment or datetime.now(UTC)).astimezone(UTC)
    host = validate_host(config["host"])
    origin = f"http://{hostname(host)}:{int(config.get('onvif_port', 80))}/onvif/device_service"
    user, password = config.get("username", ""), config.get("password", "")
    body = f"""<tds:SetSystemDateAndTime xmlns:tds="http://www.onvif.org/ver10/device/wsdl" xmlns:tt="http://www.onvif.org/ver10/schema"><tds:DateTimeType>Manual</tds:DateTimeType><tds:DaylightSavings>false</tds:DaylightSavings><tds:UTCDateTime><tt:Time><tt:Hour>{now.hour}</tt:Hour><tt:Minute>{now.minute}</tt:Minute><tt:Second>{now.second}</tt:Second></tt:Time><tt:Date><tt:Year>{now.year}</tt:Year><tt:Month>{now.month}</tt:Month><tt:Day>{now.day}</tt:Day></tt:Date></tds:UTCDateTime></tds:SetSystemDateAndTime>"""
    try:
        soap(
            origin,
            "http://www.onvif.org/ver10/device/wsdl/SetSystemDateAndTime",
            body,
            user,
            password,
        )
        try:
            readback = soap(
                origin,
                "http://www.onvif.org/ver10/device/wsdl/GetSystemDateAndTime",
                '<tds:GetSystemDateAndTime xmlns:tds="http://www.onvif.org/ver10/device/wsdl"/>',
                user,
                password,
            )
            drift = abs((_utc_from_onvif(readback) - now).total_seconds())
            return {
                "status": "synced" if drift <= 10 else "readback_drift",
                "method": "ONVIF",
                "drift_seconds": drift,
            }
        except Exception as error:
            return {
                "status": "set_unverified",
                "method": "ONVIF",
                "error_type": type(error).__name__,
            }
    except Exception:
        pass  # A reset WS-Security clock can reject ONVIF; Digest ISAPI is independent.
    try:
        current = _isapi(config, "GET")
        node = next(node for node in current.iter() if node.tag.rsplit("}", 1)[-1] == "localTime")
        old = datetime.fromisoformat(node.text.replace("Z", "+00:00"))
        node.text = now.astimezone(old.tzinfo or UTC).isoformat(timespec="seconds")
        mode = next(
            (node for node in current.iter() if node.tag.rsplit("}", 1)[-1] == "timeMode"), None
        )
        if mode is not None:
            mode.text = "manual"
        _isapi(config, "PUT", ET.tostring(current, encoding="utf-8", xml_declaration=True))
        readback = _isapi(config, "GET")
        text = next(
            node.text for node in readback.iter() if node.tag.rsplit("}", 1)[-1] == "localTime"
        )
        actual = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if actual.tzinfo is None:
            return {"status": "set_unverified", "method": "ISAPI"}
        drift = abs((actual - now).total_seconds())
        return {
            "status": "synced" if drift <= 10 else "readback_drift",
            "method": "ISAPI",
            "drift_seconds": drift,
        }
    except Exception as error:
        return {"status": "failed", "method": "ONVIF / ISAPI", "error_type": type(error).__name__}
