"""Read-only response optimization: never reuse counts across requests/companies."""

from collections import Counter
from types import SimpleNamespace

from fastapi.testclient import TestClient

from workledger.config import Settings
from workledger.main import create_app


def test_roster_and_attendance_scan_templates_once_per_response():
    app = create_app(Settings(database_url="sqlite:///:memory:", mode="test", local_ai=False))
    with TestClient(app, headers={"x-workledger-request": "1"}) as client:
        setup = client.post("/api/v1/setup", json={
            "company": "Read tests", "site": "Dhaka", "name": "Test Admin",
            "email": "reads@example.test", "password": "test-only-password-123", "demo": False,
        })
        assert setup.status_code == 201, setup.text
        workspace = client.get("/api/v1/me").json()
        site = workspace["sites"][0]["id"]
        employees = []
        for index in range(3):
            response = client.post("/api/v1/employees", json={
                "site_id": site, "code": f"T{index}", "name": f"Test person {index}",
                "department": "Test", "designation": "Engineer",
                "monthly_salary": "1000.00", "overtime_rate": "0.00",
            })
            assert response.status_code == 201, response.text
            employees.append(response.json()["id"])
        calls = []
        samples = [{"employee_id": employees[0]}, {"employee_id": employees[0]},
                   {"employee_id": employees[1]}]

        def templates(company):
            calls.append(company)
            return samples

        app.state.vision = SimpleNamespace(store=SimpleNamespace(templates=templates))
        response = client.get("/api/v1/employees", params={"site_id": site})
        assert response.status_code == 200, response.text
        assert len(calls) == 1
        counts = {row["id"]: row["face_sample_count"] for row in response.json()}
        assert counts == {employees[0]: 2, employees[1]: 1, employees[2]: 0}
        calls.clear()
        response = client.get("/api/v1/attendance", params={
            "site_id": site, "day": workspace["default_date"],
        })
        assert response.status_code == 200, response.text
        assert len(calls) == 1
        for row in response.json()["rows"]:
            employee = row["employee"]
            assert employee["face_sample_count"] == counts[employee["id"]]
        # No cross-request cache: a removed sample is reflected on the next read.
        samples.clear()
        calls.clear()
        response = client.get("/api/v1/employees", params={"site_id": site})
        assert len(calls) == 1
        assert all(row["enrollment_status"] == "not_enrolled" for row in response.json())
        assert all(row["face_sample_count"] == 0 for row in response.json())
        assert Counter(calls) == {workspace["company"]["id"]: 1}
