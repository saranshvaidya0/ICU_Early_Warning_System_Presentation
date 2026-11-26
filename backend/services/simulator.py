"""Real-time ICU cohort simulator and alert manager."""

from datetime import datetime, timedelta, timezone
import random
from typing import Dict, List
import uuid

from backend.schemas import (
    AlertItem,
    PatientCreate,
    PatientDetail,
    PatientSummary,
    ScenarioType,
    VitalsReading,
)
from backend.services.predictor import compute_mean_bp, predict_patient_risk


class ICUSimulator:
    """Maintains live ICU beds, longitudinal vitals, predictions, and early-warning alerts."""

    def __init__(self) -> None:
        self._rng = random.Random(42)
        self.patients: Dict[str, dict] = {}
        self.alerts: List[AlertItem] = []
        self._seed_initial_cohort()

    def _seed_initial_cohort(self) -> None:
        initial_beds = [
            {
                "id": "ICU-101",
                "name": "Aarav Sharma",
                "age": 64,
                "gender": "M",
                "bed_number": "MICU-01",
                "admission_reason": "Post-op Abdominal Sepsis Surveillance",
                "scenario": "septic_shock",
            },
            {
                "id": "ICU-102",
                "name": "Meera Deshmukh",
                "age": 58,
                "gender": "F",
                "bed_number": "CICU-02",
                "admission_reason": "Acute Coronary Syndrome / Arrhythmia Watch",
                "scenario": "cardiac_arrest",
            },
            {
                "id": "ICU-103",
                "name": "Rohan Kulkarni",
                "age": 49,
                "gender": "M",
                "bed_number": "MICU-03",
                "admission_reason": "Community-Acquired Pneumonia",
                "scenario": "stable",
            },
            {
                "id": "ICU-104",
                "name": "Priya Nair",
                "age": 71,
                "gender": "F",
                "bed_number": "SICU-04",
                "admission_reason": "Urosepsis Recovery & Vasopressor Weaning",
                "scenario": "recovering",
            },
            {
                "id": "ICU-105",
                "name": "Vikram Joshi",
                "age": 67,
                "gender": "M",
                "bed_number": "MICU-05",
                "admission_reason": "COPD Exacerbation & Respiratory Insufficiency",
                "scenario": "septic_shock",
            },
            {
                "id": "ICU-106",
                "name": "Ananya Iyer",
                "age": 42,
                "gender": "F",
                "bed_number": "SICU-06",
                "admission_reason": "Post-Trauma Hemodynamic Monitoring",
                "scenario": "stable",
            },
        ]

        now = datetime.now(timezone.utc)
        for idx, p in enumerate(initial_beds):
            history: List[VitalsReading] = []
            risk_history: List[Dict[str, float | str]] = []
            total_hours = 16
            for h in range(total_hours):
                ts = (now - timedelta(hours=total_hours - 1 - h)).isoformat()
                progress = h / max(total_hours - 1, 1)
                reading = self._generate_reading(
                    scenario=p["scenario"],
                    progress=progress if idx in (0, 1) else progress * 0.75,
                    hour_index=h + 1,
                    timestamp=ts,
                )
                history.append(reading)
                pred = predict_patient_risk(reading, history)
                risk_history.append(
                    {
                        "timestamp": ts,
                        "hour": f"H{h + 1}",
                        "sepsis_risk": pred.sepsis_risk,
                        "cardiac_arrest_risk": pred.cardiac_arrest_risk,
                        "news2_score": float(pred.news2_score),
                    }
                )

            latest_pred = predict_patient_risk(history[-1], history)
            self.patients[p["id"]] = {
                **p,
                "icu_hours": total_hours,
                "history": history,
                "risk_history": risk_history,
                "prediction": latest_pred,
            }
            self._maybe_emit_alert(self.patients[p["id"]])

    def _generate_reading(
        self,
        scenario: ScenarioType,
        progress: float,
        hour_index: int,
        timestamp: str,
    ) -> VitalsReading:
        n = lambda scale: self._rng.gauss(0.0, scale)

        if scenario == "septic_shock":
            hr = 82.0 + 36.0 * progress + n(2.2)
            sysbp = 118.0 - 28.0 * progress + n(2.5)
            diabp = 74.0 - 18.0 * progress + n(1.8)
            spo2 = 97.0 - 4.5 * progress + n(0.6)
            rr = 16.0 + 10.0 * progress + n(0.9)
            temp = 37.1 + 1.9 * progress + n(0.15)
            lactate = 1.1 + 2.6 * progress + n(0.12)
            wbc = 9.0 + 8.5 * progress
        elif scenario == "cardiac_arrest":
            hr = 78.0 + 48.0 * progress + n(3.0)
            sysbp = 120.0 - 34.0 * progress + n(2.8)
            diabp = 75.0 - 20.0 * progress + n(2.0)
            spo2 = 96.5 - 9.5 * progress + n(0.7)
            rr = 17.0 + 11.0 * progress + n(1.0)
            temp = 36.7 - 0.5 * progress + n(0.12)
            lactate = 1.3 + 2.2 * progress + n(0.15)
            wbc = 10.2 + 2.0 * progress
        elif scenario == "recovering":
            hr = 104.0 - 24.0 * progress + n(1.8)
            sysbp = 96.0 + 22.0 * progress + n(2.0)
            diabp = 58.0 + 14.0 * progress + n(1.4)
            spo2 = 93.0 + 5.0 * progress + n(0.4)
            rr = 23.0 - 6.0 * progress + n(0.7)
            temp = 38.2 - 1.2 * progress + n(0.1)
            lactate = 2.6 - 1.3 * progress + n(0.1)
            wbc = 14.5 - 4.0 * progress
        else:
            hr = 76.0 + n(2.5)
            sysbp = 122.0 + n(3.0)
            diabp = 76.0 + n(2.0)
            spo2 = min(100.0, 98.0 + n(0.5))
            rr = 15.0 + n(0.9)
            temp = 36.8 + n(0.12)
            lactate = 1.0 + abs(n(0.15))
            wbc = 7.8

        sysbp = round(max(55.0, min(200.0, sysbp)), 1)
        diabp = round(max(35.0, min(120.0, diabp)), 1)
        return VitalsReading(
            timestamp=timestamp,
            hour_index=hour_index,
            heartrate=round(max(35.0, min(190.0, hr)), 1),
            sysbp=sysbp,
            diabp=diabp,
            meanbp=compute_mean_bp(sysbp, diabp),
            spo2_pulsoxy=round(max(65.0, min(100.0, spo2)), 1),
            resprate=round(max(8.0, min(48.0, rr)), 1),
            tempc=round(max(33.5, min(41.5, temp)), 1),
            lactate=round(max(0.4, min(15.0, lactate)), 2),
            wbc=round(max(1.5, min(45.0, wbc)), 1),
        )

    def _maybe_emit_alert(self, patient: dict) -> None:
        pred = patient["prediction"]
        if not pred.predictive_alarm_triggered:
            return

        # Avoid duplicate unacknowledged alert for same patient & severity
        for existing in self.alerts[:10]:
            if existing.patient_id == patient["id"] and not existing.acknowledged and existing.severity == pred.risk_level:
                return

        if pred.sepsis_risk >= pred.cardiac_arrest_risk:
            alert_type = "SEPTIC_SHOCK"
            msg = f"Early Septic Shock risk {pred.sepsis_risk}% (~{pred.lead_time_hours}h lead time)"
        else:
            alert_type = "CARDIAC_ARREST"
            msg = f"Early Cardiac Arrest risk {pred.cardiac_arrest_risk}% (~{pred.lead_time_hours}h lead time)"

        alert = AlertItem(
            id=f"ALT-{uuid.uuid4().hex[:8].upper()}",
            patient_id=patient["id"],
            patient_name=patient["name"],
            bed_number=patient["bed_number"],
            timestamp=patient["history"][-1].timestamp or datetime.now(timezone.utc).isoformat(),
            alert_type=alert_type,
            severity="CRITICAL" if pred.risk_level == "CRITICAL" else "WARNING",
            sepsis_risk=pred.sepsis_risk,
            cardiac_arrest_risk=pred.cardiac_arrest_risk,
            lead_time_hours=pred.lead_time_hours,
            message=msg,
            top_drivers=pred.attention.top_drivers,
            acknowledged=False,
        )
        self.alerts.insert(0, alert)
        self.alerts = self.alerts[:50]

    def tick(self) -> List[PatientSummary]:
        """Advance all monitored ICU beds by one live telemetry step."""
        now = datetime.now(timezone.utc).isoformat()
        for p in self.patients.values():
            p["icu_hours"] += 1
            last = p["history"][-1]
            # Evolve smoothly from last reading based on active scenario
            scenario = p["scenario"]
            if scenario == "septic_shock":
                progress = min(1.0, 0.65 + (p["icu_hours"] % 12) * 0.03)
            elif scenario == "cardiac_arrest":
                progress = min(1.0, 0.7 + (p["icu_hours"] % 10) * 0.03)
            elif scenario == "recovering":
                progress = min(1.0, 0.5 + (p["icu_hours"] % 12) * 0.04)
            else:
                progress = 0.2

            next_reading = self._generate_reading(
                scenario=scenario,
                progress=progress,
                hour_index=p["icu_hours"],
                timestamp=now,
            )
            # Smooth blend with previous value for realistic bedside telemetry
            next_reading.heartrate = round(0.65 * last.heartrate + 0.35 * next_reading.heartrate, 1)
            next_reading.sysbp = round(0.65 * last.sysbp + 0.35 * next_reading.sysbp, 1)
            next_reading.diabp = round(0.65 * last.diabp + 0.35 * next_reading.diabp, 1)
            next_reading.meanbp = compute_mean_bp(next_reading.sysbp, next_reading.diabp)
            next_reading.spo2_pulsoxy = round(0.65 * last.spo2_pulsoxy + 0.35 * next_reading.spo2_pulsoxy, 1)
            next_reading.resprate = round(0.65 * last.resprate + 0.35 * next_reading.resprate, 1)
            next_reading.tempc = round(0.75 * last.tempc + 0.25 * next_reading.tempc, 1)

            p["history"].append(next_reading)
            p["history"] = p["history"][-48:]

            pred = predict_patient_risk(next_reading, p["history"])
            p["prediction"] = pred
            p["risk_history"].append(
                {
                    "timestamp": now,
                    "hour": f"H{p['icu_hours']}",
                    "sepsis_risk": pred.sepsis_risk,
                    "cardiac_arrest_risk": pred.cardiac_arrest_risk,
                    "news2_score": float(pred.news2_score),
                }
            )
            p["risk_history"] = p["risk_history"][-48:]
            self._maybe_emit_alert(p)

        return self.list_patients()

    def list_patients(self) -> List[PatientSummary]:
        return [
            PatientSummary(
                id=p["id"],
                name=p["name"],
                age=p["age"],
                gender=p["gender"],
                bed_number=p["bed_number"],
                admission_reason=p["admission_reason"],
                scenario=p["scenario"],
                icu_hours=p["icu_hours"],
                latest_vitals=p["history"][-1],
                prediction=p["prediction"],
            )
            for p in self.patients.values()
        ]

    def get_patient(self, patient_id: str) -> PatientDetail | None:
        p = self.patients.get(patient_id)
        if not p:
            return None
        return PatientDetail(
            id=p["id"],
            name=p["name"],
            age=p["age"],
            gender=p["gender"],
            bed_number=p["bed_number"],
            admission_reason=p["admission_reason"],
            scenario=p["scenario"],
            icu_hours=p["icu_hours"],
            latest_vitals=p["history"][-1],
            prediction=p["prediction"],
            history=p["history"],
            risk_history=p["risk_history"],
        )

    def add_patient(self, payload: PatientCreate) -> PatientDetail:
        pid = f"ICU-{101 + len(self.patients)}"
        now = datetime.now(timezone.utc)
        history: List[VitalsReading] = []
        risk_history: List[Dict[str, float | str]] = []
        for h in range(8):
            ts = (now - timedelta(hours=7 - h)).isoformat()
            reading = self._generate_reading(payload.scenario, h / 7.0, h + 1, ts)
            history.append(reading)
            pred = predict_patient_risk(reading, history)
            risk_history.append(
                {
                    "timestamp": ts,
                    "hour": f"H{h + 1}",
                    "sepsis_risk": pred.sepsis_risk,
                    "cardiac_arrest_risk": pred.cardiac_arrest_risk,
                    "news2_score": float(pred.news2_score),
                }
            )
        latest_pred = predict_patient_risk(history[-1], history)
        self.patients[pid] = {
            "id": pid,
            "name": payload.name,
            "age": payload.age,
            "gender": payload.gender,
            "bed_number": payload.bed_number,
            "admission_reason": payload.admission_reason,
            "scenario": payload.scenario,
            "icu_hours": 8,
            "history": history,
            "risk_history": risk_history,
            "prediction": latest_pred,
        }
        self._maybe_emit_alert(self.patients[pid])
        return self.get_patient(pid)  # type: ignore

    def push_vitals(self, patient_id: str, reading: VitalsReading) -> PatientDetail | None:
        p = self.patients.get(patient_id)
        if not p:
            return None
        p["icu_hours"] += 1
        reading.timestamp = reading.timestamp or datetime.now(timezone.utc).isoformat()
        reading.hour_index = p["icu_hours"]
        reading.meanbp = compute_mean_bp(reading.sysbp, reading.diabp, reading.meanbp)
        p["history"].append(reading)
        p["history"] = p["history"][-48:]

        pred = predict_patient_risk(reading, p["history"])
        p["prediction"] = pred
        p["risk_history"].append(
            {
                "timestamp": reading.timestamp,
                "hour": f"H{p['icu_hours']}",
                "sepsis_risk": pred.sepsis_risk,
                "cardiac_arrest_risk": pred.cardiac_arrest_risk,
                "news2_score": float(pred.news2_score),
            }
        )
        p["risk_history"] = p["risk_history"][-48:]
        self._maybe_emit_alert(p)
        return self.get_patient(patient_id)

    def set_scenario(self, patient_id: str, scenario: ScenarioType) -> PatientDetail | None:
        p = self.patients.get(patient_id)
        if not p:
            return None
        p["scenario"] = scenario
        return self.tick_single(patient_id)

    def tick_single(self, patient_id: str) -> PatientDetail | None:
        p = self.patients.get(patient_id)
        if not p:
            return None
        now = datetime.now(timezone.utc).isoformat()
        p["icu_hours"] += 1
        reading = self._generate_reading(p["scenario"], 0.85, p["icu_hours"], now)
        p["history"].append(reading)
        p["history"] = p["history"][-48:]
        pred = predict_patient_risk(reading, p["history"])
        p["prediction"] = pred
        p["risk_history"].append(
            {
                "timestamp": now,
                "hour": f"H{p['icu_hours']}",
                "sepsis_risk": pred.sepsis_risk,
                "cardiac_arrest_risk": pred.cardiac_arrest_risk,
                "news2_score": float(pred.news2_score),
            }
        )
        self._maybe_emit_alert(p)
        return self.get_patient(patient_id)

    def acknowledge_alert(self, alert_id: str) -> AlertItem | None:
        for alert in self.alerts:
            if alert.id == alert_id:
                alert.acknowledged = True
                return alert
        return None
