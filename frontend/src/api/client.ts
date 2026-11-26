import type {
  AlertItem,
  FeatureImportanceItem,
  ModelAnalyticsResponse,
  PatientCreatePayload,
  PatientDetail,
  PatientSummary,
  PredictionResult,
  ScenarioType,
  VitalsReading,
} from '../types/icu';

const API_BASE = import.meta.env.VITE_API_URL || '';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) detail = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const icuApi = {
  getPatients: () => request<PatientSummary[]>('/api/patients'),
  getPatient: (id: string) => request<PatientDetail>(`/api/patients/${id}`),
  createPatient: (payload: PatientCreatePayload) =>
    request<PatientDetail>('/api/patients', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  pushVitals: (id: string, vitals: VitalsReading) =>
    request<PatientDetail>(`/api/patients/${id}/vitals`, {
      method: 'POST',
      body: JSON.stringify(vitals),
    }),
  simulateEvent: (id: string, scenario: ScenarioType) =>
    request<PatientDetail>(`/api/patients/${id}/simulate-event`, {
      method: 'POST',
      body: JSON.stringify({ scenario }),
    }),
  predict: (vitals: VitalsReading, history?: VitalsReading[]) =>
    request<PredictionResult>('/api/predict', {
      method: 'POST',
      body: JSON.stringify({ vitals, history }),
    }),
  getAlerts: () => request<AlertItem[]>('/api/alerts'),
  acknowledgeAlert: (id: string) =>
    request<AlertItem>(`/api/alerts/${id}/acknowledge`, { method: 'POST' }),
  getModelAnalytics: (split = 0) =>
    request<ModelAnalyticsResponse>(`/api/analytics/models?split=${split}`),
  getFeatureImportances: (importanceType = 'gain', limit = 15) =>
    request<{ importance_type: string; features: FeatureImportanceItem[] }>(
      `/api/analytics/features?importance_type=${importanceType}&limit=${limit}`,
    ),
};
