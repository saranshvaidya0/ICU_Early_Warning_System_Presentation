export type RiskLevel = 'STABLE' | 'WATCH' | 'WARNING' | 'CRITICAL';
export type ScenarioType = 'stable' | 'septic_shock' | 'cardiac_arrest' | 'recovering';

export interface VitalsReading {
  timestamp?: string;
  hour_index?: number;
  heartrate: number;
  sysbp: number;
  diabp: number;
  meanbp?: number;
  spo2_pulsoxy: number;
  resprate: number;
  tempc: number;
  lactate?: number;
  wbc?: number;
  creatinine?: number;
  bilirubin?: number;
  platelet?: number;
  fio2?: number;
}

export interface AttentionOutput {
  temporal_weights: number[];
  hour_labels: string[];
  vital_weights: Record<string, number>;
  top_drivers: string[];
}

export interface PredictionResult {
  sepsis_risk: number;
  cardiac_arrest_risk: number;
  combined_risk: number;
  risk_level: RiskLevel;
  lead_time_hours: number;
  news2_score: number;
  sofa_score: number;
  threshold_alarm_triggered: boolean;
  predictive_alarm_triggered: boolean;
  attention: AttentionOutput;
  clinical_summary: string;
}

export interface PatientSummary {
  id: string;
  name: string;
  age: number;
  gender: string;
  bed_number: string;
  admission_reason: string;
  scenario: ScenarioType;
  icu_hours: number;
  latest_vitals: VitalsReading;
  prediction: PredictionResult;
}

export interface RiskHistoryPoint {
  timestamp: string;
  hour: string;
  sepsis_risk: number;
  cardiac_arrest_risk: number;
  news2_score: number;
}

export interface PatientDetail extends PatientSummary {
  history: VitalsReading[];
  risk_history: RiskHistoryPoint[];
}

export interface AlertItem {
  id: string;
  patient_id: string;
  patient_name: string;
  bed_number: string;
  timestamp: string;
  alert_type: 'SEPTIC_SHOCK' | 'CARDIAC_ARREST' | 'MULTI_ORGAN_WATCH';
  severity: 'WARNING' | 'CRITICAL';
  sepsis_risk: number;
  cardiac_arrest_risk: number;
  lead_time_hours: number;
  message: string;
  top_drivers: string[];
  acknowledged: boolean;
}

export interface PatientCreatePayload {
  name: string;
  age: number;
  gender: 'M' | 'F' | 'Other';
  bed_number: string;
  admission_reason: string;
  scenario: ScenarioType;
}

export interface ModelAnalyticsResponse {
  split: number;
  available_splits: number[];
  horizon_comparison: Array<Record<string, number | string | null>>;
  summary_models: Array<{
    name: string;
    family: string;
    auroc_0h: number;
    auprc_0h: number;
    auroc_4h: number;
    sensitivity: number;
    specificity: number;
    avg_lead_time_h: number;
  }>;
  confusion_matrices: Record<string, { tp: number; fp: number; fn: number; tn: number }>;
  best_hyperparameters: Array<Record<string, string | number>>;
}

export interface FeatureImportanceItem {
  feature: string;
  importance_type: string;
  score: number;
  normalized: number;
}
