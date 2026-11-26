import { useState, type FormEvent } from 'react';
import { Activity, AlertTriangle, CheckCircle2 } from 'lucide-react';
import { icuApi } from '../api/client';
import { RiskBadge, RiskBar } from '../components/RiskBadge';
import type { PredictionResult, VitalsReading } from '../types/icu';

const PRESETS: Record<string, { label: string; vitals: VitalsReading }> = {
  stable: {
    label: 'Stable Baseline',
    vitals: {
      heartrate: 76,
      sysbp: 122,
      diabp: 76,
      spo2_pulsoxy: 98,
      resprate: 15,
      tempc: 36.8,
      lactate: 1.0,
      wbc: 7.8,
      creatinine: 0.9,
      bilirubin: 0.7,
      platelet: 240,
    },
  },
  early_sepsis: {
    label: 'Early Septic Shock',
    vitals: {
      heartrate: 114,
      sysbp: 92,
      diabp: 56,
      spo2_pulsoxy: 93,
      resprate: 24,
      tempc: 38.7,
      lactate: 3.1,
      wbc: 16.4,
      creatinine: 1.6,
      bilirubin: 1.4,
      platelet: 135,
    },
  },
  cardiac_risk: {
    label: 'Acute Cardiac Risk',
    vitals: {
      heartrate: 132,
      sysbp: 84,
      diabp: 52,
      spo2_pulsoxy: 88,
      resprate: 28,
      tempc: 36.2,
      lactate: 3.6,
      wbc: 11.2,
      creatinine: 1.4,
      bilirubin: 0.9,
      platelet: 185,
    },
  },
};

export function PredictPage() {
  const [form, setForm] = useState<VitalsReading>(PRESETS.early_sepsis.vitals);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const updateField = (key: keyof VitalsReading, value: number) => {
    setForm((prev) => ({ ...prev, [key]: value }));
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const pred = await icuApi.predict(form);
      setResult(pred);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction request failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold tracking-tight text-slate-900">
          Clinical Risk Predictor & Simulator
        </h1>
        <p className="text-sm text-slate-500">
          Enter patient vitals and laboratory biomarkers to run real-time multi-task risk inference
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6 items-start">
        {/* Input Form */}
        <form
          onSubmit={handleSubmit}
          className="lg:col-span-3 bg-white rounded-xl border border-slate-200 p-5 space-y-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
            <span className="text-sm font-semibold text-slate-900">Bedside Vitals & Labs</span>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(PRESETS).map(([k, preset]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setForm(preset.vitals)}
                  className="px-2.5 py-1 rounded-md text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 cursor-pointer"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          {error && (
            <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-700 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div>
            <h3 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">
              5 Core Continuous Vitals
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-sm">
              {[
                { key: 'heartrate', label: 'Heart Rate (bpm)', min: 20, max: 260, step: 1 },
                { key: 'sysbp', label: 'Systolic BP (mmHg)', min: 40, max: 260, step: 1 },
                { key: 'diabp', label: 'Diastolic BP (mmHg)', min: 20, max: 180, step: 1 },
                { key: 'spo2_pulsoxy', label: 'SpO2 (%)', min: 40, max: 100, step: 0.5 },
                { key: 'resprate', label: 'Respiratory Rate (/min)', min: 4, max: 70, step: 1 },
                { key: 'tempc', label: 'Temperature (°C)', min: 30, max: 43, step: 0.1 },
              ].map((field) => (
                <label key={field.key} className="block">
                  <span className="block text-xs font-medium text-slate-700 mb-1">
                    {field.label}
                  </span>
                  <input
                    type="number"
                    min={field.min}
                    max={field.max}
                    step={field.step}
                    required
                    value={form[field.key as keyof VitalsReading] ?? ''}
                    onChange={(e) =>
                      updateField(field.key as keyof VitalsReading, Number(e.target.value))
                    }
                    className="w-full font-mono-tabular px-3 py-2 rounded-lg border border-slate-200 focus:outline-none focus:border-teal-500"
                  />
                </label>
              ))}
            </div>
          </div>

          <div>
            <h3 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">
              Laboratory Biomarkers (Sepsis-3 SOFA)
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-sm">
              {[
                { key: 'lactate', label: 'Lactate (mmol/L)', min: 0.2, max: 25, step: 0.1 },
                { key: 'wbc', label: 'WBC (10⁹/L)', min: 0.5, max: 80, step: 0.1 },
                { key: 'creatinine', label: 'Creatinine (mg/dL)', min: 0.1, max: 15, step: 0.1 },
                { key: 'bilirubin', label: 'Bilirubin (mg/dL)', min: 0.1, max: 30, step: 0.1 },
                { key: 'platelet', label: 'Platelets (10⁹/L)', min: 5, max: 1000, step: 1 },
              ].map((field) => (
                <label key={field.key} className="block">
                  <span className="block text-xs font-medium text-slate-700 mb-1">
                    {field.label}
                  </span>
                  <input
                    type="number"
                    min={field.min}
                    max={field.max}
                    step={field.step}
                    value={form[field.key as keyof VitalsReading] ?? ''}
                    onChange={(e) =>
                      updateField(field.key as keyof VitalsReading, Number(e.target.value))
                    }
                    className="w-full font-mono-tabular px-3 py-2 rounded-lg border border-slate-200 focus:outline-none focus:border-teal-500"
                  />
                </label>
              ))}
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-teal-600 text-white text-sm font-medium hover:bg-teal-700 disabled:opacity-50 cursor-pointer"
          >
            <Activity className="w-4 h-4" />
            {loading ? 'Running Inference…' : 'Predict Deterioration Risk'}
          </button>
        </form>

        {/* Prediction Output Card */}
        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-5 space-y-4">
          <h2 className="text-sm font-semibold text-slate-900">Inference Output</h2>

          {!result ? (
            <div className="py-12 text-center text-sm text-slate-500">
              Adjust vitals or pick a clinical preset, then click{' '}
              <strong className="text-slate-700">Predict Deterioration Risk</strong>.
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center justify-between p-3 rounded-lg bg-slate-50 border border-slate-100">
                <div>
                  <div className="text-xs text-slate-500">Overall Risk Classification</div>
                  <div className="font-mono-tabular text-2xl font-bold text-slate-900">
                    {result.combined_risk}%
                  </div>
                </div>
                <RiskBadge level={result.risk_level} />
              </div>

              <div className="space-y-3">
                <RiskBar
                  label="Septic Shock Risk"
                  value={result.sepsis_risk}
                  accent="sepsis"
                />
                <RiskBar
                  label="Cardiac Arrest Risk"
                  value={result.cardiac_arrest_risk}
                  accent="cardiac"
                />
              </div>

              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-[11px] text-slate-500">NEWS2</div>
                  <div className="font-mono-tabular text-base font-bold text-slate-900">
                    {result.news2_score}
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-[11px] text-slate-500">SOFA</div>
                  <div className="font-mono-tabular text-base font-bold text-slate-900">
                    {result.sofa_score}
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-teal-50 border border-teal-100">
                  <div className="text-[11px] text-teal-700">Lead Time</div>
                  <div className="font-mono-tabular text-base font-bold text-teal-800">
                    +{result.lead_time_hours}h
                  </div>
                </div>
              </div>

              <div className="p-3 rounded-lg bg-slate-50 border border-slate-100 text-xs text-slate-700 flex items-start gap-2">
                <CheckCircle2 className="w-4 h-4 text-teal-600 shrink-0 mt-0.5" />
                <span>{result.clinical_summary}</span>
              </div>

              <div>
                <div className="text-xs font-semibold text-slate-700 mb-2">
                  Top Attention Drivers
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {result.attention.top_drivers.map((d) => (
                    <span
                      key={d}
                      className="px-2 py-1 rounded-md bg-slate-100 text-xs font-medium text-slate-700"
                    >
                      {d}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
