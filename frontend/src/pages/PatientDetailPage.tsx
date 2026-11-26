import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowLeft, Brain, Clock, Zap } from 'lucide-react';
import { icuApi } from '../api/client';
import { RiskBadge, RiskBar } from '../components/RiskBadge';
import type { PatientDetail, ScenarioType } from '../types/icu';

gsap.registerPlugin(useGSAP);

export function PatientDetailPage() {
  const { id } = useParams<{ id: string }>();
  const [patient, setPatient] = useState<PatientDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [simulating, setSimulating] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const fetchDetail = useCallback(async () => {
    if (!id) return;
    try {
      const data = await icuApi.getPatient(id);
      setPatient(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load patient telemetry');
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    fetchDetail();
    const timer = window.setInterval(fetchDetail, 3000);
    return () => window.clearInterval(timer);
  }, [fetchDetail]);

  useGSAP(
    () => {
      if (!patient) return;
      gsap.from('.detail-panel', {
        y: 10,
        opacity: 0,
        duration: 0.35,
        stagger: 0.05,
        ease: 'power2.out',
        clearProps: 'transform,opacity',
      });
    },
    { scope: containerRef, dependencies: [id] },
  );

  const handleSimulate = async (scenario: ScenarioType) => {
    if (!id) return;
    setSimulating(true);
    try {
      const updated = await icuApi.simulateEvent(id, scenario);
      setPatient(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update scenario');
    } finally {
      setSimulating(false);
    }
  };

  if (loading) {
    return <div className="h-96 rounded-xl bg-white border border-slate-200 animate-pulse" />;
  }

  if (error || !patient) {
    return (
      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-3">
        <p className="text-sm text-red-600">{error || 'Patient not found'}</p>
        <Link to="/" className="text-sm text-teal-700 font-medium hover:underline">
          ← Back to ICU Command
        </Link>
      </div>
    );
  }

  const { prediction: pred, latest_vitals: v } = patient;

  const vitalsChartData = patient.history.slice(-16).map((h, idx) => ({
    hour: `H${h.hour_index ?? idx + 1}`,
    HR: h.heartrate,
    MAP: h.meanbp ?? Math.round((h.sysbp + 2 * h.diabp) / 3),
    SpO2: h.spo2_pulsoxy,
    RR: h.resprate,
    Temp: h.tempc,
  }));

  const attentionData = pred.attention.hour_labels.map((label, i) => ({
    hour: label,
    weight: Number(((pred.attention.temporal_weights[i] || 0) * 100).toFixed(1)),
  }));

  const vitalAttributionData = Object.entries(pred.attention.vital_weights).map(
    ([vital, weight]) => ({
      vital,
      contribution: Number((weight * 100).toFixed(1)),
    }),
  );

  return (
    <div ref={containerRef} className="space-y-6">
      {/* Breadcrumb + Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="space-y-1">
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-slate-900"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to ICU Command
          </Link>
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="font-mono-tabular text-xs font-semibold px-2 py-0.5 rounded bg-slate-200 text-slate-800">
              {patient.bed_number}
            </span>
            <h1 className="text-xl font-bold text-slate-900">{patient.name}</h1>
            <RiskBadge level={pred.risk_level} />
          </div>
          <p className="text-sm text-slate-500">
            {patient.age}y {patient.gender} · ICU Hour {patient.icu_hours} · {patient.admission_reason}
          </p>
        </div>

        {/* Live Clinical Scenario Controls (for Demo / Viva) */}
        <div className="flex flex-wrap items-center gap-2 bg-white p-2 rounded-xl border border-slate-200">
          <span className="text-xs font-medium text-slate-500 px-1.5 flex items-center gap-1">
            <Zap className="w-3.5 h-3.5 text-amber-500" />
            Simulate Trajectory:
          </span>
          {(
            [
              { key: 'septic_shock', label: 'Septic Shock' },
              { key: 'cardiac_arrest', label: 'Cardiac Arrest' },
              { key: 'recovering', label: 'Recovering' },
              { key: 'stable', label: 'Stabilize' },
            ] as const
          ).map((item) => (
            <button
              key={item.key}
              type="button"
              disabled={simulating}
              onClick={() => handleSimulate(item.key)}
              className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                patient.scenario === item.key
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Risk Summary + Fig 3.1 Lead-Time Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="detail-panel bg-white rounded-xl border border-slate-200 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Multi-Task Risk Forecast</h2>
            <span className="text-xs text-slate-500">LSTM/GRU + Attn</span>
          </div>
          <RiskBar label="Septic Shock Probability" value={pred.sepsis_risk} accent="sepsis" />
          <RiskBar
            label="Cardiac Arrest Probability"
            value={pred.cardiac_arrest_risk}
            accent="cardiac"
          />
          <p className="text-xs text-slate-600 bg-slate-50 p-2.5 rounded-lg border border-slate-100">
            {pred.clinical_summary}
          </p>
        </div>

        {/* Fig 3.1 Lead Time Comparison */}
        <div className="detail-panel lg:col-span-2 bg-white rounded-xl border border-slate-200 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
              <Clock className="w-4 h-4 text-teal-600" />
              Predictive Early Warning vs. Reactive Threshold Alarm
            </h2>
            <span className="text-xs font-mono-tabular font-semibold text-teal-700">
              {pred.lead_time_hours > 0 ? `+${pred.lead_time_hours}h Lead Time` : 'Baseline'}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-lg border border-slate-200 bg-slate-50">
              <div className="font-semibold text-slate-800 mb-1">
                Reactive Threshold (NEWS2 / Fixed Cutoffs)
              </div>
              <div className="flex items-center justify-between text-slate-600">
                <span>NEWS2 Score: {pred.news2_score}</span>
                <span
                  className={`font-semibold ${
                    pred.threshold_alarm_triggered ? 'text-red-600' : 'text-slate-500'
                  }`}
                >
                  {pred.threshold_alarm_triggered ? 'ALARM FIRED (Late)' : 'No Threshold Breach'}
                </span>
              </div>
            </div>

            <div className="p-3 rounded-lg border border-teal-200 bg-teal-50/50">
              <div className="font-semibold text-teal-900 mb-1">
                Predictive Early Warning (Joint Multi-Vital)
              </div>
              <div className="flex items-center justify-between text-teal-800">
                <span>SOFA Proxy: {pred.sofa_score}</span>
                <span className="font-semibold">
                  {pred.predictive_alarm_triggered
                    ? `FLAGGED (${pred.combined_risk}% Risk)`
                    : 'Monitoring'}
                </span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 pt-1 text-center">
            {[
              { label: 'HR', val: `${Math.round(v.heartrate)} bpm` },
              { label: 'MAP', val: `${Math.round(v.meanbp ?? 0)} mmHg` },
              { label: 'SpO2', val: `${v.spo2_pulsoxy.toFixed(1)}%` },
              { label: 'RR', val: `${Math.round(v.resprate)} /m` },
              { label: 'Temp', val: `${v.tempc.toFixed(1)} °C` },
              { label: 'Lactate', val: `${(v.lactate ?? 1.2).toFixed(1)} mmol/L` },
            ].map((item) => (
              <div key={item.label} className="p-2 rounded-lg bg-slate-50 border border-slate-100">
                <div className="text-[11px] text-slate-500">{item.label}</div>
                <div className="font-mono-tabular text-xs font-semibold text-slate-900">
                  {item.val}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Synchronized Vitals & Risk Trajectory Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="detail-panel bg-white rounded-xl border border-slate-200 p-4">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">
            Longitudinal Bedside Vitals (HR, MAP, SpO2, RR)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={vitalsChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="hour" tick={{ fontSize: 11 }} stroke="#64748B" />
                <YAxis tick={{ fontSize: 11 }} stroke="#64748B" />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="HR" stroke="#DC2626" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="MAP" stroke="#0D9488" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="SpO2" stroke="#2563EB" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="RR" stroke="#D97706" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="detail-panel bg-white rounded-xl border border-slate-200 p-4">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">
            Predicted Deterioration Trajectory (%)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={patient.risk_history.slice(-16)}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="hour" tick={{ fontSize: 11 }} stroke="#64748B" />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} stroke="#64748B" />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Area
                  type="monotone"
                  dataKey="sepsis_risk"
                  name="Septic Shock %"
                  stroke="#0D9488"
                  fill="#0D9488"
                  fillOpacity={0.18}
                  strokeWidth={2}
                />
                <Area
                  type="monotone"
                  dataKey="cardiac_arrest_risk"
                  name="Cardiac Arrest %"
                  stroke="#4F46E5"
                  fill="#4F46E5"
                  fillOpacity={0.14}
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Temporal Attention & Vital Attribution Interpretability */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="detail-panel bg-white rounded-xl border border-slate-200 p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
              <Brain className="w-4 h-4 text-teal-600" />
              Temporal Attention Weights (Time-Step Focus)
            </h3>
            <span className="text-xs text-slate-500">Softmax % across recent hours</span>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={attentionData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="hour" tick={{ fontSize: 11 }} stroke="#64748B" />
                <YAxis tick={{ fontSize: 11 }} stroke="#64748B" />
                <Tooltip />
                <Bar dataKey="weight" name="Attention Weight (%)" fill="#0D9488" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="detail-panel bg-white rounded-xl border border-slate-200 p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">
              Vital-Level Risk Attribution
            </h3>
            <span className="text-xs text-slate-500">Contribution to current score</span>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={vitalAttributionData} layout="vertical" margin={{ left: 30 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" tick={{ fontSize: 11 }} stroke="#64748B" />
                <YAxis type="category" dataKey="vital" tick={{ fontSize: 11 }} width={120} stroke="#64748B" />
                <Tooltip />
                <Bar dataKey="contribution" name="Attribution (%)" fill="#4F46E5" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
