import { Link } from 'react-router-dom';
import { Clock, ChevronRight } from 'lucide-react';
import type { PatientSummary } from '../types/icu';
import { RiskBadge, RiskBar } from './RiskBadge';

export function PatientCard({ patient }: { patient: PatientSummary }) {
  const { latest_vitals: v, prediction: p } = patient;
  const isCritical = p.risk_level === 'CRITICAL';
  const isWarning = p.risk_level === 'WARNING';

  const borderClass = isCritical
    ? 'border-red-300 ring-1 ring-red-100'
    : isWarning
      ? 'border-amber-300'
      : 'border-slate-200';

  return (
    <Link
      to={`/patients/${patient.id}`}
      className={`bed-card block bg-white rounded-xl border ${borderClass} p-4 hover:border-teal-400 transition-colors`}
    >
      <div className="flex items-start justify-between gap-2 mb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono-tabular text-xs font-semibold px-1.5 py-0.5 rounded bg-slate-100 text-slate-700">
              {patient.bed_number}
            </span>
            <h3 className="text-sm font-semibold text-slate-900">{patient.name}</h3>
          </div>
          <p className="text-xs text-slate-500 mt-0.5 line-clamp-1">
            {patient.age}y {patient.gender} · {patient.admission_reason}
          </p>
        </div>
        <RiskBadge level={p.risk_level} />
      </div>

      {/* 5 Core Bedside Vitals */}
      <div className="grid grid-cols-5 gap-1.5 py-2.5 px-2 rounded-lg bg-slate-50 border border-slate-100 mb-3 text-center">
        <div>
          <div className="text-[11px] text-slate-500">HR</div>
          <div
            className={`font-mono-tabular text-sm font-semibold ${
              v.heartrate > 110 || v.heartrate < 50 ? 'text-red-600' : 'text-slate-900'
            }`}
          >
            {Math.round(v.heartrate)}
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-500">BP</div>
          <div
            className={`font-mono-tabular text-sm font-semibold ${
              v.sysbp < 95 ? 'text-red-600' : 'text-slate-900'
            }`}
          >
            {Math.round(v.sysbp)}/{Math.round(v.diabp)}
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-500">SpO2</div>
          <div
            className={`font-mono-tabular text-sm font-semibold ${
              v.spo2_pulsoxy < 93 ? 'text-red-600' : 'text-slate-900'
            }`}
          >
            {v.spo2_pulsoxy.toFixed(0)}%
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-500">RR</div>
          <div
            className={`font-mono-tabular text-sm font-semibold ${
              v.resprate > 22 ? 'text-amber-700' : 'text-slate-900'
            }`}
          >
            {Math.round(v.resprate)}
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-500">Temp</div>
          <div
            className={`font-mono-tabular text-sm font-semibold ${
              v.tempc >= 38.2 || v.tempc <= 35.8 ? 'text-amber-700' : 'text-slate-900'
            }`}
          >
            {v.tempc.toFixed(1)}°
          </div>
        </div>
      </div>

      {/* Multi-Task Risk Forecasts */}
      <div className="space-y-2 mb-3">
        <RiskBar label="Septic Shock Risk" value={p.sepsis_risk} accent="sepsis" />
        <RiskBar label="Cardiac Arrest Risk" value={p.cardiac_arrest_risk} accent="cardiac" />
      </div>

      {/* Footer: NEWS2/SOFA vs Predictive Lead Time */}
      <div className="pt-2.5 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
        <div className="flex items-center gap-3">
          <span>
            NEWS2: <strong className="font-mono-tabular text-slate-800">{p.news2_score}</strong>
          </span>
          <span>
            SOFA: <strong className="font-mono-tabular text-slate-800">{p.sofa_score}</strong>
          </span>
        </div>
        <div className="flex items-center gap-1 text-teal-700 font-medium">
          {p.lead_time_hours > 0 && (
            <>
              <Clock className="w-3.5 h-3.5" />
              <span>+{p.lead_time_hours}h lead</span>
            </>
          )}
          <ChevronRight className="w-4 h-4 text-slate-400" />
        </div>
      </div>
    </Link>
  );
}
