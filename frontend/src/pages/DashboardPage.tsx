import { useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import {
  AlertTriangle,
  Bell,
  CheckCircle2,
  Clock,
  Plus,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import { icuApi } from '../api/client';
import { AdmitPatientModal } from '../components/AdmitPatientModal';
import { PatientCard } from '../components/PatientCard';
import type { AlertItem, PatientCreatePayload, PatientSummary, RiskLevel } from '../types/icu';

gsap.registerPlugin(useGSAP);

interface DashboardPageProps {
  patients: PatientSummary[];
  alerts: AlertItem[];
  loading: boolean;
  error: string | null;
  onAcknowledgeAlert: (id: string) => void;
  onRefresh: () => Promise<void>;
}

export function DashboardPage({
  patients,
  alerts,
  loading,
  error,
  onAcknowledgeAlert,
  onRefresh,
}: DashboardPageProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const hasAnimated = useRef(false);
  const [filterRisk, setFilterRisk] = useState<'ALL' | RiskLevel>('ALL');
  const [admitOpen, setAdmitOpen] = useState(false);

  useGSAP(
    () => {
      if (hasAnimated.current || patients.length === 0) return;
      hasAnimated.current = true;
      gsap.from('.kpi-card', {
        y: 12,
        opacity: 0,
        duration: 0.4,
        stagger: 0.06,
        ease: 'power2.out',
        clearProps: 'transform,opacity',
      });
      gsap.from('.bed-card', {
        y: 14,
        opacity: 0,
        duration: 0.45,
        stagger: 0.05,
        ease: 'power2.out',
        clearProps: 'transform,opacity',
      });
    },
    { scope: containerRef, dependencies: [patients.length] },
  );

  const stats = useMemo(() => {
    const critical = patients.filter((p) => p.prediction.risk_level === 'CRITICAL').length;
    const warning = patients.filter((p) => p.prediction.risk_level === 'WARNING').length;
    const activeLeadTimes = patients
      .map((p) => p.prediction.lead_time_hours)
      .filter((h) => h > 0);
    const avgLead =
      activeLeadTimes.length > 0
        ? activeLeadTimes.reduce((a, b) => a + b, 0) / activeLeadTimes.length
        : 0;
    return {
      total: patients.length,
      criticalOrWarning: critical + warning,
      avgLead: avgLead.toFixed(1),
      unackAlerts: alerts.filter((a) => !a.acknowledged).length,
    };
  }, [patients, alerts]);

  const filteredPatients = useMemo(() => {
    if (filterRisk === 'ALL') return patients;
    return patients.filter((p) => p.prediction.risk_level === filterRisk);
  }, [patients, filterRisk]);

  const handleAdmit = async (payload: PatientCreatePayload) => {
    await icuApi.createPatient(payload);
    await onRefresh();
  };

  return (
    <div ref={containerRef} className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-slate-900">
            ICU Real-Time Command Center
          </h1>
          <p className="text-sm text-slate-500">
            Multi-task LSTM/GRU + Temporal Attention surveillance across all monitored beds
          </p>
        </div>
        <button
          type="button"
          onClick={() => setAdmitOpen(true)}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-teal-600 text-white text-sm font-medium hover:bg-teal-700 transition-colors cursor-pointer self-start"
        >
          <Plus className="w-4 h-4" />
          Admit ICU Bed
        </button>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-sm text-red-700 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="kpi-card bg-white rounded-xl border border-slate-200 p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 mb-1">
            <span>Monitored ICU Beds</span>
            <TrendingUp className="w-4 h-4 text-teal-600" />
          </div>
          <div className="font-mono-tabular text-2xl font-bold text-slate-900">{stats.total}</div>
          <div className="text-xs text-slate-500 mt-1">5 core bedside vitals + labs</div>
        </div>

        <div className="kpi-card bg-white rounded-xl border border-slate-200 p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 mb-1">
            <span>High-Risk Deterioration</span>
            <ShieldAlert className="w-4 h-4 text-red-600" />
          </div>
          <div className="font-mono-tabular text-2xl font-bold text-slate-900">
            {stats.criticalOrWarning}
          </div>
          <div className="text-xs text-slate-500 mt-1">Warning or Critical beds</div>
        </div>

        <div className="kpi-card bg-white rounded-xl border border-slate-200 p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 mb-1">
            <span>Avg Early Lead Time</span>
            <Clock className="w-4 h-4 text-teal-600" />
          </div>
          <div className="font-mono-tabular text-2xl font-bold text-slate-900">
            {stats.avgLead}h
          </div>
          <div className="text-xs text-slate-500 mt-1">Ahead of fixed threshold alarms</div>
        </div>

        <div className="kpi-card bg-white rounded-xl border border-slate-200 p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 mb-1">
            <span>Unacknowledged Alerts</span>
            <Bell className="w-4 h-4 text-amber-600" />
          </div>
          <div className="font-mono-tabular text-2xl font-bold text-slate-900">
            {stats.unackAlerts}
          </div>
          <div className="text-xs text-slate-500 mt-1">Active clinical notifications</div>
        </div>
      </div>

      {/* Main Split: Patient Bed Grid + Live Early Warning Alert Feed */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6 items-start">
        {/* Beds Section */}
        <div className="xl:col-span-2 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-800">Live Patient Monitors</h2>
            <div className="flex items-center gap-1 bg-white p-1 rounded-lg border border-slate-200 text-xs">
              {(['ALL', 'CRITICAL', 'WARNING', 'WATCH', 'STABLE'] as const).map((lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setFilterRisk(lvl)}
                  className={`px-2.5 py-1 rounded-md font-medium transition-colors cursor-pointer ${
                    filterRisk === lvl
                      ? 'bg-slate-900 text-white'
                      : 'text-slate-600 hover:bg-slate-100'
                  }`}
                >
                  {lvl === 'ALL' ? 'All' : lvl}
                </button>
              ))}
            </div>
          </div>

          {loading ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {[1, 2, 3, 4].map((n) => (
                <div key={n} className="h-56 rounded-xl bg-white border border-slate-200 animate-pulse" />
              ))}
            </div>
          ) : filteredPatients.length === 0 ? (
            <div className="bg-white rounded-xl border border-slate-200 p-8 text-center text-sm text-slate-500">
              No ICU beds match the selected risk filter.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {filteredPatients.map((patient) => (
                <PatientCard key={patient.id} patient={patient} />
              ))}
            </div>
          )}
        </div>

        {/* Live Early Warning Alert Feed */}
        <div className="bg-white rounded-xl border border-slate-200 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Early-Warning Alert Feed</h2>
            <span className="text-xs text-slate-500">{alerts.length} recent</span>
          </div>

          <div className="space-y-2.5 max-h-[620px] overflow-y-auto pr-1">
            {alerts.length === 0 ? (
              <p className="text-xs text-slate-500 py-6 text-center">
                No active deterioration alerts.
              </p>
            ) : (
              alerts.map((alert) => (
                <div
                  key={alert.id}
                  className={`p-3 rounded-lg border text-xs space-y-2 ${
                    alert.acknowledged
                      ? 'bg-slate-50 border-slate-200 opacity-70'
                      : alert.severity === 'CRITICAL'
                        ? 'bg-red-50/70 border-red-200'
                        : 'bg-amber-50/70 border-amber-200'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <span className="font-mono-tabular font-semibold text-slate-900">
                        {alert.bed_number}
                      </span>{' '}
                      <span className="font-medium text-slate-800">{alert.patient_name}</span>
                    </div>
                    <span
                      className={`px-1.5 py-0.5 rounded font-semibold text-[11px] ${
                        alert.severity === 'CRITICAL'
                          ? 'bg-red-100 text-red-700'
                          : 'bg-amber-100 text-amber-800'
                      }`}
                    >
                      {alert.alert_type.replace('_', ' ')}
                    </span>
                  </div>

                  <p className="text-slate-700 leading-relaxed">{alert.message}</p>

                  <div className="flex flex-wrap gap-1">
                    {alert.top_drivers.map((drv) => (
                      <span
                        key={drv}
                        className="px-1.5 py-0.5 rounded bg-white border border-slate-200 text-[11px] text-slate-600"
                      >
                        {drv}
                      </span>
                    ))}
                  </div>

                  <div className="flex items-center justify-between pt-1">
                    <Link
                      to={`/patients/${alert.patient_id}`}
                      className="text-teal-700 font-medium hover:underline"
                    >
                      Inspect attention →
                    </Link>
                    {!alert.acknowledged ? (
                      <button
                        type="button"
                        onClick={() => onAcknowledgeAlert(alert.id)}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded bg-white border border-slate-200 text-slate-700 hover:bg-slate-100 cursor-pointer"
                      >
                        <CheckCircle2 className="w-3 h-3 text-teal-600" />
                        Acknowledge
                      </button>
                    ) : (
                      <span className="text-slate-400">Acknowledged</span>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      <AdmitPatientModal
        open={admitOpen}
        onClose={() => setAdmitOpen(false)}
        onSubmit={handleAdmit}
      />
    </div>
  );
}
