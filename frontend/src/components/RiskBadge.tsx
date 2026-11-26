import type { RiskLevel } from '../types/icu';

const BADGE_STYLES: Record<RiskLevel, string> = {
  STABLE: 'bg-teal-50 text-teal-700 border-teal-200',
  WATCH: 'bg-sky-50 text-sky-700 border-sky-200',
  WARNING: 'bg-amber-50 text-amber-800 border-amber-200',
  CRITICAL: 'bg-red-50 text-red-700 border-red-200',
};

export function RiskBadge({ level }: { level: RiskLevel }) {
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded-md text-xs font-semibold border ${BADGE_STYLES[level]}`}
    >
      {level}
    </span>
  );
}

export function RiskBar({
  label,
  value,
  accent,
}: {
  label: string;
  value: number;
  accent: 'sepsis' | 'cardiac';
}) {
  const barColor =
    value >= 75
      ? 'bg-red-600'
      : value >= 50
        ? 'bg-amber-500'
        : accent === 'sepsis'
          ? 'bg-teal-600'
          : 'bg-indigo-600';

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="text-slate-600 font-medium">{label}</span>
        <span className="font-mono-tabular font-semibold text-slate-900">{value.toFixed(1)}%</span>
      </div>
      <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-500 ${barColor}`}
          style={{ width: `${Math.min(100, Math.max(0, value))}%` }}
        />
      </div>
    </div>
  );
}
