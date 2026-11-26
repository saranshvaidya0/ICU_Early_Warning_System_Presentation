import type { ReactNode } from 'react';
import { NavLink } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  HeartPulse,
  Pause,
  Play,
  Sliders,
  Wifi,
  WifiOff,
} from 'lucide-react';

interface LayoutProps {
  children: ReactNode;
  connected: boolean;
  paused: boolean;
  onTogglePause: () => void;
  activeAlertsCount: number;
  bedCount: number;
}

const navItems = [
  { to: '/', label: 'ICU Command', icon: Activity },
  { to: '/predict', label: 'Risk Predictor', icon: Sliders },
  { to: '/analytics', label: 'Model Benchmarks', icon: BarChart3 },
];

export function Layout({
  children,
  connected,
  paused,
  onTogglePause,
  activeAlertsCount,
  bedCount,
}: LayoutProps) {
  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-[#F4F6F9] text-slate-900">
      {/* Left Navigation Rail */}
      <aside className="lg:w-60 lg:shrink-0 bg-white border-b lg:border-b-0 lg:border-r border-slate-200 flex flex-col justify-between">
        <div>
          <div className="px-5 py-4 border-b border-slate-200 flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-teal-600 text-white flex items-center justify-center shrink-0">
              <HeartPulse className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-slate-900">
                VitalsGuard ICU
              </div>
              <div className="text-xs text-slate-500">Early Warning Predictor</div>
            </div>
          </div>

          <nav className="p-3 flex lg:flex-col gap-1 overflow-x-auto">
            {navItems.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition-colors whitespace-nowrap ${
                    isActive
                      ? 'bg-teal-50 text-teal-800 border border-teal-200/70'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                  }`
                }
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>

        <div className="hidden lg:block p-4 border-t border-slate-200 text-xs text-slate-500 space-y-2">
          <div className="flex items-center justify-between">
            <span>Architecture</span>
            <span className="font-medium text-slate-700">LSTM/GRU + Attn</span>
          </div>
          <div className="flex items-center justify-between">
            <span>Cohort Standard</span>
            <span className="font-medium text-slate-700">MIMIC-III / Sepsis-3</span>
          </div>
          <div className="flex items-center justify-between">
            <span>Monitored Beds</span>
            <span className="font-mono-tabular font-semibold text-slate-800">{bedCount}</span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Clinical Telemetry Bar */}
        <header className="bg-white border-b border-slate-200 px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium ${
                connected
                  ? 'bg-teal-50 text-teal-700 border border-teal-200'
                  : 'bg-amber-50 text-amber-700 border border-amber-200'
              }`}
            >
              {connected ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
              {connected ? 'Live Telemetry Stream' : 'Reconnecting Stream…'}
            </span>
            {activeAlertsCount > 0 && (
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-red-50 text-red-700 border border-red-200">
                <span className="w-2 h-2 rounded-full bg-red-600 animate-pulse" />
                {activeAlertsCount} Active Early {activeAlertsCount === 1 ? 'Warning' : 'Warnings'}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onTogglePause}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-slate-200 bg-white hover:bg-slate-50 text-slate-700 transition-colors cursor-pointer"
            >
              {paused ? <Play className="w-3.5 h-3.5 text-teal-600" /> : <Pause className="w-3.5 h-3.5" />}
              {paused ? 'Resume Stream' : 'Pause Stream'}
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 max-w-[1440px] w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}
