import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { useLiveICU } from './hooks/useLiveICU';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { DashboardPage } from './pages/DashboardPage';
import { PatientDetailPage } from './pages/PatientDetailPage';
import { PredictPage } from './pages/PredictPage';

export function App() {
  const {
    patients,
    alerts,
    loading,
    error,
    connected,
    paused,
    setPaused,
    refresh,
    acknowledgeAlert,
  } = useLiveICU();

  const activeAlertsCount = alerts.filter((a) => !a.acknowledged).length;

  return (
    <BrowserRouter>
      <Layout
        connected={connected}
        paused={paused}
        onTogglePause={() => setPaused((p) => !p)}
        activeAlertsCount={activeAlertsCount}
        bedCount={patients.length}
      >
        <Routes>
          <Route
            path="/"
            element={
              <DashboardPage
                patients={patients}
                alerts={alerts}
                loading={loading}
                error={error}
                onAcknowledgeAlert={acknowledgeAlert}
                onRefresh={refresh}
              />
            }
          />
          <Route path="/patients/:id" element={<PatientDetailPage />} />
          <Route path="/predict" element={<PredictPage />} />
          <Route path="/analytics" element={<AnalyticsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
