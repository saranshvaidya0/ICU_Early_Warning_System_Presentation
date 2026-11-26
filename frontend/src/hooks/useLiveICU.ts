import { useCallback, useEffect, useRef, useState } from 'react';
import { icuApi } from '../api/client';
import type { AlertItem, PatientSummary } from '../types/icu';

export function useLiveICU() {
  const [patients, setPatients] = useState<PatientSummary[]>([]);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const [paused, setPaused] = useState(false);
  const pausedRef = useRef(paused);
  pausedRef.current = paused;

  const refresh = useCallback(async () => {
    try {
      const [pts, alts] = await Promise.all([icuApi.getPatients(), icuApi.getAlerts()]);
      setPatients(pts);
      setAlerts(alts);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach ICU backend API');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = import.meta.env.VITE_WS_URL || `${proto}//${window.location.host}/ws/vitals`;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | undefined;
    let unmounted = false;

    const connect = () => {
      if (unmounted) return;
      ws = new WebSocket(wsUrl);
      ws.onopen = () => {
        if (!unmounted) {
          setConnected(true);
          setError(null);
        }
      };
      ws.onmessage = (event) => {
        if (unmounted || pausedRef.current) return;
        try {
          const data = JSON.parse(event.data) as {
            patients?: PatientSummary[];
            alerts?: AlertItem[];
          };
          if (data.patients) setPatients(data.patients);
          if (data.alerts) setAlerts(data.alerts);
          setLoading(false);
        } catch {
          // ignore malformed frames
        }
      };
      ws.onclose = () => {
        if (unmounted) return;
        setConnected(false);
        reconnectTimer = window.setTimeout(connect, 3000);
      };
      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();
    return () => {
      unmounted = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  const acknowledgeAlert = useCallback(async (alertId: string) => {
    try {
      const updated = await icuApi.acknowledgeAlert(alertId);
      setAlerts((prev) => prev.map((a) => (a.id === alertId ? updated : a)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to acknowledge alert');
    }
  }, []);

  return {
    patients,
    alerts,
    loading,
    error,
    connected,
    paused,
    setPaused,
    refresh,
    acknowledgeAlert,
  };
}
