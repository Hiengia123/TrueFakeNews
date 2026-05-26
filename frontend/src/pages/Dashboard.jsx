import { useEffect, useState } from 'react';
import { Doughnut } from 'react-chartjs-2';
import { Chart as ChartJS, ArcElement, Tooltip, Legend } from 'chart.js';
import { fetchStats } from '../services/api';

ChartJS.register(ArcElement, Tooltip, Legend);

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchStats()
      .then(setStats)
      .catch(() => setError('Failed to load stats. Is the backend running?'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="container" style={{ paddingTop: '3rem' }}><div className="spinner" /></div>;
  if (error) return (
    <div className="container" style={{ paddingTop: '3rem' }}>
      <div className="card" style={{ borderColor: 'var(--color-fake)', color: 'var(--color-fake)' }}>{error}</div>
    </div>
  );

  const chartData = {
    labels: ['Fake', 'True'],
    datasets: [{
      data: [stats.fake_count, stats.true_count],
      backgroundColor: ['rgba(229,62,62,0.8)', 'rgba(56,161,105,0.8)'],
      borderColor: ['#e53e3e', '#38a169'],
      borderWidth: 2,
    }],
  };

  return (
    <div className="container" style={{ paddingTop: '3rem', paddingBottom: '3rem' }}>
      <h1 style={{ fontSize: '2rem', fontWeight: 800, marginBottom: '2rem' }}>Dashboard</h1>

      {/* Stat cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '1rem', marginBottom: '2rem' }}>
        <StatCard label="Total Predictions" value={stats.total_predictions} />
        <StatCard label="Fake" value={stats.fake_count} color="var(--color-fake)" />
        <StatCard label="True" value={stats.true_count} color="var(--color-true)" />
        <StatCard label="Fake Ratio" value={`${(stats.fake_ratio * 100).toFixed(1)}%`} color="var(--color-fake)" />
        <StatCard label="Model v1 Uses" value={stats.model_v1_count ?? 0} />
        <StatCard label="Model v2 Uses" value={stats.model_v2_count ?? 0} />
      </div>

      {/* Donut chart */}
      {stats.total_predictions > 0 && (
        <div className="card" style={{ maxWidth: '360px', margin: '0 auto' }}>
          <h2 style={{ textAlign: 'center', marginBottom: '1rem', fontSize: '1.1rem' }}>Prediction Distribution</h2>
          <Doughnut
            data={chartData}
            options={{
              cutout: '65%',
              plugins: {
                legend: { position: 'bottom', labels: { color: '#e2e8f0' } },
              },
            }}
          />
        </div>
      )}
    </div>
  );
}

function StatCard({ label, value, color }) {
  return (
    <div className="card" style={{ textAlign: 'center' }}>
      <p style={{ color: 'var(--color-muted)', fontSize: '0.8rem', marginBottom: '0.4rem', textTransform: 'uppercase', letterSpacing: '0.08em' }}>{label}</p>
      <p style={{ fontSize: '2rem', fontWeight: 800, color: color || 'var(--color-text)' }}>{value}</p>
    </div>
  );
}
