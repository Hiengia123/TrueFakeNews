import { Link, NavLink, Outlet } from 'react-router-dom';

export default function App() {
  const navStyle = ({ isActive }) => ({
    color: isActive ? 'var(--color-text)' : 'var(--color-muted)',
    fontWeight: isActive ? 700 : 400,
    padding: '0.4rem 0.75rem',
    borderRadius: '0.5rem',
    background: isActive ? 'var(--color-border)' : 'transparent',
  });

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* Nav */}
      <nav
        style={{
          background: 'var(--color-surface)',
          borderBottom: '1px solid var(--color-border)',
          padding: '0.85rem 1.5rem',
          display: 'flex',
          alignItems: 'center',
          gap: '1.5rem',
        }}
      >
        <Link to="/" style={{ fontWeight: 800, fontSize: '1.1rem', color: 'var(--color-text)' }}>
          FakeNewsDetector
        </Link>
        <NavLink to="/" end style={navStyle}>Analyse</NavLink>
        <NavLink to="/dashboard" style={navStyle}>Dashboard</NavLink>
      </nav>

      {/* Page content */}
      <main style={{ flex: 1 }}>
        <Outlet />
      </main>

      {/* Footer */}
      <footer style={{ textAlign: 'center', padding: '1rem', color: 'var(--color-muted)', fontSize: '0.8rem', borderTop: '1px solid var(--color-border)' }}>
        BERT-based Fake News Detector · Powered by FastAPI + React
      </footer>
    </div>
  );
}
