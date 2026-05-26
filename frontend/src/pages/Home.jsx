import { useState } from 'react';
import { usePrediction } from '../hooks/usePrediction';
import ResultCard from '../components/ResultCard';
import ConfidenceChart from '../components/ConfidenceChart';

export default function Home() {
  const [text, setText] = useState('');
  const [modelVersion, setModelVersion] = useState('v1');
  const { result, isLoading, error, analyze } = usePrediction();

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = text.trim();
    if (trimmed.length < 5) return;
    analyze(trimmed, modelVersion);
  };

  return (
    <div className="container" style={{ paddingTop: '3rem', paddingBottom: '3rem' }}>
      {/* Header */}
      <div style={{ textAlign: 'center', marginBottom: '2.5rem' }}>
        <h1 style={{ fontSize: '2.25rem', fontWeight: 800, letterSpacing: '-0.02em' }}>
          Fake News Detector
        </h1>
        <p style={{ color: 'var(--color-muted)', marginTop: '0.5rem' }}>
          Powered by BERT — paste a news headline or article and let AI analyse it.
        </p>
      </div>

      {/* Input form */}
      <div className="card">
        <form onSubmit={handleSubmit}>
          <label htmlFor="news-input" style={{ display: 'block', marginBottom: '0.5rem', fontWeight: 600 }}>
            News Text
          </label>
          <textarea
            id="news-input"
            rows={5}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste a news headline or article here…"
            style={{
              width: '100%',
              background: 'var(--color-bg)',
              border: '1px solid var(--color-border)',
              borderRadius: 'var(--radius)',
              color: 'var(--color-text)',
              padding: '0.75rem 1rem',
              fontSize: '1rem',
              resize: 'vertical',
              outline: 'none',
            }}
          />
          <div style={{ marginTop: '1rem', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
              <label style={{ fontSize: '0.875rem', color: 'var(--color-muted)', fontWeight: 500 }}>Model:</label>
              <select
                value={modelVersion}
                onChange={(e) => setModelVersion(e.target.value)}
                style={{
                  background: 'var(--color-bg)',
                  border: '1px solid var(--color-border)',
                  color: 'var(--color-text)',
                  borderRadius: 'var(--radius)',
                  padding: '0.35rem 0.75rem',
                  fontSize: '0.875rem',
                  cursor: 'pointer',
                }}
              >
                <option value="v1">v1 — Baseline</option>
                <option value="v2">v2 — Improved</option>
              </select>
            </div>
            <button
              type="submit"
              className="btn-primary"
              disabled={isLoading || text.trim().length < 5}
            >
              {isLoading ? 'Analysing…' : 'Analyse'}
            </button>
          </div>
        </form>
      </div>

      {/* Loading */}
      {isLoading && <div className="spinner" />}

      {/* Error */}
      {error && (
        <div
          className="card"
          style={{ marginTop: '1.5rem', borderColor: 'var(--color-fake)', color: 'var(--color-fake)' }}
        >
          {error}
        </div>
      )}

      {/* Result */}
      {result && !isLoading && (
        <>
          <ResultCard
            prediction={result.prediction}
            confidence={result.confidence}
            modelVersion={result.model_version}
          />
          <ConfidenceChart prediction={result.prediction} confidence={result.confidence} />
        </>
      )}
    </div>
  );
}
