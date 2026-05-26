/**
 * ResultCard — displays the prediction verdict and confidence badge.
 *
 * Props:
 *   prediction  {string}  "Fake" | "True"
 *   confidence  {number}  0–1
 */
export default function ResultCard({ prediction, confidence, modelVersion }) {
  const isFake = prediction === 'Fake';
  const badgeClass = isFake ? 'badge badge-fake' : 'badge badge-true';
  const borderColor = isFake ? 'var(--color-fake)' : 'var(--color-true)';
  const percent = (confidence * 100).toFixed(1);

  return (
    <div className="card" style={{ borderColor, marginTop: '1.5rem' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '0.75rem', flexWrap: 'wrap' }}>
        <span className={badgeClass}>{prediction}</span>
        <span style={{ color: 'var(--color-muted)', fontSize: '0.9rem' }}>
          {percent}% confidence
        </span>
        {modelVersion && (
          <span style={{ marginLeft: 'auto', fontSize: '0.75rem', color: 'var(--color-muted)', background: 'var(--color-border)', padding: '0.15rem 0.5rem', borderRadius: '1rem' }}>
            {modelVersion}
          </span>
        )}
      </div>
      <p style={{ color: 'var(--color-muted)', fontSize: '0.875rem' }}>
        {isFake
          ? 'Our model flagged this article as likely fake. Always verify with trusted sources.'
          : 'Our model considers this article likely credible. Critical reading is still advised.'}
      </p>
    </div>
  );
}
