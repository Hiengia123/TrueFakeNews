import { Doughnut } from 'react-chartjs-2';
import { Chart as ChartJS, ArcElement, Tooltip, Legend } from 'chart.js';

ChartJS.register(ArcElement, Tooltip, Legend);

/**
 * ConfidenceChart — animated doughnut chart showing Fake vs True confidence.
 *
 * Props:
 *   prediction  {string}  "Fake" | "True"
 *   confidence  {number}  0–1
 */
export default function ConfidenceChart({ prediction, confidence }) {
  const isFake = prediction === 'Fake';
  const fakeVal = isFake ? confidence * 100 : (1 - confidence) * 100;
  const trueVal = 100 - fakeVal;

  const data = {
    labels: ['Fake', 'True'],
    datasets: [
      {
        data: [fakeVal, trueVal],
        backgroundColor: ['rgba(229,62,62,0.8)', 'rgba(56,161,105,0.8)'],
        borderColor: ['#e53e3e', '#38a169'],
        borderWidth: 2,
        hoverOffset: 6,
      },
    ],
  };

  const options = {
    cutout: '70%',
    animation: { animateRotate: true, duration: 800 },
    plugins: {
      legend: {
        position: 'bottom',
        labels: { color: '#e2e8f0', font: { size: 13 } },
      },
      tooltip: {
        callbacks: {
          label: (ctx) => ` ${ctx.parsed.toFixed(1)}%`,
        },
      },
    },
  };

  return (
    <div style={{ maxWidth: '260px', margin: '1.5rem auto 0' }}>
      <Doughnut data={data} options={options} />
    </div>
  );
}
