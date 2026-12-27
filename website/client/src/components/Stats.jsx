import { BarChart3 } from 'lucide-react';
import { useEffect, useRef } from 'react';
import styles from './Stats.module.css';

export default function Stats() {
  const dotMatrixRef = useRef(null);
  const barChartRef = useRef(null);

  useEffect(() => {
    if (dotMatrixRef.current) {
      dotMatrixRef.current.innerHTML = '';
      const rows = 12, cols = 14;
      for (let i = 0; i < rows * cols; i++) {
        const d = document.createElement('div');
        d.className = styles.dot;
        d.style.opacity = Math.random() > 0.15 ? (0.3 + Math.random() * 0.7).toFixed(2) : '0.05';
        dotMatrixRef.current.appendChild(d);
      }
    }

    if (barChartRef.current) {
      barChartRef.current.innerHTML = '';
      const heights = [15,20,18,25,22,30,28,35,32,40,38,45,42,50,55,60,58,65,70,75,72,80,85,90,88,95,100,98,105,110,108,115];
      const maxH = Math.max(...heights);
      heights.forEach(h => {
        const b = document.createElement('div');
        b.className = styles.bar;
        b.style.height = `${(h / maxH) * 100}%`;
        barChartRef.current.appendChild(b);
      });
    }
  }, []);

  return (
    <section>
      <div className="container">
        <div className={styles.sectionStats}>
          <h2>Project Status & Milestones</h2>
          <div className={styles.statsIntro}>
            <BarChart3 className={styles.featureBullet} aria-hidden="true" />
            <p>
              The repository currently has <strong>6</strong> commits, supports <strong>Python 3.11–3.13</strong>, uses a locked <strong>uv</strong> environment, and includes a <strong>unittest</strong> smoke test plus a <strong>Ruff</strong> CI quality workflow. The model, dataset, training, generation, and evaluation milestones are planned work.
            </p>
          </div>

          <div className={styles.chartsGrid}>
            <div className={styles.chartContainer}>
              <div className={styles.chartArea}>
                <svg className={styles.chartLine} viewBox="0 0 200 280" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
                  <defs>
                    <pattern id="hatch" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(45)">
                      <line x1="0" y1="0" x2="0" y2="5" stroke="#3a3636" strokeWidth="1"/>
                    </pattern>
                    <clipPath id="curve-clip">
                      <path d="M10,280 Q30,270 50,250 Q70,230 90,210 Q110,180 130,140 Q150,100 165,60 Q175,30 190,10 L200,10 L200,280 Z"/>
                    </clipPath>
                  </defs>
                  <rect x="0" y="0" width="200" height="280" fill="url(#hatch)" clipPath="url(#curve-clip)" opacity="0.6"/>
                  <path d="M10,275 Q30,270 50,255 Q70,235 90,215 Q110,185 130,145 Q150,105 165,65 Q175,35 190,12" fill="none" stroke="#9a9898" strokeWidth="1.5"/>
                </svg>
              </div>
              <div className={styles.chartCaption}>Fig 1. <strong>6</strong> Commits</div>
            </div>

            <div className={styles.chartContainer}>
              <div className={`${styles.chartArea} ${styles.chartAreaDots}`}>
                <div className={styles.dotMatrix} ref={dotMatrixRef}></div>
              </div>
              <div className={styles.chartCaption}>Fig 2. <strong>3.11–3.13</strong> Python</div>
            </div>

            <div className={styles.chartContainer}>
              <div className={styles.chartArea}>
                <div className={styles.barChart} ref={barChartRef}></div>
              </div>
              <div className={styles.chartCaption}>Fig 3. <strong>Foundation</strong> Stage</div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
