import { ShieldCheck } from 'lucide-react';
import styles from './Privacy.module.css';

export default function Privacy() {
  return (
    <section>
      <div className="container">
        <div className={styles.sectionPrivacy}>
          <h2>Engineering Principles & Reproducibility</h2>
          <div className={styles.statsIntro}>
            <ShieldCheck className={styles.featureBullet} aria-hidden="true" />
            <p className={styles.sectionBody}>
              GPT from Scratch favors correctness, clarity, and honest project status over premature optimization. The repository pins its environment with <strong>uv.lock</strong>, keeps smoke tests and Ruff checks in CI, records architectural decisions, and documents data, compute budget, limitations, and experiment results. Read the <a href="#">reproducibility contract</a>.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
