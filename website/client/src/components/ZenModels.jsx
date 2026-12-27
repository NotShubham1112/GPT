import { ArrowRight, CheckCircle2, GitBranch, Workflow } from 'lucide-react';
import { SiGithub, SiGit, SiPython, SiPytorch, SiRuff, SiUv } from 'react-icons/si';
import { Button } from './ui/button';
import styles from './ZenModels.module.css';

const technologies = [
  { label: 'Python', icon: SiPython, className: styles.python },
  { label: 'PyTorch', icon: SiPytorch, className: styles.pytorch },
  { label: 'uv', icon: SiUv, className: styles.uv },
  { label: 'Ruff', icon: SiRuff, className: styles.ruff },
  { label: 'GitHub', icon: SiGithub, className: styles.github },
  { label: 'Git', icon: SiGit, className: styles.git }
];

export default function ZenModels() {
  return (
    <section>
      <div className="container">
        <div className={styles.sectionZen}>
          <h2>Implementation Roadmap</h2>
          <p className={styles.sectionBody}>
            The target data flow is text to tokenizer to token IDs to token embeddings and position information to Transformer blocks to vocabulary logits to next-token sampling. The roadmap introduces each component explicitly, from a character-level tokenizer and dataset pipeline to attention, MLP layers, training, generation, and evaluation. PyTorch will be added when the model implementation milestone begins.
          </p>

          <div className={styles.modelIcons} aria-label="Project technology stack">
            {technologies.map(({ label, icon: Icon, className }) => (
              <span key={label} className={styles.techItem} title={label}>
                <Icon className={`${styles.modelIcon} ${className}`} aria-hidden="true" />
                <span className={styles.techLabel}>{label}</span>
              </span>
            ))}
            <Workflow className={styles.flowIcon} aria-hidden="true" />
            <GitBranch className={styles.flowIcon} aria-hidden="true" />
            <CheckCircle2 className={styles.flowIcon} aria-hidden="true" />
          </div>

          <Button asChild variant="outline" className={styles.btnSecondary}>
            <a href="#">
              Read Architecture
              <ArrowRight aria-hidden="true" />
            </a>
          </Button>
        </div>
      </div>
    </section>
  );
}
