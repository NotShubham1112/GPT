import { ArrowRight, BrainCircuit, CheckCircle2, Database, Gauge, GitBranch, Layers3, ShieldCheck } from 'lucide-react';
import { motion } from 'framer-motion';
import { MotionButton } from './MotionButton';
import styles from './WhatIs.module.css';

const features = [
  { name: 'Decoder-Only Transformer', desc: 'Targets a GPT-2-inspired architecture with explicit embeddings, attention, MLP layers, residual paths, and a language-model head', icon: BrainCircuit },
  { name: 'Tokenizer Pipeline', desc: 'Starts with a character-level tokenizer before progressing to a documented, versioned subword tokenizer such as BPE', icon: Layers3 },
  { name: 'Data Pipeline', desc: 'Covers dataset download, validation, preprocessing, encoding, and train/validation splitting', icon: Database },
  { name: 'Training & Checkpointing', desc: 'Adds a configurable training loop with loss reporting, checkpointing, and resumable training state', icon: GitBranch },
  { name: 'Autoregressive Generation', desc: 'Produces tokens from a prompt with documented sampling strategies and tokenizer compatibility', icon: Gauge },
  { name: 'Evaluation', desc: 'Measures held-out loss and other explicitly defined metrics instead of optimizing for benchmarks first', icon: CheckCircle2 },
  { name: 'Reproducible Experiments', desc: 'Tracks configurations, architecture decisions, experiment records, and the limitations of each result', icon: ShieldCheck }
];

export default function WhatIs() {
  return (
    <section>
      <div className="container">
        <div className={styles.sectionWhat}>
          <h2>About GPT from Scratch</h2>
          <p className={styles.sectionBody}>
            GPT from Scratch is a reproducible, well-documented project for implementing a GPT-style, decoder-only language model using PyTorch. It is designed to make the complete language-modeling workflow inspectable—from data preparation and tokenization through architecture, training, checkpointing, generation, evaluation, and reproducible experiments.
          </p>

          <ul className={styles.featureList}>
            {features.map(({ name, desc, icon: Icon }) => (
              <motion.li
                key={name}
                className={styles.featureItem}
                initial={{ opacity: 0, y: 14 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.2 }}
                whileHover={{ y: -4, borderColor: 'rgba(59, 130, 246, 0.55)' }}
                transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
              >
                <Icon className={styles.featureBullet} aria-hidden="true" />
                <div>
                  <span className={styles.featureName}>{name}</span>
                  <span className={styles.featureDesc}>&nbsp;{desc}</span>
                </div>
              </motion.li>
            ))}
          </ul>

          <MotionButton asChild variant="outline" className={styles.btnSecondary}>
            <a href="#">
              Read Project Scope
              <ArrowRight aria-hidden="true" />
            </a>
          </MotionButton>
        </div>
      </div>
    </section>
  );
}
