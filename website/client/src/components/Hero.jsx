import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { Check, Copy, Terminal } from 'lucide-react';
import { Badge } from './ui/badge';
import { Card } from './ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './ui/tabs';
import { MotionButton } from './MotionButton';
import styles from './Hero.module.css';

const cmds = {
  clone: {
    label: 'Clone',
    plain: 'git clone ',
    url: 'https://github.com/NotShubham1112/GPT.git',
    full: 'git clone https://github.com/NotShubham1112/GPT.git'
  },
  setup: {
    label: 'Setup',
    plain: 'uv sync ',
    flag: '--locked',
    full: 'uv sync --locked'
  },
  test: {
    label: 'Test',
    plain: 'uv run ',
    flag: 'python -m unittest discover -s tests -v',
    full: 'uv run python -m unittest discover -s tests -v'
  },
  quality: {
    label: 'Quality',
    plain: 'uvx ',
    flag: '--from ruff==0.17.7 ruff check .',
    full: 'uvx --from ruff==0.17.7 ruff check .'
  },
  format: {
    label: 'Format',
    plain: 'uvx ',
    flag: '--from ruff==0.17.7 ruff format --check .',
    full: 'uvx --from ruff==0.17.7 ruff format --check .'
  }
};

export default function Hero() {
  const [activeTab, setActiveTab] = useState('clone');
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(cmds[activeTab].full).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    }).catch(() => {});
  };

  const renderCmd = () => {
    const cmd = cmds[activeTab];
    return (
      <>
        {cmd.plain && <span className={styles.cmdPlain}>{cmd.plain}</span>}
        {cmd.flag && <span className={styles.cmdFlag}>{cmd.flag}</span>}
        {cmd.url && <span className={styles.cmdUrl}>{cmd.url}</span>}
      </>
    );
  };

  return (
    <section>
      <div className="container">
        <div className={styles.hero}>
          <div className={styles.badge}>
            <Badge variant="default" className={styles.badgeNew}>OPEN SOURCE</Badge>
            <span className={styles.badgeText}>
              A reproducible project for building a GPT-style language model.{' '}
              <motion.a
                href="#"
                className={styles.badgeLink}
                whileHover={{ color: '#60A5FA' }}
                transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
              >
                Read the project
              </motion.a>
            </span>
          </div>
          <h1>Build a GPT Model From Scratch</h1>
          <p className={styles.heroSub}>
            A well-documented roadmap for a GPT-2-inspired decoder-only Transformer.<br />
            From text to token IDs to next-token sampling—learn every layer of the workflow.
          </p>

          <motion.div
            className={styles.motionShell}
            initial={{ opacity: 0, y: 14 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.2 }}
            transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
          >
          <Card className={styles.terminalBlock}>
            <Tabs value={activeTab} onValueChange={setActiveTab}>
              <TabsList className={styles.tabBar} aria-label="Repository commands">
                {Object.entries(cmds).map(([key, cmd]) => (
                  <TabsTrigger key={key} value={key} className={styles.tab}>
                    {cmd.label}
                    {activeTab === key && (
                      <motion.span
                        layoutId="activeTabIndicator"
                        className={styles.tabIndicator}
                        transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                      />
                    )}
                  </TabsTrigger>
                ))}
              </TabsList>
              {Object.keys(cmds).map((key) => (
                <TabsContent key={key} value={key} className={styles.terminalBody}>
                  <motion.div
                    key={activeTab}
                    className={styles.terminalBodyMotion}
                    initial={{ opacity: 0, x: 8 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                  >
                    <div className={styles.terminalCmd}>
                      {renderCmd()}
                    </div>
                    <MotionButton
                      type="button"
                      variant="ghost"
                      size="icon-sm"
                      className={styles.copyBtn}
                      onClick={handleCopy}
                      aria-label={copied ? 'Command copied' : 'Copy command'}
                      title={copied ? 'Command copied' : 'Copy command'}
                    >
                      <AnimatePresence mode="wait" initial={false}>
                        <motion.span
                          key={copied ? 'check' : 'copy'}
                          initial={{ opacity: 0, scale: 0.75 }}
                          animate={{ opacity: 1, scale: 1 }}
                          exit={{ opacity: 0, scale: 0.75 }}
                          transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
                        >
                          {copied ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />}
                        </motion.span>
                      </AnimatePresence>
                    </MotionButton>
                  </motion.div>
                </TabsContent>
              ))}
            </Tabs>
            <div className={styles.terminalPreview}>
              <div className={styles.terminalLine}>
                <Check className={styles.statusIcon} aria-hidden="true" />
                <span className={styles.tAction}>STATUS</span>
                <span className={styles.tDesc}>Foundation implementation</span>
                <span className={styles.tAside}><Terminal aria-hidden="true" /> model milestone planned</span>
              </div>
            </div>
          </Card>
          </motion.div>
        </div>
      </div>
    </section>
  );
}
