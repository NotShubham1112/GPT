import { ChevronDown, Languages } from 'lucide-react';
import { Button } from './ui/button';
import styles from './Footer.module.css';

const footerLinks = [
  { label: 'README' },
  { label: 'Architecture' },
  { label: 'Roadmap' },
  { label: 'Tests' },
  { label: 'Contribute' }
];

export default function Footer() {
  return (
    <>
      <div className={styles.footerLinksBar}>
        {footerLinks.map((link) => (
          <Button asChild variant="ghost" key={link.label} className={styles.footerLinkCell}>
            <a href="#">{link.label}</a>
          </Button>
        ))}
      </div>

      <footer>
        <div className={styles.footerBottom}>
          <span>©2026 GPT from Scratch</span>
          <Button asChild variant="link" className={styles.footerBottomLink}>
            <a href="#">About</a>
          </Button>
          <Button asChild variant="link" className={styles.footerBottomLink}>
            <a href="#">Reproducibility</a>
          </Button>
          <Button asChild variant="link" className={styles.footerBottomLink}>
            <a href="#">License</a>
          </Button>
          <Button type="button" variant="ghost" className={styles.langSelect}>
            <Languages aria-hidden="true" />
            English
            <ChevronDown aria-hidden="true" />
          </Button>
        </div>
      </footer>
    </>
  );
}
