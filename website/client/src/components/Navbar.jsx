import { useState } from 'react';
import { motion } from 'framer-motion';
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  SheetTrigger
} from './ui/sheet';
import { Menu } from 'lucide-react';
import { SiGithub } from 'react-icons/si';
import { MotionButton } from './MotionButton';
import styles from './Navbar.module.css';

const navItems = ['Overview', 'Architecture', 'Roadmap', 'Reproducibility', 'Tests', 'Contact'];

export default function Navbar() {
  const [hoveredNav, setHoveredNav] = useState('Overview');

  return (
    <nav className={styles.nav}>
      <a href="#" className={styles.logo} aria-label="GPT from Scratch home">
        <span className={styles.logoOpen}>GPT</span>
      </a>
      <ul className={styles.navLinks}>
        {navItems.map((item) => (
          <li key={item}>
            <MotionButton asChild variant="ghost" className={styles.navButton}>
              <motion.a
                href="#"
                onMouseEnter={() => setHoveredNav(item)}
                onFocus={() => setHoveredNav(item)}
                whileHover={{ color: '#60A5FA' }}
                transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
              >
                {item}
                {hoveredNav === item && (
                  <motion.span
                    layoutId="navUnderline"
                    className={styles.navUnderline}
                    transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                  />
                )}
              </motion.a>
            </MotionButton>
          </li>
        ))}
      </ul>
      <MotionButton asChild variant="default" className={styles.btnDownload}>
        <a href="https://github.com/NotShubham1112/GPT" target="_blank" rel="noreferrer">
          <SiGithub aria-hidden="true" />
          <span className={styles.repoLabel}>View Repository</span>
        </a>
      </MotionButton>
      <Sheet>
        <SheetTrigger asChild>
          <MotionButton
            type="button"
            variant="ghost"
            size="icon"
            className={styles.mobileMenuTrigger}
            aria-label="Open project navigation"
          >
            <Menu aria-hidden="true" />
          </MotionButton>
        </SheetTrigger>
        <SheetContent side="right" className={styles.mobileMenu}>
          <SheetHeader className={styles.mobileMenuHeader}>
            <SheetTitle className={styles.mobileMenuTitle}>GPT from Scratch</SheetTitle>
            <SheetDescription className={styles.mobileMenuDescription}>
              Browse the project overview and implementation notes.
            </SheetDescription>
          </SheetHeader>
          <nav className={styles.mobileNavList} aria-label="Mobile project navigation">
            {navItems.map((item) => (
              <MotionButton asChild variant="ghost" key={item} className={styles.mobileNavButton}>
                <motion.a
                  href="#"
                  whileHover={{ color: '#60A5FA' }}
                  transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
                >
                  {item}
                </motion.a>
              </MotionButton>
            ))}
          </nav>
          <div className={styles.mobileMenuFooter}>
            <MotionButton asChild variant="default" className={styles.mobileRepoLink}>
              <a href="https://github.com/NotShubham1112/GPT" target="_blank" rel="noreferrer">
                <SiGithub aria-hidden="true" />
                View Repository
              </a>
            </MotionButton>
          </div>
        </SheetContent>
      </Sheet>
    </nav>
  );
}
