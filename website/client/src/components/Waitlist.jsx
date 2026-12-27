import { ArrowUpRight } from 'lucide-react';
import { useState } from 'react';
import { Button } from './ui/button';
import styles from './Waitlist.module.css';

export default function Waitlist() {
  const [email, setEmail] = useState('');

  const handleSubscribe = (e) => {
    e.preventDefault();
    console.log('Repository updates:', email);
    setEmail('');
  };

  return (
    <section>
      <div className="container">
        <div className={styles.sectionWaitlist}>
          <h2>Follow the Build</h2>
          <p className={styles.waitlistSub}>Track GPT from Scratch implementation milestones, reproducible experiments, and architecture decisions.</p>
          <form className={styles.emailForm} onSubmit={handleSubscribe}>
            <input
              type="email"
              className={styles.emailInput}
              placeholder="Email address"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
            />
            <Button type="submit" className={styles.btnSubscribe}>
              Get Updates
              <ArrowUpRight aria-hidden="true" />
            </Button>
          </form>
        </div>
      </div>
    </section>
  );
}
