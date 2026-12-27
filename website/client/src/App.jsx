import Navbar from './components/Navbar';
import Hero from './components/Hero';
import WhatIs from './components/WhatIs';
import Stats from './components/Stats';
import Privacy from './components/Privacy';
import ZenModels from './components/ZenModels';
import FAQ from './components/FAQ';
import Waitlist from './components/Waitlist';
import Footer from './components/Footer';
import { MotionConfig } from 'framer-motion';
import './global.css';

function App() {
  return (
    <MotionConfig
      reducedMotion="user"
      transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
    >
      <div>
        <Navbar />
        <Hero />
        <WhatIs />
        <Stats />
        <Privacy />
        <ZenModels />
        <FAQ />
        <Waitlist />
        <Footer />
      </div>
    </MotionConfig>
  );
}

export default App;
