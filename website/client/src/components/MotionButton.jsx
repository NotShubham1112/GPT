import { motion } from 'framer-motion';
import { Button } from './ui/button';

const MotionBaseButton = motion(Button);

export function MotionButton({ children, ...props }) {
  return (
    <MotionBaseButton
      whileHover={{ y: -1.5, scale: 1.01 }}
      whileTap={{ scale: 0.98 }}
      transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
      {...props}
    >
      {children}
    </MotionBaseButton>
  );
}
