import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from './ui/accordion';
import styles from './FAQ.module.css';

const faqItems = [
  {
    q: 'What is GPT from Scratch?',
    a: 'It is a reproducible, educational project for implementing a GPT-style, decoder-only language model using PyTorch. The goal is to make the full language-modeling workflow understandable, not just to produce text from a Transformer.'
  },
  {
    q: 'What is implemented today?',
    a: 'The foundation implementation is in place: the package scaffold, locked environment, smoke test, and CI quality workflow are committed. The GPT model, dataset pipeline, training, generation, and evaluation are planned milestones rather than completed features.'
  },
  {
    q: 'What architecture is planned?',
    a: 'The initial target is a GPT-2-inspired decoder-only Transformer. The expected flow is text to tokenizer to token IDs to embeddings and position information to Transformer blocks to vocabulary logits to next-token sampling.'
  },
  {
    q: 'How does the tokenizer roadmap work?',
    a: 'The project starts with a character-level tokenizer so the data flow is easy to inspect and test. A documented, versioned subword tokenizer such as byte-pair encoding can be added as a separate component with its vocabulary and merge artifacts tracked.'
  },
  {
    q: 'What is intentionally out of scope?',
    a: 'The project does not claim frontier-scale or production-scale training, equivalence to OpenAI GPT models, a production inference API, a chat product, or complex distributed-training infrastructure before a reliable single-device baseline exists.'
  }
];

export default function FAQ() {
  return (
    <section>
      <div className="container">
        <div className={styles.sectionFaq}>
          <h2>Frequently Asked Questions</h2>
          <Accordion type="single" collapsible className={styles.faqList}>
            {faqItems.map((item, idx) => (
              <AccordionItem key={item.q} value={`item-${idx}`} className={styles.faqItem}>
                <AccordionTrigger className={styles.faqQ}>{item.q}</AccordionTrigger>
                <AccordionContent className={styles.faqA}>{item.a}</AccordionContent>
              </AccordionItem>
            ))}
          </Accordion>
        </div>
      </div>
    </section>
  );
}
