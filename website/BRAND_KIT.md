# BRAND_KIT.md — GPT from Scratch

> **Agent Instruction:** Always read and follow this file before adding, editing, or refactoring any UI component, page, section, or style. Do not introduce arbitrary colors, fonts, icons, or spacing outside these tokens.

---

## 1. Brand Identity & Aesthetic

- **Project Name:** GPT from Scratch
- **Tagline:** *Reproducible Language Model Implementation*
- **Design Language:** Minimalist dark-mode developer documentation / terminal-first editorial. High contrast, crisp 1px borders, monospace precision, zero decorative clutter.
- **UI Framework:** `shadcn/ui` (Tailwind CSS + Radix UI primitives)
- **Icon System:** `lucide-react` (UI icons) + `react-icons/si` (official tech stack logos)

---

## 2. Color Palette & Design Tokens

Use CSS variables / Tailwind tokens exclusively. **Never hardcode random hex values.**

### Core Surfaces
| Token | Hex | Tailwind / CSS Usage | Purpose |
| :--- | :--- | :--- | :--- |
| `--background` | `#121212` | `bg-[#121212]` / `bg-background` | Primary page canvas |
| `--surface` | `#1A1A1A` | `bg-[#1A1A1A]` / `bg-card` | Cards, code blocks, terminal panels |
| `--surface-elevated` | `#222222` | `bg-[#222222]` | Hover states, active tab headers, dropdowns |
| `--border` | `#2E2E2E` | `border-[#2E2E2E]` / `border-border` | Hairline 1px dividers, card outlines, input borders |
| `--border-strong` | `#404040` | `border-[#404040]` | Focused inputs, active tab outlines |

### Typography & Ink
| Token | Hex | Usage |
| :--- | :--- | :--- |
| `--foreground` | `#F5F5F5` | Headings, active nav items, primary button text (on dark) |
| `--foreground-secondary` | `#B3B3B3` | Body copy, descriptions, inactive nav items |
| `--foreground-muted` | `#737373` | Captions, metadata, timestamps, figure labels (`Fig 1.`) |

### Accents & Actions
| Token | Hex | Usage |
| :--- | :--- | :--- |
| `--primary` | `#FFFFFF` | Primary buttons (`View Repository`, `Get Updates`), badges (`OPEN SOURCE`) |
| `--primary-foreground` | `#111111` | Text & icons inside solid white buttons/badges |
| `--accent-success` | `#22C55E` | Status checks (`STATUS Foundation implementation`), passing CI |
| `--accent-warning` | `#F59E0B` | Preview banners, planned milestones |
| `--accent-destructive` | `#EF4444` | Errors, failed checks |

---

## 3. Typography

### Font Families
- **Primary / Monospace (Headings, Nav, Code, Badges, Buttons):** `JetBrains Mono`, `Geist Mono`, or `ui-monospace` fallback.
- **Body / UI Sans (Optional for long-form paragraphs):** `Inter`, `Geist Sans`, or system sans-serif.

```css
:root {
  --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
```

### Type Scale & Text Styles
| Element | Size | Weight | Tracking | Font | Color |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hero H1** | `text-4xl md:text-5xl` (36–48px) | `font-bold` (700) | `tracking-tight` | Mono | `#F5F5F5` |
| **Section H2** | `text-2xl md:text-3xl` (24–30px) | `font-semibold` (600) | `tracking-tight` | Mono | `#F5F5F5` |
| **Card H3** | `text-lg` (18px) | `font-semibold` (600) | `tracking-normal` | Mono | `#F5F5F5` |
| **Body Copy** | `text-sm md:text-base` (14–16px) | `font-normal` (400) | `normal` | Mono/Sans | `#B3B3B3` |
| **Nav Links** | `text-sm` (14px) | `font-medium` (500) | `normal` | Mono | `#B3B3B3` → hover `#F5F5F5` |
| **Badges / Eyebrows** | `text-xs` (12px) | `font-bold` (700) | `tracking-wider uppercase` | Mono | `#111111` on `#FFFFFF` |
| **Code / Terminal** | `text-sm` (14px) | `font-normal` (400) | `normal` | Mono | `#F5F5F5` |
| **Muted Meta / Fig.** | `text-xs` (12px) | `font-normal` (400) | `normal` | Mono | `#737373` |

### Strict Formatting Rules
- **NO stray Markdown characters** (e.g., never render literal `*text*` asterisks or raw backticks in visible UI).
- **Consistent line-height:** `leading-tight` for headings, `leading-relaxed` for body copy.

---

## 4. Icons & Official Tech Stack Logos

### Rules
1. **ZERO ASCII/text placeholder symbols.** Never use `[*]`, `*T*`, `*[]*`, `*QK*`, `*MLP*`, `+`, `→`, `✓`, `∨` as UI icons.
2. **Use `lucide-react`** for all standard UI icons (`Copy`, `Check`, `ChevronDown`, `ArrowRight`, `Terminal`, `GitBranch`, `ExternalLink`, `Menu`, `X`).
3. **Use `react-icons/si` (Simple Icons)** for all official brand and technology logos. **Never hand-code custom SVGs for brands.**

### Approved Tech Stack Logo Mapping
Install: `npm install lucide-react react-icons`

| Technology | Package Import | Recommended Size | Color Mode |
| :--- | :--- | :--- | :--- |
| **Python** | `SiPython` from `react-icons/si` | `w-4 h-4` or `w-5 h-5` | `currentColor` (`#F5F5F5` or `#3776AB` on accent) |
| **PyTorch** | `SiPytorch` from `react-icons/si` | `w-4 h-4` or `w-5 h-5` | `currentColor` (`#F5F5F5` or `#EE4C2C` on accent) |
| **uv** | `SiUv` (or `Terminal` fallback if unavailable) | `w-4 h-4` or `w-5 h-5` | `currentColor` |
| **Ruff** | `SiRuff` from `react-icons/si` | `w-4 h-4` or `w-5 h-5` | `currentColor` |
| **GitHub** | `SiGithub` from `react-icons/si` | `w-4 h-4` | `currentColor` |
| **Git** | `SiGit` from `react-icons/si` | `w-4 h-4` or `w-5 h-5` | `currentColor` |

Always wrap icons + labels in: `inline-flex items-center gap-2 shrink-0`.

---

## 5. Layout, Spacing & Component Rules (`shadcn/ui`)

### Global Layout
- **Max Container Width:** `max-w-5xl` or `max-w-6xl mx-auto px-4 sm:px-6 lg:px-8`
- **Vertical Section Spacing:** `py-16 md:py-24`
- **Section Dividers:** Hairline `border-t border-[#2E2E2E]` between major sections.

### Header / Navbar
- **Height:** `h-16` (`64px`), sticky top with subtle border bottom (`border-b border-[#2E2E2E] bg-[#121212]/95 backdrop-blur`).
- **Spacing:** Brand logo (`GPT`) on the left, **minimum `gap-6`** between navigation links, and `View Repository` button on the far right with `whitespace-nowrap shrink-0`.
- **Never allow links to touch or collide** (e.g., avoid `GPTOverview`).
- **Mobile:** Collapse nav links into a `shadcn/ui` `Sheet` menu below `md:` breakpoint.

### Component Patterns
Use official `shadcn/ui` components:
- **`Button`**: Primary (`bg-white text-[#111111] hover:bg-neutral-200 rounded-md font-mono font-medium`), Secondary/Outline (`border border-[#2E2E2E] bg-transparent text-[#F5F5F5] hover:bg-[#1A1A1A]`).
- **`Badge`**: Sharp/minimal pill (`rounded-sm bg-white text-[#111111] px-2.5 py-0.5 text-xs font-bold uppercase tracking-wider`).
- **`Tabs`**: For code snippets (`Clone`, `Setup`, `Test`, `Quality`, `Format`) with bottom active indicator (`border-b-2 border-white`).
- **`Card`**: `bg-[#1A1A1A] border border-[#2E2E2E] rounded-md p-6`.
- **`Accordion`**: For FAQ items using `ChevronDown` from `lucide-react` (rotates 180° when open).
- **`Input`**: `bg-[#1A1A1A] border border-[#2E2E2E] text-[#F5F5F5] placeholder:text-[#737373] rounded-md`.

### Border Radius & Elevation
- **Radius:** Sharp, technical feel (`rounded-sm` = 2px or `rounded-md` = 6px). Avoid overly bubbly `rounded-full` except for small status dots.
- **Shadows:** Flat design — rely on 1px `#2E2E2E` borders and surface value shifts (`#121212` → `#1A1A1A` → `#222222`), **not** drop shadows.

---

## 6. Agent Implementation Checklist

Before finishing any UI change, verify:
- [ ] All colors use the dark palette tokens (`#121212`, `#1A1A1A`, `#2E2E2E`, `#F5F5F5`, `#B3B3B3`).
- [ ] All UI icons come from `lucide-react` (no ASCII symbols).
- [ ] All tech stack logos come from `react-icons/si` (no custom/fake SVGs).
- [ ] All interactive elements use `shadcn/ui` primitives (`Button`, `Tabs`, `Accordion`, `Card`, `Badge`, `Input`).
- [ ] No stray markdown characters (`*`, `` ` ``) appear in the rendered DOM.
- [ ] Navbar items have clear spacing (`gap-6`), `whitespace-nowrap`, and work on mobile.
- [ ] Build passes with zero TypeScript, import, or console errors.
