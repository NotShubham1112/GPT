# Architecture

The project remains a React + Vite single-page application using the existing component tree and plain CSS Modules. Navbar, Hero, WhatIs, Stats, Privacy, ZenModels, FAQ, Waitlist, and Footer retain their desktop layout and styling responsibilities; mobile behavior is layered on with breakpoint-scoped rules and a mobile-only shadcn Sheet navigation.

The visual system remains the dark JetBrains Mono research/engineering interface already established in the project. The content voice is now transparent, educational, and repository-led, matching GPT from Scratch's current foundation-stage status rather than implying a finished production model.

The Hero command panel exposes the repository's documented clone, setup, test, and Ruff quality commands. Charts remain procedural and decorative; their captions now reflect repository facts instead of polymer prediction metrics. The Vite SPA route manifest remains rooted at `/`, and Vercel continues to serve `dist/public` with the existing fallback rewrite.

Mobile architecture uses the same content and component logic rather than parallel pages. At 768px and below, the desktop nav is replaced visually by a compact header plus right-side Sheet, section gutters and type scale become fluid, touch targets reach at least 44px where practical, command tabs distribute evenly, chart panels stack with reduced heights, roadmap technologies wrap into readable chips, FAQ rows gain comfortable tap areas, and the signup form becomes a full-width vertical flow. Safe-area padding is applied to the mobile drawer, signup section, and footer. No desktop rule is changed outside responsive media queries.
