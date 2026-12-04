# Portfolio (Next.js)

Felipe Mestre's portfolio as a Next.js app. It is the same page as `../portfolio-redesign`, rebuilt so it can be published and indexed: the content is rendered on the server into static HTML, and everything heavy loads afterwards.

## Run it

```bash
npm install
```

```bash
npm run dev
```

```bash
npm run build
```

```bash
npm start
```

`npm run build` prerenders every route as static content. `npm run lint` runs ESLint.

## Before publishing

Set one environment variable in the host (for Vercel: Project → Settings → Environment Variables):

| Variable | What it is for |
| --- | --- |
| `NEXT_PUBLIC_SITE_URL` | The public address, for example `https://example.com`. Canonical links, the sitemap, `robots.txt` and the social image are built from it. On Vercel it falls back to the project's production domain; anywhere else it falls back to `http://localhost:3000`, which is wrong for a live site. |
| `GOOGLE_SITE_VERIFICATION` | Optional. The code Google Search Console gives you for the "HTML tag" method. |

## Getting it into Google Search

1. Deploy with `NEXT_PUBLIC_SITE_URL` set.
2. Open [Google Search Console](https://search.google.com/search-console) and add the site as a "URL prefix" property.
3. Choose the "HTML tag" verification method, copy the `content` value into `GOOGLE_SITE_VERIFICATION` and redeploy. Then press Verify.
4. Under Sitemaps, submit `sitemap.xml`.
5. Under URL inspection, paste the home address and press "Request indexing".

What the page already gives search engines: a title and description, a canonical link, Open Graph and Twitter cards with a generated image (`/opengraph-image`), `robots.txt`, `sitemap.xml`, a web manifest, and JSON-LD describing the page as the profile of one person (`WebSite`, `ProfilePage`, `Person`).

## How it is built

```
src/
  app/
    layout.tsx           fonts, metadata, the pre-paint script
    page.tsx             composes the sections
    globals.css          the design system: primitives, tokens per ground, what Tailwind and shadcn see
    robots.ts  sitemap.ts  manifest.ts  opengraph-image.tsx  icon.svg
  components/
    sections/            one server component per section
    ui/button.tsx        shadcn button, restyled with the site's tokens
    site-behaviour.tsx   the one client entry point (renders nothing)
    copy-email-button.tsx
    piano-roll.tsx  arch-figure.tsx  json-ld.tsx  site-header.tsx  site-footer.tsx
  content/piano-roll.ts  the notes of the training example
  lib/
    site-config.ts       name, description, links: one place for SEO text
    site.js              page behaviour: navigation, the dog classifier, GSAP motion
    scenes/              the three.js hero puzzle and the architecture models
  styles/site.css        component styles ported from the static site
public/dogs/             the ONNX model and breed list for the classifier
```

### Design system

`globals.css` has three layers:

1. **Primitives** in `@theme`: the ink, paper, sand and teal scales. They become Tailwind utilities (`bg-ink-900`, `text-sand-300`).
2. **Semantic tokens per ground.** A section sets `data-ground="ink" | "paper" | "paper-raised"` and everything inside reads `--bg`, `--text`, `--line`, `--brand` from it.
3. **Tailwind and shadcn names** mapped to those tokens (`bg-background`, `text-primary`, `border-input`), so a shadcn component follows the ground it sits on.

The bespoke section layouts live in `styles/site.css` as component classes, loaded into Tailwind's `components` layer, so utilities still override them.

### Why it loads fast

- **Static HTML.** Every route is prerendered; the sections are server components and ship no JavaScript.
- **One client entry point.** `SiteBehaviour` wires the server HTML after it is on screen. The copy button is the only other client component.
- **Code split by need.** three.js loads for the hero; the architecture models load when a diagram is about a screen away; GSAP and Lenis load in their own chunk; the 41 MB classifier model and the ONNX runtime load only when a visitor picks a photo.
- **Fonts self-hosted** with `next/font`: no request to Google, no layout shift.
- **The hero paints with the first frame.** Its entrance is CSS, so the largest text never waits for a script.
- **No third-party requests** on load.

There are no raster images on the page, so `next/image` has nothing to optimise yet. Use it for any photo or screenshot added later.

### Measured

Lighthouse 13 against `npm start` on a laptop, GPU enabled:

| | Performance | Accessibility | Best practices | LCP | CLS | Blocking time |
| --- | --- | --- | --- | --- | --- | --- |
| Mobile (throttled) | 92–93 | 100 | 100 | 0.9 s | 0 | 310–330 ms |
| Desktop | 100 | 100 | 100 | 0.3 s | 0 | 60 ms |

All eight scored SEO audits pass. The remaining blocking time on mobile is the 3D hero building its board.
