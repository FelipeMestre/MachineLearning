// One place for what search engines and social cards say about the site.
// Set NEXT_PUBLIC_SITE_URL to the public address (for example https://example.com) before publishing:
// canonical links, the sitemap and the social image are built from it.
const fromEnv = process.env.NEXT_PUBLIC_SITE_URL;
const fromVercel = process.env.VERCEL_PROJECT_PRODUCTION_URL && `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}`;

export const site = {
  url: (fromEnv || fromVercel || "http://localhost:3000").replace(/\/$/, ""),
  name: "Felipe Mestre",
  title: "Felipe Mestre, AI full-stack software engineer",
  description:
    "Felipe Mestre is a full-stack software engineer in Montevideo, Uruguay. Since 2021 he has built scalable SaaS applications, AI-powered products and data-intensive systems.",
  jobTitle: "AI full-stack software engineer",
  email: "felipej.mestre@gmail.com",
  locality: "Montevideo",
  country: "UY",
  github: "https://github.com/FelipeMestre",
  linkedin: "https://www.linkedin.com/in/felipe-mestre-55224816a/",
  keywords: [
    "Felipe Mestre",
    "full-stack software engineer",
    "AI engineer",
    "TypeScript",
    "Python",
    "Next.js",
    "FastAPI",
    "LLM applications",
    "Montevideo",
    "Uruguay",
  ],
} as const;
