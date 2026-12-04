import { site } from "@/lib/site-config";

// Structured data: tells search engines this page is the profile of one person, and who that person is.
const graph = {
  "@context": "https://schema.org",
  "@graph": [
    {
      "@type": "WebSite",
      "@id": `${site.url}/#website`,
      url: site.url,
      name: site.name,
      description: site.description,
      inLanguage: "en",
    },
    {
      "@type": "ProfilePage",
      "@id": `${site.url}/#profile`,
      url: site.url,
      name: site.title,
      isPartOf: { "@id": `${site.url}/#website` },
      mainEntity: { "@id": `${site.url}/#person` },
    },
    {
      "@type": "Person",
      "@id": `${site.url}/#person`,
      name: site.name,
      url: site.url,
      email: `mailto:${site.email}`,
      jobTitle: site.jobTitle,
      description: site.description,
      address: { "@type": "PostalAddress", addressLocality: site.locality, addressCountry: site.country },
      sameAs: [site.github, site.linkedin],
      alumniOf: { "@type": "CollegeOrUniversity", name: "Universidad Católica del Uruguay" },
      knowsLanguage: ["es", "pt", "en"],
      knowsAbout: [
        "Full-stack software engineering",
        "Generative AI applications",
        "LLM tool calling",
        "Distributed systems",
        "TypeScript",
        "Python",
        "Next.js",
        "FastAPI",
        "PostgreSQL",
        "Machine learning",
      ],
    },
  ],
};

export function JsonLd() {
  return <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(graph).replace(/</g, "\\u003c") }} />;
}
