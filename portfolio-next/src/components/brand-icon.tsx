import { mdiGithub, mdiLinkedin } from "@mdi/js";

// Lucide ships no brand marks, so GitHub and LinkedIn come from Material Design Icons
const PATHS = { github: mdiGithub, linkedin: mdiLinkedin };

export function BrandIcon({ name }: { name: keyof typeof PATHS }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
      <path d={PATHS[name]} fill="currentColor" />
    </svg>
  );
}
