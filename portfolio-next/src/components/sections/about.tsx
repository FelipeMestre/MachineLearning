import { Award, BrainCircuit, Cloud, Code, Database, GraduationCap, KeyRound, Languages, LayoutTemplate } from "lucide-react";
export function About() {
  return (
    <section className="section about" id="about" data-ground="paper-raised" aria-labelledby="about-title">
      <div className="wrap">
        <h2 className="eyebrow" id="about-title">About</h2>
        <p className="about__statement" data-words>I’m Felipe Mestre, a <em>full-stack software engineer</em> since <em>2021</em> in Montevideo, Uruguay</p>
        <div className="about__facts">
          <div>
            <h3 className="about__sub">Skills</h3>
            <dl className="spec about__spec" data-reveal>
              <div><dt><Code className="icon" aria-hidden="true" />Languages and frameworks</dt><dd>TypeScript, Python, C#, Node.js, ASP.NET, FastAPI, ABP.IO</dd></div>
              <div><dt><BrainCircuit className="icon" aria-hidden="true" />AI and LLM</dt><dd>RAG, Tools, Telemetry, Testing, Anthropic API, OpenRouter, TensorFlow</dd></div>
              <div><dt><Database className="icon" aria-hidden="true" />Data and storage</dt><dd>PostgreSQL, Redis, SQL Server. Neon</dd></div>
              <div><dt><Cloud className="icon" aria-hidden="true" />Cloud and DevOps</dt><dd>Azure, AWS, Vercel, Git, Docker</dd></div>
              <div><dt><KeyRound className="icon" aria-hidden="true" />Auth</dt><dd>Auth0</dd></div>
              <div><dt><LayoutTemplate className="icon" aria-hidden="true" />Frontend</dt><dd>React, Next.js, Angular, Tailwind CSS, Design Systems</dd></div>
            </dl>
          </div>
          <div>
            <h3 className="about__sub">Education and languages</h3>
            <dl className="spec about__spec" data-reveal>
              <div><dt><GraduationCap className="icon" aria-hidden="true" />2018 – 2023</dt><dd>Bachelor in Computer Engineering, Universidad Católica del Uruguay</dd></div>
              <div><dt><Award className="icon" aria-hidden="true" />2017</dt><dd>Certificate of Proficiency in English, University of Michigan</dd></div>
              <div><dt><Languages className="icon" aria-hidden="true" />Languages</dt><dd>Spanish and Portuguese, native. C2 level English.</dd></div>
            </dl>
          </div>
        </div>
      </div>
    </section>
  );
}
