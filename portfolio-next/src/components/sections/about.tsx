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
              <div><dt>Languages and frameworks</dt><dd>TypeScript, Python, C#, Node.js, ASP.NET, FastAPI, ABP.IO</dd></div>
              <div><dt>AI and LLM</dt><dd>RAG, Tools, Telemetry, Testing, Anthropic API, OpenRouter, TensorFlow</dd></div>
              <div><dt>Data and storage</dt><dd>PostgreSQL, Redis, SQL Server. Neon</dd></div>
              <div><dt>Cloud and DevOps</dt><dd>Azure, AWS, Vercel, Git, Docker</dd></div>
              <div><dt>Auth</dt><dd>Auth0</dd></div>
              <div><dt>Frontend</dt><dd>React, Next.js, Angular, Tailwind CSS, Design Systems</dd></div>
            </dl>
          </div>
          <div>
            <h3 className="about__sub">Education and languages</h3>
            <dl className="spec about__spec" data-reveal>
              <div><dt>2018 – 2023</dt><dd>Bachelor in Computer Engineering, Universidad Católica del Uruguay</dd></div>
              <div><dt>2017</dt><dd>Certificate of Proficiency in English, University of Michigan</dd></div>
              <div><dt>Languages</dt><dd>Spanish and Portuguese, native. C2 level English.</dd></div>
            </dl>
          </div>
        </div>
      </div>
    </section>
  );
}
