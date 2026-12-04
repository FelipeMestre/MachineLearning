import { Activity, Boxes, Cloud, Factory, Layers, ListChecks, Mic, Plug, Server, Sparkles, Truck, Users, Wrench, Zap } from "lucide-react";
export function Experience() {
  return (
    <section className="section xp" id="experience" data-ground="paper" aria-labelledby="experience-title">
      <div className="wrap">
        <header className="section-head">
          <h2 className="display" id="experience-title" data-split>My experience</h2>
          <p data-reveal><mark className="hl">Five years of production software</mark> at two companies: platforms for industrial clients at Inzol Consulting, then generative AI products at HoneyJar.</p>
        </header>

        <article className="xp__entry">
          <div className="project__head">
            <p className="project__when">May – August 2026</p>
            <h3>HoneyJar</h3>
          </div>
          <div className="xp__time" aria-hidden="true">
            <div className="xp__bar"><i className="xp__seg" style={{ "--a": "88.89%", "--b": "94.44%" } as React.CSSProperties}></i></div>
            <div className="xp__years"><span>2021</span><span>2022</span><span>2023</span><span>2024</span><span>2025</span><span>2026</span></div>
          </div>
          <div className="project__body" data-reveal>
            <p className="project__note"><a className="text-link" target="_blank" rel="noopener noreferrer" href="https://honeyjar.ai">HoneyJar</a> is a San Francisco startup building an AI platform for communications and PR teams. It brings messaging, media research, media list building, pitching and coverage tracking into one shared workspace, with AI agents that draft and organize the work alongside the team. The company launched in late 2025.</p>
            <p className="project__lede">As an AI full-stack software engineer, I built <mark className="hl">end-to-end SaaS features powered by generative AI</mark>: onboarding, reporting and conversational AI experiences. </p>
            <p className="project__lede">
              I worked closely with the founders and a diverse international team of developers to{' '}
              <mark className="hl">improve the product, pay down technical debt and act on user feedback</mark>.
            </p>
          </div>
          <dl className="spec">
            <div><dt><Wrench className="icon" aria-hidden="true" />LLM tools</dt><dd>Multi-Model tool ecosystems for chat, onboarding, reporting and asset editing: structured context retrieval, source-aware document changes, workflow routing and transactional persistence</dd></div>
            <div><dt><Zap className="icon" aria-hidden="true" />Caching</dt><dd> Prompt caching for multi-turn agent workflows, which significantly reduced repeated context processing while keeping prompt, tool and conversation prefixes stable</dd></div>
            <div><dt><Activity className="icon" aria-hidden="true" />Observability</dt><dd>LLM performance made visible: cache utilization, latency, tool execution rounds and request payload metrics</dd></div>
            <div><dt><Mic className="icon" aria-hidden="true" />Voice Agent</dt><dd>Interactions with text-to-playback synchronization and development metrics</dd></div>
            <div><dt><ListChecks className="icon" aria-hidden="true" />Practices</dt><dd>Clear service boundaries, type safety, automated testing, feature flags and observability</dd></div>
            <div><dt><Layers className="icon" aria-hidden="true" />Stack</dt><dd>React, Next.js, Node.js, TypeScript, PostgreSQL, Redis, BullMQ</dd></div>
          </dl>
        </article>

        <article className="xp__entry xp__entry--alt">
          <div className="project__head">
            <p className="project__when">June 2021 – April 2026</p>
            <h3>Inzol Consulting</h3>
          </div>
          <div className="xp__time" aria-hidden="true">
            <div className="xp__bar"><i className="xp__seg" style={{ "--a": "6.94%", "--b": "88.89%" } as React.CSSProperties}></i></div>
            <div className="xp__years"><span>2021</span><span>2022</span><span>2023</span><span>2024</span><span>2025</span><span>2026</span></div>
          </div>
          <div className="project__body" data-reveal>
            <p className="project__note"><a className="text-link" target="_blank" rel="noopener noreferrer" href="https://inzol.com">Inzol Consulting</a> is a Montevideo firm, founded in 2009, that helps industrial companies run better. It pairs process engineering with technology to improve manufacturing, maintenance and logistics, from analysing the process to building the software that connects it all.</p>
            <p className="project__lede">Full-stack software engineer and tech lead. <mark className="hl">I led the design and development of full-stack web applications for industrial clients</mark>, digitalizing their business processes and improving operational efficiency.</p>
            <div className="project__aside">
              <h4 className="project__item"><Factory className="icon" aria-hidden="true" />Fischer ERP</h4>
              <p className="project__item-text">A custom ERP for Fischer Uruguay, a metalworking plant. Operators logged raw material, production and quality checks for every process; the system then planned how to cover sales orders from stock and showed where the plant lost performance.</p>
              <h4 className="project__item"><Truck className="icon" aria-hidden="true" />Wood transport planning for UPM</h4>
              <p className="project__item-text">A trip planner for UPM’s logistics team, moving wood from forests through intermediate yards to the mills. It used Gurobi to turn stock, truck capacity and drivers’ hours into the best set of trips for each mill’s demand.</p>
            </div>
          </div>
          <dl className="spec">
            <div><dt><Server className="icon" aria-hidden="true" />Backend</dt><dd>Scalable backend services, REST APIs and business workflows in .NET, Python and relational databases</dd></div>
            <div><dt><Boxes className="icon" aria-hidden="true" />Platforms</dt><dd>Web applications and internal platforms, working closely with stakeholders to turn business requirements into reliable software</dd></div>
            <div><dt><Cloud className="icon" aria-hidden="true" />Cloud</dt><dd>Cloud-native applications and deployment pipelines on Azure, with AWS on some projects, for secure and scalable production environments</dd></div>
            <div><dt><Plug className="icon" aria-hidden="true" />Integrations</dt><dd>Third-party services and enterprise systems, while optimizing application performance and reliability</dd></div>
            <div><dt><Users className="icon" aria-hidden="true" />Leadership</dt><dd>Mentored developers through technical guidance, code reviews and architecture discussions, and contributed to engineering standards and delivery planning</dd></div>
            <div><dt><Sparkles className="icon" aria-hidden="true" />AI</dt><dd>AI and automation initiatives, including early experiments with AI agents</dd></div>
            <div><dt><Layers className="icon" aria-hidden="true" />Stack</dt><dd>.NET, ABP.IO, Angular, React, Python, SQL Server, Azure, AWS</dd></div>
          </dl>
        </article>
      </div>
    </section>
  );
}
