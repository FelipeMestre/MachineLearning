import { ArrowUpRight, BrainCircuit, CalendarClock, Cpu, Database, FlaskConical, LayoutTemplate, Network, Radio, Server, TrendingUp, Workflow } from "lucide-react";
import { BrandIcon } from "@/components/brand-icon";
import { ArchFigure } from "@/components/arch-figure";
import { buttonVariants } from "@/components/ui/button";

export function Projects() {
  return (
    <section className="section projects" id="projects" data-ground="paper-raised" aria-labelledby="projects-title">
      <div className="wrap">
        <header className="section-head">
          <h2 className="display" id="projects-title" data-split>My projects</h2>
          <p data-reveal>Researching system design I created this two systems, emphasizing in non-functional requirements. Both are public, with the architecture written down next to the code.</p>
        </header>

        <article className="project project--story">
          <div data-reveal>
            <h3>World Cup AI Scout</h3>
            <p className="project__lede">
              A chat app that answers questions about the FIFA World Cup 2026, built to research best practices for agents that use tools.
              <mark className="hl">A conversation survives a page refresh while the agent is still streaming</mark>, and a second client, such as a mobile app,
              can join it <mark className="hl">without losing or repeating messages</mark>.
            </p>
            <p className="mt-3">
              The key is <mark className="hl">a worker that talks to the LLM API</mark> and writes each message to a Redis stream, so the answer is computed even
              after the frontend’s request has ended. Each client subscribes over a WebSocket with <mark className="hl">its own cursor</mark>, so it only receives
              what it has not seen yet.
            </p>
            <div className="project__links">
              <a className={buttonVariants()} target="_blank" rel="noopener noreferrer" href="https://football-data-agent.vercel.app/">Open the live app<ArrowUpRight className="icon" aria-hidden="true" /></a>
              <a className="repo-link" target="_blank" rel="noopener noreferrer" href="https://github.com/FelipeMestre/FIFA-World-Cup-Ai-Agent"><BrandIcon name="github" />github.com/FelipeMestre/FIFA-World-Cup-Ai-Agent</a>
            </div>
            <p className="project__login">Sign in with <code>qa-local@example.com</code> and the password <code>password</code>. Yes, I am publishing a login on the open internet, and yes, the password is “password”. It is a demo account with nothing to steal but a few bucks in tokens, so please ask it about football.</p>
          </div>
          <dl className="spec" data-reveal>
            <div><dt><LayoutTemplate className="icon" aria-hidden="true" />Frontend</dt><dd>Next.js 16, with route handlers as a backend for the frontend</dd></div>
            <div><dt><Server className="icon" aria-hidden="true" />API</dt><dd>FastAPI</dd></div>
            <div><dt><Workflow className="icon" aria-hidden="true" />Async work</dt><dd>An Arq worker runs the model calls; results reach the browser through Redis Streams</dd></div>
            <div><dt><Database className="icon" aria-hidden="true" />Data</dt><dd>Postgres 16 and Redis 7 for the job queue, streams, cache and flags</dd></div>
            <div><dt><BrainCircuit className="icon" aria-hidden="true" />Model</dt><dd>OpenRouter</dd></div>
            <div><dt><TrendingUp className="icon" aria-hidden="true" />Scaling</dt><dd>Horizontal: add FastAPI replicas or workers</dd></div>
          </dl>
          <ArchFigure name="worldcup" />
        </article>

        <article className="project project--story">
          <div data-reveal>
            <h3>OpenBank</h3>
            <p className="project__lede">
              A banking backend built to research how a bank can process many operations at once <mark className="hl">without race conditions</mark>
              or balances left inconsistent by a request cut halfway, and <mark className="hl">recover reliably after a crash</mark>. It covers accounts,
              transfers, deposits, withdrawals, credit cards, payments and balances, and how they scale.
            </p>
            <p className="mt-3">
              The key is Kafka and Flink. Kafka keys every event by account, so the operations on one account are read in order
              even when they arrive at the same time, which rules out race conditions. Flink processes each event by type with pure
              functions and deduplicates by request, <mark className="hl">so handling an event twice never changes a balance twice</mark>. It checkpoints its
              state to disk and, <mark className="hl">after a crash, resumes from the last checkpoint</mark>. A transfer reserves the funds on the source account
              and emits the credit as its own event, so a request cut halfway never leaves money debited and not credited.
            </p>
            <a className="repo-link" target="_blank" rel="noopener noreferrer" href="https://github.com/FelipeMestre/Banking-System"><BrandIcon name="github" />github.com/FelipeMestre/Banking-System</a>
          </div>
          <dl className="spec" data-reveal>
            <div><dt><Radio className="icon" aria-hidden="true" />Streaming</dt><dd>Kafka in KRaft mode, with 9 consumers</dd></div>
            <div><dt><Cpu className="icon" aria-hidden="true" />Processing</dt><dd>Two PyFlink jobs: account service and card service</dd></div>
            <div><dt><Network className="icon" aria-hidden="true" />Gateway</dt><dd>FastAPI, laid out by domain</dd></div>
            <div><dt><Database className="icon" aria-hidden="true" />Data</dt><dd>Postgres, plus Redis as cache and status registry</dd></div>
            <div><dt><CalendarClock className="icon" aria-hidden="true" />Batch</dt><dd>Statement close</dd></div>
            <div><dt><FlaskConical className="icon" aria-hidden="true" />Tests</dt><dd>46 backend and 10 frontend</dd></div>
          </dl>
          <ArchFigure name="openbank" />
        </article>
      </div>
    </section>
  );
}
