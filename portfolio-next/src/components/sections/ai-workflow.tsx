import { FileText, Flame, GitFork, Palette, Search, ShieldCheck, Split, Workflow } from "lucide-react";
export function AiWorkflow() {
  return (
    <section className="section ai" id="ai" data-ground="ink" aria-labelledby="ai-title">
      <div className="wrap">
        <header className="section-head">
          <h2 className="display" id="ai-title" data-split>How I Use AI Coding</h2>
          <p data-reveal>I spent three years in the industry before coding agents arrived. 
            Since then I have combined that experience with the new tools to sharpen my engineering workflow, so I build systems faster and to a higher standard.</p>
        </header>

        <div className="ai__flow">
          <ol className="flow" id="ai-flow">
            <li className="flow__rail" aria-hidden="true"><i></i></li>
            <li className="flow__step" data-reveal>
              <span className="flow__n" aria-hidden="true">01</span>
              <h3><Search className="icon" aria-hidden="true" />Understand the Context</h3>
              <p>Understand the business, the project and the people involved in it, and then the change to build.</p>
              <p>From there work out the expected behaviour, the edge cases and the non-functional limits the system has to respect.</p>
            </li>
            <li className="flow__step" data-reveal>
              <span className="flow__n" aria-hidden="true">02</span>
              <h3><FileText className="icon" aria-hidden="true" />Brief the model</h3>
              <p>Explain the feature the way I would to a new teammate: the goal, the constraints on reliability, concurrency, load and data consistency, and what is out of scope.</p>
            </li>
            <li className="flow__step" data-reveal>
              <span className="flow__n" aria-hidden="true">03</span>
              <h3><Flame className="icon" aria-hidden="true" />Warm it up and save time</h3>
              <p>Before asking for code, ask it to walk me through the current flow and name the risks. This will make the model read the code, that is cheaper than writing it.</p>
              <p>Correct anything here, where a mistake costs one message instead of a rewrite.</p>
            </li>
            <li className="flow__step" data-reveal>
              <span className="flow__n" aria-hidden="true">04</span>
              <h3><GitFork className="icon" aria-hidden="true" />Ask for alternatives</h3>
              <p>When a problem has more than one reasonable answer, ask for two or three, each with its trade-offs, and then I decide.</p>
            </li>
            <li className="flow__step" data-reveal>
              <span className="flow__n" aria-hidden="true">05</span>
              <h3><Workflow className="icon" aria-hidden="true" />Leverage orchestration and spend less tokens</h3>
              <p>A stronger model plans the work, splits it into independent units and reviews what comes back.</p>
              <p>Cheaper models write the units in parallel, each one limited to its own files, with the tests next to the code.</p>
            </li>
            <li className="flow__step" data-reveal>
              <span className="flow__n" aria-hidden="true">06</span>
              <h3><ShieldCheck className="icon" aria-hidden="true" />Validation</h3>
              <p>The agent records product decisions in long-term memory, so other agent sessions and teammates start with the same context. </p>
              <p>Then it turns those decisions into automated tests for the application logic and, when it helps, drives the browser to test the system end to end. </p>

            </li>
          </ol>
          <div className="ai__side">
            <div className="ai__intro">
              <p className="ai__kicker" data-reveal>Leverage Worktrees and Docker</p>
              <h3 className="ai__title" data-reveal><Split className="icon" aria-hidden="true" />Parallel work</h3>
              <p className="ai__note" data-reveal>When the work splits into simple, independent tasks, each one gets its own git worktree and its own Docker stack. </p>
            </div>
          <div className="ai__intro">
            <p className="ai__kicker" data-reveal>The design</p>
            <h3 className="ai__title" data-reveal><Palette className="icon" aria-hidden="true" />Leverage the App&apos;s Design System</h3>
            <p className="ai__note" data-reveal>Load the app&apos;s design system into the agent to generate designs. Or integrate the agent against the work of the designer to speed up frontend implementations</p>
          </div>

          </div>
        </div>
      </div>
    </section>
  );
}
