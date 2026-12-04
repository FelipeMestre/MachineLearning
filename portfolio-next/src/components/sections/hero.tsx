import { ArrowDown } from "lucide-react";
import { buttonVariants } from "@/components/ui/button";

export function Hero() {
  return (
    <section className="hero hero--puzzle" id="top" data-ground="ink" aria-labelledby="hero-puzzle-title">
      <div className="puzzle" aria-hidden="true"><canvas id="puzzle"></canvas></div>
      <div className="hero__lead">
        <div className="hero__copy">
          <h1 className="hero__title" id="hero-puzzle-title">
            <span className="hero__who">Felipe Mestre, AI full-stack software engineer</span>
            <span className="hero__claim display">
              <span className="sr-only">IT connects the pieces</span>
              <span aria-hidden="true">
                <span className="w"><span className="w__i" style={{ "--i": "0" } as React.CSSProperties}>IT</span></span>{' '}
                <span className="w"><span className="w__i" style={{ "--i": "1" } as React.CSSProperties}>connects</span></span>{' '}
                <span className="w"><span className="w__i" style={{ "--i": "2" } as React.CSSProperties}>the</span></span>{' '}
                <span className="w"><span className="w__i" style={{ "--i": "3" } as React.CSSProperties}>pieces</span></span>
              </span>
            </span>
          </h1>
          <p className="hero__sub">Every organization is a puzzle, and IT is the piece that lets the rest work at their best. </p>
          <p>I design and build that piece, so teams move faster, decisions rest on real data and customers get a better experience.</p>
          <div className="hero__actions">
            <a className={buttonVariants()} href="#contact">Get in touch<ArrowDown className="icon" aria-hidden="true" /></a>
          </div>
        </div>
      </div>
    </section>
  );
}
