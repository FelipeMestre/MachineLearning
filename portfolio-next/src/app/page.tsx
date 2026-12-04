import { JsonLd } from "@/components/json-ld";
import { About } from "@/components/sections/about";
import { AiWorkflow } from "@/components/sections/ai-workflow";
import { Contact } from "@/components/sections/contact";
import { Experience } from "@/components/sections/experience";
import { Hero } from "@/components/sections/hero";
import { MachineLearning } from "@/components/sections/machine-learning";
import { Projects } from "@/components/sections/projects";
import { SiteBehaviour } from "@/components/site-behaviour";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";

// Everything here renders on the server into static HTML. The only client code is SiteBehaviour,
// which adds motion and the 3D scenes to that HTML after it is on screen, and the copy button.
export default function Home() {
  return (
    <>
      <SiteHeader />
      <main id="main">
        <Hero />
        <About />
        <Experience />
        <Projects />
        <MachineLearning />
        <AiWorkflow />
        <Contact />
      </main>
      <SiteFooter />
      <SiteBehaviour />
      <JsonLd />
    </>
  );
}
