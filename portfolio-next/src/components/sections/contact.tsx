import { Mail } from "lucide-react";
import { BrandIcon } from "@/components/brand-icon";
import { CopyEmailButton } from "@/components/copy-email-button";
import { buttonVariants } from "@/components/ui/button";

export function Contact() {
  return (
    <section className="section contact" id="contact" data-ground="paper-raised" aria-labelledby="contact-title">
      <div className="wrap">
        <h2 className="eyebrow" id="contact-title">Get in touch</h2>
        <p className="contact__email" id="email" data-reveal>felipej.mestre@gmail.com</p>
        <p className="contact__text" data-reveal>Email is the fastest way to reach me, whether it is a role, a project or a second opinion on an architecture. I’m based in Montevideo, Uruguay, and work in English, Spanish and Portuguese.</p>
        <div className="contact__actions" data-reveal>
          <a className={buttonVariants()} href="mailto:felipej.mestre@gmail.com"><Mail className="icon" aria-hidden="true" />Write an email</a>
          <CopyEmailButton email="felipej.mestre@gmail.com" />
        </div>
        <ul className="contact__links" role="list" data-reveal>
          <li><a className="text-link" target="_blank" rel="noopener noreferrer" href="https://github.com/FelipeMestre"><BrandIcon name="github" />GitHub</a></li>
          <li><a className="text-link" target="_blank" rel="noopener noreferrer" href="https://www.linkedin.com/in/felipe-mestre-55224816a/"><BrandIcon name="linkedin" />LinkedIn</a></li>
        </ul>
      </div>
    </section>
  );
}
