"use client";
import { Check, Copy } from "lucide-react";

import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";

const LABEL = { idle: "Copy the address", copied: "Copied", selected: "Selected, now copy it" };

export function CopyEmailButton({ email }: { email: string }) {
  const [state, setState] = useState<keyof typeof LABEL>("idle");
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);

  async function copy() {
    try {
      await navigator.clipboard.writeText(email);
      setState("copied");
    } catch {
      // no clipboard permission: select the address on the page for a manual copy
      const shown = document.getElementById("email");
      if (shown) getSelection()?.selectAllChildren(shown);
      setState("selected");
    }
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setState("idle"), 2200);
  }

  return (
    <>
      <Button variant="outline" onClick={copy}>
        {state === "copied" ? <Check className="icon" aria-hidden="true" /> : <Copy className="icon" aria-hidden="true" />}
        {LABEL[state]}
      </Button>
      <span className="sr-only" role="status">
        {state === "copied" ? "Email address copied" : ""}
      </span>
    </>
  );
}
