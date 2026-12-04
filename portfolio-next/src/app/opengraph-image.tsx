import { ImageResponse } from "next/og";
import { site } from "@/lib/site-config";

// The card shown when the page is shared. Built once, at build time.
export const alt = site.title;
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default function OpengraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: 72,
          background: "#06100b",
          color: "#f8f0e3",
        }}
      >
        <div style={{ display: "flex", fontSize: 30, letterSpacing: 4, color: "#94cbbd" }}>FELIPE MESTRE</div>
        <div style={{ display: "flex", flexDirection: "column" }}>
          <div style={{ display: "flex", fontSize: 132, fontWeight: 800, lineHeight: 0.95, letterSpacing: -3 }}>IT CONNECTS</div>
          <div style={{ display: "flex", fontSize: 132, fontWeight: 800, lineHeight: 0.95, letterSpacing: -3, color: "#fcd58d" }}>THE PIECES</div>
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", fontSize: 32 }}>
          <div style={{ display: "flex" }}>AI full-stack software engineer</div>
          <div style={{ display: "flex", color: "#97aaa0" }}>Montevideo, Uruguay</div>
        </div>
      </div>
    ),
    size,
  );
}
