import { pianoRoll } from "@/content/piano-roll";

export function PianoRoll({ track, describedBy }: { track: keyof typeof pianoRoll; describedBy: string }) {
  const { viewBox, height, label, grid, notes } = pianoRoll[track];
  return (
    <div className="roll__lane">
      <svg className="roll__plot" viewBox={viewBox} preserveAspectRatio="none" role="img" aria-describedby={describedBy} aria-label={label}>
        <g className="roll__grid">
          {grid.map((x) => (
            <line key={x} x1={x} x2={x} y1={0} y2={height} />
          ))}
        </g>
        <g className="roll__notes">
          {notes.map(([x, y, width, noteHeight, title]) => (
            <rect key={`${x}-${y}`} x={x} y={y} width={width} height={noteHeight}>
              <title>{title}</title>
            </rect>
          ))}
        </g>
      </svg>
    </div>
  );
}
