// The stage is empty on the server: the 3D model is drawn into it once it nears the screen (see lib/site.js).
// Without WebGL the figure hides itself and the facts beside it carry the design.
export function ArchFigure({ name }: { name: "worldcup" | "openbank" }) {
  return (
    <figure className="arch" data-arch={name} data-ground="ink">
      <div className="arch__stage">
        <canvas aria-hidden="true"></canvas>
        <div className="arch__labels"></div>
      </div>
      <figcaption>Click any part to lift it out, turn it and read what it does.</figcaption>
    </figure>
  );
}
