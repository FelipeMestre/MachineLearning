export function SiteHeader() {
  return (
    <header className="site-header" id="site-header" data-ground="ink">
      <a className="brand" href="#top">Felipe Mestre</a>
      <button className="nav-toggle" type="button" aria-expanded="false" aria-controls="site-nav">Menu</button>
      <nav className="site-nav" id="site-nav" aria-label="Primary">
        <ul role="list">
          <li><a href="#about">About</a></li>
          <li><a href="#experience">My experience</a></li>
          <li><a href="#projects">My projects</a></li>
          <li><a href="#machine-learning">Machine learning</a></li>
          <li><a href="#ai">How I use AI</a></li>
          <li><a className="site-nav__contact" href="#contact">Get in touch</a></li>
        </ul>
      </nav>
    </header>
  );
}
