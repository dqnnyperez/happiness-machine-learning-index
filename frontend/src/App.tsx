import ExplorerPage from './pages/ExplorerPage';

export default function App() {
  return (
    <div className="app-shell">
      <header className="site-header">
        <a className="brand" href="/" aria-label="Happiness Index home">
          <span className="brand-icon" aria-hidden="true">h<span>.</span></span>
          <span>Happiness Index <small>EXPLORER</small></span>
        </a>
        <span className="project-label">CS 222 · Team project</span>
      </header>
      <main id="main-content"><ExplorerPage /></main>
      <footer>Happiness Machine Learning Index <span>Interactive model demo</span></footer>
    </div>
  );
}
