import { useEffect, useRef, useState } from 'react';
import { getCountries, getCountry, type Country } from '../api/client';
import WhatIfPanel from '../components/WhatIfPanel';

const features: { name: keyof Country['indicators']; label: string; definition: string }[] = [
  { name: 'gdp_per_capita', label: 'GDP per capita', definition: 'Contribution associated with economic output per person; not GDP in dollars.' },
  { name: 'social_support', label: 'Social support', definition: 'Contribution associated with having someone to count on.' },
  { name: 'healthy_life_expectancy', label: 'Healthy life expectancy', definition: 'Contribution associated with healthy lifespan; not a number of years.' },
  { name: 'freedom', label: 'Freedom to make life choices', definition: 'Contribution associated with freedom to choose how to live.' },
  { name: 'generosity', label: 'Generosity', definition: 'Contribution associated with generosity.' },
  { name: 'perceptions_of_corruption', label: 'Perceptions of corruption', definition: 'Contribution associated with perceptions of corruption; not a corruption percentage.' },
];

export default function ExplorerPage() {
  const [names, setNames] = useState<string[]>([]);
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [country, setCountry] = useState<Country | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const request = useRef(0);
  const optionsRef = useRef<HTMLUListElement>(null);
  useEffect(() => { getCountries().then(setNames).catch(() => setError('Could not load the demo list. Reload the page to retry.')); }, []);
  const matches = names.filter(name => name.toLowerCase().includes(query.trim().toLowerCase()));
  useEffect(() => {
    if (open && active >= 0) {
      const option = optionsRef.current?.children[active] as HTMLElement | undefined;
      option?.scrollIntoView?.({ block: 'nearest' });
    }
  }, [active, open]);
  async function select(name: string) {
    const id = ++request.current;
    setQuery(name); setOpen(false); setActive(-1); setCountry(null); setError(''); setLoading(true);
    try { const data = await getCountry(name); if (id === request.current) setCountry(data); }
    catch (err) { if (id === request.current) setError(err instanceof Error ? err.message : 'Could not load this country. Try again.'); }
    finally { if (id === request.current) setLoading(false); }
  }
  return <>
    <div className="page-heading"><p className="eyebrow">COUNTRY EXPLORER</p><h1>A closer look at happiness.</h1><p className="intro">Explore a country's reported happiness score and the six indicators that help put it in context.</p></div>
    <aside className="demo-banner"><strong>Local demo · 2019</strong> Uses all 156 country rows from 2019.csv. Backend integration is pending.</aside>
    <section className="search-panel" aria-labelledby="search-heading">
      <form onSubmit={event => { event.preventDefault(); void select(open && active >= 0 ? matches[active] : query.trim()); }}>
        <label id="search-heading" htmlFor="country-search">Find a country</label>
        <div className="search-row"><div className="search-control">
          <input id="country-search" role="combobox" aria-autocomplete="list" aria-expanded={open && matches.length > 0} aria-controls="country-options" aria-activedescendant={open && active >= 0 ? `country-${active}` : undefined} autoComplete="off" value={query} placeholder="Try Finland or South Korea" onFocus={() => setOpen(true)} onBlur={() => setOpen(false)} onChange={event => { setQuery(event.target.value); setOpen(true); setActive(-1); }} onKeyDown={event => {
            if (event.key === 'Escape') { setOpen(false); setActive(-1); }
            if (event.key === 'Enter' && open && active >= 0) { event.preventDefault(); void select(matches[active]); }
            if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); setOpen(true); setActive(index => matches.length ? (event.key === 'ArrowDown' ? (index + 1) % matches.length : (index <= 0 ? matches.length - 1 : index - 1)) : -1); }
          }} />
          {open && matches.length > 0 && <ul ref={optionsRef} id="country-options" role="listbox" aria-label="Country suggestions">{matches.map((name, index) => <li id={`country-${index}`} role="option" aria-selected={active === index} key={name} className={active === index ? 'active' : ''} onMouseDown={event => event.preventDefault()} onClick={() => void select(name)}>{name}</li>)}</ul>}
        </div><button type="submit" disabled={!query.trim() || loading}>Explore</button></div>
        <p className="muted">Type to filter countries, or scroll the list to browse. Use arrow keys and Enter to choose a suggestion.</p>
        {open && query.trim() && matches.length === 0 && <p role="status" className="muted">No matching countries in this demo. Try Finland or Korea.</p>}
      </form>

    </section>
    <div aria-live="polite" aria-busy={loading}>
      {loading && <p className="empty-panel" role="status">Loading country…</p>}
      {error && <div className="error-panel" role="alert"><p>{error}</p><button onClick={() => void select(query.trim())}>Retry</button></div>}
      {!loading && !error && country && <>
        <section className="score-card" aria-label="Reported happiness score"><div><p className="eyebrow">REPORTED · {country.year}</p><h2>{country.name}</h2><p>Happiness score · 2019 dataset</p></div><div className="score-number">{country.lifeLadder.toFixed(3)}<span> / 10</span></div></section>
        <section className="indicator-panel" aria-labelledby="indicators-heading"><h2 id="indicators-heading">Six indicators</h2><p className="muted">These are contribution values from the provided 2019 table, not raw measurements. They do not establish causation.</p>
          <div className="table-scroll"><table><caption className="sr-only">Indicators for {country.name}, {country.year}</caption><thead><tr><th scope="col">Indicator</th><th scope="col">Value</th><th scope="col">Unit</th><th scope="col">What it means</th></tr></thead><tbody>{features.map(feature => <tr key={feature.name}><th scope="row">{feature.label}</th><td>{country.indicators[feature.name].toFixed(3)}</td><td>Score contribution</td><td>{feature.definition}</td></tr>)}</tbody></table></div>
        </section>
        <WhatIfPanel key={country.name} country={country} />
      </>}
      {!loading && !error && !country && <section className="empty-panel"><span className="empty-icon" aria-hidden="true">◎</span><h2>Every country has a story</h2><p>Choose a country above to see its reported score, year, and indicators.</p></section>}
    </div>
  </>;
}
