import { useState } from 'react';
import { features, predict, type PredictionModel, type Country, type Indicators } from '../api/client';

export default function WhatIfPanel({ country }: { country: Country }) {
  const [values, setValues] = useState<Indicators>(country.indicators);
  const [model, setModel] = useState<PredictionModel>('random-forest');
  const estimate = predict(values, model);
  const changed = features.some(feature => values[feature.name] !== country.indicators[feature.name]);

  return (
    <section className="whatif-panel" aria-labelledby="whatif-heading">
      <div className="whatif-header">
        <div>
          <h2 id="whatif-heading">What if?</h2>
          <p className="muted">Starting from {country.name}. Move a slider to see how the model's estimate changes.</p>
        </div>
        <button type="button" onClick={() => setValues(country.indicators)} disabled={!changed}>Reset</button>
      </div>

      <label htmlFor="prediction-model">Prediction model</label>
      <select id="prediction-model" value={model} onChange={event => setModel(event.target.value as PredictionModel)}>
        <option value="random-forest">Random forest (300 trees)</option>
        <option value="linear-regression">Linear regression</option>
      </select>
      <div className="whatif-sliders">
        {features.map(feature => (
          <div className="whatif-row" key={feature.name}>
            <label htmlFor={`whatif-${feature.name}`}>{feature.label}</label>
            <input
              id={`whatif-${feature.name}`}
              type="range"
              min={feature.min}
              max={feature.max}
              step={feature.step}
              value={values[feature.name]}
              onChange={event => setValues({ ...values, [feature.name]: Number(event.target.value) })}
            />
            <output htmlFor={`whatif-${feature.name}`}>{values[feature.name].toFixed(3)}</output>
          </div>
        ))}
      </div>

      <div className="whatif-results">
        <div>
          <p className="eyebrow">REPORTED</p>
          <p className="whatif-number">{country.lifeLadder.toFixed(3)}</p>
        </div>
        <div aria-live="polite">
          <p className="eyebrow">MODEL ESTIMATE</p>
          <p className="whatif-number" data-testid="estimate">{estimate.toFixed(3)}</p>
        </div>
      </div>
      <p className="muted">Estimate from {model === 'random-forest' ? 'random forest (average of 300 trees)' : 'linear regression'}, kept between 0 and 10. Sliders stay within the range seen in the 2019 data. Estimates show patterns in the data, not causes.</p>
    </section>
  );
}
