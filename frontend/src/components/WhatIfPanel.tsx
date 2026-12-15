import { useState } from 'react';
import { features, predict, predictionModels, modelMetrics, modelTraining, type PredictionModel, type Country, type Indicators } from '../api/client';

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
        {predictionModels.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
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
      <p className="muted">Estimate from {predictionModels.find(item => item.id === model)!.name.toLowerCase()}, kept between 0 and 10. Sliders stay within the range seen in the 2019 data. Estimates show patterns in the data, not causes.</p>
      <h3>Compare all models</h3>
      <p className="muted">All predictions below use the same slider values. Models are evaluated separately, without averaging their predictions together.</p>
      <div className="table-scroll"><table aria-label="Model comparison">
        <thead><tr><th scope="col">Model</th><th scope="col">Current estimate</th><th scope="col">Test RMSE ↓</th><th scope="col">Test MAE ↓</th><th scope="col">Test R² ↑</th></tr></thead>
        <tbody>{modelMetrics.map(item => <tr key={item.id}>
          <th scope="row">{item.name}</th><td>{predict(values, item.id as PredictionModel).toFixed(3)}</td>
          <td>{item.rmse.toFixed(3)}</td><td>{item.mae.toFixed(3)}</td><td>{item.r2.toFixed(3)}</td>
        </tr>)}</tbody>
      </table></div>
      <p className="muted">All models use the same {modelTraining.trainCount} training countries and {modelTraining.testCount} held-out test countries from 2019. Lower RMSE and MAE mean less prediction error; higher R² is better. These test metrics stay fixed when sliders move. One split does not establish which model will perform best on new data. Displayed estimates are limited to 0–10; test metrics use original predictions.</p>
    </section>
  );
}
