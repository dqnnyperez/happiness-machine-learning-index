import { describe, expect, it } from 'vitest';
import { features, getCountry, predict, type Indicators } from './client';
import predictModel from '../mocks/predictModel.json';

function allAt(value: number): Indicators {
  return Object.fromEntries(features.map(feature => [feature.name, value])) as Indicators;
}

describe('predict', () => {
  it('returns the intercept when every indicator is zero', () => {
    expect(predict(allAt(0), 'linear-regression')).toBeCloseTo(predictModel.intercept);
  });

  it('adds coefficient times value for each indicator', async () => {
    const finland = await getCountry('Finland');
    let expected = predictModel.intercept;
    for (const feature of features) {
      expected += predictModel.coefficients[feature.name] * finland.indicators[feature.name];
    }
    expect(predict(finland.indicators, 'linear-regression')).toBeCloseTo(expected);
  });

  it('keeps estimates between 0 and 10', () => {
    expect(predict(allAt(100), 'linear-regression')).toBe(10);
    expect(predict(allAt(-100), 'linear-regression')).toBe(0);
  });
});
