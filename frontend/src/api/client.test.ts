import { describe, expect, it } from 'vitest';
import { features, getCountry, predict, type Indicators } from './client';
import predictModel from '../mocks/predictModel.json';

function allAt(value: number): Indicators {
  return Object.fromEntries(features.map(feature => [feature.name, value])) as Indicators;
}

describe('predict', () => {
  it('returns the intercept when every indicator is zero', () => {
    expect(predict(allAt(0))).toBeCloseTo(predictModel.intercept);
  });

  it('adds coefficient times value for each indicator', async () => {
    const finland = await getCountry('Finland');
    let expected = predictModel.intercept;
    for (const feature of features) {
      expected += predictModel.coefficients[feature.name] * finland.indicators[feature.name];
    }
    expect(predict(finland.indicators)).toBeCloseTo(expected);
  });

  it('keeps estimates between 0 and 10', () => {
    expect(predict(allAt(100))).toBe(10);
    expect(predict(allAt(-100))).toBe(0);
  });
});
