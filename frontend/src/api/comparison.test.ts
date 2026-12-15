import { expect, it } from 'vitest';
import { predict, predictionModels, modelMetrics, type Indicators, type PredictionModel } from './client';
import references from './comparison.reference.json';

it('matches Python predictions for every model on countries and adjusted inputs', () => {
  expect(predictionModels).toHaveLength(8);
  expect(modelMetrics).toHaveLength(8);
  for (const sample of references) {
    for (const [model, expected] of Object.entries(sample.predictions)) {
      expect(predict(sample.values as Indicators, model as PredictionModel)).toBeCloseTo(expected, 9);
    }
  }
});
