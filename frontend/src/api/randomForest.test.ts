import { expect, it } from 'vitest';
import { predict, type Indicators } from './client';
import references from './randomForest.reference.json';

it('matches sklearn for countries, changed inputs, and tree split boundaries', () => {
  for (const sample of references) {
    expect(predict(sample.values as Indicators)).toBeCloseTo(sample.expected, 10);
  }
});
