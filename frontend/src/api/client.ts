import records from '../mocks/countries.json';
import featureRecords from '../mocks/features.json';
import comparison from '../mocks/comparisonModels.json';
import forest from '../mocks/randomForest.json';

export type Country = typeof records[number];
export type FeatureName = keyof Country['indicators'];
export type Indicators = Record<FeatureName, number>;
export type Feature = Omit<typeof featureRecords[number], 'name'> & { name: FeatureName };

// Temporary local adapter. Backend field names remain to be agreed.
export async function getCountries(): Promise<string[]> {
  return records.map(country => country.name).sort((a, b) => a.localeCompare(b));
}

export async function getCountry(name: string): Promise<Country> {
  const country = records.find(item => item.name.toLowerCase() === name.toLowerCase());
  if (!country) throw new Error("We don't have demo data for that country. Choose a search suggestion.");
  return country;
}

export const features = featureRecords as Feature[];

export type PredictionModel = 'random-forest' | 'linear-regression' | 'ridge' | 'lasso' | 'elastic-net' | 'decision-tree' | 'svr' | 'mean-baseline';
export const predictionModels = [{ id: 'random-forest', name: 'Random forest (300 trees)' }, ...comparison.models.map(model => ({id: model.id, name: model.name}))] as {id: PredictionModel; name: string}[];
export const modelMetrics = comparison.metrics;
export const modelTraining = comparison.training;
export const predictionModelName = forest.model;

export function predict(values: Indicators, model: PredictionModel = 'random-forest'): number {
  if (model === 'random-forest') {
    // sklearn converts prediction inputs to float32 before traversing trees.
    const inputs = forest.features.map(name => Math.fround(values[name as FeatureName]));
    let total = 0;
    for (const tree of forest.trees) {
      let node = 0;
      while (tree.left[node] !== -1) {
        node = inputs[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
      }
      total += tree.value[node];
    }
    return Math.min(10, Math.max(0, total / forest.trees.length));
  }
  const fitted = comparison.models.find(item => item.id === model)!;
  const inputs = comparison.features.map(name => values[name as FeatureName]);
  let score: number;
  if (fitted.kind === 'tree') {
    const tree = fitted as unknown as {left: number[]; right: number[]; feature: number[]; threshold: number[]; value: number[]};
    let node = 0;
    while (tree.left[node] !== -1) {
      node = Math.fround(inputs[tree.feature[node]]) <= tree.threshold[node] ? tree.left[node] : tree.right[node];
    }
    score = tree.value[node];
  } else if (fitted.kind === 'svr') {
    const svr = fitted as unknown as {mean: number[]; scale: number[]; support: number[][]; dual: number[]; gamma: number; intercept: number};
    const scaled = inputs.map((value, i) => (value - svr.mean[i]) / svr.scale[i]);
    score = svr.intercept;
    svr.support.forEach((support, i) => {
      const distance = support.reduce((sum, value, j) => sum + (scaled[j] - value) ** 2, 0);
      score += svr.dual[i] * Math.exp(-svr.gamma * distance);
    });
  } else {
    const linear = fitted as unknown as {intercept: number; coefficients: number[]};
    score = linear.intercept + inputs.reduce((sum, value, i) => sum + value * linear.coefficients[i], 0);
  }
  return Math.min(10, Math.max(0, score));
}
