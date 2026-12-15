import records from '../mocks/countries.json';
import featureRecords from '../mocks/features.json';
import predictModel from '../mocks/predictModel.json';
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

export type PredictionModel = 'random-forest' | 'linear-regression';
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
  let score = predictModel.intercept;
  for (const feature of features) {
    score += predictModel.coefficients[feature.name] * values[feature.name];
  }
  return Math.min(10, Math.max(0, score));
}
