import records from '../mocks/countries.json';
import featureRecords from '../mocks/features.json';
import predictModel from '../mocks/predictModel.json';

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

export const predictionModelName = predictModel.model;

export function predict(values: Indicators): number {
  let score = predictModel.intercept;
  for (const feature of features) {
    score += predictModel.coefficients[feature.name] * values[feature.name];
  }
  return Math.min(10, Math.max(0, score));
}
