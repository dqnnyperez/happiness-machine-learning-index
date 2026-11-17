import records from '../mocks/countries.json';
export type Country = typeof records[number];
// Temporary local adapter. Backend field names remain to be agreed.
export async function getCountries(): Promise<string[]> {
  return records.map(country => country.name).sort((a, b) => a.localeCompare(b));
}
export async function getCountry(name: string): Promise<Country> {
  const country = records.find(item => item.name.toLowerCase() === name.toLowerCase());
  if (!country) throw new Error("We don't have demo data for that country. Choose a search suggestion.");
  return country;
}
