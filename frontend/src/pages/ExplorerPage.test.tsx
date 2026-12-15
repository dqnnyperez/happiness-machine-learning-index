import React from 'react';
import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import ExplorerPage from './ExplorerPage';
import { getCountries } from '../api/client';

afterEach(cleanup);
describe('country explorer milestone', () => {
  it('starts with an empty state and identifies the partial local dataset', () => {
    render(<ExplorerPage />);
    expect(screen.getByText('Every country has a story')).toBeTruthy();
    expect(screen.getByText(/Uses all 156 country rows/)).toBeTruthy();
    expect(screen.queryByLabelText('Reported happiness score')).toBeNull();
  });
  it('selects Finland using partial search and the keyboard, with six defined indicators', async () => {
    const user = userEvent.setup(); render(<ExplorerPage />);
    await user.type(screen.getByRole('combobox'), 'fIN');
    expect(await screen.findByRole('option', { name: 'Finland' })).toBeTruthy();
    await user.keyboard('{ArrowDown}{Enter}');
    const score = await screen.findByLabelText('Reported happiness score');
    expect(within(score).getByText('Finland')).toBeTruthy();
    expect(within(score).getByText('7.769')).toBeTruthy();
    expect(within(score).getByText('REPORTED · 2019')).toBeTruthy();
    expect(within(screen.getByRole('table', { name: /Indicators for/ })).getAllByRole('row')).toHaveLength(7);
    expect(screen.getAllByText('Score contribution')).toHaveLength(6);
    expect(screen.getByText(/not GDP in dollars/)).toBeTruthy();
    expect(screen.getByText(/not a number of years/)).toBeTruthy();
  });
  it('matches within the country name and supports pointer selection', async () => {
    const user = userEvent.setup(); render(<ExplorerPage />);
    await user.type(screen.getByRole('combobox'), 'korea');
    await user.click(await screen.findByRole('option', { name: 'South Korea' }));
    const score = await screen.findByLabelText('Reported happiness score');
    expect(within(score).getByText('South Korea')).toBeTruthy();
    expect(within(score).getByText('5.895')).toBeTruthy();
  });
  it('removes the previous score after a missing-country search and allows recovery', async () => {
    const user = userEvent.setup(); render(<ExplorerPage />);
    const input = screen.getByRole('combobox');
    await user.type(input, 'Finland{Enter}');
    await screen.findByLabelText('Reported happiness score');
    await user.clear(input); await user.type(input, 'Atlantis{Enter}');
    expect(await screen.findByRole('alert')).toBeTruthy();
    expect(screen.queryByLabelText('Reported happiness score')).toBeNull();
    await user.clear(input); await user.type(input, 'Denmark{Enter}');
    const score = await screen.findByLabelText('Reported happiness score');
    expect(within(score).getByText('7.600')).toBeTruthy();
    expect(screen.queryByRole('alert')).toBeNull();
  });
  it('closes suggestions on Escape', async () => {
    const user = userEvent.setup(); render(<ExplorerPage />);
    await user.type(screen.getByRole('combobox'), 'fin');
    await screen.findByRole('option', { name: 'Finland' });
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('listbox')).toBeNull();
  });
  it('shows all countries in the dropdown and lets users choose beyond the first eight', async () => {
    const user = userEvent.setup(); render(<ExplorerPage />);
    const names = await getCountries();
    await user.click(screen.getByRole('combobox'));
    const options = await screen.findAllByRole('option');
    expect(options).toHaveLength(names.length);
    expect(screen.queryByRole('slider')).toBeNull();
    await user.click(screen.getByRole('option', { name: names[names.length - 1] }));
    expect(within(await screen.findByLabelText('Reported happiness score')).getByText(names[names.length - 1])).toBeTruthy();
  });
  it('allows keyboard navigation beyond the first eight suggestions', async () => {
    const user = userEvent.setup(); render(<ExplorerPage />);
    const names = await getCountries();
    await user.click(screen.getByRole('combobox'));
    await screen.findAllByRole('option');
    await user.keyboard('{ArrowDown>12}{Enter}');
    expect(within(await screen.findByLabelText('Reported happiness score')).getByText(names[11])).toBeTruthy();
  });
});
