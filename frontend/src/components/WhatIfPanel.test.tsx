import React from 'react';
import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import WhatIfPanel from './WhatIfPanel';
import { getCountry, predict, predictionModels } from '../api/client';

afterEach(cleanup);

describe('what-if panel', () => {
  it('offers every model and updates the comparison table with slider inputs', async () => {
    const finland = await getCountry('Finland');
    render(<WhatIfPanel country={finland} />);
    expect(screen.getAllByRole('option')).toHaveLength(8);
    fireEvent.change(screen.getByLabelText('Social support'), { target: { value: '0.5' } });
    const inputs = { ...finland.indicators, social_support: 0.5 };
    for (const model of predictionModels) {
      fireEvent.change(screen.getByLabelText('Prediction model'), { target: { value: model.id } });
      expect(screen.getByTestId('estimate').textContent).toBe(predict(inputs, model.id).toFixed(3));
    }
    expect(screen.getByRole('table', { name: 'Model comparison' }).textContent).toContain(predict(inputs, 'svr').toFixed(3));
  });
  it('defaults to random forest and allows switching models after changing an input', async () => {
    const finland = await getCountry('Finland');
    render(<WhatIfPanel country={finland} />);
    const selector = screen.getByLabelText('Prediction model') as HTMLSelectElement;
    expect(selector.value).toBe('random-forest');
    fireEvent.change(screen.getByLabelText('Social support'), { target: { value: '0.5' } });
    const inputs = { ...finland.indicators, social_support: 0.5 };
    expect(screen.getByTestId('estimate').textContent).toBe(predict(inputs).toFixed(3));
    fireEvent.change(selector, { target: { value: 'linear-regression' } });
    expect(screen.getByTestId('estimate').textContent).toBe(predict(inputs, 'linear-regression').toFixed(3));
    fireEvent.change(selector, { target: { value: 'random-forest' } });
    expect(screen.getByTestId('estimate').textContent).toBe(predict(inputs).toFixed(3));
  });
  it('starts each slider at the country values and shows both scores', async () => {
    const finland = await getCountry('Finland');
    render(<WhatIfPanel country={finland} />);
    expect(screen.getAllByRole('slider')).toHaveLength(6);
    expect((screen.getByLabelText('GDP per capita') as HTMLInputElement).value).toBe('1.34');
    expect(screen.getByText('7.769')).toBeTruthy();
    expect(screen.getByTestId('estimate').textContent).toBe(predict(finland.indicators).toFixed(3));
    expect((screen.getByRole('button', { name: 'Reset' }) as HTMLButtonElement).disabled).toBe(true);
  });

  it('updates the estimate when a slider moves and restores it on reset', async () => {
    const finland = await getCountry('Finland');
    render(<WhatIfPanel country={finland} />);
    const start = screen.getByTestId('estimate').textContent;

    fireEvent.change(screen.getByLabelText('Social support'), { target: { value: '0.5' } });
    const lowered = predict({ ...finland.indicators, social_support: 0.5 }).toFixed(3);
    expect(screen.getByTestId('estimate').textContent).toBe(lowered);
    expect(lowered).not.toBe(start);

    fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
    expect(screen.getByTestId('estimate').textContent).toBe(start);
    expect((screen.getByLabelText('Social support') as HTMLInputElement).value).toBe('1.587');
  });
});
