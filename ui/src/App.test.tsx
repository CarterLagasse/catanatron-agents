import { test, expect, vi, afterEach } from 'vitest';
import { render, fireEvent, cleanup } from '@testing-library/react';
import App from './App';
import { getJaxAgents } from './utils/apiClient';

afterEach(cleanup);

vi.mock('./utils/apiClient', async (importOriginal) => ({
  ...await importOriginal<typeof import('./utils/apiClient')>(),
  getJaxAgents: vi.fn().mockResolvedValue([]),
}));

test('renders opponent choice and settings on the home page', () => {
  const { getByText, getByRole, getAllByRole } = render(<App />);
  expect(getByText(/Choose your opponent/i)).toBeInTheDocument();
  expect(getByText(/Points to win/i)).toBeInTheDocument();
  expect(getByText(/Card discard limit/i)).toBeInTheDocument();
  expect(getByText(/Seats/i)).toBeInTheDocument();
  expect(getAllByRole('button', { name: /Catanatron/i }).length).toBeGreaterThan(0);
  expect(getByRole('button', { name: /^Play/i })).toBeInTheDocument();
});

test('defaults to three v3 bots and switches back to a duel', async () => {
  vi.mocked(getJaxAgents).mockResolvedValue([
    { key: 'JAX:psro-medium', label: 'PSRO Medium', group: 'PSRO', level: 'Medium' },
    { key: 'JAX:psro-v3', label: 'PSRO v3', group: 'PSRO', num_players: 4 },
  ]);
  const { findByRole, getByRole, getByText } = render(<App />);
  expect(await findByRole('button', { name: 'Play PSRO v3' })).toBeEnabled();
  expect(getByText('Seats (4 of 4)')).toBeInTheDocument();
  expect(getByRole('button', { name: /^PSRO v3/ })).toHaveAttribute('aria-pressed', 'true');
  fireEvent.click(getByRole('button', { name: /^Medium/ }));
  expect(getByText('Seats (2 of 4)')).toBeInTheDocument();
  expect(getByRole('button', { name: 'Play PSRO Medium' })).toBeEnabled();
});
