import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MarkdownRenderer } from './MarkdownRenderer';

describe('MarkdownRenderer', () => {
  it('renders headings, bold/italic text, lists, tables, and safe links', () => {
    const md = [
      '### Summary Heading',
      '',
      'Intro with **bold** and *italic* and [NASA](https://www.nasa.gov).',
      '',
      '- Bullet one',
      '- Bullet two',
      '',
      '1. Step one',
      '2. Step two',
      '',
      '| Event | UTC |',
      '| --- | --- |',
      '| Touchdown | 20:17:40 |',
    ].join('\n');

    render(<MarkdownRenderer content={md} />);

    expect(screen.getByRole('heading', { name: 'Summary Heading' })).toBeInTheDocument();
    expect(screen.getByText('bold').tagName).toBe('STRONG');
    expect(screen.getByText('italic').tagName).toBe('EM');
    expect(screen.getByRole('link', { name: 'NASA' })).toHaveAttribute('href', 'https://www.nasa.gov');
    expect(screen.getByText('Bullet one')).toBeInTheDocument();
    expect(screen.getByText('Step one')).toBeInTheDocument();
    expect(screen.getByRole('table')).toBeInTheDocument();
    expect(screen.getByText('Touchdown')).toBeInTheDocument();
  });

  it('blocks unsafe javascript: links and does not execute raw HTML', () => {
    const unsafeMd = '<script>alert(1)</script> and [click](javascript:alert(1))';
    const { container } = render(<MarkdownRenderer content={unsafeMd} />);

    expect(container.querySelector('script')).toBeNull();
    expect(screen.queryByRole('link', { name: 'click' })).toBeNull();
    expect(screen.getByText(/click/)).toBeInTheDocument();
  });
});

