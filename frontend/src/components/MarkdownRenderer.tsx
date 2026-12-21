import React from 'react';

interface MarkdownRendererProps {
  content: string;
  className?: string;
}

const SAFE_URL_RE = /^(https?:\/\/|\/)/i;

function renderInline(text: string, keyPrefix: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  // Match links [label](url), bold **text**, inline code `code`, or italic *text* / _text_
  const tokenRe = /\[([^\]]+)\]\(([^)]+)\)|\*\*([^*]+)\*\*|`([^`]+)`|\*([^*\n]+)\*|_([^_\n]+)_/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null;
  let tokenIdx = 0;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(text.slice(lastIdx, match.index));
    }

    const key = `${keyPrefix}-${tokenIdx++}`;
    if (match[1] !== undefined && match[2] !== undefined) {
      const label = match[1];
      const href = match[2].trim();
      if (SAFE_URL_RE.test(href)) {
        nodes.push(
          <a key={key} href={href} target="_blank" rel="noopener noreferrer" className="md-link">
            {renderInline(label, `${key}-l`)}
          </a>,
        );
      } else {
        nodes.push(label);
      }
    } else if (match[3] !== undefined) {
      nodes.push(<strong key={key}>{renderInline(match[3], `${key}-b`)}</strong>);
    } else if (match[4] !== undefined) {
      nodes.push(
        <code key={key} className="md-inline-code">
          {match[4]}
        </code>,
      );
    } else if (match[5] !== undefined || match[6] !== undefined) {
      const emText = match[5] ?? match[6] ?? '';
      nodes.push(<em key={key}>{renderInline(emText, `${key}-i`)}</em>);
    }

    lastIdx = tokenRe.lastIndex;
  }

  if (lastIdx < text.length) {
    nodes.push(text.slice(lastIdx));
  }

  return nodes;
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes('|')) return false;
  const cells = trimmed.replace(/^\|/, '').replace(/\|$/, '').split('|');
  return cells.length > 0 && cells.every((c) => /^\s*:?-{2,}:?\s*$/.test(c));
}

function parseTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim());
}

export const MarkdownRenderer: React.FC<MarkdownRendererProps> = ({ content, className }) => {
  if (!content) return null;

  const lines = content.replace(/\r\n/g, '\n').split('\n');
  const blocks: React.ReactNode[] = [];
  let i = 0;
  let blockIdx = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Headings (# .. ######)
    const headingMatch = /^(#{1,6})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2];
      const key = `h-${blockIdx++}`;
      const Tag = (`h${Math.min(level + 1, 6)}`) as keyof React.JSX.IntrinsicElements;
      blocks.push(
        <Tag key={key} className={`md-heading md-h${level}`}>
          {renderInline(text, key)}
        </Tag>,
      );
      i++;
      continue;
    }

    // Markdown table (header line + separator line)
    if (trimmed.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = parseTableRow(trimmed);
      i += 2; // skip header + separator
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes('|')) {
        rows.push(parseTableRow(lines[i]));
        i++;
      }
      const key = `tbl-${blockIdx++}`;
      blocks.push(
        <div key={key} className="md-table-wrapper">
          <table className="md-table">
            <thead>
              <tr>
                {headers.map((h, hIdx) => (
                  <th key={`${key}-th-${hIdx}`}>{renderInline(h, `${key}-th-${hIdx}`)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rIdx) => (
                <tr key={`${key}-tr-${rIdx}`}>
                  {headers.map((_, cIdx) => (
                    <td key={`${key}-td-${rIdx}-${cIdx}`}>
                      {renderInline(row[cIdx] ?? '', `${key}-td-${rIdx}-${cIdx}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    // Unordered list (- or *)
    if (/^[-*]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*]\s+/, ''));
        i++;
      }
      const key = `ul-${blockIdx++}`;
      blocks.push(
        <ul key={key} className="md-list md-ul">
          {items.map((item, idx) => (
            <li key={`${key}-li-${idx}`}>{renderInline(item, `${key}-li-${idx}`)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    // Ordered list (1. 2. ...)
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
        i++;
      }
      const key = `ol-${blockIdx++}`;
      blocks.push(
        <ol key={key} className="md-list md-ol">
          {items.map((item, idx) => (
            <li key={`${key}-li-${idx}`}>{renderInline(item, `${key}-li-${idx}`)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    // Paragraph (collect consecutive non-special lines)
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^#{1,6}\s+/.test(lines[i].trim()) &&
      !/^[-*]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      !(lines[i].trim().includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      paraLines.push(lines[i].trim());
      i++;
    }
    const key = `p-${blockIdx++}`;
    blocks.push(
      <p key={key} className="answer-paragraph md-paragraph">
        {paraLines.map((pLine, pIdx) => (
          <React.Fragment key={`${key}-l-${pIdx}`}>
            {pIdx > 0 && <br />}
            {renderInline(pLine, `${key}-l-${pIdx}`)}
          </React.Fragment>
        ))}
      </p>,
    );
  }

  return <div className={className ? `markdown-content ${className}` : 'markdown-content'}>{blocks}</div>;
};

