// Citation markers are `[n]` outside Markdown code. This mirrors
// `citation_markers` in src/chat.rs; both are checked against citation-cases.json.

export type CitationMarker = { start: number; end: number; number: string };

const BACKTICK = 96, TILDE = 126, OPEN = 91, CLOSE = 93, NEWLINE = 10;
const isDigit = (code: number) => code >= 48 && code <= 57;
const isBlank = (code: number) => code === 32 || code === 9 || code === 13;

// Fence opener/closer: leading spaces, tabs and blockquote markers, then a run of ` or ~.
function fence(line: string): { char: number; count: number; rest: string } | null {
  let index = 0;
  while (index < line.length && (isBlank(line.charCodeAt(index)) || line.charCodeAt(index) === 62)) index++;
  const char = line.charCodeAt(index);
  if (char !== BACKTICK && char !== TILDE) return null;
  let count = 0;
  while (line.charCodeAt(index + count) === char) count++;
  return { char, count, rest: line.slice(index + count) };
}

function closingRun(body: string, from: number, end: number, run: number): number | null {
  let index = from;
  while (index < end) {
    const code = body.charCodeAt(index);
    if (code === BACKTICK) {
      let count = 0;
      while (index + count < end && body.charCodeAt(index + count) === BACKTICK) count++;
      if (count === run) return index + count;
      index += count;
    } else if (code === NEWLINE) {
      // A code span never crosses a blank line (paragraph boundary).
      let next = index + 1;
      while (next < end && isBlank(body.charCodeAt(next))) next++;
      if (next >= end || body.charCodeAt(next) === NEWLINE) return null;
      index++;
    } else index++;
  }
  return null;
}

function scanProse(body: string, start: number, end: number, markers: CitationMarker[]) {
  let index = start;
  while (index < end) {
    const code = body.charCodeAt(index);
    if (code === BACKTICK) {
      let run = 0;
      while (index + run < end && body.charCodeAt(index + run) === BACKTICK) run++;
      index = closingRun(body, index + run, end, run) ?? index + run;
    } else if (code === OPEN) {
      let digits = index + 1;
      while (digits < end && isDigit(body.charCodeAt(digits))) digits++;
      if (digits > index + 1 && digits < end && body.charCodeAt(digits) === CLOSE) {
        markers.push({ start: index, end: digits + 1, number: body.slice(index + 1, digits) });
        index = digits + 1;
      } else index++;
    } else index++;
  }
}

export function citationMarkers(body: string): CitationMarker[] {
  const markers: CitationMarker[] = [];
  let open: { char: number; count: number } | null = null;
  let prose = 0, lineStart = 0;
  while (lineStart < body.length) {
    const newline = body.indexOf('\n', lineStart);
    const lineEnd = newline === -1 ? body.length : newline;
    const next = newline === -1 ? body.length : newline + 1;
    const run = fence(body.slice(lineStart, lineEnd));
    if (open) {
      if (run && run.char === open.char && run.count >= open.count && run.rest.trim() === '') { open = null; prose = next; }
    } else if (run && run.count >= 3 && (run.char === TILDE || !run.rest.includes('`'))) {
      scanProse(body, prose, lineStart, markers);
      open = { char: run.char, count: run.count };
    }
    lineStart = next;
  }
  if (!open) scanProse(body, prose, body.length, markers);
  return markers;
}

// Turns citation markers into `#source-n` links for the Markdown renderer.
export function linkCitations(body: string): string {
  let output = '', last = 0;
  for (const marker of citationMarkers(body)) {
    output += body.slice(last, marker.start) + `[${marker.number}](#source-${marker.number})`;
    last = marker.end;
  }
  return output + body.slice(last);
}
