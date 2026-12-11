import { describe, expect, test } from 'bun:test';
import cases from '../src/citation-cases.json';
import { citationMarkers, linkCitations } from '../src/citations.ts';

describe('citation markers', () => {
  for (const item of cases) {
    test(item.name, () => { expect(citationMarkers(item.body).map(marker => marker.number)).toEqual(item.markers); });
  }

  test('only prose markers become source links', () => {
    expect(linkCitations('结论 [1]，代码 `arr[0]`\n```\nx = [2]\n```\n另见 [2]'))
      .toBe('结论 [1](#source-1)，代码 `arr[0]`\n```\nx = [2]\n```\n另见 [2](#source-2)');
  });
});
