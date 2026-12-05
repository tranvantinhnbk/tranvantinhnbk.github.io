import { ChangeDetectionStrategy, Component, Input } from '@angular/core';
import { CommonModule } from '@angular/common';
import { SafeHtml } from '@angular/platform-browser';

export interface ProofContent {
  input: SafeHtml; output: SafeHtml; known: SafeHtml; construction: SafeHtml; conclusion: SafeHtml;
  steps: { title: string; html: SafeHtml; example: SafeHtml }[];
}

// Only call with the manifest-selected, identity-checked, build-generated article.
// Markdown HTML and KaTeX trust are disabled by the content compiler.
export function parseProofArticle(html: string, trust: (value: string) => SafeHtml): ProofContent {
  const doc = new DOMParser().parseFromString(html, 'text/html');
  const article = doc.querySelector('.ge-article');
  if (!article) throw new Error('Missing proof article');
  const sections = new Map<string, string>();
  let title = '', body = '';
  for (const node of Array.from(article.children)) {
    if (node.tagName === 'H2') {
      if (title) sections.set(title, body);
      title = node.textContent?.trim() || ''; body = '';
      if (sections.has(title)) throw new Error('Duplicate proof section');
    } else body += node.outerHTML;
  }
  if (title) sections.set(title, body);
  const take = (key: string) => {
    const value = sections.get(key);
    if (!value) throw new Error(`Missing proof section: ${key}`);
    return value;
  };
  return {
    input: trust(take('Input')), output: trust(take('Output')), known: trust(take('Known facts')),
    construction: trust(take('Construction')), conclusion: trust(take('Conclusion')),
    steps: ['Well defined', 'Homomorphism', 'One-to-one', 'Onto'].map(title => {
      const container = doc.createElement('div'); container.innerHTML = take(title);
      const example = Array.from(container.querySelectorAll('h3')).find(node => node.textContent === 'Example');
      if (!example) throw new Error('Missing proof example');
      let exampleHtml = '';
      while (example.nextElementSibling) {
        exampleHtml += example.nextElementSibling.outerHTML; example.nextElementSibling.remove();
      }
      example.remove();
      return { title, html: trust(container.innerHTML), example: trust(exampleHtml) };
    }),
  };
}

@Component({
  selector: 'app-isomorphism-proof', standalone: true, imports: [CommonModule],
  changeDetection: ChangeDetectionStrategy.Eager,
  templateUrl: './isomorphism-proof.component.html',
  styleUrls: ['./isomorphism-proof.component.scss'],
})
export class IsomorphismProofComponent {
  proof!: ProofContent;
  index = 0;
  showExample = false;
  @Input({ required: true }) set content(value: ProofContent) {
    this.proof = value; this.index = 0; this.showExample = false;
  }
  readonly goals = [
    'Same input coset → same Φ-output, even with different representatives.',
    'Combining cosets before mapping agrees with combining mapped outputs.',
    'Equal Φ-outputs → equal input cosets.',
    'Every element of im(f) is a Φ-output.',
  ];
  select(index: number) { this.index = Math.max(0, Math.min(3, index)); }
}
