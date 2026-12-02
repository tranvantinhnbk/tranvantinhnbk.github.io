import { ChangeDetectionStrategy } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Component } from '@angular/core';

@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  selector: 'app-kernel-comparison', standalone: true, imports: [CommonModule],
  templateUrl: './kernel-comparison.component.html',
  styleUrls: ['./kernel-comparison.component.scss'],
})
export class KernelComparisonComponent {
  selected = 4;
  a: number | null = 2;
  b: number | null = 2;
  previous: number | null = null;
  readonly integers = Array.from({length:13}, (_, i) => i-6);
  readonly remainders = [0, 1, 2];
  readonly samples = ['…, −6, −3, 0, 3, 6, …', '…, −5, −2, 1, 4, 7, …', '…, −4, −1, 2, 5, 8, …'];
  mod(n: number) { return ((n % 3) + 3) % 3; }
  get valid() { return this.a !== null && this.b !== null; }
  get total() { return (this.a ?? 0) + (this.b ?? 0); }
  get shiftedPoints() { return '… ' + [-6,-3,0,3,6].map(n => n + this.selected).join('  ') + ' …'; }
  set(which: 'a' | 'b', raw: string) {
    const n = Number(raw);
    this[which] = /^-?(0|[1-9]\d*)$/.test(raw) && Number.isInteger(n) && n>=-20 && n<=20 ? n : null;
    this.previous = null;
  }
  shift() {
    if (!this.valid || this.a! > 17 || this.b! > 17) return;
    this.previous = this.total; this.a! += 3; this.b! += 3;
  }
  reset() { this.a = 2; this.b = 2; this.previous = null; }
}
