import { ChangeDetectionStrategy } from '@angular/core';
import { Component } from '@angular/core';
import { CanvasComponent } from './canvas/canvas.component';

@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  selector: 'app-mnist',
  standalone: true,
  imports: [CanvasComponent],
  templateUrl: './mnist.component.html',
  styleUrl: './mnist.component.scss'
})
export class MnistComponent {

}
