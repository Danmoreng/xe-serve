// SPDX-License-Identifier: Apache-2.0
// AudioWorklet. The microphone stays in the audio clock domain even as the
// camera and inference run asynchronously. A silent source keeps typed turns moving.
class Mono16 extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.left = this.ratio;
    this.sum = 0;
    this.power = 0;
    this.block = new Float32Array(16000);
    this.index = 0;
    this.port.onmessage = event => {
      if (event.data === 'flush') {
        this.block.fill(0, this.index);
        this.port.postMessage({tail:this.block.buffer}, [this.block.buffer]);
        this.block = new Float32Array(16000);
        this.index = 0;
        this.power = 0;
        return;
      }
      if (event.data === 'clear') {
        this.index = this.sum = this.power = 0;
        this.left = this.ratio;
      }
    };
  }
  process(inputs, outputs) {
    const channels = inputs[0];
    const count = outputs[0][0].length;
    for (let i=0; i<count; ++i) {
      let x = 0;
      for (let c=0; c<channels.length; ++c) x += channels[c][i] / channels.length;
      let width = 1;
      while (width > 1e-8) {
        const part = Math.min(this.left, width);
        this.sum += part * x;
        this.left -= part;
        width -= part;
        if (this.left > 1e-8) continue;
        const value = Math.max(-1, Math.min(1, this.sum / this.ratio));
        this.power += value * value;
        this.block[this.index++] = value;
        this.left = this.ratio;
        this.sum = 0;
        if (this.index % 800 === 0) {
          this.port.postMessage(Math.sqrt(this.power / 800));
          this.power = 0;
        }
        if (this.index === 16000) {
          this.port.postMessage(this.block.buffer, [this.block.buffer]);
          this.block = new Float32Array(16000);
          this.index = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("mono-16", Mono16);
