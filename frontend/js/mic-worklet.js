// AudioWorkletProcessor for mono microphone capture off the main thread.
// Batches 4096 samples (~85 ms at 48 kHz) before posting a transferable
// Float32Array to the main thread so message-passing overhead stays negligible.

const BATCH_SAMPLES = 4096;

class HeylookMicCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = new Float32Array(BATCH_SAMPLES);
    this._offset = 0;
    this.port.onmessage = (ev) => {
      if (ev.data === 'flush') {
        if (this._offset > 0) {
          const tail = this._buf.slice(0, this._offset);
          this._offset = 0;
          this.port.postMessage(tail, [tail.buffer]);
        }
        this.port.postMessage({ flushed: true });
      }
    };
  }

  process(inputs) {
    const ch = inputs?.[0]?.[0];
    if (!ch || !ch.length) return true;
    let i = 0;
    while (i < ch.length) {
      const take = Math.min(ch.length - i, BATCH_SAMPLES - this._offset);
      this._buf.set(ch.subarray(i, i + take), this._offset);
      this._offset += take;
      i += take;
      if (this._offset >= BATCH_SAMPLES) {
        const out = this._buf;
        this.port.postMessage(out, [out.buffer]);
        this._buf = new Float32Array(BATCH_SAMPLES);
        this._offset = 0;
      }
    }
    return true;
  }
}

registerProcessor('heylook-mic-capture', HeylookMicCaptureProcessor);
