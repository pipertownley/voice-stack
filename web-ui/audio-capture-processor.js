const PCM_BUFFER_SIZE = 4096;

class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Int16Array(PCM_BUFFER_SIZE);
    this.bufferOffset = 0;
    this.capturing = false;

    this.port.onmessage = (event) => {
      if (event.data?.type !== 'set-capturing') return;
      this.capturing = event.data.capturing;
      if (!this.capturing) this.bufferOffset = 0;
    };
  }

  process(inputs) {
    if (!this.capturing) return true;

    const input = inputs[0];
    const channel = input && input[0];
    if (!channel) return true;

    for (let i = 0; i < channel.length; i++) {
      this.buffer[this.bufferOffset++] = Math.max(
        -32768,
        Math.min(32767, channel[i] * 32768),
      );

      if (this.bufferOffset === this.buffer.length) {
        this.port.postMessage(this.buffer.buffer, [this.buffer.buffer]);
        this.buffer = new Int16Array(PCM_BUFFER_SIZE);
        this.bufferOffset = 0;
      }
    }

    return true;
  }
}

registerProcessor('pcm-capture-processor', PcmCaptureProcessor);
