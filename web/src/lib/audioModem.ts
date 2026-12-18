import type { DemodReport, OperationalBox } from "../types/whiteout";

export interface RawAudioStatus {
  active: boolean;
  sampleRate: number;
  echoCancellation: boolean | undefined;
  noiseSuppression: boolean | undefined;
  autoGainControl: boolean | undefined;
  rawLocked: boolean;
  error?: string;
}

const WORKLET_CODE = `
class RingCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      this.port.postMessage(input[0].slice(0));
    }
    return true;
  }
}
registerProcessor('whiteout-ring-capture', RingCaptureProcessor);
`;

export class AcousticModemEngine {
  private ctx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private micStream: MediaStream | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private muteGain: GainNode | null = null;
  private workletLoaded = false;

  private ringBuffer: Float32Array = new Float32Array(0);
  private ringWriteIdx = 0;
  private ringFilled = false;
  private rxTimer: number | null = null;
  private lastDecodeMs = 0;

  ensureContext(): { ctx: AudioContext; analyser: AnalyserNode } {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 2048;
      this.analyser.smoothingTimeConstant = 0.15;
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return { ctx: this.ctx, analyser: this.analyser! };
  }

  getSampleRate(): number {
    return this.ctx?.sampleRate ?? 48000;
  }

  getAnalyser(): AnalyserNode | null {
    return this.analyser;
  }

  /** Play PCM through speakers AND route through AnalyserNode so live waterfall renders it. */
  async playPcm(samples: Float32Array, sampleRate: number): Promise<void> {
    const { ctx, analyser } = this.ensureContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    const buf = ctx.createBuffer(1, samples.length, sampleRate);
    buf.getChannelData(0).set(samples);

    const src = ctx.createBufferSource();
    src.buffer = buf;

    const gain = ctx.createGain();
    gain.gain.value = 0.85;

    src.connect(gain);
    gain.connect(analyser);
    gain.connect(ctx.destination);

    await new Promise<void>((resolve) => {
      src.onended = () => {
        src.disconnect();
        gain.disconnect();
        resolve();
      };
      src.start();
    });
  }

  /** Arm zero-hardware microphone receiver with OS audio filters explicitly disabled. */
  async startMicRx(
    getBbox: () => OperationalBox,
    demodFn: (samples: Float32Array, sr: number, bboxJson: string) => string,
    onDecoded: (report: DemodReport) => void,
    onRms?: (rms: number) => void,
  ): Promise<RawAudioStatus> {
    this.stopMicRx();
    const { ctx, analyser } = this.ensureContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
      });
      this.micStream = stream;

      const track = stream.getAudioTracks()[0];
      const settings = track?.getSettings?.() ?? {};
      const ec =
        typeof settings.echoCancellation === "boolean"
          ? settings.echoCancellation
          : settings.echoCancellation
            ? true
            : undefined;
      const ns = settings.noiseSuppression;
      const agc = settings.autoGainControl;
      const rawLocked = ec === false && ns === false && agc === false;

      if (!this.workletLoaded) {
        const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
        const url = URL.createObjectURL(blob);
        await ctx.audioWorklet.addModule(url);
        URL.revokeObjectURL(url);
        this.workletLoaded = true;
      }

      const ringSeconds = 3.2;
      this.ringBuffer = new Float32Array(Math.ceil(ctx.sampleRate * ringSeconds));
      this.ringWriteIdx = 0;
      this.ringFilled = false;

      this.micSource = ctx.createMediaStreamSource(stream);
      this.workletNode = new AudioWorkletNode(ctx, "whiteout-ring-capture");
      this.muteGain = ctx.createGain();
      this.muteGain.gain.value = 0;

      this.workletNode.port.onmessage = (ev: MessageEvent<Float32Array>) => {
        const chunk = ev.data;
        let sq = 0;
        const len = this.ringBuffer.length;
        for (let i = 0; i < chunk.length; i++) {
          const v = chunk[i];
          sq += v * v;
          this.ringBuffer[this.ringWriteIdx] = v;
          this.ringWriteIdx++;
          if (this.ringWriteIdx >= len) {
            this.ringWriteIdx = 0;
            this.ringFilled = true;
          }
        }
        if (onRms) {
          onRms(Math.sqrt(sq / Math.max(1, chunk.length)));
        }
      };

      this.micSource.connect(analyser);
      this.micSource.connect(this.workletNode);
      this.workletNode.connect(this.muteGain);
      this.muteGain.connect(ctx.destination);

      // Periodic squelch-gated Rust WASM demodulation
      this.rxTimer = window.setInterval(() => {
        const now = performance.now();
        if (now - this.lastDecodeMs < 1800) return;

        const snapshot = this.snapshotRing(2.8, ctx.sampleRate);
        if (!snapshot) return;

        // Cheap RMS squelch gate before invoking Goertzel preamble search
        let energy = 0;
        for (let i = 0; i < snapshot.length; i += 8) {
          energy += snapshot[i] * snapshot[i];
        }
        const rms = Math.sqrt(energy / (snapshot.length / 8));
        if (rms < 0.008) return;

        try {
          const rawJson = demodFn(snapshot, ctx.sampleRate, JSON.stringify(getBbox()));
          const report: DemodReport = JSON.parse(rawJson);
          this.lastDecodeMs = performance.now();
          onDecoded(report);
        } catch {
          // No valid preamble / frame in current rolling window
        }
      }, 400);

      return {
        active: true,
        sampleRate: ctx.sampleRate,
        echoCancellation: ec,
        noiseSuppression: ns,
        autoGainControl: agc,
        rawLocked,
      };
    } catch (err) {
      return {
        active: false,
        sampleRate: ctx.sampleRate,
        echoCancellation: undefined,
        noiseSuppression: undefined,
        autoGainControl: undefined,
        rawLocked: false,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  private snapshotRing(seconds: number, sr: number): Float32Array | null {
    const needed = Math.min(this.ringBuffer.length, Math.floor(seconds * sr));
    const available = this.ringFilled ? this.ringBuffer.length : this.ringWriteIdx;
    if (available < Math.floor(2.2 * sr)) return null;

    const out = new Float32Array(needed);
    const len = this.ringBuffer.length;
    const start = (this.ringWriteIdx - needed + len) % len;
    const firstPart = Math.min(needed, len - start);
    out.set(this.ringBuffer.subarray(start, start + firstPart), 0);
    if (firstPart < needed) {
      out.set(this.ringBuffer.subarray(0, needed - firstPart), firstPart);
    }
    return out;
  }

  stopMicRx(): void {
    if (this.rxTimer !== null) {
      window.clearInterval(this.rxTimer);
      this.rxTimer = null;
    }
    this.workletNode?.disconnect();
    this.micSource?.disconnect();
    this.muteGain?.disconnect();
    this.micStream?.getTracks().forEach((t) => t.stop());
    this.workletNode = null;
    this.micSource = null;
    this.muteGain = null;
    this.micStream = null;
  }
}
