// Numbers from the paper (arXiv:2612.17232), copied from its tables.
window.RESULTS = {
  // Table 2. Columns of `v`: OVO-Bench, StreamingBench, StreamBench, ODV-Bench, TwinPast, Avg,
  // OVO-Timing, OmniMMI-PA, ProactiveVQA, LiveProBench, Avg. `lat` = seconds from a question to the end of its answer
  // (AMD MI210 for open models). `poll` = proactive cells by per-second polling.
  sotaCols: [
    { key: 0, label: "OVO-Bench", group: "pm" },
    { key: 1, label: "StreamingBench", group: "pm" },
    { key: 2, label: "StreamBench", group: "pm" },
    { key: 3, label: "ODV-Bench", group: "pm" },
    { key: 4, label: "TwinPast", group: "pm" },
    { key: 5, label: "Avg.", group: "pm", avg: true },
    { key: 6, label: "OVO-Timing", group: "pro" },
    { key: 7, label: "OmniMMI-PA", group: "pro" },
    { key: 8, label: "ProactiveVQA", group: "pro" },
    { key: 9, label: "LiveProBench", group: "pro" },
    { key: 10, label: "Avg.", group: "pro", avg: true },
  ],
  sota: [
    { name: "GPT-5.4", params: "–", group: "closed", poll: true, v: [56.0, 78.8, 73.6, 64.1, 75.0, 69.5, 15.0, 28.5, 60.8, 37.1, 35.4], lat: 7.32 },
    { name: "Gemini-3.1-Pro", params: "–", group: "closed", poll: true, v: [69.7, 85.2, 60.3, 63.4, 85.0, 72.7, 26.8, 48.5, 53.7, 39.3, 42.1], lat: 5.74 },
    { name: "MOSS-VL-Realtime", params: "11B", group: "gt10", v: [70.2, 82.9, 49.7, 63.9, 59.3, 65.2, 38.5, 66.0, 47.2, 31.6, 45.8], lat: 5.99 },
    { name: "JoyAI-VL", params: "8B+4B", group: "gt10", v: [58.5, 85.4, 65.0, 68.6, 61.4, 67.8, 20.0, 16.0, 29.6, 41.0, 26.7], lat: 3.65 },
    { name: "OASIS", params: "8B+0.6B", group: "le9", poll: true, v: [61.8, 78.2, 62.1, 53.8, 58.7, 62.9, 23.1, 53.0, 51.2, 44.8, 43.0], lat: 9.65 },
    { name: "VideoLLM-online", params: "8B", group: "le9", v: [14.5, 36.0, 56.4, 16.6, 40.9, 32.9, 6.9, 0.5, 23.6, 1.1, 8.0], lat: 3.14 },
    { name: "Flash-VStream", params: "7B", group: "le9", poll: true, v: [50.3, 74.5, 48.3, 53.6, 53.7, 56.1, 12.3, 16.5, 46.3, 23.2, 24.6], lat: 0.96 },
    { name: "TimeChat-Online", params: "7B", group: "le9", poll: true, v: [47.6, 75.4, 55.6, 47.2, 59.9, 57.1, 9.7, 42.0, 33.0, 13.5, 24.6], lat: 12.22 },
    { name: "StreamForest", params: "7B", group: "le9", poll: true, v: [55.6, 77.3, 56.9, 59.9, 63.1, 62.6, 18.6, 47.0, 43.2, 30.1, 34.7], lat: 7.37 },
    { name: "ReKV", params: "7B", group: "le9", poll: true, v: [50.5, 69.2, 46.0, 54.0, 56.7, 55.3, 15.5, 46.0, 41.9, 29.4, 33.2], lat: 3.00 },
    { name: "DeltaS", params: "9B", group: "le9", poll: true, v: [58.4, 80.2, 51.0, 58.0, 49.0, 59.3, 12.8, 20.0, 21.9, 17.0, 17.9], lat: 3.02 },
    { name: "M4", params: "7B", group: "le9", v: [42.8, 58.4, 51.0, 45.4, 52.7, 50.1, 7.1, 25.5, 26.1, 5.3, 16.0], lat: 2.36 },
    { name: "AURA", params: "8B", group: "le9", v: [65.3, 83.2, 58.4, 58.3, 61.3, 65.3, 11.1, 37.5, 30.8, 40.7, 30.0], lat: 0.96 },
    { name: "Em-Garde", params: "7B+2B", group: "le9", v: [50.3, 76.7, 49.4, 47.7, 47.3, 54.3, 31.0, 9.5, 40.0, 18.3, 24.7], lat: 2.70 },
    { name: "Mage-VL", params: "4B", group: "le4", v: [58.5, 82.1, 36.4, 64.1, 40.9, 56.4, 21.5, 5.5, 33.9, 18.6, 19.9], lat: 1.54 },
    { name: "MMDuet2", params: "3B", group: "le4", v: [46.9, 70.0, 48.2, 45.9, 57.4, 53.7, 21.7, 49.5, 40.7, 31.7, 35.9], lat: 9.12 },
    { name: "Streamo", params: "3B", group: "le4", v: [52.3, 75.8, 23.8, 15.8, 25.9, 38.7, 23.2, 30.0, 29.1, 15.9, 24.6], lat: 11.9, latS: "11.9" },
    { name: "InfiniteVL", params: "4B", group: "le4", poll: true, v: [46.1, 64.6, 54.3, 36.5, 47.1, 49.7, 8.1, 2.0, 47.3, 6.0, 15.9], lat: 3.83 },
    { name: "StreamTTT", params: "4B", group: "le4", poll: true, v: [62.1, 81.3, 47.8, 55.7, 48.6, 59.1, 13.9, 21.5, 48.5, 30.4, 28.6], lat: 2.95 },
    { name: "Qwen3-VL", params: "4B", group: "le4", v: [58.8, 81.8, 53.3, 57.6, 45.9, 59.5, 29.4, 41.5, 34.3, 42.5, 36.9], lat: 6.05 },
    { name: "Qwen3.5-0.8B", params: "0.8B", group: "le4", v: [53.5, 76.0, 45.6, 49.5, 44.4, 53.8, 12.2, 15.5, 21.0, 17.0, 16.4], lat: 1.91 },
    { name: "Qwen3.5-2B", params: "2B", group: "le4", v: [54.6, 78.5, 47.6, 47.0, 45.0, 54.5, 14.5, 19.0, 24.0, 21.0, 19.6], lat: 2.68 },
    { name: "OneStreamer", params: "4B", group: "le4", rival: true, v: [72.2, 86.8, 51.9, 71.3, 55.4, 67.5, 40.1, 49.5, 47.5, 58.9, 49.0], lat: 9.02 },
    { name: "EfficientStream-4B", params: "4B", group: "le4", ours: true, v: [72.6, 87.3, 55.6, 76.5, 60.0, 70.4, 47.6, 61.5, 46.1, 61.7, 54.2], lat: 1.64 },
    { name: "EfficientStream-2B", params: "2B", group: "le4", ours: true, v: [66.5, 84.1, 54.8, 64.5, 57.3, 65.4, 35.4, 60.0, 43.3, 50.1, 47.2], lat: 0.97 },
    { name: "EfficientStream-0.8B", params: "0.8B", group: "le4", ours: true, v: [63.4, 79.8, 53.3, 55.3, 53.6, 61.1, 26.4, 50.0, 40.0, 44.2, 40.2], lat: 0.85 },
  ],
  groups: { closed: "Closed source", gt10: "Params > 10B", le9: "Params ≤ 9B", le4: "Params ≤ 4B" },

  // Table 3. Building EfficientStream-0.8B; each row adds one change to the row above.
  // speed = how many times faster than real time the stream runs; time = seconds to answer.
  build: [
    { step: "0.8B, rebuilt every chunk", ovo: 63.3, sb: 80.1, stb: 49.7, tp: 47.7, speed: 1.85, time: 2.50 },
    { step: "+ cached context", ovo: 63.3, sb: 79.8, stb: 49.2, tp: 48.7, speed: 4.80, time: 2.09 },
    { step: "+ KV memory retrieval", ovo: 62.9, sb: 79.4, stb: 54.0, tp: 53.6, speed: 4.83, time: 2.33 },
    { step: "+ 640×360 frames", ovo: 62.3, sb: 78.8, stb: 54.5, tp: 53.6, speed: 4.61, time: 1.11 },
    { step: "+ 4-bit stored KV", ovo: 63.4, sb: 79.8, stb: 53.3, tp: 53.6, speed: 4.61, time: 0.85 },
  ],

  // Table 6. Timing correction on the 4B model. late = late answers per OVO-Timing question,
  // early = % of OVO-Timing questions answered before the event, missed = % of OmniMMI clips without an alert.
  timingStages: [
    { label: "SFT model π₀", short: "π₀", ovo: 39.8, omni: 53.5, late: 0.90, early: 44.2, missed: 12.0 },
    { label: "+ Stage 1, silence after answers", short: "+ Stage 1", ovo: 41.6, omni: 58.5, late: 0.56, early: 45.3, missed: 9.5 },
    { label: "+ Stage 2, silence on wrong answers", short: "+ Stage 2", ovo: 47.6, omni: 61.5, late: 0.34, early: 38.7, missed: 11.5 },
  ],
  timingAlts: [
    { label: "SFT model π₀", ovo: 39.8, omni: 53.5, missed: 12.0 },
    { label: "+ Stage 1", ovo: 41.6, omni: 58.5, missed: 9.5 },
    { label: "Timing correction (ours)", ovo: 47.6, omni: 61.5, missed: 11.5, ours: true },
    { label: "π₀ + higher threshold", ovo: 41.5, omni: 53.0, missed: 15.0 },
    { label: "π₀ + GRPO (2× GPU-hours)", ovo: 42.7, omni: 53.0, missed: 31.0 },
    { label: "Extended SFT", ovo: 41.2, omni: 58.5, missed: 9.0 },
    { label: "Hard targets instead of KL", ovo: 43.1, omni: 50.5, missed: 35.5 },
  ],

  // Table 10. Seconds added to the time to first token when answering with 16 retrieved past chunks.
  retrievalCost: [
    { label: "Re-encode 16 frames", iphone: 1.61, mi210: 1.67, search: "11 ms" },
    { label: "KV, key scoring (ReKV)", iphone: 5.57, mi210: 6.10, search: "5.19 s" },
    { label: "KV, index (ours)", iphone: 0.07, mi210: 0.00, search: "12 ms", ours: true },
    { label: "+ layer sharing (ours)", iphone: -0.37, mi210: -0.13, search: "12 ms", ours: true },
  ],

  // Table 11. Needle accuracy (10 needles per length), index size and retrieval time on the iPhone 17 Pro.
  needles: [
    { len: "1 min", ours: 100, captions: 90, index: "0.1 MB", ret: "19.0 ms" },
    { len: "5 min", ours: 100, captions: 90, index: "0.6 MB", ret: "39.7 ms" },
    { len: "30 min", ours: 80, captions: 60, index: "3.7 MB", ret: "35.6 ms" },
    { len: "60 min", ours: 90, captions: 70, index: "7.4 MB", ret: "24.9 ms" },
  ],

  // Tables 5 and 13. One hour of live video on an iPhone 17 Pro, on battery.
  phoneCols: [
    { key: "tp", label: "TwinPast", unit: "%", better: "high" },
    { key: "omni", label: "OmniMMI-PA", unit: "%", better: "high" },
    { key: "answer", label: "Time to answer", unit: "s", better: "low", log: true },
    { key: "power", label: "Power", unit: "W", better: "low" },
    { key: "battery", label: "Battery per hour", unit: "%", better: "low" },
    { key: "peak", label: "Peak temperature", unit: "°C", better: "low" },
  ],
  phone: [
    { name: "Streamo-3B", tp: 23.7, omni: 30.0, answer: 315, power: 4.51, battery: 27.0, peak: 48.3 },
    { name: "MMDuet2-3B", tp: 49.1, omni: 49.5, answer: 137, power: 4.02, battery: 23.0, peak: 48.1 },
    { name: "HERMES-4B", tp: 52.0, omni: 44.0, answer: 276, power: 4.57, battery: 25.2, peak: 47.9 },
    { name: "SAVEMem-3B", tp: 51.0, omni: 40.0, answer: 92.7, power: 2.78, battery: 15.8, peak: 40.2 },
    { name: "SimpleStream-3B", tp: 48.0, omni: 38.0, answer: 572, power: 4.57, battery: 25.4, peak: 47.3 },
    { name: "InfiniteVL-4B", tp: 47.0, omni: 2.0, answer: 84.9, power: 4.78, battery: 26.3, peak: 47.3 },
    { name: "ReKV-0.5B", tp: 48.0, omni: 45.5, answer: 1.62, power: 4.87, battery: 27.7, peak: 47.3 },
    { name: "DeltaS-0.8B", tp: 46.0, omni: 19.0, answer: 3.48, power: 4.48, battery: 24.6, peak: 47.2 },
    { name: "MEMO", tp: 48.7, omni: 42.0, answer: 5.24, power: 4.50, battery: 24.9, peak: 47.8 },
    { name: "Ours, OneStreamer protocol", tp: 41.0, omni: 33.0, answer: 6.54, power: 2.56, battery: 13.8, peak: 40.0, rival: true },
    { name: "EfficientStream-0.8B", tp: 51.0, omni: 49.5, answer: 0.33, power: 1.48, battery: 7.9, peak: 32.9, ours: true },
  ],
};
