<h1 align="center">
  <img src="assets/logo.png" alt="EfficientStream logo" height="80" align="middle">&nbsp;
  EfficientStream
</h1>
<h3 align="center">Towards Real-Time Streaming Video Understanding on Mobile Devices</h3>

<p align="center">
  <a href="https://ahmedheakl.github.io/">Ahmed Heakl</a><sup>1*</sup>,
  <a href="https://python-arch.github.io/">Abdelrahman Elsayed</a><sup>1*</sup>,
  <a href="https://www.linkedin.com/in/rana-zayed-709a24280/">Rana Zayed</a><sup>1</sup>,
  <a href="https://amshaker.github.io/">Abdelrahman M Shaker</a><sup>1</sup>,
  <a href="https://sites.google.com/view/fahadkhans">Fahad Shahbaz Khan</a><sup>1,2</sup>,
  <a href="https://salman-h-khan.github.io/">Salman Khan</a><sup>1,2</sup>
  <br>
  <sub><sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence &nbsp; <sup>2</sup>Apertix &nbsp; * Equal contribution</sub>
</p>

<p align="center">
  <a href="https://ahmedheakl.github.io/EfficientStream/"><img src="https://img.shields.io/badge/Project-Page-0c8466?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.17232"><img src="https://img.shields.io/badge/arXiv-2612.17232-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/papers/2612.17232"><img src="https://img.shields.io/badge/Paper-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000" alt="Paper on Hugging Face"></a>
  <a href="https://ahmedheakl.github.io/EfficientStream/#video"><img src="https://img.shields.io/badge/Demo-Video-1f5f9e?style=for-the-badge&logo=airplayvideo&logoColor=white" alt="Demo video"></a>
  <br>
  <a href="https://huggingface.co/ahmedheakl/EfficientStream-4B"><img src="https://img.shields.io/badge/Models-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000" alt="Models on Hugging Face"></a>
  <img src="https://img.shields.io/badge/Data-coming%20soon-9aa5ab?style=for-the-badge&logo=huggingface&logoColor=white" alt="Training data, coming soon">
  <a href="https://github.com/ahmedheakl/EfficientStream/stargazers"><img src="https://img.shields.io/github/stars/ahmedheakl/EfficientStream?style=for-the-badge&logo=github&color=0b2537" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="https://mbzuai.ac.ae/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/mbzuai_logo_dark.svg"><img src="assets/mbzuai_logo.svg" alt="MBZUAI, Mohamed bin Zayed University of Artificial Intelligence" height="48"></picture></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Left: EfficientStream-0.8B on an iPhone 17 Pro streams a cooking video, writes captions, answers questions about the present and the past from memory, and alerts each time a brick is added to a toy build. Right: accuracy against latency on an AMD MI210; the 4B, 2B and 0.8B models against other streaming video LLMs on perception and proactive benchmarks.">
</p>

A video assistant on a phone or smart glasses must keep pace with the camera, recall events from long ago, and speak only
when it should. Streaming video LLMs that rebuild their context at every step are slower than real time, models that keep
only recent frames forget the past, and most proactive models answer before the awaited event and keep answering after it.

**EfficientStream** avoids that redundant work. It caches its context instead of rebuilding it, stores each chunk of video
once, and is trained to answer once per event.

- **Cached streaming.** The model keeps its context across steps. In the hybrid 0.8B and 2B models, old chunks leave only the
  attention layers. Their keys and values go to disk, and a question about the past puts them back without re-encoding a frame.
- **Timing correction.** Training streams continue past the answer, and the model trains on its own rollouts with only its
  wrong answers relabeled. This raises OVO-Timing F1 by 7.8%.
- **Fast on a GPU and on a phone.** EfficientStream-4B has the best average of the open models on both perception and
  proactive benchmarks and answers 5.5× faster than OneStreamer-4B. On an iPhone 17 Pro, EfficientStream-0.8B streams live
  video for an hour on 8% of the battery, with a time to first token of 0.12 s.

## Release checklist

- [x] Paper on [arXiv](https://arxiv.org/abs/2612.17232) and [Hugging Face Papers](https://huggingface.co/papers/2612.17232)
- [x] Model weights on Hugging Face ([4B](https://huggingface.co/ahmedheakl/EfficientStream-4B), [2B](https://huggingface.co/ahmedheakl/EfficientStream-2B) and [0.8B](https://huggingface.co/ahmedheakl/EfficientStream-0.8B))
- [x] Cleaner evaluation code for all benchmarks
- [x] Training code
- [ ] Training data

## How it works

<p align="center">
  <img src="assets/overview.png" width="100%" alt="EfficientStream reads one chunk of video at a time with the cache of the previous chunks and emits one state token per chunk: Silence, Observe (a caption), Summary or Response. Evicted chunks' keys and values are written to disk, and one image embedding per stored chunk is kept in a GPU index. A question searches the index and loads the top-p chunks back into the context.">
</p>

After each one-second chunk the model emits one state token: stay silent, write a caption (`Observe`), summarize an event
(`Summary`) or answer (`Response`). Captions and summaries form a text memory of the stream. Chunks that leave the window go
to disk with their keys and values, and a small image index finds the ones a question needs.

<p align="center">
  <img src="assets/timing_correction.png" width="100%" alt="Timing correction. (a) The SFT model alerts too early on an OmniMMI clip and again after the event. (b) Stage 1 adds silence after the answer, and each round of Stage 2 relabels the model's wrong answers in its own rollouts.">
</p>

## Results

| Model | OVO-Bench | Streaming-Bench | StreamBench | ODV-Bench | TwinPast | **Avg.** | OVO-Timing | OmniMMI-PA | Proactive-VQA | LivePro-Bench | **Avg.** | Latency (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EfficientStream-4B | 72.6 | 87.3 | 55.6 | 76.5 | 60.0 | **70.4** | 47.6 | 61.5 | 46.1 | 61.7 | **54.2** | 1.64 |
| EfficientStream-2B | 66.5 | 84.1 | 54.8 | 64.5 | 57.3 | **65.4** | 35.4 | 60.0 | 43.3 | 50.1 | **47.2** | 0.97 |
| EfficientStream-0.8B | 63.4 | 79.8 | 53.3 | 55.3 | 53.6 | **61.1** | 26.4 | 50.0 | 40.0 | 44.2 | **40.2** | 0.85 |

The first five benchmarks test perception and memory, the next four proactive response. Latency runs from a question to the
end of its answer on one AMD MI210. The paper compares these with other streaming video LLMs.

## Models

Each size is one checkpoint, used for perception, memory and proactive response.

| Size | Backbone | Model |
|---|---|---|
| 4B | Qwen3-VL-4B | [EfficientStream-4B](https://huggingface.co/ahmedheakl/EfficientStream-4B) |
| 2B | Qwen3.5-2B | [EfficientStream-2B](https://huggingface.co/ahmedheakl/EfficientStream-2B) |
| 0.8B | Qwen3.5-0.8B | [EfficientStream-0.8B](https://huggingface.co/ahmedheakl/EfficientStream-0.8B) |

Each model card shows how to run it with Transformers and vLLM. Retrieval uses MobileCLIP2-S0 as its frame index.
The evaluation scripts load the checkpoints from these folders in `ES_MODELS`:

```bash
hf download ahmedheakl/EfficientStream-4B --local-dir $ES_MODELS/efficientstream-4b
hf download ahmedheakl/EfficientStream-2B --local-dir $ES_MODELS/efficientstream-2b
hf download ahmedheakl/EfficientStream-0.8B --local-dir $ES_MODELS/efficientstream-0.8b
hf download timm/MobileCLIP2-S0-OpenCLIP --local-dir $ES_MODELS/mobileclip2-s0
```

## Setup

```bash
git clone https://github.com/ahmedheakl/EfficientStream && cd EfficientStream
cp configs/paths.example.sh configs/paths.sh      # set the data, output and model folders
```

Two Python environments: `requirements/4b.txt` for the 4B (transformers 4.57.6) and `requirements/small.txt` for the
Qwen3.5 models (transformers 5.14.1; earlier versions restart the gated delta-net state at every prefill and break the
streaming cache). `requirements/judges.txt` serves the ProactiveVQA judge with vLLM.

Benchmark loaders and scorers come from three public code bases, used unchanged:
the [OneStreamer](https://github.com/MCG-NJU/OneStreamer) evaluation toolkit (`Eval/`, set as `ONESTREAMER_EVAL`),
[TwinPast](https://github.com/Yh1zzzzzzz/TwinPast_code) at `b20e5e5`, and [LiveProBench](https://github.com/v0yager33/LiveProBench) at `116f228`.

**Data.** Put the benchmark videos under `ES_DATA`: `OVOBench/` (`chunked_videos/`, `src_videos/`),
`StreamingBench/videos/Real-Time Visual Understanding/`, `StreamBench/videos/`, `TwinPast/`, `ODVBench/`, `OVOBench_timing/`
and `LiveProBench/`. The question files in `data/` name their videos relative to `ES_DATA`.

## Evaluation

```bash
scripts/eval_4b.sh 0 1 2 3                  # 4B: OVO-Bench, StreamingBench, StreamBench, ODV-Bench, TwinPast
scripts/eval_small.sh 2b 0 1 2 3            # 2B or 0.8B: OVO-Bench, StreamingBench, StreamBench, TwinPast
scripts/eval_odv_small.sh 2b 0 1            # 2B or 0.8B: ODV-Bench
scripts/eval_proactive.sh 4b 0 1 2 3        # any size: OVO-Timing, OmniMMI-PA, ProactiveVQA, LiveProBench
```

The arguments are GPU ids. `SMOKE=1` runs two questions per benchmark to check the setup, and a script that stops resumes
where it left off. [eval/README.md](eval/README.md) walks through the setup, the data layout, where each script writes its
scores and how each benchmark is scored.

```
efficientstream/qwen35/      the 0.8B and 2B: streaming loop, KV cache of past seconds, retrieval
efficientstream/qwen3vl/     the 4B: KV-cached caption stream and frame retrieval
efficientstream/proactive/   proactive mode: the KV-cached proactive sessions
eval/                        scorers, the StreamBench judge and the evaluation guide
scripts/                     one script per group of benchmarks, and the training runs
data/                        question files and the training records
training/                    the training code (training/README.md)
```

## Training

`training/` holds the training code: Stage 0 (streaming training from the Qwen base models), then Stage 1 and the
timing-correction rounds, with the released runs' record lists in `data/train/`. Steps, data sources and settings are in [training/README.md](training/README.md).

```bash
scripts/train_stream.sh 4b all   # Stage 0: the streaming 4B from Qwen3-VL-4B-Instruct (2b, 0.8b: from Qwen3.5)
scripts/train_4b.sh all          # data, Stage 1, round 1, round 2
scripts/train_small.sh 2b        # Stage 1 and round 1, after the data step
```

## Acknowledgements

EfficientStream builds on [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Qwen3.5](https://github.com/QwenLM) and
[MobileCLIP2](https://github.com/apple/ml-mobileclip), and trains on [OneStreamer-1M](https://github.com/MCG-NJU/OneStreamer)
and [LLaVA-Video](https://github.com/LLaVA-VL/LLaVA-NeXT). We thank the authors of OVO-Bench, StreamingBench, StreamBench,
ODV-Bench, TwinPast, OmniMMI, ProactiveVideoQA and LiveProBench for their benchmarks and code.

This work was supported by a Google Gemini Academic Program Award.

## Citation

```bibtex
@misc{heakl2026efficientstream,
  title  = {{EfficientStream: Towards Real-Time Streaming Video Understanding on Mobile Devices}},
  author = {Heakl, Ahmed and Elsayed, Abdelrahman and Zayed, Rana and Shaker, Abdelrahman M and Khan, Fahad Shahbaz and Khan, Salman},
  year   = {2026}
}
```
