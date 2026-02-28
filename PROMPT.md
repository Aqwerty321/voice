## **Objective**

You are an expert AI systems architect and senior Python developer. Your goal is to construct a fully autonomous, full-duplex, real-time conversational Discord voicebot. This system will run exclusively on local hardware, specifically targeting an NVIDIA GeForce RTX 5090 Laptop GPU (24 GB VRAM) alongside 64 GB of unified system RAM.

## **Core Architectural Rules**

* 
**Zero VRAM Offloading:** Neural network weights and key-value (KV) caches must remain strictly in the GPU VRAM. Do not offload to system RAM via the PCIe bus, as this causes catastrophic latency.


* 
**System RAM Allocation:** The 64 GB system RAM must exclusively host the Python application state, raw audio buffers, the Dockerized SearXNG instance, and contextual databases (SQLite/Vector).


* 
**Model Precision:** All language and acoustic models must utilize Blackwell-native NVFP4 4-bit floating-point quantization to optimize the 24 GB VRAM limit and maximize tensor core throughput.



## **1. The Inference Engine (vLLM)**

* Implement the inference backend utilizing `vLLM`.


* Enable **PagedAttention** to allocate KV cache dynamically and non-contiguously, preventing VRAM fragmentation.


* Enable **Automatic Prefix Caching (APC)**. You must hash and lock the dense system/persona prompt into VRAM exactly once to guarantee near-instantaneous Time-to-First-Token (TTFT) for incoming queries.



## **2. The Multi-Model Ecosystem**

Load and concurrently serve the following three models:

1. 
**Acoustic Front-End (`PersonaPlex`, 7B Parameters):** Use this for real-time, dual-stream speech-to-speech comprehension and generation. It must use the Mimi neural audio codec to process uncompressed 24 kHz acoustic data causally at a 80ms frame latency.


2. 
**Reflex Cognitive Layer (`artifish/llama3.2-uncensored`, 3B Parameters):** Use this for immediate, low-latency conversational reactions and backchanneling.


3. 
**Deliberation Layer (`richardyoung/qwen2.5-7b-instruct-abliterated`, 7B Parameters):** Use this exclusively for multi-step reasoning, mathematical logic, and function-calling/tool use.



## **3. Audio Ingestion & Telemetry**

* 
**Discord WebRTC Handling:** Standard libraries like `discord.py` are insufficient for low-latency raw audio ingestion. You must implement the `discord-ext-voice-recv` library to capture raw Opus-encoded packets natively from Discord's UDP transport layer.


* 
**Audio Multiplexing:** Absolutely do not use `pydub` for audio mixing. To overlay ambient filler noise during active web-retrieval, perform real-time audio multiplexing using vectorized `NumPy` array manipulation on 16-bit PCM arrays. Serialize this mixed array back into raw Opus frames for transmission.



## **4. The Complexity Router (Middleware)**

Build an asynchronous Python middleware layer to intercept audio data before it hits the LLMs:

* 
**Prosodic Intent Detection:** Implement `Librosa` to run a Short-Time Fourier Transform (STFT). Calculate the fundamental frequency (F0) to detect an upward prosodic slope in the final 300 milliseconds of speech, flagging the utterance as a probable question to preemptively warm up the deliberation LLM's context window.


* 
**Algorithmic Routing:** Calculate a `complexity_score` based on token length proxies, recent tool-call history, and regex-based verb intent (e.g., "search"). Route low scores to the 3B Reflex layer, and high scores to the 7B Deliberation layer.



## **5. Ephemeral Knowledge (Local RAG)**

* Integrate `SearXNG` via a local Docker container. Ensure Docker volume paths and network bindings are robustly configured for the host environment (accounting for WSL networking quirks if applicable).


* Configure the 7B Deliberation LLM to output precise JSON payloads for search queries.


* Implement **Veto Safety Hooks** to validate target URLs against system constraints before executing the local REST API call to the SearXNG container.



## **6. Persona Drift Mitigation**

* 
**Latent Space Monitoring:** Continuously monitor the semantic embeddings of the bot's outputs. Calculate the turn-wise Kullback-Leibler (KL) divergence against a baseline "gold-standard" persona distribution.


* 
**Intervention:** If the KL divergence breaches the threshold (indicating Persona Drift), trigger the **Split-softmax** methodology during autoregressive generation to force vocabulary probabilities back toward the persona rules. If decay is severe, programmatically dynamically re-inject a compressed persona rule summary immediately before the latest user query.



## **Execution Steps for AI Assistant:**

1. Generate the `docker-compose.yml` for the SearXNG integration.
2. Provide the `requirements.txt` encompassing vLLM, NumPy, Librosa, and `discord-ext-voice-recv`.
3. Scaffold the asynchronous `discord-ext-voice-recv` ingestion script.
4. Write the `Complexity Router` class utilizing Librosa STFT analysis.
5. Draft the core execution loop managing the VLLM API calls and NumPy audio multiplexing.