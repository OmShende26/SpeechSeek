# 🎙️ SpeechSeek

SpeechSeek is an advanced, end-to-end audio processing pipeline designed to extract rich conversational metadata from audio recordings. It automatically performs speaker diarization, Language Identification (LID), transcription (ASR), and emotion detection, ultimately compiling the results into a clean, formatted transcript using an LLM.

## 🚀 Key Features & Pipeline

1. **Speaker Diarization (NaturalSpeech 3 FACodec)**
   * Utilizes the `FACodecEncoder` and `FACodecDecoder` from the NaturalSpeech 3 architecture to generate robust speaker embeddings from audio chunks.
   * Employs adaptive angular distance clustering and cosine similarity-based reassignment to group contiguous chunks and accurately assign voices to distinct speakers.
2. **Language Identification (LID)**
   * Leverages acoustic embeddings extracted via `SpeechTokenizer`.
   * A custom-trained 6-class neural network classifier predicts the spoken language (e.g., Tamil, Hindi, English, Telugu, Marathi, Kannada) to guide the downstream transcription process.
3. **Automatic Speech Recognition (ASR)**
   * Uses OpenAI's `whisper-medium` model via Hugging Face's pipeline.
   * Transcribes audio segments in their native language, preserving code-switching without forced translation.
4. **Emotion Detection (Q-Former Architecture)**
   * Extracts paralinguistic features from the first 3 acoustic codebooks of the `SpeechTokenizer`.
   * Passes these features through a custom **Q-Former Bridge** (with self-attention and cross-attention) and projects them into a CLAP embedding space.
   * Uses cosine similarity against pre-computed emotion embeddings to classify segments into categories like HAPPY, SAD, ANGER, FEAR, DISGUST, or SURPRISE.
5. **LLM Formatting & Correction (Gemini 2.0 Flash)**
   * Feeds the generated segment metadata (timestamps, speaker IDs, transcripts, and emotions) along with the original audio to Google's Gemini API.
   * Gemini refines the diarization, corrects minor ASR errors, and outputs a highly readable, chronologically ordered text transcript in the format: `(start-end) speaker: text (emotion)`.

## 🛠️ Tech Stack & Dependencies

* **Core Framework:** PyTorch, Torchaudio
* **Models:** Whisper (OpenAI), SpeechTokenizer (FNLP), FACodec (Amphion/NaturalSpeech 3), Gemini 2.0 Flash 
* **Audio Processing:** Librosa, Soundfile, PyWorld
* **UI:** Gradio (for web interface)
* **Environment:** Designed for execution on a GPU-enabled environment (e.g., Google Colab).
   ```bash
   git clone [https://github.com/OmShende26/SpeechSeek.git](https://github.com/OmShende26/SpeechSeek.git)
   cd SpeechSeek
