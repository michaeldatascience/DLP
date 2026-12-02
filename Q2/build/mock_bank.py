"""All Quiz 2 (speech, weeks 5-8) questions from the five recent papers, with the official keys.

Keys were read from the green ticks / "Possible Answers" in the IITM answer-key PDFs:
2025T1, 2025T2, 2025T3, 2026T1, 2026T2 (da5013 Q2). Subject-confirmation questions are left out.

Each question: paper, qno, marks, topic, type ("mcq" | "msq" | "num"), q (HTML), options (list of HTML),
answer (list of correct option indices, or for "num": [low, high]), explain (HTML).
"""

TOPICS = {
    "audio": "Audio basics",
    "w5": "W5 · Language ID, Wav2Vec2",
    "w6": "W6 · Diarization",
    "w7": "W7 · ASR, CTC, Whisper",
    "wer": "WER",
    "w8": "W8 · TTS",
    "train": "Training & HF plumbing",
}

def code(s):
    s = s.strip("\n").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"<pre><code>{s}</code></pre>"

Q = []
def add(paper, qno, marks, topic, qtype, q, options, answer, explain):
    Q.append(dict(paper=paper, qno=qno, marks=marks, topic=topic, type=qtype, q=q,
                  options=options, answer=answer, explain=explain))

# ======================================================================= 2025T1
P = "2025T1"
add(P, 181, 3, "w5", "mcq",
    "Consider the following code using <code>Wav2Vec2Processor</code>. What will be the printed shape?" + code("""
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
sample_audio = {"array": torch.randn(12000), "sampling_rate": 16000}
inputs = processor(sample_audio["array"], sampling_rate=16000, return_tensors="pt", padding=True)
print(inputs["input_values"].shape)"""),
    ["(1, 16000)", "(1, X), where X depends on the model", "(1, 12000)",
     "Error: Wav2Vec2Processor does not support PyTorch tensors"],
    [2],
    "The processor only normalises and pads; it never changes the number of samples. 12 000 samples in → <code>(1, 12000)</code> out (batch of 1). Trap: the 16000 in the code is the <em>sampling rate</em>, not the length.")

add(P, 182, 3, "w5", "mcq",
    "What is the primary mistake in this code?" + code("""
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h")
input_values = processor("audio.wav", return_tensors="pt", sampling_rate=16000).input_values"""),
    ['return_tensors="pt" should be return_tensors="np".',
     "input_values should be extracted using .input_values[0] to match expected dimensions.",
     "The sampling_rate argument should be passed during from_pretrained(), not while calling processor().",
     "processor cannot process raw audio file paths, only arrays of audio samples."],
    [3],
    "A processor takes arrays of samples. Load the file first (librosa / torchaudio / <code>datasets</code>), then pass the array.")

add(P, 183, 3, "wer", "mcq",
    "What will be the output of this code?" + code("""
from jiwer import wer
ground_truth = ["hello world", "this is a test"]
predictions  = ["hello word", "this test"]
error = wer(ground_truth, predictions)
print(f"WER: {error:.2f}")"""),
    ["WER: 0.25", "WER: 0.50", "WER: 0.33", "WER: 0.67"],
    [1],
    "jiwer on lists = <b>corpus</b> WER: total errors / total reference words. world→word (1 S), \"is\" and \"a\" missing (2 D) → 3 / 6 = <b>0.50</b>.")

add(P, 184, 2, "w7", "mcq",
    "What type of language modeling objective does the Whisper model use during training?",
    ["Causal Language Modeling (CLM)", "Sequence-to-Sequence Learning (S2S)",
     "Masked Language Modeling (MLM)", "Self-Supervised Contrastive Learning"],
    [1],
    "Whisper is an encoder–decoder: audio in, text out, cross-entropy on the next text token. That is sequence-to-sequence. (Contrastive is Wav2Vec2 pre-training; MLM is BERT; CLM is GPT.)")

add(P, 185, 2, "w7", "mcq",
    "Why is <code>Wav2Vec2CTCTokenizer</code> used instead of directly using <code>Wav2Vec2Processor</code> for tokenization?",
    ["Wav2Vec2CTCTokenizer provides more flexibility for tokenization strategies.",
     "Wav2Vec2CTCTokenizer is optimized for Transformer models.",
     "Wav2Vec2Processor only works with speech data, not text labels.",
     "Both are equivalent and interchangeable."],
    [2],
    "Official key: <b>the processor is for speech, the tokenizer is for text labels</b>. (In current 🤗 the processor wraps the tokenizer and also accepts <code>text=</code>, but the key goes with this split of roles. Pick it.)")

add(P, 186, 2, "w7", "mcq",
    "In an ASR model like Wav2Vec2, what do the logits output by the model represent?" + code("outputs = model(input_values).logits"),
    ["Probability distributions over all possible phonemes.",
     "Probability distributions over all tokens in the vocabulary.",
     "Raw unnormalized scores for each phoneme.",
     "Raw unnormalized scores for each token in the vocabulary."],
    [3],
    "Logits = <b>raw, unnormalised</b> scores (no softmax yet), one per <b>vocabulary token</b> (characters for wav2vec2-base-960h, including the blank/[PAD]) at each time step. Shape (B, T, V).")

add(P, 187, 2, "w7", "mcq",
    "Which of the following correctly describes the end-to-end ASR workflow when training a Wav2Vec2 model?",
    ["Load the dataset → convert audio to spectrograms → train a CNN on the spectrograms → generate text output",
     "Convert audio into MFCCs → train a deep neural network to classify phonemes → generate words based on phoneme sequences",
     "Load dataset → convert speech to numerical arrays → tokenize text labels → train the model on speech-text pairs",
     "Load dataset → convert text into phonemes → convert speech into text embeddings → use an attention-based model to generate sentences"],
    [2],
    "Wav2Vec2 eats raw waveform arrays (no spectrogram, no MFCC), labels are tokenised characters, and it trains on (audio, text) pairs with CTC.")

add(P, 188, 3, "w5", "msq",
    "Which of the following statements are True?",
    ["The Wav2Vec2Model takes a raw audio waveform and converts it into input_values (which are normalized and padded).",
     "The Wav2Vec2Processor takes a raw audio waveform and converts it into input_values (which are normalized and padded).",
     "Both Wav2Vec2Model and Wav2Vec2Processor involve deep neural networks in their architectures.",
     "Like BERT, Wav2Vec2 applies masked learning to the audio representations.",
     "Wav2Vec2 processes audio in a left-to-right manner like GPT (which uses CLM)."],
    [1, 3],
    "Processor = plumbing (normalise + pad, no weights). Model = CNN + Transformer. Pre-training masks spans and predicts them (BERT-like, bidirectional), not left-to-right.")

add(P, 189, 3, "w6", "msq",
    "You transcribed an audio recording using Whisper and applied speaker diarization. The transcribed text is accurate, but the speaker labels frequently change mid-sentence, even when the same person is speaking. Which of the following are definite causes of this issue?",
    ["The speaker segments are too short, causing the clustering model to misclassify speakers.",
     "Whisper does not support speaker diarization, so the labels are randomly assigned.",
     "The timestamps from Whisper do not align with the diarization output, leading to incorrect speaker switching.",
     "The transcription model has misrecognized words, which affects speaker identification."],
    [0, 2],
    "Short segments → noisy embeddings → clustering scatters one voice. Misaligned timestamps → labels attached to the wrong words. Whisper assigns no labels at all (not \"random\"), and word errors don't touch embeddings.")

add(P, 190, 3, "w7", "msq",
    "Which of the following statements are correct about this code?" + code("""
from faster_whisper import WhisperModel
model = WhisperModel("large-v2")

def transcribe_audio(audio_file):
    segments, info = model.transcribe(audio_file, beam_size=3)
    return [segment.text for segment in segments]"""),
    ["It loads a large pre-trained Whisper model for transcription.",
     "It splits the audio into segments and returns the transcribed text.",
     "It performs speaker diarization in addition to transcription.",
     "The beam_size=3 ensures that the output will always be 100% accurate."],
    [0, 1],
    "Beam search keeps 3 candidate transcripts; it helps, it never guarantees. Whisper never diarizes.")

add(P, 191, 3, "w6", "msq",
    "A speaker diarization pipeline typically consists of multiple components. Which of the following components are essential in a speaker diarization system?",
    ["Voice Activity Detection (VAD) to remove non-speech segments.",
     "Speaker Embedding Extraction (e.g., ECAPA-TDNN, x-vectors) to represent speaker characteristics.",
     "Speech-to-Text Transcription to convert spoken words into text.",
     "Clustering (e.g., Agglomerative Clustering, K-Means) to group similar speaker embeddings.",
     "Automatic Language Identification (ALI) to detect the spoken language."],
    [0, 1, 3],
    "Who-spoke-when needs: find speech (VAD), describe each voice (embeddings), group voices (clustering). Transcription and language ID are optional extras.")

add(P, 192, 3, "w8", "msq",
    "Which of the following are true about <code>SpeechT5ForTextToSpeech</code>?",
    ["It requires both text and speaker embeddings as inputs.",
     "The decoder input is compressed by a factor of 2 during training.",
     "It transcribes speech into text like Whisper.",
     "It can only generate speech in English."],
    [0, 1],
    "Text ids + a 512-d x-vector go in. <code>reduction_factor = 2</code>: the decoder works on every 2nd mel frame. It's TTS (not ASR) and can be fine-tuned to other languages (the lecture does Dutch).")

add(P, 193, 3, "audio", "num",
    "The following code uses librosa. If <code>audio_data.shape</code> outputs <code>(320000,)</code>, how long (in seconds) is the audio file?" + code("""
audio_data, sample_rate = librosa.load("audio.wav", sr=16000)"""),
    [], [20, 20],
    "seconds = samples / sr = 320 000 / 16 000 = <b>20</b>. (With <code>sr=16000</code> librosa resamples to 16 kHz, so that is the rate to divide by.)")

add(P, 194, 2, "w6", "num",
    "A SpeechBrain verification model (<code>speechbrain/spkrec-xvect-voxceleb</code>) uses x-vector embeddings of size 512. If an audio dataset has 100 speakers, calculate the total embedding parameters stored.",
    [], [51200, 51200],
    "One 512-d vector per speaker: 100 × 512 = <b>51 200</b> values.")

add(P, 195, 3, "w5", "mcq",
    "What will be the printed shape of <code>conv_out</code> and <code>pool_out</code>?" + code("""
conv = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2)
maxpool = nn.MaxPool1d(kernel_size=2, stride=2)
x = torch.randn(1, 64, 100)   # (batch_size, channels, sequence_length)
conv_out = conv(x)
pool_out = maxpool(conv_out)"""),
    ["conv_out: (1, 128, 100), pool_out: (1, 128, 100)",
     "conv_out: (1, 128, 96), pool_out: (1, 128, 48)",
     "conv_out: (1, 128, 100), pool_out: (1, 128, 50)",
     "conv_out: (1, 128, 102), pool_out: (1, 128, 51)"],
    [2],
    "L' = (L + 2p − k)/s + 1 = (100 + 4 − 5)/1 + 1 = <b>100</b> (padding 2 with kernel 5 keeps length). Channels → 128. MaxPool(2,2) halves: <b>50</b>.")

add(P, 196, 4, "w5", "msq",
    "(Same Conv1d + MaxPool setup.) Which of the following changes will reduce the output sequence length?",
    ["Increasing padding", "Increasing kernel size", "Increasing stride", "Increasing maxpool size"],
    [1, 2, 3],
    "From L' = (L + 2p − k)/s + 1: bigger k or s shrinks it, bigger p grows it; a bigger pool window divides by more.")

T5 = "Snippet: fine-tuning SpeechT5 for TTS with <code>TrainingArguments(output_dir=\"./speechT5-finetuned\", per_device_train_batch_size=8, gradient_accumulation_steps=2, learning_rate=3e-5, num_train_epochs=3, save_strategy=\"epoch\")</code>.<br>"
add(P, 197, 2, "w8", "mcq",
    T5 + "What is the primary input format required for fine-tuning SpeechT5?",
    ["Raw speech waveforms only.", "Speaker embeddings only.",
     "A combination of text and speaker embeddings.", "MFCC features extracted from audio."],
    [2],
    "Inputs = text ids + speaker embedding; the <em>target</em> is the log-mel spectrogram.")

add(P, 198, 2, "w8", "msq",
    T5 + "What additional preprocessing is required when fine-tuning SpeechT5 on low-resource languages?",
    ["Use phoneme-based tokenization instead of direct text tokenization.",
     "Train on speaker embeddings that include multiple dialects.",
     "Convert all text to uppercase for better model accuracy.",
     "Increase the hidden size of the transformer layers to accommodate new languages."],
    [0, 1],
    "Phonemes sidestep an unfamiliar alphabet; dialect-diverse embeddings help voices generalise. Case and model width are irrelevant.")

add(P, 199, 2, "train", "msq",
    T5 + "Which of the following statements are true about the fine-tuning process?",
    ["The gradient_accumulation_steps=2 allows effective batch size doubling without increasing memory usage.",
     "The num_train_epochs=3 means the model will always achieve perfect speech synthesis.",
     "The learning_rate=3e-5 is too low and must be set above 1e-1 for TTS fine-tuning.",
     "The output_dir=\"./speechT5-finetuned\" stores fine-tuned model checkpoints at the end of each epoch."],
    [0, 3],
    "Accumulation: 8 × 2 = 16 effective, memory of 8. <code>save_strategy=\"epoch\"</code> → a checkpoint in output_dir each epoch.")

# ======================================================================= 2025T2
P = "2025T2"
add(P, 339, 3, "w6", "mcq",
    "A diarization pipeline uses Whisper for transcription and an embedding model for speaker identification. One speaker's segments are consistently broken into multiple smaller segments, each assigned a different label (SPEAKER 1, SPEAKER 3, SPEAKER 5). The transcribed text for this speaker is perfectly accurate. What is the MOST likely cause?",
    ["The AgglomerativeClustering algorithm was configured with too few clusters (speakers).",
     "Whisper's word-level timestamps are inaccurate, causing segmentation errors.",
     "The audio file had a low sampling rate, which confused the Whisper transcription model.",
     "The speaker's voice changed pitch and tone significantly during their speech, causing the embedding model to generate very different x-vectors for the same person."],
    [3],
    "One person → several labels means their embeddings landed far apart. Official key: big pitch/tone changes → very different x-vectors. (Too <em>few</em> clusters would merge speakers, the opposite symptom.)")

add(P, 340, 3, "w7", "mcq",
    "What is the primary issue in the above code?" + code("""
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")
input_values = torch.randn(16000)          # 1 second of fake audio
logits = model(input_values).logits"""),
    ["The model cannot accept torch.Tensor inputs; it only works with NumPy arrays.",
     "The processor must be used after the model to decode the output.",
     "The model expects batched input; input_values must have shape (batch_size, sequence_length), but currently has shape (sequence_length,).",
     "The model cannot run on CPU and must be moved to GPU."],
    [2],
    "Models take a batch axis first. Use <code>input_values.unsqueeze(0)</code> → (1, 16000), or run it through the processor with <code>return_tensors=\"pt\"</code>.")

add(P, 341, 5, "train", "msq",
    "Which statements accurately describe the roles and differences of the data collators used in the ASR and TTS training scripts?",
    ["The DataCollatorCTCWithPadding for ASR replaces padded label IDs with -100 to prevent them from contributing to the CTC loss calculation.",
     "The TTSDataCollatorWithPadding for TTS does not need to replace padded labels with -100 because spectrogram loss is calculated differently.",
     "The TTSDataCollatorWithPadding must adjust the target spectrogram lengths to be a multiple of the SpeechT5 model's reduction factor.",
     "Both collators dynamically pad the input_values (audio features) to the length of the longest sequence in the batch to create rectangular tensors.",
     "The DataCollatorCTCWithPadding is responsible for generating speaker embeddings for each batch."],
    [0, 2, 3],
    "Both collators pad per batch and both mask padded targets with −100 (the TTS one masks padded spectrogram frames). The TTS one also trims target length to a multiple of r = 2. Speaker embeddings are computed in <code>prepare_dataset</code>, not in a collator.")

add(P, 342, 5, "w8", "msq",
    "You are fine-tuning a <code>SpeechT5ForTextToSpeech</code> model on a new, non-English dataset. Which statements are true regarding the process and potential challenges?",
    ["It is not mandatory to create new speaker embeddings using an x-vector model trained specifically on the target language for the model to produce any output.",
     "If the tokenizer's vocabulary does not cover the new language's alphabet extensively, converting the input text to a sequence of phonemes is a valid and often necessary preprocessing step.",
     "During inference, a speaker embedding must be provided to the model to generate speech, as it is a required conditional input.",
     "The model is fine-tuned to directly predict a raw audio waveform from the input text and speaker embeddings.",
     "The microsoft/speecht5_hifigan vocoder is generally language-agnostic and can be used to convert the model's predicted spectrograms into an audio waveform for the new target language."],
    [0, 1, 2, 4],
    "The English-trained x-vector model works well enough (the lecture uses it for Dutch). SpeechT5 predicts a <b>mel spectrogram</b>, not a waveform; HiFi-GAN turns mel into audio and doesn't care about language.")

add(P, 343, 5, "wer", "num",
    "Compute the WER (two decimals):" + code("""
ground_truth = "i like to eat apples and bananas"
prediction   = "i like eating apple and banana" """),
    [], [0.55, 0.59],
    "Reference has 7 words. Alignment: to→eating (S), eat (D), apples→apple (S), bananas→banana (S) → 4 / 7 = <b>0.57</b>. Singular vs plural counts as a full substitution.")

add(P, 344, 5, "w6", "num",
    "The <code>speechbrain/spkrec-xvect-voxceleb</code> model produces 512-dimensional embeddings. A script stores embeddings for 150 unique speakers, with an average of 20 audio segments per speaker, one embedding per segment, in a single NumPy array. What is the total number of floating-point values in this array?",
    [], [1536000, 1536000],
    "150 × 20 = 3 000 segments × 512 = <b>1 536 000</b> values. (Asked for values, not bytes.)")

W2C = "Context: <code>processor(sample_audio, sampling_rate=16000, return_tensors=\"pt\")</code> on a 1-second clip <code>torch.randn(1, 16000)</code> gives <code>input_values</code> (1, 16000); <code>Wav2Vec2Model(...).last_hidden_state</code> gives <code>features</code> (1, 49, 768).<br>"
add(P, 345, 4, "w5", "mcq",
    W2C + "What is the primary function of the <code>Wav2Vec2Processor</code> in this context?",
    ["To convert the raw audio waveform into a sequence of contextualized hidden states.",
     "To normalize the raw audio waveform and prepare it in the correct tensor format for the model.",
     "To downsample the audio from its native sampling rate to 16000 Hz.",
     "To tokenize the audio into a sequence of discrete units, similar to a text tokenizer."],
    [1],
    "Normalise (zero mean, unit variance) + pad + tensor. It does <b>not</b> resample; you must give it 16 kHz audio.")

add(P, 346, 5, "w5", "num",
    W2C + "The model's output <code>features</code> has a sequence length of 49, while the input audio had 16000 samples. What is the approximate downsampling factor applied by the feature encoder (CNN)? Round to the nearest integer.",
    [], [327, 327],
    "Use the numbers given: 16 000 / 49 = 326.5 → <b>327</b>. (The true stride is 320; 49 rather than 50 comes from the 400-sample receptive field. This question wants the ratio, not 320.)")

add(P, 347, 5, "w5", "msq",
    W2C + "Which statements about the Wav2Vec2Model's output (<code>features</code>) are correct?",
    ["The output dimension of 768 corresponds to the model's hidden size, representing the feature dimension for each timestep.",
     "The sequence length of 49 is fixed and will be the same for any input audio length.",
     "The last_hidden_state is the result of passing the CNN features through the Transformer encoder layers.",
     "To get a single fixed-size feature vector for the entire audio (e.g., for classification), one could apply mean pooling across the sequence length dimension (dim=1).",
     "The last_hidden_state represents probability distributions over a vocabulary."],
    [0, 2, 3],
    "768 = hidden size; T grows with duration (≈ 50 per second); mean over dim=1 gives a fixed (1, 768). No vocabulary here: that needs the CTC head.")

TA = "Context: fine-tuning Wav2Vec2ForCTC with <code>TrainingArguments(output_dir=\"AsrTaskModel\", group_by_length=True, per_device_train_batch_size=8, evaluation_strategy=\"steps\", num_train_epochs=7, fp16=True, save_steps=1000, eval_steps=500, learning_rate=1e-4, warmup_steps=1000, save_total_limit=2, load_best_model_at_end=True)</code>.<br>"
add(P, 348, 5, "train", "mcq",
    TA + "What is the primary purpose of setting <code>group_by_length=True</code>?",
    ["To sort the entire dataset by audio duration before training begins.",
     "To ensure each batch contains audios of exactly the same length, eliminating the need for padding.",
     "To create batches with samples of similar input length, which minimizes the amount of padding required and improves training efficiency.",
     "To group samples by the length of their text transcription rather than their audio length."],
    [2],
    "Similar lengths per batch → less padding → less wasted compute. Lengths are similar, not identical; batches are still shuffled.")

add(P, 349, 5, "train", "msq",
    TA + "Which statements are definitively true about the training process?",
    ["The model's performance will be evaluated on the validation set every 500 training steps.",
     "At any point during training, the AsrTaskModel directory will contain at most two saved checkpoints, plus the final best model if training completes.",
     "The learning rate will linearly increase from 0 to 1e-4 over the first 1000 steps and then decay according to the default schedule.",
     "The total number of training steps will be exactly (num_train_samples / 8) * 7.",
     "Mixed-precision training is enabled, which typically speeds up training on compatible GPUs (e.g., those with Tensor Cores)."],
    [0, 1, 2, 4],
    "eval_steps = 500; save_total_limit = 2; warmup is linear up to the LR, then the default linear decay; fp16 = mixed precision. Total steps use <b>ceil</b>(N / 8) per epoch, so \"exactly N/8 × 7\" fails when N isn't a multiple of 8.")

# ======================================================================= 2025T3
P = "2025T3"
add(P, 200, 3, "w6", "mcq",
    "In an embedding-based speaker diarization pipeline, what is the primary role of the Agglomerative Clustering algorithm?",
    ["To transcribe the audio segments into text using a model like Whisper.",
     "To extract a 512-dimensional embedding (x-vector) from each audio segment.",
     "To compare the cosine distance between segment embeddings and iteratively merge the closest ones until a target number of speakers is reached.",
     "To detect non-speech segments (Voice Activity Detection) and discard them."],
    [2],
    "Agglomerative = bottom-up: every segment starts alone; repeatedly merge the closest pair until K clusters remain.")

add(P, 201, 3, "w8", "mcq",
    "In modern TTS pipelines like Tacotron2 or FastSpeech, what is the specific role of a component like HiFi-GAN or WaveNet?",
    ["To convert the input text into a sequence of phonemes (G2P).",
     "To predict the duration of each phoneme in the sequence.",
     "To convert the intermediate mel-spectrogram representation into a raw audio waveform.",
     "To extract a speaker embedding from a reference audio file."],
    [2],
    "That's the vocoder's job: mel → waveform.")

add(P, 202, 3, "w5", "mcq",
    "A 1-second (16000 samples) clip passed to <code>Wav2Vec2Model</code> gives <code>last_hidden_state</code> of shape (1, 49, 768). What do 49 and 768 represent?",
    ["49 = number of possible phonemes; 768 = batch size.",
     "49 = the model's hidden dimension; 768 = the downsampled sequence length.",
     "49 = the downsampled sequence length (timesteps); 768 = the model's hidden feature dimension.",
     "49 = number of attention heads; 768 = the vocabulary size."],
    [2],
    "(batch, time steps, hidden). T = ⌊(16000 − 400)/320⌋ + 1 = 49; hidden size of wav2vec2-base = 768.")

add(P, 203, 3, "w7", "mcq",
    "In an ASR model like Wav2Vec2-CTC, the final linear layer outputs a tensor of logits. What does this tensor represent?",
    ["The final transcribed text string.",
     "A probability distribution over potential speaker identities.",
     "Raw, unnormalized scores for each token in the vocabulary (including the blank token) for each time step.",
     "The mel-spectrogram of the input audio, compressed by the encoder."],
    [2],
    "(B, T, V) raw scores. Argmax per frame, then CTC collapse (merge repeats, drop blanks) gives the text.")

add(P, 204, 3, "w8", "mcq",
    "What is the primary architectural innovation of FastSpeech that makes it faster and more robust than an auto-regressive model like Tacotron2?",
    ["It uses a more powerful vocoder (HiFi-GAN) to generate speech.",
     "It predicts raw audio directly instead of mel-spectrograms.",
     "It replaces the auto-regressive attention mechanism with a parallel \"Duration Predictor\" and \"Length Regulator\".",
     "It uses a much larger Transformer encoder to understand text."],
    [2],
    "Explicit durations + length regulator (repeat each phoneme's state d times) → all frames in parallel; no attention to skip or repeat words.")

add(P, 205, 3, "audio", "mcq",
    "An audio clip has a duration of 5 seconds at 44.1 kHz. What happens to the total number of samples if it is downsampled to 22.05 kHz?",
    ["The number of samples remains the same.", "The number of samples is halved.",
     "The number of samples doubles.", "The number of samples becomes one-quarter of the original."],
    [1],
    "Samples = rate × seconds; the duration stays 5 s. 220 500 → 110 250.")

add(P, 206, 2, "train", "mcq",
    "When loading a very large audio dataset (e.g., 500 GB) using 🤗 <code>datasets</code>, which argument should be passed to <code>load_dataset</code> to avoid downloading and loading the entire dataset into memory at once?",
    ["lazy_load=True", "batch_size=1024", "streaming=True", "in_memory=False"],
    [2],
    "<code>streaming=True</code> returns an IterableDataset that fetches rows as you iterate (no len, no indexing). The other three arguments don't exist for this purpose.")

add(P, 207, 4, "w6", "msq",
    "Which of the following are essential components of a modern, embedding-based diarization system? (Select ALL that apply)",
    ["Voice Activity Detection (VAD) to filter out silence.",
     "A speaker embedding model (e.g., ECAPA-TDNN) to create vectors for speech segments.",
     "A clustering algorithm (e.g., Agglomerative Clustering) to group segments by speaker.",
     "A Text-to-Speech (TTS) engine to generate the final output."],
    [0, 1, 2],
    "VAD → embeddings → clustering. TTS has nothing to do with diarization.")

add(P, 208, 4, "w5", "msq",
    "Given a 1D convolutional layer (<code>nn.Conv1d</code>) applied to a sequence, which parameter changes will decrease the length of the output sequence (others constant, padding not \"same\")? (Select ALL)",
    ["Increasing the stride.", "Decreasing the padding.", "Increasing the kernel_size.", "Increasing the in_channels."],
    [0, 1, 2],
    "L' = (L + 2p − k)/s + 1. Channels change the depth, never the length.")

add(P, 209, 4, "w5", "msq",
    "Which of the following statements accurately describe the Wav2Vec2 model and its components? (Select ALL)",
    ["The Wav2Vec2Processor handles both feature extraction (processing raw audio) and tokenization (processing text labels).",
     "Wav2Vec2 is pre-trained using a supervised Text-to-Speech objective.",
     "The core idea of Wav2Vec2 pre-training is to predict masked-out parts of the quantized audio representations.",
     "Wav2Vec2 is an encoder-only Transformer model."],
    [0, 2, 3],
    "Processor = FeatureExtractor + CTCTokenizer. Pre-training is self-supervised (mask, then pick the true quantised vector, contrastively). Encoder-only. (Compare 2025T1 Q185, where the key says the processor is for speech only. Read each question's own framing.)")

add(P, 210, 4, "w8", "msq",
    "Regarding the SpeechT5 model for TTS, which statements are true? (Select ALL)",
    ["It is an encoder-decoder Transformer model.",
     "To generate speech for a specific voice, it requires a speaker embedding as an additional input.",
     "HiFi-GAN is an integrated and mandatory part of the SpeechT5 model architecture.",
     "It is pre-trained only on text data, similar to BERT."],
    [0, 1],
    "HiFi-GAN is a separate model (<code>SpeechT5HifiGan</code>), passed via <code>vocoder=</code>. SpeechT5 is pre-trained on speech <em>and</em> text.")

add(P, 211, 4, "train", "msq",
    "A developer on a GPU with limited VRAM wants an effective batch size of 64, but the GPU only handles <code>per_device_train_batch_size=8</code>. Which settings could help? (Select ALL)",
    ["gradient_accumulation_steps = 8", "learning_rate = 1e-10",
     "gradient_checkpointing = True", "per_device_train_batch_size = 64"],
    [0, 2],
    "8 × 8 = 64 through accumulation. Gradient checkpointing frees activation memory, which helps fit the batch. Setting batch 64 directly is what doesn't fit.")

add(P, 212, 3, "wer", "num",
    "Ground truth: \"the quick brown fox jumps over the lazy dog\" (9 words). Prediction: \"the quick fox jumped over a lazy dog\". WER, two decimals?",
    [], [0.33, 0.33],
    "brown (D), jumps→jumped (S), the→a (S) → 3 / 9 = <b>0.33</b>.")

add(P, 213, 3, "w5", "num",
    "A 3.5-second file at 16 000 Hz is fed into <code>Wav2Vec2Model</code> (wav2vec2-base-960h), whose CNN feature extractor downsamples by a factor of 320. Sequence length of <code>last_hidden_state</code>?",
    [], [175, 175],
    "Use the factor given: 56 000 / 320 = <b>175</b>. (The real model gives 174 from ⌊(N − 400)/320⌋ + 1; the key wants the division.)")

add(P, 214, 4, "w6", "num",
    "200 unique speakers, an average of 15 segments each, 512-d embeddings, 32-bit floats (4 bytes). Total memory in MB (1 MB = 1024² bytes), rounded to the nearest integer?",
    [], [6, 6],
    "200 × 15 × 512 × 4 = 6 144 000 bytes ÷ 1 048 576 = 5.86 → <b>6</b>.")

# ======================================================================= 2026T1
P = "2026T1"
LID = "Context: <code>outputs = model(**inputs)</code> on <code>Wav2Vec2Model</code> (output_hidden_states=True); <code>features = outputs.last_hidden_state.mean(dim=1)</code>; <code>last_hidden_state</code> has shape (batch_size, sequence_length, hidden_size).<br>"
add(P, 2, 4, "w5", "mcq",
    LID + "When using a pre-trained Transformer such as Wav2Vec 2.0 for language identification, what is the primary purpose of applying mean pooling across the sequence dimension?",
    ["To reduce the sampling rate of the audio to make it compatible with standard deep learning layers.",
     "To convert a variable-length sequence of hidden vectors into a single fixed-length representation that summarizes the entire utterance.",
     "To ensure that the model focuses only on the most intense amplitude peaks of the speech signal.",
     "To reverse the effects of the CNN encoder and return the data to the time domain."],
    [1],
    "(B, T, 768) → mean over T → (B, 768), the same size for every clip, so a classifier can use it.")

add(P, 3, 4, "w5", "mcq",
    "When using Wav2Vec2Model to extract hidden states for a downstream task, what is the most efficient way to ensure the model does not calculate gradients or update weights during extraction?",
    ["Use model.train() before passing the audio through the model.",
     "Wrap the extraction code block with the torch.no_grad(): context manager.",
     "Manually set each layer's requires_grad attribute to False using a for loop before every forward pass.",
     "Use the torch.squeeze() function on the output tensor to remove unnecessary dimensions."],
    [1],
    "<code>no_grad()</code> turns off autograd bookkeeping for the whole block. (<code>model.eval()</code> is a different switch: dropout/batch-norm behaviour.)")

add(P, 4, 4, "w7", "mcq",
    "When fine-tuning Whisper with 🤗 transformers, which statement best describes the role and behaviour of the <code>WhisperProcessor</code>?",
    ["It is a standalone model that converts audio directly into text before passing it to WhisperForConditionalGeneration.",
     "It is a wrapper class that combines a WhisperFeatureExtractor (for audio) and a WhisperTokenizer (for text) into a single object to simplify data preprocessing and padding.",
     "It is primarily used to change the sampling_rate of the raw audio files to 16,000 Hz during the dataset.map() phase.",
     "It is a specialized loss function that calculates WER by comparing the model's audio features directly against the ground-truth text label."],
    [1],
    "Processor = feature extractor (audio → log-mel) + tokenizer (text ↔ ids). No weights, no resampling, no loss.")

add(P, 5, 4, "w8", "mcq",
    "When working with TTS models like SpeechT5, what is the role of the <code>speaker_embeddings</code>?",
    ["To translate the text into different languages before speaking.",
     "To define the specific vocal characteristics (voice identity) of the speaker.",
     "To remove background noise from the generated file.",
     "To increase the speed of the audio generation."],
    [1],
    "The 512-d x-vector tells the <b>acoustic model</b> whose voice to produce. (It goes into SpeechT5, not into the vocoder.)")

add(P, 6, 3, "audio", "num",
    "<code>dataset = load_dataset(\"facebook/voxpopuli\", \"en\", split=\"train\")</code>. A sample has <code>sampling_rate</code> 48 000 and <code>len(array)</code> 13 440 000. Duration in seconds?",
    [], [280, 280],
    "13 440 000 / 48 000 = <b>280</b> s.")

add(P, 7, 3, "wer", "num",
    "Actual: \"the quick brown fox jumps over a lazy dog\". ASR: \"a quick hungry fox jumps over lazy dog\". WER?",
    [], [0.30, 0.36],
    "Reference 9 words. the→a (S), brown→hungry (S), a (D) → 3 / 9 = <b>0.33</b>.")

add(P, 8, 4, "w6", "msq",
    "In a standard modular speaker diarization pipeline, which processes are responsible for identifying and grouping unique speaker characteristics from speech segments?",
    ["Speaker Embedding Extraction: generating numerical representations (e.g., x-vectors) that capture identity-bearing features.",
     "Part-of-Speech (POS) Tagging: assigning grammatical categories to words.",
     "Clustering: applying algorithms like Spectral Clustering or AHC to group embeddings into clusters corresponding to speakers.",
     "Named Entity Recognition (NER): extracting proper nouns from the transcribed text.",
     "Distance/Similarity Metric Computation: calculating cosine similarity or distances between speech segments."],
    [0, 2, 4],
    "Embed → measure distance → cluster. POS/NER are text tasks.")

add(P, 9, 4, "w6", "msq",
    "Whisper can be used as a component in a diarization pipeline in which of the following ways?",
    ["As the automatic speech recognition backend for transcription after diarization",
     "To provide word-level timestamps for aligning speaker segments",
     "As the primary clustering algorithm for speaker embeddings",
     "As the speaker embedding extractor"],
    [0, 1],
    "Whisper = text + timestamps (\"when\"). Embeddings + clustering do the \"who\".")

add(P, 10, 4, "w6", "msq",
    "When implementing diarization with SpeechBrain and PyTorch, which practices are recommended? (Select all)",
    ["Use .to(device) to move models to GPU", "Normalize audio waveforms before feeding to the embedding model",
     "Use batch processing for extracting embeddings from multiple segments", "Pass raw text tokens to the speaker encoder",
     "Use torch.no_grad() during inference to save memory"],
    [0, 1, 2, 4],
    "Speaker encoders take audio, never text tokens.")

ASM = "Building an ASR pipeline for Assamese:" + code("""
dataset = DatasetDict()
dataset["train"] = load_dataset("SPRINGLab/w2v-exercise", split="train")
dataset = dataset.____(A)____("audio", Audio(sampling_rate=16000))

model_id = "openai/whisper-tiny"
feature_extractor = WhisperFeatureExtractor.from_pretrained(model_id)
tokenizer = ____(B)____.from_pretrained(model_id, language="Assamese", task="transcribe")

def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_features"] = ____(C)____(audio["array"],
                                  sampling_rate=audio["sampling_rate"]).input_features[0]
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch""")
add(P, 11, 2, "train", "mcq", ASM + "Fill in blank A.", ["apply", "cast_column", "transform", "batch_decode"], [1],
    "<code>cast_column(\"audio\", Audio(sampling_rate=16000))</code> resamples lazily whenever a row is read.")
add(P, 12, 2, "w7", "mcq", ASM + "Fill in blank B.", ["WhisperTokenizer", "WhisperProcessor", "WhisperForConditionalGeneration", "Seq2SeqTrainingArguments"], [0],
    "The variable is called <code>tokenizer</code> and is later called on text → <code>WhisperTokenizer</code>.")
add(P, 13, 2, "w7", "mcq", ASM + "Fill in blank C.", ["feature_extractor", "tokenizer", "collator", "None of these"], [0],
    "Audio → log-mel <code>input_features</code> is the <code>feature_extractor</code>'s job (the object created above).")

VOC = "Vocabulary building:" + code("""
data = {"text": ["this is first sentence", "this is second sentence"]}
dataset = Dataset.from_dict(data)

def extract_all_chars(batch):
    all_text = " ".join(batch["text"])
    vocab = list(set(all_text))
    return {"vocab": [vocab], "all_text": [all_text]}

vocabs = dataset.map(extract_all_chars, batch_size=8)
print(vocabs)   # Dataset({features: ['text', 'vocab', 'all_text'], num_rows: 2})
# --------missing code--------""")
add(P, 14, 3, "w7", "mcq", VOC + "What should replace <b>missing code</b> to get a vocabulary of only unique characters?",
    ["vocab_list = []<br>for v in vocabs[\"vocab\"]:<br>&nbsp;&nbsp;vocab_list.extend(v[0])",
     "vocab_list = [char for v in vocabs[\"vocab\"] for char in v]",
     "vocab_list = []<br>for v in vocabs[\"vocab\"]:<br>&nbsp;&nbsp;vocab_list.extend(v[0])<br>vocab_list = list(set(vocab_list))",
     "vocab_list = dict(vocabs[\"vocab\"])"],
    [2],
    "Without <code>batched=True</code>, map runs once per row, so each row has its own char list; collect them all, then <code>set()</code> removes duplicates across rows.")
add(P, 15, 2, "w7", "num", VOC + "If <code>vocab_list</code> is generated correctly, what would be its length?",
    [], [12, 12],
    "Unique characters in \"this is first sentence\" + \"this is second sentence\": t h i s f r e n c o d + space = <b>12</b>. [UNK]/[PAD] are added <em>later</em>, not counted here.")

add(P, 16, 3, "w8", "mcq",
    "In the context of Hugging Face TTS, what is the purpose of the 'Vocoder' component?",
    ["To translate the input text into a different language.", "To tokenize the text into sub-word units.",
     "To convert intermediate acoustic features (like mel-spectrograms) into audible waveforms.",
     "To compress the final audio file into a ZIP format."],
    [2], "Vocoder = mel → waveform.")

add(P, 17, 2, "audio", "mcq",
    "Why is it important to normalize or resample reference audio to 16,000 Hz when extracting speaker embeddings for models like SpeechT5?",
    ["To make the file size as large as possible.", "Because Python cannot process any frequency higher than 16kHz.",
     "Because 16kHz is the highest quality audio humans can hear.",
     "Because the model was specifically trained on 16kHz audio data."],
    [3], "Models learn patterns at the time scale they were trained on. Feed them that rate.")

# ======================================================================= 2026T2
P = "2026T2"
add(P, 2, 3, "w5", "msq",
    "Which of the following factors can adversely impact the accuracy of speech language identification?",
    ["Background noise", "Very short utterances", "Code-switching", "Large balanced training data"],
    [0, 1, 2], "Noise masks cues, short clips carry little evidence, code-switching gives two right answers. More balanced data helps.")

add(P, 3, 3, "w6", "msq",
    "You are building an end-to-end speaker-attributed transcription pipeline using Whisper (speech recognition + timestamps), ECAPA-TDNN (speaker embeddings) and SpeechBrain. Which subtasks are necessary? (Select all)",
    ["Voice Activity Detection (VAD) / Segmentation", "Speech Recognition and Timestamp Generation",
     "Speaker Embedding Extraction", "Language Identification", "Speaker Clustering",
     "Text-to-Speech (TTS) Synthesis", "Alignment and Segment Merging"],
    [0, 1, 2, 4, 6],
    "\"Speaker-attributed transcription\" needs the text <em>too</em>, so ASR is in this time (unlike pure diarization). LID and TTS aren't needed.")

add(P, 4, 3, "w6", "msq",
    "When feeding audio into the pretrained <code>speechbrain/spkrec-ecapa-voxceleb</code> model, which statements about the expected input are true? (Select all)",
    ["The system is trained on single-channel (mono) recordings.",
     "The user must manually extract acoustic features (like MFCCs or Mel-filterbanks) before passing the data to the model.",
     "The expected sampling rate for the input audio is 16kHz.",
     "The model accepts variable-length audio inputs, dynamically generating fixed-size embeddings regardless of the utterance duration."],
    [0, 2, 3], "Waveform in (mono, 16 kHz, any length); filterbanks are computed inside; out comes a fixed 192-d vector.")

add(P, 5, 3, "train", "msq",
    "Which statements accurately describe the roles, constraints, and data-processing behaviours when preparing batches for speech models (Whisper, Wav2Vec2, SpeechT5) in 🤗 transformers?",
    ["For seq2seq ASR models such as Whisper, the data collator replaces padded token label IDs with -100 so they are ignored by the cross-entropy loss.",
     "Dynamic padding in speech data collators pads input features and target labels only to the maximum sequence length within each batch, reducing memory usage compared to dataset-wide padding.",
     "Speech data collators automatically resample raw audio (e.g., 44.1 kHz to 16 kHz) during batch collation.",
     "During SpeechT5 TTS training, the target spectrogram is padded to a length that is a multiple of the reduction factor (r) so that it is compatible with the decoder's frame-reduction architecture.",
     "DataCollatorCTCWithPadding computes log-Mel spectrogram features directly from raw audio waveforms while constructing each batch."],
    [0, 1, 3],
    "Resampling and feature extraction happen <em>before</em> the collator (cast_column / prepare_dataset). Note: the lecture code actually rounds the target length <em>down</em> to a multiple of r, but the key accepts \"padded to a multiple\".")

add(P, 6, 2, "audio", "num", "An audio recording is sampled at 16,000 Hz for 8 seconds. How many samples?", [], [128000, 128000], "16 000 × 8 = <b>128 000</b>.")

add(P, 7, 2, "w5", "num",
    "A multilingual LID model classifies <b>40 languages</b>; the training set has <b>1000 clips per language</b> at <b>16 kHz</b>; the encoder gives a <b>1024-d embedding</b> per clip. A mini-batch has <b>64 clips</b>, stacked as (batch_size, embedding_dimension). Total number of embedding values in this tensor?",
    [], [65536, 65536], "64 × 1024 = <b>65 536</b>. Languages, clip counts and sampling rate are distractors.")

add(P, 8, 2, "wer", "num",
    "Reference: \"the quick brown fox jumps over the lazy black dog\". Hypothesis: \"the fast brown fox jumped over lazy black dog today\". WER (two decimals)?",
    [], [0.39, 0.41], "Reference 10 words. quick→fast (S), jumps→jumped (S), the (D), today (I) → 4 / 10 = <b>0.40</b>.")

add(P, 9, 2, "w5", "mcq",
    "To obtain a single fixed-length embedding for language classification, fill in the missing statement:" + code("""
inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
embedding = outputs.last_hidden_state.__________(dim=1)   # missing code"""),
    ["sum", "max", "mean", "flatten"], [2],
    "Key: <b>mean</b> (the lecture's choice). <code>max</code> also returns a tuple (values, indices), and sum scales with duration.")

add(P, 10, 2, "w7", "mcq", "What is the effect of setting <code>compute_type=\"int8\"</code> in <code>WhisperModel(whisper_model, compute_type=\"int8\")</code>?",
    ["It restricts the model to only transcribing 8-second audio chunks.", "It forces the audio file to be read as an 8-bit WAV file.",
     "It quantizes the model weights to 8-bit integers, significantly reducing GPU/CPU memory usage with minimal accuracy loss.",
     "It limits the language detection capability to the 8 most common languages."],
    [2], "faster-whisper quantisation: int8 weights → about 4× smaller than fp32, faster, small accuracy cost.")

add(P, 11, 2, "w7", "mcq",
    "Which code correctly fills the blank so the model's output layer matches the tokenizer's vocabulary size and recognises its padding token?" + code("""
tokenizer = AutoTokenizer.from_pretrained("facebook/wav2vec2-base-960h")
model = AutoModelForCTC.from_pretrained(
    "facebook/wav2vec2-base",
    ________________________,     # FILL IN THE BLANK
    ctc_loss_reduction="mean")"""),
    ["pad_token_id=tokenizer.pad_token_id, vocab_size=len(tokenizer)",
     "padding_id=tokenizer.pad_token, vocabulary=tokenizer.vocab",
     "pad_token=tokenizer.pad_token_id, size=tokenizer.vocab_size",
     "pad_token_id=tokenizer.pad_token, vocab_len=len(tokenizer)"],
    [0], "Exact config names: <code>pad_token_id</code> (an id, not the string) and <code>vocab_size</code>.")

add(P, 12, 2, "w7", "mcq",
    "Which of the following describes the correct input for the Decoder during the training of a Seq2Seq ASR model like Whisper?",
    ["The raw audio waveform normalized to a zero mean.", "A sequence of random noise to improve robustness.",
     "The Log-Mel Spectrogram extracted from the audio signal.",
     "The tokens predicted by the decoder up to the previous time step during inference"],
    [3],
    "Key: the previous tokens. Strictly, in <em>training</em> those are the ground-truth previous tokens (teacher forcing) and at inference they're the model's own predictions; the log-mel goes to the <b>encoder</b>. Of the four, only the last is a decoder input.")

add(P, 13, 2, "w7", "mcq", "When fine-tuning a pre-trained ASR model with CTC, what is the primary function of the 'blank' token?",
    ["Indicating the end of a sentence.", "Handling out-of-vocabulary words.", "Aligning variable-length sequences.", "Representing silent audio segments."],
    [2], "The blank lets 50 frames/s collapse to ~15 chars/s and separates real repeats (L_L → LL). It isn't silence or end-of-sentence.")

CNN = "CNN for audio LID; input <code>(batch_size, input_dim, sequence_length)</code>:" + code("""
class CNNModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.conv2 = ______(A)______
        self.fc1 = nn.Linear(in_features=______(B)______, out_features=128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool1d(x, kernel_size=2, stride=2, padding=0)
        x = F.relu(self.conv2(x))
        x = F.max_pool1d(x, kernel_size=2, stride=2, padding=0)
        x = x.view(x.size(0), -1)   # flatten
        x = F.relu(self.fc1(x))
        return self.fc2(x)

model = CNNModel(input_dim=1, num_classes=3)
outputs = model(train_data)""")
add(P, 14, 2, "w5", "mcq", CNN + "Fill in missing code (A).",
    ["nn.Conv1d(in_channels=input_dim, out_channels=256, kernel_size=3, stride=1, padding=1)",
     "nn.Conv2d(in_channels=input_dim, out_channels=256, kernel_size=3, stride=1, padding=1)",
     "nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)",
     "nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)",
     "nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, stride=1, padding=1)"],
    [2], "conv2's in_channels must equal conv1's out_channels (128). It stays 1-D.")
add(P, 15, 3, "w5", "num", CNN + "<code>train_data</code> has shape (100, 1, 768). Determine <code>in_features</code> for fc1.",
    [], [49152, 49152], "Length 768 → conv1 (k3, p1) 768 → pool 384 → conv2 384 → pool 192. Channels 256. 256 × 192 = <b>49 152</b>.")

add(P, 16, 3, "w6", "mcq",
    "<code>torchaudio.load()</code> returns [channels, num_samples]; a stereo file is [2, num_samples]. If you pass it directly into <code>embedding_model</code> (pyannote <code>PretrainedSpeakerEmbedding(\"speechbrain/spkrec-ecapa-voxceleb\")</code>) without averaging to mono, how will it be interpreted?",
    ["It will raise a RuntimeError, since ECAPA-TDNN strictly requires mono (1-channel) input.",
     "It will automatically mean-pool the left and right channels into a mono signal before processing.",
     "It will treat the tensor's first dimension as a batch dimension, producing two separate embeddings, one per channel.",
     "It will produce a single embedding, but with double the feature dimension to account for the extra channel."],
    [2], "Shape (2, N) looks exactly like a batch of two mono clips. No error, silently two embeddings. Fix: <code>wav.mean(dim=0, keepdim=True)</code>.")

add(P, 17, 3, "w7", "mcq", "Why might you freeze the encoder layers of a pre-trained ASR model during the initial phases of fine-tuning on a very small dataset?",
    ["Reducing the inference latency.", "Eliminating the need for CTC.", "Preventing catastrophic forgetting.", "Increasing the model capacity."],
    [2], "Large updates from a little data can wipe out the general pre-trained features. (Cf. <code>freeze_feature_encoder()</code>.)")

add(P, 18, 3, "w7", "mcq", "What is the primary disadvantage of using a character-level tokenizer compared to BPE for ASR fine-tuning?",
    ["Longer output sequence lengths.", "Larger vocabulary size.", "Inability to predict new words.", "Higher memory usage for embedding."],
    [0], "One token per character → long target sequences. The vocabulary is <em>smaller</em>, and characters can spell any new word.")

add(P, 19, 3, "w8", "mcq", "In a standard TTS pipeline with an acoustic model and a vocoder, which component converts mel-spectrograms into time-domain waveforms?",
    ["The Vocoder.", "The Duration Predictor.", "The Phonemizer.", "The Attention Mechanism."], [0], "Vocoder.")

add(P, 20, 2, "w6", "msq", "Which of the following linkages is possible in agglomerative clustering?",
    ["Ward Linkage", "Web Linkage", "Single Linkage", "Hierarchical Linkage"], [0, 2],
    "Real linkages: single, complete, average, ward. \"Hierarchical\" names the whole method, not a linkage.")

add(P, 21, 3, "w5", "num",
    "<code>sentence-transformers/all-mpnet-base-v2</code> gives 768-d sentence embeddings. 400 documents × 25 sentences, one embedding per sentence, in one NumPy array. How many floating-point values?",
    [], [7680000, 7680000], "400 × 25 × 768 = <b>7 680 000</b>.")

if __name__ == "__main__":
    from collections import Counter
    print(len(Q), "questions |", sum(q["marks"] for q in Q), "marks")
    print(Counter(q["paper"] for q in Q))
    print(Counter(q["topic"] for q in Q))
    for q in Q:
        assert q["type"] in ("mcq", "msq", "num")
        if q["type"] != "num":
            assert all(0 <= a < len(q["options"]) for a in q["answer"]), (q["paper"], q["qno"])
            assert q["type"] == "msq" or len(q["answer"]) == 1, (q["paper"], q["qno"])
        else:
            assert len(q["answer"]) == 2 and q["answer"][0] <= q["answer"][1]
