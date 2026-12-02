from page import render

toc = [("terms","Terms, defined first"),("problem","The ASR problem in one picture"),("family","Where these models come from"),("ctc","CTC: blank, collapse, loss"),("w2vpipe","Wav2Vec2 fine-tuning pipeline"),
       ("whisper","Whisper: encoder–decoder"),("tf","Teacher forcing and the −100 trick"),("wer","WER"),("knobs","Training knobs the quiz asks about"),
       ("nppe","Bridge to NPPE-2"),("pairs","Confusable pairs"),("num","Numericals (worked)"),("edge","Edge cases"),("quiz","Past-paper questions")]

body = r"""
<p class="lead">ASR turns a waveform into text. The hard part is that 50 audio frames per second must become about 15 characters per second with no one telling you which frame belongs to which letter. The course shows the two standard answers to that alignment problem: <b>CTC</b> (Wav2Vec2) and <b>attention-based sequence-to-sequence</b> (Whisper). NPPE-2 is built on exactly this material.</p>

<h2 id="terms">1. Terms, defined first</h2>
<dl class="terms">
<dt>ASR</dt><dd>Automatic Speech Recognition: audio → transcript.</dd>
<dt>transcript / reference</dt><dd>The correct text. Called "labels" in training.</dd>
<dt>hypothesis</dt><dd>The model's predicted text.</dd>
<dt>token</dt><dd>The unit the model predicts. Wav2Vec2-CTC: a character. Whisper: a BPE sub-word piece.</dd>
<dt>vocabulary</dt><dd>The set of tokens, each with an integer id. Stored as <code>vocab.json</code>.</dd>
<dt>alignment</dt><dd>Which frames correspond to which tokens. Unknown in the data; both methods avoid needing it.</dd>
<dt>CTC</dt><dd>Connectionist Temporal Classification. A loss + decoding rule for mapping a long frame sequence to a short token sequence using a blank symbol.</dd>
<dt>blank</dt><dd>CTC's special "nothing new here" token. In Hugging Face it is the <code>[PAD]</code> token.</dd>
<dt>collapse</dt><dd>CTC decoding rule: merge consecutive repeats, then drop blanks.</dd>
<dt>logits</dt><dd>Raw unnormalised scores for every token at every time step. Shape (B, T, vocab).</dd>
<dt>greedy decoding</dt><dd>Take the argmax token at every step.</dd>
<dt>beam search</dt><dd>Keep the k best partial sequences at each step (<code>beam_size</code>). Better than greedy, slower, never "100% accurate".</dd>
<dt>encoder–decoder (seq2seq)</dt><dd>Encoder reads the input into hidden states; an autoregressive decoder writes the output one token at a time while attending to them.</dd>
<dt>autoregressive</dt><dd>Each output token is conditioned on the previous output tokens.</dd>
<dt>teacher forcing</dt><dd>During training, feed the decoder the <em>true</em> previous tokens instead of its own guesses.</dd>
<dt>log-mel spectrogram</dt><dd>Whisper's input: 80 mel bands × 3000 frames (30 s). See Module 0.</dd>
<dt>data collator</dt><dd>Function that turns a list of examples into one padded batch of tensors.</dd>
<dt>−100</dt><dd>PyTorch's <code>ignore_index</code> for cross-entropy. Label positions set to −100 contribute no loss.</dd>
<dt>WER</dt><dd>Word Error Rate = (S + D + I) / words in reference.</dd>
<dt>jiwer</dt><dd>Python library that computes WER/CER.</dd>
<dt>catastrophic forgetting</dt><dd>A pre-trained model losing its general skills when fine-tuned aggressively on little data.</dd>
<dt>BPE</dt><dd>Byte-Pair Encoding: sub-word tokenizer that merges frequent character pairs. Whisper uses it.</dd>
</dl>

<h2 id="problem">2. The ASR problem in one picture</h2>
<div class="diagram"><div class="flow"><span>1 s audio</span><i>→</i><span>50 frames (Wav2Vec2) or 100 log-mel frames (Whisper)</span><i>→ ??? →</i><span>"hello" = 5 characters</span></div>
<p style="font-family:system-ui,sans-serif;font-size:13px;color:#5b6470;margin:8px 0 0">The "???" is the alignment. CTC solves it with a blank token and a collapse rule. Seq2seq solves it with attention: the decoder looks wherever it needs.</p></div>
<div class="box analogy"><b class="tag">Analogy</b>Imagine a stenographer typing while someone speaks slowly. <b>CTC</b> is a stenographer who presses a key every 20 ms: either a letter or a "nothing" key, and holds letters down when sounds are long. Afterwards you clean the tape: squash repeated presses, delete the "nothing" presses. <b>Seq2seq</b> is a stenographer who listens to the whole sentence first, then writes it out word by word, glancing back at their memory of the audio for each word.</div>

<h2 id="family">3. Where these models come from (live-session timeline)</h2>
<table><tr><th>Year</th><th>Model</th><th>Pre-training</th><th>ASR head</th></tr>
<tr><td>2020</td><td><b>Wav2Vec2</b> (Meta)</td><td>self-supervised: mask spans, pick the true quantised vector among distractors (contrastive)</td><td>linear layer + <b>CTC</b></td></tr>
<tr><td>2021</td><td><b>HuBERT</b> (Meta)</td><td>self-supervised: mask spans, predict <em>cluster ids</em> (k-means on MFCCs, later on its own features) with cross-entropy, BERT-style</td><td>linear + CTC</td></tr>
<tr><td>2021</td><td><b>XLS-R</b> (Meta)</td><td>Wav2Vec2 recipe on ~436 k hours in 128 languages</td><td>linear + CTC, fine-tuned per language</td></tr>
<tr><td>2022</td><td><b>Whisper</b> (OpenAI)</td><td>supervised on 680 k hours of (audio, transcript) pairs from the web</td><td>its own text <b>decoder</b> (seq2seq), no CTC</td></tr></table>
<p>Until about 2022, "speech model + CTC" was the standard recipe: pre-train an encoder without labels, then fine-tune it with CTC on a small labelled set. Whisper changed the default to one encoder–decoder trained directly on transcripts. The course teaches both, and the quiz asks which is which: Wav2Vec2/HuBERT/XLS-R are <b>encoder-only</b> and need CTC; Whisper is <b>encoder–decoder</b> and generates text itself.</p>

<h2 id="ctc">4. CTC: blank, collapse, loss</h2>
<p><b>The model</b>: <code>Wav2Vec2ForCTC</code> = Wav2Vec2 encoder + one linear layer (768 → vocab size). For each of the T frames it outputs logits over the vocabulary, <em>including the blank</em>. Shape (B, T, V); for <code>wav2vec2-base-960h</code> V = 32.</p>
<p><b>Decoding</b> (greedy): argmax per frame → a sequence like <code>HH_EE_LL_L_OO</code> → merge repeats → <code>H_E_L_L_O</code> → drop blanks → <code>HELLO</code>. The double L survives only because a blank sat between the two L's. That is the blank's purpose: it lets a short string be produced from a long frame sequence, and it separates genuine repeats. It is <b>not</b> "silence" and <b>not</b> an end-of-sentence marker (2026T2 Q13: "aligning variable-length sequences").</p>
<p><b>Loss</b>: for a target like HELLO, many frame sequences collapse to it. CTC loss = −log of the <em>sum</em> of the probabilities of all of them (computed efficiently with dynamic programming). You never supply an alignment. <code>ctc_loss_reduction="mean"</code> averages over the batch.</p>
<div class="box trick"><b class="tag">Memory trick</b><b>"Merge, then purge."</b> Merge repeats first, purge blanks second. Doing it in the other order turns <code>L_L</code> into <code>LL</code> into <code>L</code>.</div>

<h2 id="w2vpipe">5. The Wav2Vec2 fine-tuning pipeline (Week 7 notebook)</h2>
<table><tr><th>#</th><th>Step</th><th>Code</th><th>What to remember</th></tr>
<tr><td>1</td><td>Build character vocab from the transcripts</td><td><code>ds.map(extract_all_chars, batched=True, batch_size=-1)</code> → set of chars → dict → replace <code>" "</code> by <code>"|"</code>, add <code>[UNK]</code>, <code>[PAD]</code> → <code>vocab.json</code></td><td>Unique characters first (2026T1 Q15 stops here: "this is first sentence" + "this is second sentence" → <b>12</b>, space included), then <code>[UNK]</code> and <code>[PAD]</code> → final size 14. <code>[PAD]</code> doubles as the CTC blank. With <code>batched=True, batch_size=-1</code> you get one char list; without it, one list per row, so you must <code>extend</code> them all and <code>set()</code> again (2026T1 Q14).</td></tr>
<tr><td>2</td><td>Tokenizer</td><td><code>Wav2Vec2CTCTokenizer("vocab.json", unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")</code></td><td>Character-level. You chose the vocab, so you can fine-tune on any language/script.</td></tr>
<tr><td>3</td><td>Feature extractor</td><td><code>Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False)</code></td><td>Normalise + pad. No weights.</td></tr>
<tr><td>4</td><td>Processor</td><td><code>Wav2Vec2Processor(feature_extractor, tokenizer)</code></td><td>Call with audio → <code>input_values</code>; call with <code>text=</code> → <code>input_ids</code>.</td></tr>
<tr><td>5</td><td>prepare_dataset</td><td><code>input_values = processor(audio["array"], sampling_rate=...).input_values[0]</code>; <code>labels = processor(text=...).input_ids</code></td><td>Pass the <em>array</em>, never a file path (2025T1 Q182). The <code>[0]</code> removes the batch axis the processor adds, because <code>map</code> stores one example per row. <code>input_length</code> is stored for <code>group_by_length</code>.</td></tr>
<tr><td>6</td><td>Collator</td><td>pad <code>input_values</code> with 0.0, pad labels, then <code>labels.masked_fill(attention_mask.ne(1), -100)</code></td><td>Dynamic padding: to the longest in <em>this batch</em>, not the dataset (2026T2 Q5). Collators do <b>not</b> resample audio.</td></tr>
<tr><td>7</td><td>Model</td><td><code>AutoModelForCTC.from_pretrained("facebook/wav2vec2-base", ctc_loss_reduction="mean", pad_token_id=tok.pad_token_id, vocab_size=len(tok))</code></td><td>Exact kwarg names (2026T2 Q11). <code>lm_head</code> is newly initialised; the load report lists it as MISSING, quantizer keys as UNEXPECTED (expected).</td></tr>
<tr><td>8</td><td>Freeze</td><td><code>model.freeze_feature_encoder()</code></td><td>The CNN front-end is generic; with little data, training it causes catastrophic forgetting (2026T2 Q17).</td></tr>
<tr><td>9</td><td>Train</td><td><code>TrainingArguments(fp16=True, gradient_checkpointing=True, learning_rate=1e-4, warmup_steps=..., eval_strategy="steps", group_by_length=True)</code>; <code>Trainer(..., data_collator, compute_metrics, processing_class=processor)</code></td><td><code>compute_metrics</code>: argmax logits, restore −100 → pad id, decode predictions with collapse, decode labels with <code>group_tokens=False</code>, WER.</td></tr></table>
<div class="box trap"><b class="tag">Trap: the batch axis</b>Calling the <em>model</em> directly needs shape (batch, samples). <code>model(torch.randn(16000))</code> is wrong because the input is (16000,); use <code>.unsqueeze(0)</code> → (1, 16000), or let the processor add the axis with <code>return_tensors="pt"</code> (2025T2 Q340). The model accepts torch tensors and runs on CPU; those distractors are false.</div>
<div class="box trap"><b class="tag">Trap</b>Decode labels with <code>group_tokens=False</code>. Labels are real text, so "HELLO" must keep its double L. Only the <em>predictions</em> go through CTC collapse.</div>

<h2 id="whisper">6. Whisper: encoder–decoder</h2>
<p>Input: log-mel (80, 3000), always 30 s. The <b>encoder</b> (Transformer) produces 1500 hidden states (it halves time with a stride-2 conv). The <b>decoder</b> is a text Transformer that generates tokens autoregressively, attending to the encoder states. One multilingual BPE vocabulary (~51 k tokens).</p>
<p>The decoder is steered by a prefix of <b>special tokens</b>: <code>&lt;|startoftranscript|&gt; &lt;|hi|&gt; &lt;|transcribe|&gt; &lt;|notimestamps|&gt;</code>. Language and task are just tokens, which is why one model handles 99 languages and translation. In HF you pass <code>generate(features, language="hi", task="transcribe")</code>.</p>
<p><code>WhisperProcessor</code> = <code>WhisperFeatureExtractor</code> (audio → log-mel) + <code>WhisperTokenizer</code> (text ↔ BPE ids with the prefix tokens). Not a model, not a loss, not a resampler (2026T1 Q4).</p>
<p>Objective: ordinary <b>sequence-to-sequence</b> cross-entropy on the next token (2025T1 Q184). Not CLM (no audio conditioning), not MLM, not contrastive.</p>
<p><code>WhisperModel(..., compute_type="int8")</code> in the <em>faster-whisper</em> library quantises weights to 8-bit integers: less memory, faster, small accuracy cost (2026T2 Q10). <code>beam_size=5</code> keeps five candidate transcripts while decoding; it improves quality but never guarantees correctness (2025T1 Q190).</p>

<h2 id="tf">7. Teacher forcing and the −100 trick</h2>
<div class="pair"><div><h4>Training</h4>Decoder input = ground-truth tokens shifted right (begins with <code>&lt;|startoftranscript|&gt;</code>). Loss compares each position's prediction with the true next token. Parallel over positions, no sampling.</div><div><h4>Inference</h4>Decoder input = its own previous predictions. Sequential. Errors can compound.</div></div>
<div class="box trap"><b class="tag">Trap: 2026T2 Q12's wording</b>The question asks for the decoder's input "during training", but the teacher-forcing option is not offered. The four options are: raw waveform, random noise, log-mel spectrogram, "tokens predicted by the decoder up to the previous time step". Waveform and log-mel go to the <em>encoder</em>; noise is nonsense. The keyed answer is the last one: <b>previous tokens</b>. In your head: the decoder always reads "the tokens so far": true ones in training, its own in inference.</div>
<p>The seq2seq collator pads <code>input_features</code> and labels separately, sets padded label ids to <b>−100</b>, and strips a leading start token if the tokenizer already added one (the model prepends it itself when shifting). <code>Seq2SeqTrainer</code> with <code>predict_with_generate=True</code> runs real generation at evaluation so WER is measured on generated text.</p>

<h2 id="wer">8. WER</h2>
<p>Align reference and hypothesis with minimum edit distance on <em>words</em>, count substitutions S, deletions D, insertions I. <b>WER = (S + D + I) / N<sub>ref</sub></b>. Lower is better, 0 is perfect, values above 1 are possible.</p>
<div class="box trick"><b class="tag">Hand-alignment rule (fast and safe for quiz sentences)</b>1. Underline the words that match, in order, keeping as many as possible. 2. The unmatched words now sit in <b>gaps</b> between matches. 3. In each gap, errors = <b>max(reference words, hypothesis words)</b> in that gap: pair them off as substitutions, the leftovers are deletions (extra reference words) or insertions (extra hypothesis words). 4. Add up and divide by the reference length. This is what the edit-distance table computes for these short sentences.</div>
<p>Worked (2025T3 Q212): ref "the quick brown fox jumps over the lazy dog" (9), hyp "the quick fox jumped over a lazy dog". Alignment: brown deleted (D), jumps→jumped (S), the→a (S). 3/9 = <b>0.33</b>.</p>
<p>Worked (2025T2 Q343): ref "i like to eat apples and bananas" (7), hyp "i like eating apple and banana". Gaps: [to eat apples] vs [eating apple] → max(3, 2) = 3; [bananas] vs [banana] → 1. 4/7 = <b>0.57</b>. Singular vs plural is a full substitution: WER has no partial credit.</p>
<p>Worked (2026T1 Q7): ref "the quick brown fox jumps over a lazy dog" (9), hyp "a quick hungry fox jumps over lazy dog". the→a, brown→hungry, "a" missing: 3/9 = <b>0.33</b>.</p>
<p>Worked (2026T2 Q8): ref "the quick brown fox jumps over the lazy black dog" (10), hyp "the fast brown fox jumped over lazy black dog today". quick→fast (S), jumps→jumped (S), "the" missing (D), "today" extra (I). 4/10 = <b>0.40</b>.</p>
<div class="box trap"><b class="tag">Trap</b>Do not count position by position. After a deletion every later word shifts, and naive counting inflates the error. Always align first.<br><b>Lists in jiwer:</b> <code>wer([ref1, ref2], [hyp1, hyp2])</code> is the <em>corpus</em> WER = all errors / all reference words, not the mean of per-sentence WERs (2025T1 Q183: 3 errors / 6 words = <b>0.50</b>). NPPE-2's Kaggle metric was the other one: mean of per-row WERs. They differ when sentences have different lengths. Also: normalise both strings the same way (case, punctuation) before computing WER; for Hindi do <b>not</b> use Whisper's <code>BasicTextNormalizer</code>, it strips vowel signs (the notebook shows it).</div>

<h2 id="knobs">9. Training knobs the quiz asks about</h2>
<table><tr><th>Knob</th><th>What it does</th><th>Why</th></tr>
<tr><td><code>group_by_length=True</code></td><td>Builds batches from samples of similar input length</td><td>Less padding → less wasted compute. Not "sort the whole dataset", not "identical lengths" (2025T2 Q348).</td></tr>
<tr><td><code>freeze_feature_encoder()</code> / freezing encoder layers early</td><td>Stops gradients into the pre-trained front end</td><td>Prevents catastrophic forgetting on tiny datasets (2026T2 Q17).</td></tr>
<tr><td><code>fp16=True</code></td><td>Mixed precision</td><td>Half the memory, faster on T4/V100.</td></tr>
<tr><td><code>gradient_checkpointing=True</code></td><td>Recompute activations in backward</td><td>Memory for speed. Needs <code>use_cache=False</code> for decoders.</td></tr>
<tr><td><code>warmup_steps</code>, <code>learning_rate</code> 1e-4 (CTC) / 1e-5 (Whisper)</td><td>LR schedule</td><td>Pre-trained weights want small LRs; warmup avoids an early blow-up.</td></tr>
<tr><td>Character tokenizer vs BPE</td><td>1 token per character vs 1 per sub-word</td><td>Characters: tiny vocab, any script, but <b>longer output sequences</b> (2026T2 Q18).</td></tr>
<tr><td><code>load_best_model_at_end</code>, <code>save_total_limit</code></td><td>Checkpoint policy</td><td>Keep the best WER checkpoint, bound disk use.</td></tr></table>

<h2 id="nppe">10. Bridge to NPPE-2</h2>
<p>NPPE-2 gives Hindi audio + clean text and asks for the verbatim transcript with fillers (अं, हम्म…), scored by WER. Everything above maps directly:</p>
<ul><li>Fine-tuning Whisper (or Wav2Vec2-CTC) on the <em>disfluent</em> transcripts is this notebook's section 3.5 with Hindi data and <code>language="hi"</code>.</li>
<li>The clean text already contains every content word. Your WER risk is only missed/misplaced fillers, so the merge step (align ASR output to the clean text, copy fillers only) protects the score.</li>
<li>Use a Devanagari-safe normaliser for validation WER; keep the training <code>compute_metrics</code> consistent with the leaderboard metric.</li>
<li>Hindi character vocab for CTC would be large (consonants × matras); Whisper's BPE already covers Devanagari, which is one argument for Whisper.</li></ul>

<h2 id="pairs">11. Confusable pairs</h2>
<div class="pair"><div><h4>CTC blank</h4>Alignment device; "no new token". Reused as [PAD] in HF.</div><div><h4>Padding (−100 in labels)</h4>Batch bookkeeping; tells the loss to skip positions. Different concept, even though [PAD] id is the blank.</div></div>
<div class="pair"><div><h4>Wav2Vec2ForCTC logits</h4>(B, T<sub>audio</sub>, V): one distribution per 20 ms frame.</div><div><h4>Whisper decoder logits</h4>(B, L<sub>text</sub>, V): one distribution per generated token.</div></div>
<div class="pair"><div><h4><code>batch_decode(pred_ids)</code></h4>Collapses repeats and blanks (CTC rule).</div><div><h4><code>batch_decode(label_ids, group_tokens=False)</code></h4>No collapse; labels are literal text.</div></div>
<div class="pair"><div><h4>Trainer</h4>Standard loop; eval uses the forward pass (logits) — fine for CTC.</div><div><h4>Seq2SeqTrainer</h4>Adds <code>predict_with_generate</code>: eval runs autoregressive generation — needed for Whisper WER.</div></div>
<div class="pair"><div><h4><code>WhisperProcessor</code></h4>Feature extractor + tokenizer wrapper.</div><div><h4><code>WhisperForConditionalGeneration</code></h4>The actual encoder–decoder network.</div></div>

<h2 id="num">12. Numericals (worked)</h2>
<table><tr><th>Question</th><th>Working</th><th>Answer</th></tr>
<tr><td>CTC logits for 2 s clip, V = 32</td><td>T = ⌊(32000−400)/320⌋+1</td><td>(1, 99, 32)</td></tr>
<tr><td>WER, 2025T3 Q212</td><td>1 D + 2 S over 9</td><td><b>0.33</b></td></tr>
<tr><td>WER, 2026T2 Q8</td><td>2 S + 1 D + 1 I over 10</td><td><b>0.40</b></td></tr>
<tr><td>jiwer on two sentence pairs, 2025T1 Q183</td><td>(1 S + 2 D) / (2 + 4)</td><td><b>0.50</b></td></tr>
<tr><td>Unique characters in "this is first sentence" + "this is second sentence" (2026T1 Q15)</td><td>t h i s f r e n c o d + space</td><td><b>12</b> (+ [UNK], [PAD] → 14 in vocab.json)</td></tr>
<tr><td>WER, 2025T2 Q343</td><td>(3 + 1) / 7</td><td><b>0.57</b></td></tr>
<tr><td>WER, 2026T1 Q7</td><td>3 / 9</td><td><b>0.33</b></td></tr>
<tr><td>Whisper encoder states for any clip</td><td>3000 frames / 2</td><td>1500</td></tr>
<tr><td>WER of ref "hello world", hyp "hello there big wide world"</td><td>3 I / 2</td><td>1.50 (&gt; 1 is legal)</td></tr></table>

<h2 id="edge">13. Edge cases</h2>
<ul><li>Audio longer than 30 s: Whisper must be chunked (HF <code>pipeline(..., chunk_length_s=30)</code>); Wav2Vec2 has no hard limit but memory grows with T.</li>
<li>If a character in a label is not in <code>vocab.json</code>, it becomes <code>[UNK]</code> and can never be predicted correctly; build the vocab from <em>all</em> training text.</li>
<li>Empty predictions give WER = 1.0 (all deletions); runaway repetitions in Whisper give WER &gt; 1 (insertions). Use <code>max_new_tokens</code> and <code>no_repeat_ngram_size</code>.</li>
<li>Greedy CTC can never output two identical consecutive characters unless a blank frame separates them; a model with too coarse a frame rate struggles with "ll", "ss".</li>
<li><code>fp16</code> on CPU raises an error; guard with <code>fp16=torch.cuda.is_available()</code>.</li></ul>

<h2 id="quiz">14. Past-paper questions on this module</h2>
<div class="q"><span class="src">2025T1 Q184 · 2 marks</span><p>Whisper's training objective?</p><details><summary>Answer</summary><b>Sequence-to-sequence</b> learning (encoder–decoder cross-entropy). Not CLM, MLM, or contrastive.</details></div>
<div class="q"><span class="src">2025T1 Q186 / 2025T3 Q203 · 2–3 marks</span><p>What does the final linear layer of a CTC ASR model output?</p><details><summary>Answer</summary>Raw unnormalised scores (logits) for each token in the vocabulary, including blank, at each time step.</details></div>
<div class="q"><span class="src">2026T2 Q13 · 2 marks</span><p>Primary function of the CTC blank token?</p><details><summary>Answer</summary>Aligning variable-length sequences (audio frames vs text tokens).</details></div>
<div class="q"><span class="src">2026T2 Q11 · 2 marks</span><p>Fill the <code>from_pretrained</code> kwargs so the output layer matches the tokenizer.</p><details><summary>Answer</summary><code>pad_token_id=tokenizer.pad_token_id, vocab_size=len(tokenizer)</code>.</details></div>
<div class="q"><span class="src">2026T2 Q12 · 2 marks</span><p>Correct input for the decoder during training of a seq2seq ASR model like Whisper? (waveform / noise / log-mel / tokens predicted up to the previous time step)</p><details><summary>Answer</summary>Keyed: <b>the tokens predicted by the decoder up to the previous time step</b>, the only option that is a decoder input. (Precisely: in training these are the ground-truth previous tokens, i.e. teacher forcing; the log-mel goes to the <em>encoder</em>.)</details></div>
<div class="q"><span class="src">2026T1 Q4 · 4 marks</span><p>Role of <code>WhisperProcessor</code>?</p><details><summary>Answer</summary>A wrapper combining <code>WhisperFeatureExtractor</code> (audio) and <code>WhisperTokenizer</code> (text) for preprocessing and padding.</details></div>
<div class="q"><span class="src">2026T1 Q11–13 · 2 marks each</span><p>Assamese Whisper script: <code>dataset.__A__("audio", Audio(sampling_rate=16000))</code>; <code>tokenizer = __B__.from_pretrained(model_id, language="Assamese", task="transcribe")</code>; in <code>prepare_dataset</code>: <code>batch["input_features"] = __C__(audio["array"], sampling_rate=...).input_features[0]</code>.</p><details><summary>Answer</summary>A: <b>cast_column</b>. B: <b>WhisperTokenizer</b> (the variable is called <code>tokenizer</code> and is later called on text). C: <b>feature_extractor</b> (audio → log-mel is the feature extractor's job; it was created two lines earlier). Method: read what the blank is assigned to and what is done with it later.</details></div>
<div class="q"><span class="src">2026T1 Q14–15 · 3 + 2 marks</span><p>Vocab from <code>["this is first sentence", "this is second sentence"]</code> with a non-batched <code>map</code>: missing code, and the vocab length?</p><details><summary>Answer</summary><code>vocab_list = []; for v in vocabs["vocab"]: vocab_list.extend(v[0]); vocab_list = list(set(vocab_list))</code> (collect each row's list, then deduplicate across rows). Length <b>12</b> (unique characters including space; special tokens come later).</details></div>
<div class="q"><span class="src">2026T2 Q5 · 3 marks (MSQ)</span><p>True statements about speech data collators?</p><details><summary>Answer</summary>True: seq2seq collator replaces padded label ids with <b>−100</b>; dynamic padding pads only to the batch max; SpeechT5 target spectrogram length is made a multiple of the reduction factor. False: collators resample audio; a Whisper collator computes log-mels during collation (that happens in <code>prepare_dataset</code>).</details></div>
<div class="q"><span class="src">2026T2 Q17 · 3 marks</span><p>Why freeze encoder layers early when fine-tuning on a tiny dataset?</p><details><summary>Answer</summary>To prevent catastrophic forgetting.</details></div>
<div class="q"><span class="src">2026T2 Q18 · 3 marks</span><p>Main disadvantage of a character tokenizer vs BPE for ASR?</p><details><summary>Answer</summary>Longer output sequences.</details></div>
<div class="q"><span class="src">2025T2 Q348 · 5 marks</span><p>Purpose of <code>group_by_length</code>?</p><details><summary>Answer</summary>Batches with similar input lengths → minimal padding → efficiency.</details></div>
<div class="q"><span class="src">2025T1 Q185 · 2 marks</span><p>Why is <code>Wav2Vec2CTCTokenizer</code> used instead of directly using <code>Wav2Vec2Processor</code> for tokenization?</p><details><summary>Answer</summary>Keyed: <b>"Wav2Vec2Processor only works with speech data, not text labels."</b> Read it as the role split: feature extractor/processor = audio, tokenizer = text. (Strictly the modern processor wraps the tokenizer too, and 2025T3 Q209 keys that. See the trap box in Module 1 §5.)</details></div>
<div class="q"><span class="src">2025T2 Q340 · 3 marks</span><p><code>model(torch.randn(16000)).logits</code> on <code>Wav2Vec2ForCTC</code>: the primary issue?</p><details><summary>Answer</summary>The model expects batched input (batch, sequence_length); this is (sequence_length,). Add <code>.unsqueeze(0)</code>.</details></div>
<div class="q"><span class="src">2025T1 Q187 · 2 marks</span><p>End-to-end Wav2Vec2 ASR training workflow?</p><details><summary>Answer</summary>Load dataset → convert speech to numerical arrays → tokenize text labels → train on speech–text pairs. (No spectrograms, no MFCC, no phoneme step.)</details></div>
<div class="q"><span class="src">2025T1 Q190 · 2026T2 Q10</span><p><code>faster_whisper.WhisperModel("large-v2")</code>, <code>model.transcribe(audio, beam_size=3)</code>; and <code>compute_type="int8"</code>?</p><details><summary>Answer</summary>Loads a large pre-trained Whisper; splits audio into segments and returns their text. It does <em>not</em> diarize, and beam search never guarantees 100 % accuracy. <code>int8</code> quantises weights to 8-bit integers: less memory, faster, small accuracy cost.</details></div>
<div class="q"><span class="src">2025T1 Q183 · 2025T2 Q343 · 2026T1 Q7 · numericals</span><p>WER: jiwer on ["hello world", "this is a test"] vs ["hello word", "this test"]; "i like to eat apples and bananas" vs "i like eating apple and banana"; "the quick brown fox jumps over a lazy dog" vs "a quick hungry fox jumps over lazy dog".</p><details><summary>Answer</summary><b>0.50</b> (3/6, corpus); <b>0.57</b> (4/7); <b>0.33</b> (3/9).</details></div>
<div class="box nb">Now run <b>M3_asr_ctc_whisper_wer.ipynb</b>. Do sections 3.1–3.3 slowly (logits → collapse → WER): those are the marks. Sections 3.4–3.5 are the NPPE-2 skeleton; read every line of the two collators and say what each line does.</div>
"""
open("../pages/M3_asr.html","w").write(render("Module 3 · ASR: CTC (Wav2Vec2) and seq2seq (Whisper), WER","DLP Quiz 2 prep · Week 7 · NPPE-2 prerequisite · pairs with M3_asr_ctc_whisper_wer.ipynb", body, toc))
print("ok")
