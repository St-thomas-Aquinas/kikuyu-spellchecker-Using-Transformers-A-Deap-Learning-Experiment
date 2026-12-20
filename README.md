# Kikuyu Spellchecker Using a Hybrid Transformer Language Model

**Authors:** Maxwell Kuria and Ann Githuma  
**Research affiliation:** Linda Advanced Research Lab (LARL)

A corpus-based spelling assistant for Kikuyu. The system combines a Kikuyu word-frequency resource, character-level candidate generation and a custom Transformer language model to suggest possible corrections in sentence context. It also identifies optional orthographic preferences involving Kikuyu diacritics.

> **Important:** This tool is designed to support human proofreading. It does not automatically rewrite text, and its suggestions should be reviewed by a fluent Kikuyu speaker. A word that is absent from the training vocabulary is not necessarily misspelled.

## Project links

- **Live demo:** [Try the Kikuyu Spellchecker on Hugging Face](https://huggingface.co/spaces/ST-THOMAS-OF-AQUINAS/kikuyu_spellchecker_transformer_a_deep_learning_experiment)
- **Source code and project materials:** [GitHub repository](https://github.com/St-thomas-Aquinas/kikuyu-spellchecker-Using-Transformers-A-Deap-Learning-Experiment)
- **Kaggle notebook:** [Kikuyu Spellchecker Using Transformer](https://www.kaggle.com/code/maxwellkuria/kikuyu-spellchecker-using-transformer/edit)

---

## 1. Why this project was developed

The project began with a practical problem. While preparing parish announcements and other church communications, I noticed how difficult it could be to proofread written Kikuyu consistently. I am a Kikuyu speaker, but writing formal Kikuyu announcements accurately is not always straightforward. Existing digital writing tools provide limited support for the language, so spelling mistakes and inconsistent orthography can easily pass unnoticed.

This experience raised a broader question: could a computer learn common Kikuyu word forms from existing written material and use that knowledge to help people proofread?

The project was developed to explore that question. Instead of depending mainly on manually written spelling rules, it learns from a collection of Kikuyu texts. It combines a vocabulary built from the corpus with a Transformer language model that evaluates possible corrections in the context of a sentence.

The work also addresses a wider problem in natural language processing. Many NLP tools are designed for languages with large digital datasets and established language resources. Kikuyu, like many African languages, has fewer publicly available computational resources. Developing a spellchecker is one practical step towards improving its representation in language technology.

The aim is not to replace language experts or decide what is linguistically correct in every situation. It is to provide a useful first-pass proofreading tool and a foundation for further Kikuyu NLP research.

## 2. Dataset

### Sources

The research corpus was assembled from several sources of Kikuyu text, including:

- Kikuyu parish announcements and bulletins;
- a monthly Kikuyu publication produced by the Catholic Diocese of Murang'a;
- a synthetic Kikuyu banking dataset;
- Kikuyu Bible text; and
- other digitized Kikuyu material used during corpus preparation.

The parish and diocesan publications were particularly useful because they contain practical, contemporary written Kikuyu, including administrative language and everyday announcements.

### Reported corpus statistics

The research document reports the following corpus statistics:

| Measure | Reported value |
|---|---:|
| Raw text size | 7,981,930 characters |
| Sentences | 97,489 |
| Training sentences | 87,740 |
| Validation sentences | 9,749 |
| Word occurrences in training corpus | 1,091,170 |
| Unique word forms | 81,094 |
| Occurrences of `ũ` | 278,477 |
| Occurrences of `ĩ` | 382,542 |
| Orthographic comparison groups | 73,165 |

The notebook performs sentence segmentation and a reproducible 90/10 training-validation split using random seed `42`. Exact counts can differ if the input corpus or preprocessing changes. The figures above are the statistics reported in the accompanying research document.

### Data preparation

The text is read as UTF-8 and normalized using Unicode NFC. NFC normalization composes equivalent Unicode character sequences, but it does not remove Kikuyu diacritics.

This distinction matters. Characters such as `ũ` and `ĩ` are meaningful in Kikuyu orthography. The project therefore preserves them instead of converting all text to plain ASCII.

The notebook then:

1. separates the corpus into approximate sentences using punctuation and line breaks;
2. shuffles the sentences reproducibly using a fixed random seed;
3. divides the sentences into training and validation sets;
4. builds a word-frequency dictionary from the training sentences; and
5. creates an orthographic comparison index for retrieving possible marked and unmarked variants.

The sentence segmentation is approximate and is not a full linguistic sentence parser.

### Privacy and access

The original source publications and corpus text are not included in the model deployment bundle. Some source material may be subject to copyright, institutional restrictions or permission requirements. Please do not redistribute the original corpus or source documents unless you have the necessary authorization.

The exported inference resources contain the trained model, tokenizer, vocabulary and word-frequency information rather than the original magazine text.

## 3. How the spellchecker works

The system uses three main sources of evidence to rank possible corrections:

1. **Spelling similarity:** how closely the candidate resembles the input word.
2. **Word frequency:** how often the candidate appears in the training corpus.
3. **Sentence context:** how the Transformer scores the sentence after the candidate is substituted.

The processing pipeline is:

```text
Kikuyu text
    |
    v
Unicode NFC normalization
    |
    v
Sentence and word segmentation
    |
    v
Vocabulary lookup
    |
    +---- Recognized word
    |        |
    |        +---- Optional diacritic preference
    |
    +---- Unrecognized word
             |
             v
      Similar-word retrieval
             |
             v
      Edit-distance filtering
             |
             v
      Transformer context scoring
             |
             v
      Hybrid candidate ranking
             |
             v
      Ranked suggestions for human review
```

### 3.1 Vocabulary and orthographic index

A frequency dictionary is built from the training portion of the corpus. It is used to recognize word forms and provide frequency evidence during ranking.

A separate orthographic index folds `ũ` to `u` and `ĩ` to `i` for candidate retrieval. The original written forms are retained in the index. This makes it possible to retrieve possible marked and unmarked variants without deleting the diacritics from the actual text.

The index is a retrieval aid, not a claim that every pair of words sharing the same folded form has the same meaning. Optional diacritic suggestions should therefore be reviewed rather than applied automatically.

### 3.2 Candidate generation

For an unrecognized word, the system uses RapidFuzz to retrieve lexically similar forms. It applies a character-similarity threshold and a conservative Levenshtein edit-distance limit:

- maximum edit distance of 1 for comparison keys up to 5 characters;
- maximum edit distance of 2 for longer comparison keys;
- words shorter than 4 characters are not sent through this candidate-generation process.

The short-word restriction helps reduce ambiguous suggestions, but it also means that some errors in short words may not receive candidates.

### 3.3 Transformer language model

The project implements a causal Transformer language model in PyTorch. It learns to predict the next token from the tokens that precede it.

The model uses:

| Parameter | Configuration |
|---|---:|
| Reported model parameters | 8,754,650 |
| Tokenizer | Byte-Level Byte Pair Encoding (BPE) |
| Tokenizer vocabulary | 8,000 |
| Embedding dimension | 270 |
| Attention heads | 5 |
| Transformer layers | 5 |
| Feed-forward dimension | 1,080 |
| Maximum sequence length | 128 tokens |
| Dropout | 0.2 |
| Training objective | Next-token prediction |
| Optimizer | AdamW |
| Training epochs in research setup | 200 |

The model uses token embeddings and positional embeddings, causal self-attention, feed-forward layers, layer normalization and an output projection over the tokenizer vocabulary. The causal mask prevents the model from attending to future tokens when predicting the next token.

Byte-Level BPE is used to represent text as subword units. This helps the tokenizer handle Unicode text, including Kikuyu characters, without requiring every complete word to be present in its vocabulary.

The notebook uses a GPU when one is available and falls back to CPU otherwise. Training can be time-consuming, so a compatible saved checkpoint should be used when available.

### 3.4 Contextual scoring

The Transformer calculates the average next-token cross-entropy loss for a sentence. A lower loss means that the sentence is more compatible with patterns learned by the language model.

For an original sentence \(S\) and a sentence \(S_c\) containing a proposed candidate \(c\), contextual improvement is calculated as:

\[
I(c)=\frac{L(S)-L(S_c)}{\max(L(S),\epsilon)}\times100
\]

where:

- \(L(S)\) is the original sentence loss;
- \(L(S_c)\) is the loss after replacing the target word with candidate \(c\);
- \(\epsilon\) prevents division by zero.

A positive improvement means that the Transformer assigns a lower loss to the sentence containing the candidate. It does not prove that the candidate is linguistically correct.

### 3.5 Hybrid ranking

The selected ranking configuration is:

\[
R(c)=0.40S(c)+0.10F(c)+0.50C(c)
\]

where:

- \(S(c)\) is normalized spelling similarity;
- \(F(c)\) is normalized log word frequency;
- \(C(c)\) is the scaled contextual-improvement score.

The weights are manually configured heuristic values, not learned probabilities. The contextual score is clipped to the range 0–1 and scaled using a 20% improvement reference. The minimum contextual improvement threshold is **1.0%**: candidates that do not reduce sentence loss by at least 1% are excluded from the returned suggestions.

The 40:10:50 configuration gives spelling similarity a substantial role, keeps frequency as supporting evidence, and gives sentence context the greatest influence. In the small weight experiment, this configuration achieved 75% top-1 and 75% top-3 accuracy on the eight words for which suggestions were returned. It is a provisional setting, not a proven optimum.

## 4. Experimental results

### 4.1 Synthetic benchmark

The research evaluated the system on 1,000 sentences sampled from the held-out validation data. One target word of at least four characters was selected from each sentence and corrupted using a character insertion, deletion, substitution or transposition. The original word was retained as the reference correction.

The hybrid system was compared with a dictionary-and-edit-distance lookup baseline and a Transformer contextual-ranking baseline.

| System | Test cases | Correct | Wrong | Missed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lookup baseline | 1,000 | 561 | 368 | 71 | 60.39% | 56.10% | 58.16% |
| Transformer | 1,000 | 688 | 241 | 71 | 74.06% | 68.80% | 71.33% |
| Hybrid system | 1,000 | 682 | 230 | 88 | 74.78% | 68.20% | 71.34% |

The hybrid system achieved an F1-score of 71.34%, compared with 58.16% for the lookup baseline. It also recorded the highest precision among the three systems. The Transformer baseline had slightly higher recall.

These results apply to the synthetic benchmark and its error-generation method. They should not be interpreted as guaranteed performance on every type of naturally occurring Kikuyu spelling error.

### 4.2 Context-threshold experiment

The contextual-improvement threshold controls how much the sentence loss must decrease before a candidate can be returned.

| Minimum improvement | Correct | Wrong | Missed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.00% | 681 | 236 | 83 | 74.26% | 68.10% | 71.05% |
| 1.00% | 682 | 230 | 88 | 74.78% | 68.20% | 71.34% |
| 2.00% | 679 | 224 | 97 | 75.19% | 67.90% | 71.36% |
| 3.00% | 668 | 225 | 107 | 74.80% | 66.80% | 70.58% |

A 1.0% threshold was selected as a practical balance between precision and recall. The 2.0% threshold had a marginally higher F1-score in this table, but the 1.0% threshold retained more correct detections.

### 4.3 Real-world document test

The research also reports a test on a 7,901-word parish announcement document. The system produced 2,105 suggestions:

- **360 possible spelling corrections**;
- **1,745 optional orthographic preferences**, mainly involving marked diacritic forms; and
- **585 unrecognized words** flagged for manual review.

The 2,105 suggestions are not all spelling-error corrections. The optional orthographic preferences are kept separate because an unmarked form may still be recognized by the vocabulary.

## 5. Running the project

The easiest way to run the full notebook is through Kaggle, where the project was developed and trained.

### Option A — Run on Kaggle

1. Open the [Kaggle notebook](https://www.kaggle.com/code/maxwellkuria/kikuyu-spellchecker-using-transformer/edit).
2. Sign in to Kaggle.
3. Open the notebook and create your own editable copy if needed.
4. Attach the Kikuyu corpus dataset as a notebook input. The notebook currently expects the corpus at:

   ```text
   /kaggle/input/datasets/maxwellkuria/kikuyu-language-corpus/kikuyu_New.txt
   ```

   If your dataset is mounted at a different location, update `CORPUS_PATH` in the configuration cell.
5. In notebook settings, select a GPU accelerator if available.
6. Run the notebook from the first cell to the last.

The notebook installs the additional packages it needs, loads and preprocesses the corpus, builds the vocabulary and tokenizer, and then loads a compatible saved model if one exists. If no compatible checkpoint is available, the training section trains a new model.

**Training note:** the notebook's training configuration uses 200 epochs and 300 steps per epoch. Training from scratch can take time and requires sufficient memory. Do not force retraining if you already have the matching trained checkpoint and tokenizer.

### Option B — Run in another Python environment

The notebook is configured around Kaggle paths. To use it elsewhere, first download or clone the repository and obtain the corpus separately, subject to the relevant permissions.

Install the main dependencies:

```bash
pip install torch numpy pandas rapidfuzz tokenizers scikit-learn
```

Then:

1. Open the notebook in Jupyter or Google Colab.
2. Update `CORPUS_PATH` to point to your local UTF-8 corpus file.
3. Update the output paths so they point to a writable directory in your environment.
4. Run the notebook cells in order.
5. Use a GPU if available, especially if training the Transformer from scratch.

The exact PyTorch installation command may depend on your operating system and CUDA version. Use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) if you need a CUDA-specific installation.

### Running the spellchecker on your own text

After the model, tokenizer and vocabulary have been loaded, pass a Kikuyu passage to the checker:

```python
text_to_check = """
Mũndũ ũrĩa mwega nĩakaũhonokia.
"""

report = check_kikuyu_spelling(
    text_to_check,
    top_n=3,
    min_improvement=1.0,
    include_orthographic_preferences=True
)

print("Total words:", report["total_words"])
print("Recognized words:", report["recognized_words"])
print("Unrecognized words:", len(report["unrecognized_words"]))
print("Suggestions:", report["total_suggestions"])
```

The returned report contains the original text, unrecognized words and suggestions. Possible spelling corrections include candidate ranking information such as similarity, corpus frequency, contextual improvement and the combined score. Optional orthographic preferences are labelled separately.

The notebook also includes an interactive cell where you can enter words or sentences and type `EXIT` to stop.

### Exported inference files

The notebook includes an export step that saves a deployment bundle containing:

| File | Purpose |
|---|---|
| `kikuyu_model.pt` | Transformer weights and architecture settings |
| `tokenizer.json` | The exact Byte-Level BPE tokenizer |
| `kikuyu_frequency_dictionary.csv` | Word forms and training-corpus frequencies |
| `vocabulary.json` | Recognized word forms |
| `spellchecker_config.json` | Model and spellchecker configuration |

Keep the model checkpoint and tokenizer together. A different tokenizer can assign different token IDs, making it incompatible with the saved model.

The original corpus is not part of this export.

## 6. Limitations

The current system has several limitations:

- **Corpus coverage:** names, rare words, dialect forms and new vocabulary may be absent from the training dictionary.
- **Morphology:** Kikuyu has complex word formation. A candidate may resemble a valid root without matching the intended inflected form.
- **Short words:** words shorter than four characters are excluded from the main edit-distance candidate-generation process to reduce ambiguous suggestions.
- **Domain bias:** the corpus contains substantial religious and administrative material. Informal, technical or modern digital Kikuyu may be less well represented.
- **Context limitations:** the Transformer learns patterns from its training corpus. It does not independently verify meaning, grammar or facts.
- **Synthetic evaluation:** character errors generated programmatically do not cover every type of mistake made by writers.
- **Orthographic variants:** folding diacritics for candidate retrieval can group forms that are not linguistically equivalent. Optional preferences need human review.

Future work includes expanding the corpus across more domains, developing Kikuyu morphological resources, and evaluating the system on a larger manually verified dataset containing naturally occurring errors.

## 7. Research paper

**Development of a Corpus-Based Kikuyu Spellchecker Using a Hybrid Transformer Language Model**  
**Authors:** Maxwell Kuria and Ann Githuma  
**Affiliation:** Linda Advanced Research Lab (LARL)

The research describes the motivation, corpus, preprocessing pipeline, Transformer architecture, hybrid ranking method, benchmark evaluation, real-world document test and future work.

### Selected background references

1. Amol et al., [State of NLP in Kenya: A Survey](https://arxiv.org/abs/2410.09948), 2024.
2. Jayanthi, Pruthi and Neubig, [NeuSpell: A Neural Spelling Correction Toolkit](https://aclanthology.org/2020.emnlp-demos.21/), EMNLP 2020.
3. Li, Liu and Huang, [Context-aware Stand-alone Neural Spelling Correction](https://aclanthology.org/2020.findings-emnlp.37/), Findings of EMNLP 2020.
4. Pakray, Gelbukh and Bandyopadhyay, [Natural language processing applications for low-resource languages](https://doi.org/10.1017/nlp.2024.33), *Natural Language Processing*, 2025.
5. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
6. Sennrich, Haddow and Birch, [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/), ACL 2016.
7. Wang et al., [Neural Machine Translation with Byte-Level Subwords](https://arxiv.org/abs/1909.03341), 2019.

## 8. Acknowledgements

This project grew out of a practical need to improve written Kikuyu communication and developed into an exploration of language technology for an under-resourced African language. We acknowledge the value of the written materials and language resources that made this research possible. The use and redistribution of source materials remain subject to their respective permissions.

## 9. Citation

If you use or discuss this project, please cite the research as:

```text
Maxwell Kuria and Ann Githuma.
"Development of a Corpus-Based Kikuyu Spellchecker Using a Hybrid
Transformer Language Model."
Linda Advanced Research Lab (LARL).
```

Please check the repository for the current project licence and reuse conditions before redistributing code or model files. No licence for the source corpus is implied by the availability of this notebook or demo.
