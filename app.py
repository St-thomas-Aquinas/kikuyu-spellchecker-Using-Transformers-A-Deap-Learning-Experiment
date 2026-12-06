# Import spaces before importing spellchecker/PyTorch. ZeroGPU needs to
# install its CUDA interception before torch is initialized.
import spaces
import gradio as gr
import torch

from spellchecker import KikuyuSpellchecker

# Load the small trained model once and place it on the ZeroGPU device.
checker = KikuyuSpellchecker(model_dir="model", device="cuda")


@spaces.GPU(duration=60)
def check_kikuyu_text(text):
    """This decorated function is registered directly with Gradio."""
    if not text or not text.strip():
        return "Please enter some Kikuyu text first.", []

    try:
        report = checker.check_text(text)
    except Exception as exc:
        return f"**The checker encountered an error:** `{type(exc).__name__}: {exc}`", []

    summary = (
        f"### Results\n"
        f"- Words examined: **{report['total_words']}**\n"
        f"- Recognized words: **{report['recognized_words']}**\n"
        f"- Possible corrections: **{report['total_suggestions']}**\n"
        f"- Unrecognized word forms: **{len(report['unrecognized_words'])}**\n\n"
        "An unrecognized word is not automatically incorrect. "
        "Review every suggestion before changing your text."
    )

    rows = []
    for item in report["suggestions"]:
        rows.append([
            item["sentence_number"],
            item["original"],
            item["suggestion"],
            f"{item['similarity']:.1f}%",
            f"{item['context_improvement_percent']:.2f}%",
            item["original_sentence"],
            item["corrected_sentence"],
        ])

    if not rows:
        summary += "\n\nNo context-supported spelling suggestions were found."

    return summary, rows


with gr.Blocks(title="Kikuyu Spellchecker") as demo:
    gr.Markdown(
        "# Kikuyu Spellchecker\n"
        "Check Kikuyu text and review possible spelling corrections. "
        "The checker preserves your original text and does not rewrite it automatically."
    )

    text_input = gr.Textbox(
        label="Kikuyu text",
        placeholder="Andika kana ũhũthĩre ũhoro wa Gikũyũ haha...",
        lines=8,
    )
    check_button = gr.Button("Check spelling", variant="primary")
    summary_output = gr.Markdown()
    suggestions_output = gr.Dataframe(
        headers=[
            "Sentence", "Original", "Suggestion", "Similarity",
            "Context improvement", "Original sentence", "Suggested sentence"
        ],
        datatype=["number", "str", "str", "str", "str", "str", "str"],
        label="Review suggestions",
        interactive=False,
        wrap=True,
    )

    # Important: the exact function passed to click() has @spaces.GPU.
    check_button.click(
        fn=check_kikuyu_text,
        inputs=text_input,
        outputs=[summary_output, suggestions_output],
    )

    gr.Markdown(
        "---\n"
        "**Important:** This is an experimental Kikuyu spelling assistant. "
        "Rare or unfamiliar words may be valid. Suggestions require human review."
    )

if __name__ == "__main__":
    demo.launch()
