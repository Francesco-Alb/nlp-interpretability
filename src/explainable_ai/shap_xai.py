import re
import numpy as np
import torch
import transformers
import shap
from pathlib import Path


def build_explainer(
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizerBase,
    device: str | torch.device,
    padding: bool | str = True,
    max_length: int = 500,
    truncation: bool | str = True,
    output_type: str = "logits",
    output_names: list[str] | None = None,
) -> shap.Explainer:
    """
    Build a SHAP text explainer for a Hugging Face sequence-classification model.

    The explainer uses a text masker to perturb input text and a prediction
    function that returns either the model's raw class logits or softmax
    probabilities. SHAP then estimates each token's contribution to the
    selected model outputs.

    Note:
        Passing the tokenizer directly to shap.Explainer() would also work:
        SHAP automatically constructs a text masker from it. Here, the masker
        is instantiated explicitly to make this step of the explanation
        pipeline visible.

    Args:
        model:
            The sequence-classification model to explain.
        tokenizer:
            The tokenizer associated with the model. Used both to encode
            perturbed texts and to construct the SHAP text masker.
        device:
            Device on which to run inference (e.g. "cuda" or "cpu").
        padding:
            Padding strategy passed to the tokenizer.
        max_length:
            Maximum sequence length passed to the tokenizer.
        truncation:
            Whether to truncate sequences exceeding max_length.
        output_type:
            Quantity returned to SHAP. "logits" returns raw model outputs;
            "probabilities" applies softmax over the class dimension.
        output_names:
            Optional names for the model outputs, typically the class labels.
            If omitted, SHAP uses its default output names.

    Returns:
        A SHAP explainer configured with a text masker and the specified
        prediction function.

    Raises:
        ValueError:
            If output_type is neither "logits" nor "probabilities".
    """
    if output_type not in {"logits", "probabilities"}:
        raise ValueError(
            "output_type must be either 'logits' or 'probabilities'."
        )

    model.to(device)
    model.eval()

    def predict(texts: list[str] | np.ndarray) -> np.ndarray:
        inputs = tokenizer(
            list(texts),
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits

            if output_type == "probabilities":
                outputs = torch.softmax(logits, dim=-1)
            else:
                outputs = logits

        return outputs.cpu().numpy()

    masker = shap.maskers.Text(tokenizer)

    return shap.Explainer(
        predict,
        masker,
        output_names=output_names,
    )



def save_shap_text_plot(
    shap_values: shap.Explanation,
    filename: str | Path = Path("shap_text_plot.html"),
    sample_index: int | str | None = 0,
    class_id: int | None = None,
    max_safe_samples: int = 10
) -> None:
    """
    Save a SHAP text plot to an HTML file.

    Args:
        shap_values: The SHAP Explanation object.
        filename: Path to save the HTML output.
        sample_index: Index of the sample to plot (e.g. 0, 1, -1 for last).
                    * Set to 'all' or None to plot all samples in shap_values. Default is 0.
                    * max_safe_samples is set to 10 to avoid generating large files by accident.
        class_id: The class ID to isolate. If None, plots all classes for the sample(s).

    Examples:
        Plot one sample for all classes:
            save_shap_text_plot(
                shap_values,
                f"evals/images/xai/one_sample_all_classes_{model_type}.html",
                sample_index=3,
            )

        Plot all samples for all classes (up to max_safe_samples):
            save_shap_text_plot(
                shap_values,
                "evals/images/xai/all_samples_all_classes.html",
                sample_index="all",
            )

        Plot one sample for a single class:
            save_shap_text_plot(
                shap_values,
                "evals/images/xai/one_sample_one_class.html",
                sample_index=5,
                class_id=5,
            )
    """

    filename = Path(filename)

    # Select samples
    is_all_samples = (
        sample_index is None
        or (isinstance(sample_index, str) and sample_index.lower() == "all")
    )

    if is_all_samples:
        num_samples = len(shap_values)

        if num_samples > max_safe_samples:
            raise ValueError(
                f"Cannot plot all {num_samples} samples at once "
                f"(limit is {max_safe_samples}). "
                "Specify a sample_index to avoid generating excessively large HTML files."
            )
        
        explanation = shap_values

    else:
        if isinstance(sample_index, bool) or not isinstance(sample_index, int):
            raise TypeError(
                "`sample_index` must be an integer, 'all', or None."
            )
        
        explanation = shap_values[int(sample_index)]

    # Select class, if requested
    if class_id is not None:
        explanation = explanation[..., class_id]

    # Generate HTML
    raw_html = shap.plots.text(explanation, display=False)

    # Clean NumPy scalar representations if required by the SHAP output
    cleaned_html = re.sub(
        r"np\.float\d+\(([^)]+)\)", 
        r"\1", 
        raw_html
    )

    # Explicitly bundle the required SHAP JavaScript headers
    final_html = (
        f"<!DOCTYPE html>"
        f"<html>"
        f"<head>{shap.getjs()}</head>"
        f"<body>{cleaned_html}</body>"
        f"</html>"
    )

    # Create output directory and save
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(final_html, encoding="utf-8")