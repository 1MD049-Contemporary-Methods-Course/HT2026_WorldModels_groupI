"""Run Cosmos inference and save the scene description its prompt upsampler writes.

With "prompt_upsampling": true, Cosmos first has its own vision-language model look at
the input frame and rewrite the short prompt into a detailed description, then generates
from that description. Cosmos uses the text but never saves it; this wrapper saves it.

Usage: same arguments as `python -m cosmos_framework.scripts.inference`. Set
COSMOS_DESCRIPTION_PATH to the JSON file the description should be written to.
"""

import json
import os
import sys
from pathlib import Path

# Run from the Cosmos repository, as `python -m` would.
sys.path.insert(0, os.getcwd())

# Importing the script runs Cosmos's own process setup first.
from cosmos_framework.scripts import inference  # noqa: E402

_run_inference = inference.inference


def _record_descriptions(upsample_captions):
    """Wrap the real upsampler so it also writes its input and output prompts to disk."""

    def wrapper(self, captions, *args, **kwargs):
        # Cosmos parses the reply strictly and fails on anything around the JSON.
        self.generate_reasoner_text = _json_only(self.generate_reasoner_text)
        try:
            described = upsample_captions(self, captions, *args, **kwargs)
        finally:
            del self.generate_reasoner_text
        _save(captions, described)
        return described

    return wrapper


def _json_only(generate_reasoner_text):
    """Print each raw upsampler reply and keep only the JSON object inside it."""

    def wrapper(*args, **kwargs):
        replies = generate_reasoner_text(*args, **kwargs)
        return [_extract_json(reply) for reply in replies]

    return wrapper


def _extract_json(reply):
    """Return the first JSON object in the reply, as compact JSON text."""
    print(f"Raw prompt-upsampler reply:\n{reply}\n--- end of reply", file=sys.stderr, flush=True)
    decoder = json.JSONDecoder()
    start = reply.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(reply, start)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(obj, dict):
                return json.dumps(obj, ensure_ascii=False)
        start = reply.find("{", start + 1)
    raise RuntimeError(
        "The Cosmos prompt upsampler did not reply with a JSON description "
        f"(empty, cut off, or plain text). Reply was: {reply!r}"
    )


def _save(captions, described):
    """Write each prompt with the description Cosmos made from it."""
    target = os.environ.get("COSMOS_DESCRIPTION_PATH")
    if target:
        records = []
        for original, text in zip(captions, described):
            try:
                description = json.loads(text)
            except json.JSONDecodeError:
                description = text
            records.append({"prompt": original, "description": description})
        Path(target).write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_vision_tower_first(infer_tasks):
    """Load Cosmos3-Edge's vision tower before Cosmos checks that it exists.

    Edge builds its vision tower lazily, on the first image prompt, but Cosmos decides
    whether image-to-video prompt upsampling is possible earlier, by checking for the
    tower, and so refuses with "requires the reasoner LM to have a visual tower".
    Loading it up front (from the checkpoint's vision_encoder/, offline) lets that
    check pass; Edge would have loaded the same tower a moment later anyway.
    """

    def wrapper(data_batch, sample_args_list, model, *args, **kwargs):
        language_model = getattr(getattr(model, "net", None), "language_model", None)
        ensure_vision_tower = getattr(language_model, "_ensure_vision_tower", None)
        if ensure_vision_tower is not None:
            ensure_vision_tower()
        return infer_tasks(data_batch, sample_args_list, model, *args, **kwargs)

    return wrapper


def _inference_with_descriptions(args):
    """Patch Cosmos when inference starts: importing the model needs CUDA libraries."""
    from cosmos_framework.inference import inference as omni_inference
    from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel

    OmniMoTModel.upsample_captions = _record_descriptions(OmniMoTModel.upsample_captions)
    omni_inference._infer_native_prompt_upsampling_tasks = _load_vision_tower_first(
        omni_inference._infer_native_prompt_upsampling_tasks
    )
    _run_inference(args)


inference.inference = _inference_with_descriptions

if __name__ == "__main__":
    inference.main()
