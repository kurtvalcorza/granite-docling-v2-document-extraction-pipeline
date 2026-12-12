"""The model card's own way to run the model, to compare the pipeline with."""

import torch


def card_tokens(pipe, image, prompt: str, max_new_tokens: int) -> tuple[bool, list[int], list[int]]:
    """`(fine route, prompt ids, new ids without the end token)`: ask the router, call the processor for that
    route, generate from pixels."""
    model, processor = pipe.model, pipe.processor
    content = [{"type": "image", "image": image}, {"type": "text", "text": prompt}]

    def prepare(fine_route: bool):
        return processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"fine_route": fine_route},
        ).to(model.device)

    with torch.no_grad():
        inputs, fine = prepare(False), False
        if model.model.density_router is not None:
            fine = bool(
                model.model.predict_fine_route(inputs["pixel_values"], inputs["pixel_attention_mask"])[0]
            )
        if fine:
            inputs = prepare(True)
        output = model.generate(**inputs, fine_route=fine, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_ids = inputs["input_ids"][0].tolist()
    new = output[0, len(prompt_ids) :].tolist()
    eos = processor.tokenizer.eos_token_id
    return fine, prompt_ids, new[: new.index(eos)] if eos in new else new
