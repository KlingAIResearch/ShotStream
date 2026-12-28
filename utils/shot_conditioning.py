"""ShotStream conditioning rules. Shot indices are zero-based, oldest first."""


def history_frame_counts(budget: int, num_history: int) -> list:
    """Divide the budget evenly and give the full remainder to the newest shot."""
    if budget <= 0 or num_history <= 0:
        raise ValueError("A positive frame budget and at least one history shot are required")
    base, remainder = divmod(budget, num_history)
    return [base] * (num_history - 1) + [base + remainder]


def training_conditioning(
    global_caption, local_captions, *, target_shot, history_flags,
    target_frames, multi_caption, drop_history,
):
    """Return text prompts and per-latent RoPE flags for a single video.

    With no visible history, use the same single-prompt attention branch as
    first-shot inference. Keep the 0/1 RoPE offset between placeholders and
    targets. A RoPE value of 1 then never indexes a second caption.
    """
    if not 0 <= target_shot < len(local_captions):
        raise ValueError(f"Missing caption for shot {target_shot}")
    if target_frames <= 0:
        raise ValueError("The target must have at least one latent frame")

    no_history = target_shot == 0 or drop_history
    if no_history or not multi_caption:
        prompts = [global_caption + local_captions[target_shot]]
    else:
        prompts = [global_caption + text for text in local_captions[:target_shot + 1]]

    if no_history:
        context_flags = [0] * len(history_flags)
        target_flag = 1
    else:
        if any(index < 0 or index >= target_shot for index in history_flags):
            raise ValueError("History flags must refer to earlier shots")
        context_flags = list(history_flags)
        target_flag = target_shot

    return prompts, context_flags + [target_flag] * target_frames
