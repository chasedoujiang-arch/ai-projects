"""Portable excerpt of the frame processing loop. Callbacks own the decoder and worker."""
from collections import deque


def process_frames(frames, submit, clip_id, expected_count, limit=4):
    """Consume frames in order while keeping at most 'limit' futures in flight."""
    if type(limit) is not int or not 1 <= limit <= 8 or expected_count <= 0:
        raise ValueError("Invalid frame count or in-flight limit")
    pending = deque()
    acknowledged = peak = 0

    def receive():
        nonlocal acknowledged
        index, future = pending.popleft()
        reply = future.result(timeout=20)
        if (reply.get("clip_id") != clip_id or
                reply.get("processed_frames") != index + 1):
            raise ValueError("Frame acknowledgement mismatch")
        acknowledged += 1

    iterator = iter(frames)
    while True:
        if len(pending) == limit:
            receive()
        try:
            frame = next(iterator)
        except StopIteration:
            break
        index = acknowledged + len(pending)
        if index >= expected_count:
            raise ValueError("Unexpected extra frame")
        pending.append((index, submit(frame)))
        peak = max(peak, len(pending))
    while pending:
        receive()
    if acknowledged != expected_count:
        raise ValueError("Incomplete video")
    return acknowledged, peak
