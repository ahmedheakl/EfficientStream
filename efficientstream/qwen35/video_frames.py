"""The streaming loop's frame reader: a video as seconds of frames at a fixed rate, decoded by PyAV."""
import math


def seconds(video, fps, start=0.0):
    """(second, frames, times) for each second of the video at `fps`: the first frame of each 1/fps slot as a PIL image,
    and its time. From `start` on (seeked to), timed from it. Decoding is threaded and only the kept frames are
    converted to RGB."""
    import av
    c = av.open(video)
    s = c.streams.video[0]; s.thread_type = "AUTO"
    t0 = (float(s.start_time * s.time_base) if s.start_time is not None else 0.0) + start
    if start:
        c.seek(int((t0 - 1) / s.time_base), stream=s)
    cur, frames, times, last = 0, [], [], -1
    for fr in c.decode(s):
        if fr.pts is None:
            continue
        t = float(fr.pts * s.time_base) - t0
        if t < 0:
            continue
        slot = math.floor(t * fps + 1e-7)
        if slot <= last:
            continue
        last = slot
        if math.floor(t + 1e-7) > cur and frames:
            yield cur, frames, times
            frames, times = [], []
        cur = math.floor(t + 1e-7)
        frames.append(fr.to_image()); times.append(t)
    c.close()
    if frames:
        yield cur, frames, times
