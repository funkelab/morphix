import ffmpegio
import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import PchipInterpolator
from tqdm import tqdm


def resample_video(
    frames: np.ndarray, rates: dict[int, float]
) -> tuple[np.ndarray, float]:
    num_frames = frames.shape[0]

    # figure out for how long to show each original frame
    durations = compute_frame_durations(num_frames, rates)
    min_duration = np.min(durations)

    # approximate other original frame durations by showing them for the given
    # number of resampled frames
    repeats = np.round(durations / min_duration).astype(np.int32)

    # we set the fps to support the shortest frame duration
    fps = 1.0 / min_duration

    # we don't want the final fps to exceed a certain threshold, so we
    # interpolate over time if that's the case
    bin_size = 1
    max_fps = 50.0
    if fps > max_fps:
        print(f"FPS would be {fps}, limiting it to {max_fps}...")
        fps_correction_factor = max_fps / fps
        bin_size = round(1.0 / fps_correction_factor)
        fps = max_fps
        print(f"-> interpolating sets of {bin_size} frames")

    # resample the original frames in batches
    batch_size = 10
    resampled_frames = []
    print("Resampling frames...")
    for t in tqdm(range(0, num_frames, batch_size)):
        resampled = resample_frames(
            frames[t : t + batch_size], repeats[t : t + batch_size], bin_size
        )
        resampled_frames.append(resampled)
    resampled_frames = np.concatenate(resampled_frames)

    return resampled_frames, fps


def resample_frames(frames, repeats, bin_size=1):
    # print(f"Resampling frames of shape {frames.shape}")

    resampled_frames = np.repeat(frames, repeats, axis=0)
    # print(f"After resampling, shape of frames is {resampled_frames.shape}")

    if bin_size > 1:
        length, height, width, channels = resampled_frames.shape
        num_bins = length // bin_size

        # print(
        #     f"Reshaping into ({num_bins}, {bin_size}, {height}, {width}, {channels})..."
        # )
        resampled_frames = resampled_frames[: num_bins * bin_size].reshape(
            num_bins, bin_size, height, width, channels
        )

        # print("Averaging...")
        resampled_frames = np.mean(resampled_frames, axis=1, dtype=np.float32)
        resampled_frames = resampled_frames.astype(np.uint8)

    return resampled_frames


def interpolate_frames(frames, factor):
    frames = jnp.array(frames)

    # step 1: smooth frames over time with an exponential moving average
    alpha = factor

    def smooth(prev_smoothed, current_frame):
        smoothed = (1.0 - alpha) * prev_smoothed + alpha * current_frame
        smoothed = smoothed.astype(jnp.uint8)
        return smoothed, smoothed

    _, smoothed = jax.lax.scan(smooth, frames[0], frames)

    # step 2: downsample
    skip = round(1.0 / factor)
    return np.array(smoothed[::skip])


def compute_frame_durations(num_frames, rates: dict[int, float]) -> np.ndarray:
    """Given a few key frame rates, compute for how long each frame should be visible.

    Uses PCHIP interpolation between key frame rates for smooth acceleration
    and deceleration.

    Example:
        If rates is `{0: 1.0, 10: 1.0, 20: 25.0, 40: 1.0, 49: 1.0}` and the
        total number of frames is 50, the first and last 10 frames will be
        shown for one second each, and the frames in between will accelerate
        until 25fps and slow down again.
    """
    key_frames = np.array(list(sorted(rates.keys())))
    key_rates = np.array([rates[f] for f in key_frames])

    spline = PchipInterpolator(key_frames, key_rates)
    frames = np.arange(0, num_frames, 1.0)
    rates = spline(frames)

    durations = 1.0 / rates
    return durations


def encode_video(filename, frames, rate):
    ffmpegio.video.write(filename, rate, frames, show_log=True, overwrite=True)


def training_progress_schedule(
    num_lineages: int,
    num_timesteps: int,
    num_frames: int,
    slow_factor: int = 3,
    max_blur: int = 16,
) -> list[list[tuple[int, int, float]]]:
    """Compute what to show in each frame of a video of the training progress.

    The video plays all lineages one after the other, each from the first to
    the last timestep. The first and last lineage are played at normal speed
    (each timestep is shown for `slow_factor` video frames). The lineages in
    between are played faster, such that the video has around `num_frames`
    frames in total. If more than one timestep falls into a video frame, the
    frame is the average of those timesteps (motion blur).

    Args:
        num_lineages:

            The number of lineages.

        num_timesteps:

            The number of timesteps per lineage.

        num_frames:

            The desired length of the video in frames. The video will be
            longer if this can not be reached with `max_blur`, and shorter if
            all lineages can be shown at normal speed in less frames.

        slow_factor:

            For how many video frames to show each timestep of the first and
            last lineage.

        max_blur:

            The maximum number of timesteps to average in a video frame.

    Returns:
        For each video frame a list of `(lineage, timestep, weight)`. The
        weights of a frame sum to one.
    """
    # for how many video frames to show a timestep of each lineage: w is 1 for
    # the first and last lineage and decreases to 0 over the next few lineages
    distance_to_end = np.minimum(np.arange(num_lineages), np.arange(num_lineages)[::-1])
    ramp = min(max(1, round(0.15 * num_lineages)), 4)
    w = np.clip(1.0 - distance_to_end / ramp, 0.0, 1.0) ** 2
    if (1.0 - w).sum() > 0:
        fast = (num_frames / num_timesteps - slow_factor * w.sum()) / (1.0 - w).sum()
        fast = float(np.clip(fast, 1.0 / max_blur, slow_factor))
    else:
        fast = slow_factor
    durations = fast + (slow_factor - fast) * w
    # no blending of consecutive timesteps unless we have to
    durations = np.where(durations >= 1.0, np.round(durations), durations)

    # start and end of each timestep of each lineage in video time
    ends = np.cumsum(np.repeat(durations, num_timesteps))
    starts = ends - np.repeat(durations, num_timesteps)

    schedule = []
    for frame in range(round(ends[-1])):
        first = np.searchsorted(ends, frame, side="right")
        last = min(np.searchsorted(starts, frame + 1, side="left"), len(ends))
        indices = np.arange(first, last)
        overlap = np.minimum(ends[indices], frame + 1) - np.maximum(
            starts[indices], frame
        )
        keep = overlap > 1e-6
        indices, overlap = indices[keep], overlap[keep]
        schedule.append(
            [
                (int(i // num_timesteps), int(i % num_timesteps), float(o))
                for i, o in zip(indices, overlap / overlap.sum(), strict=True)
            ]
        )

    return schedule


class VideoWriter:
    """Encode a video frame by frame, without keeping the frames in memory.

    Args:
        filename:

            The name of the video file to create.

        fps:

            Frames per second.
    """

    def __init__(self, filename: str, fps: float = 30.0):
        self.filename = filename
        self.fps = fps
        self.writer = None

    def write(self, frame: np.ndarray, repeats: int = 1):
        """Add a frame `(height, width, 3 or 4)` to the video."""
        # drop alpha, most codecs need even dimensions
        height, width = frame.shape[0] // 2 * 2, frame.shape[1] // 2 * 2
        frame = np.ascontiguousarray(frame[:height, :width, :3])
        if self.writer is None:
            self.writer = ffmpegio.open(
                self.filename,
                "wv",
                rate_in=self.fps,
                pix_fmt="yuv420p",
                overwrite=True,
            )
        for _ in range(repeats):
            self.writer.write(frame)

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
