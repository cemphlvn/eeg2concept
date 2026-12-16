"""Cut the raw THINGS-EEG2 recordings into responses."""

import numpy as np

from . import config

SAMPLING_RATE = 1000
MICROVOLTS_PER_VOLT = 1e6


def load_session(participant, session):
    """Load the raw training recording of one session."""
    folder = config.DATA / "raw" / f"sub-{participant:02d}" / f"ses-{session:02d}"
    return np.load(folder / "raw_eeg_training.npy", allow_pickle=True).item()


def cut_session(recording):
    """Return the image index and the response (channels, moments) of each presentation."""
    if recording["sfreq"] != SAMPLING_RATE or recording["ch_names"][-1] != "stim":
        raise ValueError("The recording must have 1000 Hz and a stimulus channel at the end.")
    signal = recording["raw_eeg_data"]
    onsets = np.flatnonzero(signal[-1])
    codes = signal[-1][onsets].astype(int)
    start, stop = config.WINDOW_MS
    images, responses = [], []
    for onset, code in zip(onsets, codes, strict=True):
        inside = onset >= config.BASELINE_MS and onset + 800 <= signal.shape[1]
        if code > config.N_IMAGES or not inside:
            continue
        epoch = signal[:-1, onset - config.BASELINE_MS : onset + stop] * MICROVOLTS_PER_VOLT
        epoch = epoch - epoch[:, : config.BASELINE_MS].mean(axis=1, keepdims=True)
        epoch = epoch[:, config.BASELINE_MS + start :]
        responses.append(epoch.reshape(len(epoch), -1, config.STEP_MS).mean(axis=2))
        images.append(code - 1)
    return np.array(images), np.array(responses, dtype=np.float32)


def collect_presentations(sessions):
    """Sort the responses into an array (images, presentations, channels, moments)."""
    output, seen = None, np.zeros(config.N_IMAGES, dtype=int)
    for images, responses in sessions:
        if output is None:
            shape = (config.N_IMAGES, config.N_PRESENTATIONS, *responses.shape[1:])
            output = np.zeros(shape, dtype=np.float32)
        for image, response in zip(images, responses, strict=True):
            if seen[image] < config.N_PRESENTATIONS:
                output[image, seen[image]] = response
            seen[image] += 1
    if seen.min() < config.N_PRESENTATIONS:
        raise ValueError("Some images have too few presentations.")
    return output


def standardize(responses, channel_names, noisy_channels=()):
    """Remove the mean response, divide each channel by its spread and silence noisy channels."""
    responses = responses - responses.mean(axis=(0, 1), keepdims=True)
    responses /= responses.std(axis=(0, 1, 3), keepdims=True)
    for name in noisy_channels:
        responses[:, :, channel_names.index(name)] = 0
    return responses


def load_participant(participant):
    """Return the standardized responses and the channel names of one participant."""
    sessions, names = [], None
    for session in config.SESSIONS:
        recording = load_session(participant, session)
        names = list(recording["ch_names"])[:-1]
        sessions.append(cut_session(recording))
    responses = collect_presentations(sessions)
    return standardize(responses, names, config.NOISY_CHANNELS.get(participant, ())), names
