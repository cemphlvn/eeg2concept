"""Prepare the dataset: raw recordings to 368 features for each participant and image."""

import numpy as np
import pandas as pd

from eeg2concept import config, corrca, dataset, recordings


def learn_channel_weights(train_images):
    """Learn the channel mixtures that repeat within the training participants."""
    between = within = 0.0
    for participant in config.TRAIN_PARTICIPANTS:
        responses, _ = recordings.load_participant(participant)
        halves = responses[train_images, :2].mean(axis=1), responses[train_images, 2:].mean(axis=1)
        samples = [
            half.transpose(0, 2, 1).reshape(-1, half.shape[1]).astype(float) for half in halves
        ]
        new_between, new_within = corrca.covariances(*samples)
        between, within = between + new_between, within + new_within
        print(f"participant {participant}: covariances added", flush=True)
    return corrca.components(between, within, config.N_CHANNEL_COMPONENTS, config.SHRINKAGE)[0]


def describe_rows():
    """Return one row of labels for each participant and image."""
    names = dataset.concept_names()
    image = np.arange(config.N_IMAGES)
    concept = image // config.IMAGES_PER_CONCEPT
    categories = dataset.concept_categories(names)
    tables = []
    for participant in config.PARTICIPANTS:
        info = pd.DataFrame(
            {
                "participant": participant,
                "image": image,
                "concept": concept,
                "concept_name": np.array(names)[concept],
                "held_out": dataset.held_out_concepts()[concept],
            }
        )
        rows = categories.iloc[concept].reset_index(drop=True)
        tables.append(pd.concat([info, rows], axis=1))
    return pd.concat(tables, ignore_index=True)


def main():
    """Write the features, the labels and the channel weights."""
    dataset.FEATURES.parent.mkdir(parents=True, exist_ok=True)
    train_images = np.repeat(~dataset.held_out_concepts(), config.IMAGES_PER_CONCEPT)
    weights = learn_channel_weights(train_images).astype(np.float32)
    features = []
    for participant in config.PARTICIPANTS:
        responses, _ = recordings.load_participant(participant)
        curves = np.einsum("ck,ipct->ipkt", weights, responses)
        features.append(curves.reshape(*curves.shape[:2], -1).astype(np.float32))
        print(f"participant {participant}: {features[-1].shape}", flush=True)
    np.save(dataset.CHANNEL_WEIGHTS, weights)
    np.save(dataset.FEATURES, np.concatenate(features))
    describe_rows().to_parquet(dataset.LABELS)


if __name__ == "__main__":
    main()
