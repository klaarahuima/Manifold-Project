import numpy as np
from PIL import Image

from manifold.data import load_object, synthetic_object, train_test_split_views


def test_views_are_sorted_by_number(tmp_path):
    # sorting the file names as text would give 0, 1, 10, 2
    for i in [0, 1, 2, 10]:
        Image.fromarray(np.full((8, 8), i * 10, dtype=np.uint8)).save(tmp_path / f"obj3__{i}.png")
    # a file from another object that shouldn't be loaded
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(tmp_path / "obj30__0.png")

    images, degrees = load_object(3, tmp_path)
    assert degrees.tolist() == [0, 5, 10, 50]
    assert images.shape == (4, 128 * 128)
    assert np.allclose(images[:, 0], np.array([0, 10, 20, 100]) / 255.0, atol=1e-2)


def test_each_test_view_is_between_two_training_views():
    train, test = train_test_split_views(72, stride=2)
    assert len(train) == len(test) == 36
    assert all(t - 1 in train and (t + 1) % 72 in train for t in test)


def test_synthetic_object_is_a_loop():
    images, degrees = synthetic_object(n_views=72)
    steps = np.linalg.norm(np.diff(np.vstack([images, images[:1]]), axis=0), axis=1)
    assert steps.max() / steps.min() < 1.5
    assert degrees[1] == 5
