import numpy as np
import pytest

from mri_segment.sampler import CropSampler, fixed_batches, load_subjects, standardize


def test_standardize_keeps_zeros():
    x = np.zeros((3, 3, 3, 2), np.int16)
    x[1:, ..., 0] = 7
    x[..., 1] = 3
    z = standardize(x, np.array([5.0, 3.0]), np.array([2.0, 1.0]))
    assert (z[0, ..., 0] == 0).all() and (z[1:, ..., 0] == 1).all() and (z[..., 1] == 0).all()


@pytest.mark.parametrize('crop,batch', [((32, 48, 32), 3), (48, 2)])
def test_shapes_and_tumour_share(local, crop, batch):
    s = CropSampler(load_subjects(local, ['S1', 'S2']), crop=crop, batch_size=batch,
                    steps_per_epoch=20, seed=1)
    x, y = s[0]
    shape = crop if isinstance(crop, tuple) else (crop,) * 3
    assert x.shape == (batch, *shape, 4) and x.dtype == np.float32
    assert y.shape == (batch, *shape) and y.dtype == np.int32


def test_tumour_crops_drawn_per_crop(local):
    # S2 is larger than the crop, so a random crop can miss its tumour; tumour crops cannot
    subjects = load_subjects(local, ['S2'])
    with_tumour = {}
    for fraction in (0.0, 1 / 3, 1.0):
        s = CropSampler(subjects, crop=16, batch_size=2, steps_per_epoch=300, seed=4,
                        tumour_fraction=fraction, spatial='none')
        crops = [y for i in range(len(s)) for y in s[i][1]]
        with_tumour[fraction] = np.mean([(y > 0).any() for y in crops])
    assert with_tumour[1.0] == 1.0
    assert with_tumour[0.0] < with_tumour[1 / 3] < 1.0
    # expected share: 1/3 + 2/3 * (share of random crops that happen to hit tumour)
    expected = 1 / 3 + 2 / 3 * with_tumour[0.0]
    assert abs(with_tumour[1 / 3] - expected) < 0.06


def test_padding_is_zero(local):
    # S3 is 36^3, smaller than the crop on every axis, so every crop holds all of it
    s = CropSampler(load_subjects(local, ['S3']), crop=48, batch_size=2, spatial='none', seed=0)
    x, y = s[0]
    for b in range(2):
        nonzero = np.argwhere((x[b] != 0).any(-1))
        extent = nonzero.max(0) - nonzero.min(0) + 1
        assert (extent == 32).all()            # the 32^3 "brain" inside the 36^3 box


def test_reproducible_and_epochs_differ(local):
    subjects = load_subjects(local, ['S1', 'S2'])
    a = CropSampler(subjects, crop=32, batch_size=2, seed=5)
    b = CropSampler(subjects, crop=32, batch_size=2, seed=5)
    np.testing.assert_array_equal(a[3][0], b[3][0])
    first = a[3][0].copy()
    a.set_epoch(1)
    assert not np.array_equal(first, a[3][0])


def test_flips_keep_labels_aligned(local):
    s = CropSampler(load_subjects(local, ['S1']), crop=32, batch_size=4, spatial='flips', seed=2)
    x, y = s[0]
    # in the synthetic subject the labels form nested cubes centred on the tumour;
    # every labelled voxel must still lie inside the non-zero "brain"
    assert ((x != 0).any(-1) | (y == 0)).all()


def test_cube_needs_cubic_crop(local):
    with pytest.raises(ValueError):
        CropSampler(load_subjects(local, ['S1']), crop=(32, 48, 32), spatial='cube')


def test_intensity_augmentation_runs(local):
    s = CropSampler(load_subjects(local, ['S1', 'S2']), crop=32, batch_size=4, intensity=True)
    x, _ = s[0]
    assert np.isfinite(x).all()


def test_label_copies_and_fixed_batches(local):
    s = CropSampler(load_subjects(local, ['S1']), crop=32, batch_size=2, label_copies=3)
    x, y = s[0]
    assert isinstance(y, tuple) and len(y) == 3
    batches = fixed_batches(s, 2)
    assert len(batches) == 2 and batches[0][1].shape == (2, 32, 32, 32)
