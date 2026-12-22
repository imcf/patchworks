"""Objects followed through time, and one timepoint of a series."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from patchworks import track, track_objects  # noqa: E402
from patchworks.cli import main  # noqa: E402
from patchworks.plugins.ome_zarr import (  # noqa: E402
    count_timepoints,
    to_ome_zarr,
    write_labels,
)


def _frame(points, volumes=100.0):
    f = pd.DataFrame(points, columns=["y", "x"], dtype=float)
    f["volume"] = volumes
    f.index = np.arange(1, len(f) + 1)
    return f


def test_neighbours_moving_together_are_not_swapped():
    """Each moves nearer to where its neighbour was than to its own place:
    linked one by one the first takes its neighbour's."""
    row = np.array([[0, 10 * k] for k in range(6)], float)
    out = track_objects(
        [_frame(row), _frame(row + [0, 4]), _frame((row + [0, 8])[::-1])],
        max_distance=9,
    )
    assert out["track_id"].nunique() == 6
    for _, one in out.groupby("track_id"):
        assert np.allclose(np.diff(one["x"]), 4)


def test_a_gap_an_end_and_a_new_object():
    a, b, c = [0, 0], [0, 100], [100, 0]
    frames = [_frame([a, b]), _frame([a]), _frame([a, b, c])]
    out = track_objects(frames, max_distance=5)
    assert out.groupby("track_id")["timepoint"].apply(list).to_dict() == {
        1: [0, 1, 2],
        2: [0, 2],
        3: [2],
    }
    assert not out["parent_track"].any()
    # Not followed over a gap: the one that comes back is new.
    out = track_objects(frames, max_distance=5, gap=0)
    assert out["track_id"].nunique() == 4
    # An empty timepoint, at the start or in the middle.
    empty = _frame(np.empty((0, 2)))
    out = track_objects([empty, _frame([a]), empty, _frame([a])], 5)
    assert out["track_id"].tolist() == [1, 1]
    assert len(track_objects([empty, empty], 5)) == 0
    with pytest.raises(ValueError, match="above 0"):
        track_objects(frames, 0)


def test_a_division_names_the_mother():
    out = track_objects(
        [
            _frame([[0, 0], [0, 60]], [100.0, 100.0]),
            # The first divides; the second gets a new neighbour, itself
            # as large as before.
            _frame(
                [[0, -4], [0, 5], [0, 60], [0, 66]],
                [50.0, 50.0, 100.0, 50.0],
            ),
        ],
        max_distance=10,
    )
    last = out[out["timepoint"] == 1].set_index("label")
    assert last.loc[1, "track_id"] == 1
    assert last.loc[2, "parent_track"] == 1
    assert last.loc[4, "parent_track"] == 0


def test_followed_over_the_objects_own_size_by_default():
    # 100 voxels in 2-D: 11.3 across.
    near = track_objects([_frame([[0, 0]]), _frame([[0, 11]])])
    far = track_objects([_frame([[0, 0]]), _frame([[0, 12]])])
    assert near["track_id"].nunique() == 1 and far["track_id"].nunique() == 2


@pytest.fixture
def movie(tmp_path):
    """A series' folder as a batch leaves it: one work_dir per timepoint."""
    from patchworks._tables import compute_table

    for t in range(3):
        labels = np.zeros((4, 64, 64), "int32")
        # The ids change from one timepoint to the next.
        for k, y in enumerate((5, 30, 50)):
            labels[1:3, y : y + 8, 10 + 3 * t : 18 + 3 * t] = 1 + (k + t) % 3
        path = to_ome_zarr(
            labels.astype("uint16"),
            tmp_path / "movie" / f"t{t:04d}" / "image.zarr",
            axes="zyx",
            pixel_size={"z": 1.0, "y": 0.5, "x": 0.5},
            n_levels=1,
            progress=False,
        )
        write_labels(path, labels, name="cells", progress=False)
        compute_table(path, "cells")
    return tmp_path / "movie"


def test_track_a_series_from_its_tables(movie, tmp_path, capsys):
    from patchworks import Review

    out = tmp_path / "t.csv"
    args = ["track", str(movie), "--labels", "cells", "--out", str(out)]
    assert main(args) == 0
    assert "3 tracks over 3 timepoints, 3 of them" in capsys.readouterr().out
    found = pd.read_csv(out)
    first = found[found["track_id"] == 1]
    assert first["label"].tolist() == [1, 2, 3]
    np.testing.assert_allclose(np.diff(first["x"]), 1.5)  # in micrometers
    # A rejected object is not followed.
    stores = sorted(str(p) for p in movie.glob("t*/image.zarr"))
    Review(stores[1]).decide("cells", 2, "wrong")
    assert len(track(stores, "cells")) == 8
    with pytest.raises(KeyError, match="no object table of 'nuclei'"):
        track(stores, "nuclei")


def test_one_timepoint_is_converted(tmp_path):
    from patchworks import load_ome_zarr

    data = np.arange(3 * 2 * 4 * 16 * 16, dtype="uint16")
    data = data.reshape(3, 2, 4, 16, 16)
    src = to_ome_zarr(
        data, tmp_path / "m.zarr", axes="tczyx", n_levels=1, progress=False
    )
    assert count_timepoints(src) == 3
    out = to_ome_zarr(
        src, tmp_path / "one.zarr", timepoint=2, n_levels=1, progress=False
    )
    assert count_timepoints(out) == 1
    np.testing.assert_array_equal(
        load_ome_zarr(out, channel=1).compute(), data[2, 1]
    )
    # An image without a time axis has its timepoint 0, and no other.
    to_ome_zarr(
        out, tmp_path / "z.zarr", timepoint=0, n_levels=1, progress=False
    )
    with pytest.raises(ValueError, match="timepoint 3: the image has 3"):
        to_ome_zarr(src, tmp_path / "x.zarr", timepoint=3, progress=False)


def test_a_movies_time_axis_is_not_taken_for_channels(tmp_path):
    """The axes an OME-Zarr input names are used, not guessed from their
    number: a t,z,y,x movie was converted as c,z,y,x."""
    from patchworks._io import open_group_any
    from patchworks.plugins.ome_zarr import read_ngff_attr

    movie = np.zeros((3, 4, 16, 16), "uint16")
    src = to_ome_zarr(
        movie, tmp_path / "m.zarr", axes="tzyx", n_levels=1, progress=False
    )
    out = to_ome_zarr(src, tmp_path / "o.zarr", n_levels=1, progress=False)
    ms = read_ngff_attr(open_group_any(out).attrs, "multiscales")[0]
    assert [a["name"] for a in ms["axes"]] == ["t", "z", "y", "x"]
