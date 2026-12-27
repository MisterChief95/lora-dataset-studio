import numpy as np
from PIL import Image, ImageFilter

from curation import Scanner, analyze, duplicate_groups
from image_ops import CropBox, ImageEditState


def _picture(seed: int, size=(640, 480)) -> Image.Image:
    """Blocks of colour with hard edges, different for every seed."""
    cells = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(cells).resize(size, Image.Resampling.NEAREST)


def _save(tmp_path, name: str, image: Image.Image, **kwargs):
    path = tmp_path / name
    image.save(path, **kwargs)
    return (name, path, ImageEditState())


def test_resized_and_recompressed_copies_group_with_the_largest_first(tmp_path):
    images = [
        _save(tmp_path, "small.jpg", _picture(1).resize((320, 240)), quality=60),
        _save(tmp_path, "big.png", _picture(1)),
        _save(tmp_path, "other.png", _picture(2)),
    ]
    report = Scanner().scan(images, distance=8)
    assert report["duplicates"] == [["big.png", "small.jpg"]]
    assert report["unreadable"] == []


def test_flat_images_only_match_the_same_colour(tmp_path):
    images = [
        _save(tmp_path, f"{name}.png", Image.new("RGB", (64, 64), colour))
        for name, colour in (("red", "red"), ("red2", "red"), ("blue", "blue"))
    ]
    features = {name: analyze(path, state) for name, path, state in images}
    assert duplicate_groups(features, distance=8) == [["red.png", "red2.png"]]


def test_excluded_images_do_not_form_groups(tmp_path):
    first = _save(tmp_path, "a.png", _picture(1))
    name, path, _ = _save(tmp_path, "b.png", _picture(1))
    report = Scanner().scan([first, (name, path, ImageEditState(excluded=True))], distance=8)
    assert report["duplicates"] == []
    assert {i["name"]: i["excluded"] for i in report["images"]} == {"a.png": False, "b.png": True}


def test_blur_lowers_sharpness_but_a_soft_background_does_not(tmp_path):
    sharp = _picture(3)
    blurred = sharp.filter(ImageFilter.GaussianBlur(4))
    subject = blurred.copy()
    subject.paste(sharp.crop((160, 120, 480, 360)), (160, 120))
    scores = {
        name: analyze(*_save(tmp_path, f"{name}.png", image)[1:]).sharpness
        for name, image in (("sharp", sharp), ("blurred", blurred), ("subject", subject))
    }
    assert scores["blurred"] < scores["sharp"] / 5
    assert scores["subject"] > scores["blurred"] * 5


def test_size_follows_rotation_and_crop_and_is_remeasured_when_the_crop_changes(tmp_path):
    name, path, _ = _save(tmp_path, "a.png", _picture(1))
    scanner = Scanner()
    assert scanner.scan([(name, path, ImageEditState())], 8)["images"][0]["width"] == 640

    state = ImageEditState(rotate90=90, crop=CropBox(x=0, y=0, width=0.5, height=0.25), target_mp=4.0)
    image = scanner.scan([(name, path, state)], 8)["images"][0]
    assert (image["width"], image["height"]) == (240, 160)


def test_an_unreadable_file_is_reported_and_does_not_stop_the_scan(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    report = Scanner().scan([("bad.png", bad, ImageEditState()), _save(tmp_path, "a.png", _picture(1))], 8)
    assert report["unreadable"] == ["bad.png"]
    assert [i["name"] for i in report["images"]] == ["a.png"]
