"""Checks for the pure helpers. Run with `pytest` or `python test_dogs.py`; no dataset needed."""
from dogs import breed_name, loosen
from train import split_validation


def test_breed_names_are_readable():
    assert breed_name('n02085620-Chihuahua') == 'Chihuahua'
    assert breed_name('n02113978-Mexican_hairless') == 'Mexican hairless'
    assert breed_name('n02098105-soft-coated_wheaten_terrier') == 'Soft-coated wheaten terrier'


def test_loosen_goes_from_the_box_to_the_whole_photo():
    box = (100, 50, 300, 250)
    assert loosen(box, 500, 400, 0) == box
    assert loosen(box, 500, 400, 1) == (0, 0, 500, 400)
    left, top, right, bottom = loosen(box, 500, 400, 0.5)
    assert 0 < left < 100 and 0 < top < 50 and 300 < right < 500 and 250 < bottom < 400


def test_validation_is_stratified_disjoint_and_repeatable():
    items = [(f'{label}/{i}.jpg', label) for label in range(5) for i in range(40)]
    train, valid = split_validation(items, per_class=10, seed=42)
    assert len(valid) == 50 and len(train) == 150
    assert not set(train) & set(valid)
    assert all(sum(1 for _, label in valid if label == k) == 10 for k in range(5))
    assert split_validation(items, per_class=10, seed=42) == (train, valid)


if __name__ == '__main__':
    for name, check in list(globals().items()):
        if name.startswith('test_'):
            check()
            print('ok', name)
