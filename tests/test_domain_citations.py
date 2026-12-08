import pytest
from pydantic import ValidationError

from casescout.domain.citations import REPORTERS, CitationKey


@pytest.mark.parametrize("reporter", sorted(REPORTERS))
def test_every_allowed_reporter_builds(reporter):
    key = CitationKey(volume="12", reporter=reporter, page="345")
    assert str(key) == f"12 {reporter} 345"


def test_required_reporters_present():
    required = {
        "U.S.", "S. Ct.", "L. Ed.", "L. Ed. 2d", "F.", "F.2d", "F.3d", "F.4th", "F. Supp.",
        "F. Supp. 2d", "F. Supp. 3d", "F. App'x", "So.", "So. 2d", "So. 3d", "Fla.",
        "Fla. L. Weekly", "B.R.",
    }  # fmt: skip
    assert required <= REPORTERS


@pytest.mark.parametrize(
    "reporter",
    [
        "my client John Doe",
        "Smith v. Jones",
        "F.3d and also the defendant stole",
        "",
        "f.3d",  # exact abbreviations only
        "F.\n3d",
        "X" * 200,
        "Doe v. Acme Corp, 12 F.3d 3",
    ],
)
def test_prose_reporters_are_rejected(reporter):
    with pytest.raises(ValidationError):
        CitationKey(volume="1", reporter=reporter, page="2")


@pytest.mark.parametrize(
    "value", ["", "abc", "1 2", "-1", "1.5", "123456", "1\n2", "①", " ", "1e3"]
)
def test_volume_and_page_must_be_digits(value):
    with pytest.raises(ValidationError):
        CitationKey(volume=value, reporter="F.3d", page="1")
    with pytest.raises(ValidationError):
        CitationKey(volume="1", reporter="F.3d", page=value)


def test_non_string_components_rejected():
    for bad in (None, 1.5, ["1"], True):
        with pytest.raises(ValidationError):
            CitationKey(volume=bad, reporter="F.3d", page="1")  # type: ignore[arg-type]
    assert CitationKey(volume=12, reporter="F.3d", page=3).volume == "12"  # ints are fine


def test_key_is_frozen_and_hashable():
    key = CitationKey(volume="1", reporter="F.3d", page="2")
    with pytest.raises(ValidationError):
        key.volume = "9"  # type: ignore[misc]
    assert len({key, CitationKey(volume="1", reporter="F.3d", page="2")}) == 1
