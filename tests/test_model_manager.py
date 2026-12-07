from app.application.model_manager import ModelManager
from app.application.ports import NullObserver
from app.domain.models import UnavailableReason


class Recorder(NullObserver):
    def __init__(self):
        self.events = []

    def model_loaded(self, trigger, version):
        self.events.append(("ok", trigger, version))

    def model_load_failed(self, trigger, reason, cause):
        self.events.append(("failed", trigger, reason))


def test_before_loading_there_is_no_model_and_the_reason_is_loading(loader):
    models = ModelManager(loader)

    assert models.current() is None
    assert models.reason == UnavailableReason.LOADING


def test_a_successful_load_activates_the_champion(loader):
    observer = Recorder()
    models = ModelManager(loader, observer)

    assert models.load("startup") is True
    assert models.current().version == "1"
    assert models.reason is None
    assert observer.events == [("ok", "startup", "1")]


def test_each_failure_keeps_its_reason(loader):
    models = ModelManager(loader)
    for reason in (
        UnavailableReason.REGISTRY_UNAVAILABLE,
        UnavailableReason.NO_CHAMPION,
        UnavailableReason.INCOMPATIBLE_MODEL,
    ):
        loader.reason = reason

        assert models.load("startup") is False
        assert (models.current(), models.reason) == (None, reason)


def test_an_unexpected_failure_of_the_loader_does_not_escape(loader):
    loader.champion_version = lambda: 1 / 0
    models = ModelManager(loader)

    assert models.load("startup") is False
    assert models.reason == UnavailableReason.INCOMPATIBLE_MODEL


def test_the_initial_load_retries_with_growing_and_bounded_waits(loader):
    loader.reason = UnavailableReason.NO_CHAMPION
    models = ModelManager(loader, retry_max_seconds=60)
    waits = []

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 7:
            loader.reason = None
        return False

    models.run_initial_load(wait)

    assert waits == [2, 4, 8, 16, 32, 60, 60]
    assert models.current().version == "1"


def test_the_retries_stop_when_asked_to(loader):
    loader.reason = UnavailableReason.NO_CHAMPION
    models = ModelManager(loader)

    models.run_initial_load(lambda seconds: True)

    assert loader.attempts == 1


def test_the_retries_stop_when_another_load_already_succeeded(loader):
    models = ModelManager(loader)
    models.load("reload")

    models.run_initial_load(lambda seconds: False)

    assert loader.attempts == 1


def test_a_registry_that_fails_after_loading_changes_nothing(loader):
    models = ModelManager(loader)
    models.load("startup")
    loader.reason = UnavailableReason.REGISTRY_UNAVAILABLE

    assert models.load("reload") is False
    assert models.current().version == "1"
    assert models.reason is None


def test_start_loads_in_the_background_and_stop_ends_it(loader):
    models = ModelManager(loader, retry_max_seconds=0.01)

    models.start()
    models.join(timeout=2)
    models.stop()

    assert models.current().version == "1"
