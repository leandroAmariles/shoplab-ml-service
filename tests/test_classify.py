import pytest

from app.application.classify import ClassifyMessages
from app.domain.errors import InternalError, ModelUnavailableError
from app.domain.models import INTENTS, CustomerMessage
from tests.conftest import FakeModel


class Provider:
    def __init__(self, model):
        self.model = model
        self.reads = 0

    def current(self):
        self.reads += 1
        return self.model.loaded if self.model else None


def messages(*texts, language=None):
    return [CustomerMessage(text, language) for text in texts]


def test_one_prediction_per_message_in_order():
    result = ClassifyMessages(Provider(FakeModel("7")))(messages("hola", "mi pedido", "quiero una devolucion"))

    assert result.model_version == "7"
    assert [p.intent for p in result.predictions] == ["charla", "pedido", "politica"]
    for prediction in result.predictions:
        assert set(prediction.probabilities) == set(INTENTS)
        assert sum(prediction.probabilities.values()) == pytest.approx(1.0, abs=1e-6)


def test_the_model_only_sees_masked_text():
    model = FakeModel("1")

    ClassifyMessages(Provider(model))(messages("escribe a persona@example.com", "llama al 11987654321"))

    assert model.seen == [["escribe a [EMAIL]", "llama al [PHONE]"]]


def test_the_active_model_is_read_once_so_a_swap_cannot_mix_versions():
    first, second = FakeModel("1"), FakeModel("2")
    provider = Provider(first)
    first.on_predict = lambda: setattr(provider, "model", second)

    result = ClassifyMessages(provider)(messages("hola", "mi pedido"))

    assert result.model_version == "1"
    assert provider.reads == 1
    assert second.seen == []


def test_language_does_not_change_the_prediction_and_it_is_deterministic():
    classify = ClassifyMessages(Provider(FakeModel("1")))

    alone = classify(messages("mi pedido", language="es")).predictions[0]
    in_batch = classify(messages("hola", "mi pedido", language="pt")).predictions[1]

    assert alone == in_batch


def test_without_a_model_it_is_unavailable():
    with pytest.raises(ModelUnavailableError):
        ClassifyMessages(Provider(None))(messages("hola"))


def test_a_model_that_answers_fewer_rows_than_asked_is_an_internal_error():
    model = FakeModel("1")
    model.loaded = type(model.loaded)(version="1", mask=str, predict=lambda texts: [])

    with pytest.raises(InternalError):
        ClassifyMessages(Provider(model))(messages("hola"))
