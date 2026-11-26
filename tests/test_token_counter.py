from app.core.token_counter import TiktokenCounter, ApproximateTokenCounter, get_token_counter


def test_tiktoken_counter():
    counter = TiktokenCounter()
    assert counter.count_tokens("") == 0
    count = counter.count_tokens("Hello world, this is a test string.")
    assert count > 0


def test_approximate_token_counter():
    counter = ApproximateTokenCounter()
    assert counter.count_tokens("") == 0
    assert counter.count_tokens("12345678") == 2


def test_token_counter_factory():
    counter = get_token_counter()
    assert counter is not None
