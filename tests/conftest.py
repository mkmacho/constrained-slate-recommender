"""
Shared fixtures.

All data is generated in-process by ``slate.synth``. Nothing here is derived
from real users, and no test needs credentials or a network.
"""

import pytest

from slate.features import Featurizer
from slate.recommender import SlateBuilder
from slate.scoring import PopularityScorer
from slate.storage import LocalStore
from slate.synth import make_catalog, make_events, write_store


@pytest.fixture(scope="session")
def catalog():
    return make_catalog()


@pytest.fixture(scope="session")
def events(catalog):
    return make_events(catalog)


@pytest.fixture(scope="session")
def store_dir(tmp_path_factory, catalog, events):
    return write_store(tmp_path_factory.mktemp("store"), catalog, events)


@pytest.fixture
def store(store_dir):
    return LocalStore(store_dir)


@pytest.fixture
def featurizer():
    return Featurizer()


@pytest.fixture
def builder(catalog):
    return SlateBuilder(catalog, PopularityScorer())


@pytest.fixture
def client(builder):
    from slate.api import create_app

    app = create_app(builder=builder)
    app.config.update(TESTING=True)
    return app.test_client()
