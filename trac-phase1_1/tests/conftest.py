import pytest

from src.command_processor import CommandProcessor
from src.config_loader import load_all
from src.state_manager import StateManager


@pytest.fixture(scope="session")
def config():
    return load_all()


@pytest.fixture
def settings(config):
    return config.settings


@pytest.fixture
def commands(config):
    return config.commands


@pytest.fixture
def tool_status(config):
    return config.tool_status


@pytest.fixture
def state_manager(commands, tool_status):
    return StateManager(commands, tool_status)


@pytest.fixture
def processor(commands, tool_status):
    return CommandProcessor(commands, tool_status)
