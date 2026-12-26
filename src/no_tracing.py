# LangSmith can record every model call, and that is the whole text of a visitor's
# document. One environment variable is enough to turn it on, so everything that gets
# documents of visitors turns it off itself: streamlit_app.py and api/main.py.
#
# This file imports nothing from langchain, because it has to run before that does.

import os

NAMES = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2")


def turn_off_tracing():
    """Call it before the first import of anything from langchain. .env does not turn it on
    again, because load_dotenv() never changes a variable that is already set."""
    for name in NAMES:
        os.environ[name] = "false"
