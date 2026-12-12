"""Optional tracing shared by ingestion, retrieval and generation."""

try:
    from langfuse import observe
except ImportError:
    def observe(**kwargs):
        return lambda function: function

try:
    from langfuse.openai import OpenAI
except ImportError:
    from openai import OpenAI
