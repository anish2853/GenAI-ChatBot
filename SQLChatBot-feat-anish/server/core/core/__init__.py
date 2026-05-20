"""
Core package for the AI SQL chatbot.

Exposes the high-level `SQLChatbotPipeline` used by the Streamlit UI.
"""

from .pipeline import SQLChatbotPipeline

__all__ = ["SQLChatbotPipeline"]

