from __future__ import annotations

from fastapi import APIRouter, HTTPException

from server.auth.service import AuthService
from server.chatbot.service import ChatbotService
from server.storage.history import HistoryService
from shared.models.api import (
    DatabaseConnectRequest,
    DatabaseConnectResponse,
    HistoryListRequest,
    HistoryListResponse,
    IndexRebuildResponse,
    IndexStatusResponse,
    LLMConfigRequest,
    LLMConfigResponse,
    LoginRequest,
    LoginResponse,
    LogoutRequest,
    LogoutResponse,
    NewChatRequest,
    NewChatResponse,
    QueryRequest,
    QueryResponse,
)


router = APIRouter()
chatbot_service = ChatbotService()
auth_service = AuthService()
history_service = HistoryService()


@router.post("/database/connect", response_model=DatabaseConnectResponse)
def connect_database(request: DatabaseConnectRequest) -> DatabaseConnectResponse:
    try:
        return chatbot_service.connect_database(request)
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/llm/configure", response_model=LLMConfigResponse)
def configure_llm(request: LLMConfigRequest) -> LLMConfigResponse:
    try:
        return chatbot_service.configure_llm(request)
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/index/status", response_model=IndexStatusResponse)
def get_index_status() -> IndexStatusResponse:
    return chatbot_service.get_index_status()


@router.post("/index/rebuild", response_model=IndexRebuildResponse)
def rebuild_index() -> IndexRebuildResponse:
    try:
        return chatbot_service.rebuild_index()
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    try:
        response = chatbot_service.run_query(request)
        history_service.record_query(request, response)
        return response
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/login", response_model=LoginResponse)
def login(request: LoginRequest) -> LoginResponse:
    return auth_service.login(request)


@router.post("/logout", response_model=LogoutResponse)
def logout(request: LogoutRequest) -> LogoutResponse:
    return auth_service.logout(request)


@router.post("/history", response_model=HistoryListResponse)
def list_history(request: HistoryListRequest) -> HistoryListResponse:
    conversations = history_service.list_conversations(request.user_id)
    return HistoryListResponse(success=True, conversations=conversations)


@router.get("/history/{conversation_id}", response_model=QueryResponse)
def get_history(conversation_id: str) -> QueryResponse:
    response = history_service.get_conversation(conversation_id)
    if response is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return response


@router.post("/new_chat", response_model=NewChatResponse)
def new_chat(request: NewChatRequest) -> NewChatResponse:
    conversation = history_service.new_chat(request.user_id)
    return NewChatResponse(
        success=True,
        conversation_id=conversation.conversation_id,
        message="New conversation initialized.",
    )
